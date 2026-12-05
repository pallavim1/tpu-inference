# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Chunked execution wrapper for the JinaBert v2 encoder megakernel.

A single megakernel call holds the residual stream in VMEM and therefore caps
tokens per call at `MAX_TOKENS_PER_CALL` (2,048). Because encoder requests in a
step never attend to each other, any multi-request step with T > 2,048 tokens
(where every individual request is at most `chunk_size` <= 2,048 tokens) can be
partitioned on request boundaries into chunks of at most `chunk_size` tokens,
run through the unchanged single-call megakernel once per active chunk, and
gathered back into the original token order.

This keeps every kernel call at today's VMEM footprint while lifting the step
size limit (`--max-num-batched-tokens`) to whatever fits in HBM.
"""

import functools
import math
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tpu_inference.kernels.jina_bert_megakernel import kernel as mk


class ChunkPlan(NamedTuple):
    """Static-shape chunking plan produced by `plan_chunks`.

    Attributes:
      token_dest: int32 [T] flat destination index for each input token in
        `[0, K * chunk_size)` (to scatter `[T, D]` into `[K, chunk_size, D]`
        and gather outputs back). Padding tokens past `sum(eff_lens)` receive
        the out-of-bounds sentinel `K * chunk_size`.
      chunk_seq_lens: int32 [K, max_num_seqs] per-chunk request lengths. Each
        request stays in its original slot index in the single chunk it was
        assigned to, and is 0 in all other chunks.
      num_active_chunks: int32 scalar in `[0, K]`, the number of non-empty
        chunks (contiguously occupying indices `0 .. num_active_chunks - 1`).
    """
    token_dest: jax.Array
    chunk_seq_lens: jax.Array
    num_active_chunks: jax.Array


def num_chunks_for_step(num_tokens: int,
                        max_num_seqs: int,
                        chunk_size: int = mk.MAX_TOKENS_PER_CALL) -> int:
    """Compile-time worst-case number of chunks for greedy arrival-order packing.

    Every adjacent pair of non-empty chunks holds strictly more than
    `chunk_size` tokens (since the first request in the second chunk did not
    fit in the first), so at most `2 * ceil(T / chunk_size) - 1` chunks can be
    non-empty, and never more than `max_num_seqs` (each chunk holds at least
    one request).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if num_tokens <= 0 or max_num_seqs <= 0:
        return 0
    return min(max_num_seqs, 2 * math.ceil(num_tokens / chunk_size) - 1)


def plan_chunks(seq_lens: jax.Array,
                num_tokens: int,
                *,
                chunk_size: int = mk.MAX_TOKENS_PER_CALL) -> ChunkPlan:
    """Packs requests greedily in arrival order into chunks of <= `chunk_size`.

    Follows the `seq_lens` conventions of `build_tile_metadata`: requests are
    laid out back to back from token 0, negative lengths are clamped to 0,
    zero-length slots are ignored without opening a chunk, cumulative lengths
    are clipped at `num_tokens`, and tokens past `sum(eff_lens)` are padding.
    A request is never split across chunks.

    Args:
      seq_lens: 1-D integer array `[max_num_seqs]` of per-request token counts.
      num_tokens: static token count `T` of the step (`x.shape[0]`).
      chunk_size: maximum tokens per chunk (default `MAX_TOKENS_PER_CALL`).

    Returns:
      `ChunkPlan` with static shapes `[T]`, `[K, max_num_seqs]`, and `()`.

    Raises:
      ValueError: on invalid `num_tokens` / `chunk_size` / `seq_lens`, or (when
        called eagerly) if any effective request length exceeds `chunk_size`.
    """
    if num_tokens < 1:
        raise ValueError(f"num_tokens must be >= 1, got {num_tokens}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if seq_lens.ndim != 1 or not jnp.issubdtype(seq_lens.dtype, jnp.integer):
        raise ValueError(
            f"seq_lens must be a 1-D integer array, got {seq_lens.dtype}"
            f"{list(seq_lens.shape)}.")

    max_num_seqs = seq_lens.shape[0]
    if max_num_seqs == 0:
        return ChunkPlan(
            token_dest=jnp.zeros((num_tokens, ), dtype=jnp.int32),
            chunk_seq_lens=jnp.zeros((0, 0), dtype=jnp.int32),
            num_active_chunks=jnp.int32(0),
        )

    mk._check_max_request_len(seq_lens, num_tokens, chunk_size)

    num_chunks = num_chunks_for_step(num_tokens, max_num_seqs, chunk_size)
    lens = jnp.maximum(seq_lens.astype(jnp.int32), 0)
    cu = jnp.concatenate([jnp.zeros((1, ), jnp.int32), jnp.cumsum(lens)])
    cu = jnp.minimum(cu, num_tokens)  # Never let a request cover padding.
    eff_lens = cu[1:] - cu[:-1]  # [max_num_seqs]
    orig_starts = cu[:-1]  # [max_num_seqs]

    def _pack_step(carry, n):
        cur_chunk, cur_fill = carry
        non_empty = n > 0
        new_chunk = non_empty & (cur_fill > 0) & (cur_fill + n > chunk_size)
        assigned_chunk = jnp.where(new_chunk, cur_chunk + 1, cur_chunk)
        assigned_offset = jnp.where(new_chunk, jnp.int32(0), cur_fill)
        next_fill = jnp.where(non_empty, assigned_offset + n, cur_fill)
        # Mark zero-length slots with -1 so they never match any chunk id.
        out_chunk = jnp.where(non_empty, assigned_chunk, jnp.int32(-1))
        return (assigned_chunk, next_fill), (out_chunk, assigned_offset)

    (final_chunk, final_fill), (req_chunk, req_offset) = lax.scan(
        _pack_step, (jnp.int32(0), jnp.int32(0)), eff_lens)
    num_active_chunks = jnp.where(final_fill > 0, final_chunk + 1,
                                  jnp.int32(0))

    chunk_ids = jnp.arange(num_chunks, dtype=jnp.int32)[:, None]
    chunk_seq_lens = jnp.where(req_chunk[None, :] == chunk_ids,
                               eff_lens[None, :], jnp.int32(0))

    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    # Matches build_tile_metadata's `sum(tok[:, None] >= cu[None, 1:])` in O(T)
    # memory: returns the first non-zero request owning `tok`, or max_num_seqs
    # for trailing padding.
    seg = jnp.searchsorted(cu[1:], tok, side="right").astype(jnp.int32)
    is_real = seg < max_num_seqs
    safe_seg = jnp.minimum(seg, max_num_seqs - 1)
    dest_chunk = req_chunk[safe_seg]
    dest_pos = req_offset[safe_seg] + (tok - orig_starts[safe_seg])
    sentinel = jnp.int32(num_chunks * chunk_size)
    token_dest = jnp.where(is_real, dest_chunk * chunk_size + dest_pos,
                           sentinel)

    return ChunkPlan(
        token_dest=token_dest,
        chunk_seq_lens=chunk_seq_lens,
        num_active_chunks=num_active_chunks,
    )


def _chunked_body(x: jax.Array, seq_lens: jax.Array,
                  weights: mk.JinaBertPackedWeights, *,
                  alibi_slopes: tuple[float, ...], eps: float, precision: str,
                  tile: int | None, interpret: Any, version: str | None,
                  chunk_size: int) -> jax.Array:
    num_tokens, d = x.shape
    plan = plan_chunks(seq_lens, num_tokens, chunk_size=chunk_size)
    num_chunks = plan.chunk_seq_lens.shape[0]
    if num_chunks == 0:
        return jnp.zeros_like(x)

    flat_in = jnp.zeros((num_chunks * chunk_size, d), dtype=x.dtype)
    flat_in = flat_in.at[plan.token_dest].set(x, mode="drop")
    x_chunks = flat_in.reshape(num_chunks, chunk_size, d)

    single_call = mk._single_call_impl(num_tokens=chunk_size,
                                       alibi_slopes=alibi_slopes,
                                       eps=eps,
                                       precision=precision,
                                       tile=tile,
                                       interpret=interpret,
                                       version=version)

    def _run_chunk(k, out_buf):
        y_k = single_call(x_chunks[k], plan.chunk_seq_lens[k], weights)
        return out_buf.at[k].set(y_k)

    out_chunks = lax.fori_loop(jnp.int32(0), plan.num_active_chunks,
                               _run_chunk, jnp.zeros_like(x_chunks))
    flat_out = out_chunks.reshape(num_chunks * chunk_size, d)
    return flat_out.at[plan.token_dest].get(mode="fill", fill_value=0.0)


@functools.partial(jax.jit,
                   static_argnames=("alibi_slopes", "eps", "precision", "tile",
                                    "interpret", "version", "chunk_size"))
def _chunked_encoder_megakernel(x: jax.Array, seq_lens: jax.Array,
                                weights: mk.JinaBertPackedWeights, *,
                                alibi_slopes: tuple[float, ...], eps: float,
                                precision: str, tile: int | None,
                                interpret: Any, version: str | None,
                                chunk_size: int) -> jax.Array:
    return _chunked_body(x,
                         seq_lens,
                         weights,
                         alibi_slopes=alibi_slopes,
                         eps=eps,
                         precision=precision,
                         tile=tile,
                         interpret=interpret,
                         version=version,
                         chunk_size=chunk_size)


def jina_bert_encoder_megakernel_chunked(
        x: jax.Array,
        seq_lens: jax.Array,
        weights: mk.JinaBertPackedWeights,
        *,
        alibi_slopes: Sequence[float],
        eps: float = 1e-12,
        precision: str = "default",
        mesh: Mesh | None = None,
        tile: int | None = None,
        interpret: Any = False,
        version: str | None = None,
        chunk_size: int = mk.MAX_TOKENS_PER_CALL) -> jax.Array:
    """Runs the JinaBert encoder megakernel on arbitrary-length packed steps.

    For `x.shape[0] <= chunk_size`, delegates directly to a single
    `jina_bert_encoder_megakernel` call (identical output and zero scatter
    overhead). For `x.shape[0] > chunk_size`, packs requests greedily on
    request boundaries into chunks of at most `chunk_size` tokens, runs the
    existing megakernel once per active chunk, and gathers outputs back in the
    original token order.

    Args:
      x: float32 [T, D] encoder input. `T` may exceed `MAX_TOKENS_PER_CALL`
        as long as every individual request is at most `chunk_size` tokens.
      seq_lens: int [max_num_seqs] per-request token counts (same convention as
        `jina_bert_encoder_megakernel`).
      weights: output of `pack_jina_bert_weights` for the same `precision`.
      alibi_slopes: per-head ALiBi slopes (`get_alibi_slopes(num_heads)`).
      eps: LayerNorm epsilon.
      precision: matmul precision, one of `PRECISIONS`.
      mesh: optional 1-device mesh; the whole chunked step runs under a single
        `shard_map`.
      tile: token-tile size override (multiple of 128); None = heuristic.
      interpret: forwarded to `pallas_call` (e.g. `pltpu.InterpretParams()`).
      version: kernel implementation, one of `KERNEL_VERSIONS`; None = default.
      chunk_size: max tokens per kernel call (1 <= `chunk_size` <=
        `MAX_TOKENS_PER_CALL`, default `MAX_TOKENS_PER_CALL`).

    Returns:
      float32 [T, D] final hidden states. Padding rows are zero-filled on the
      chunked path (unspecified on the single-call fast path).

    Raises:
      ValueError: on malformed inputs, invalid `chunk_size`, or (when called
        eagerly) if any effective request length exceeds `chunk_size`.
    """
    if chunk_size < 1 or chunk_size > mk.MAX_TOKENS_PER_CALL:
        raise ValueError(
            f"chunk_size must be in [1, {mk.MAX_TOKENS_PER_CALL}], "
            f"got {chunk_size}.")
    alibi_slopes = tuple(float(s) for s in alibi_slopes)
    mk._check_inputs(x,
                     seq_lens,
                     weights,
                     alibi_slopes,
                     precision,
                     tile,
                     version,
                     max_tokens=None)
    mk._check_max_request_len(seq_lens, x.shape[0], chunk_size)
    if mesh is not None and mesh.size != 1:
        raise NotImplementedError(
            "The JinaBert encoder megakernel runs on a single TPU chip "
            f"(TP=1); got a mesh with {mesh.size} devices. Set "
            "USE_JINA_BERT_MEGAKERNEL=0 to use the XLA path.")
    if x.shape[0] <= chunk_size:
        return mk.jina_bert_encoder_megakernel(x,
                                               seq_lens,
                                               weights,
                                               alibi_slopes=alibi_slopes,
                                               eps=eps,
                                               precision=precision,
                                               mesh=mesh,
                                               tile=tile,
                                               interpret=interpret,
                                               version=version)
    if interpret is True:
        interpret = pltpu.InterpretParams()
    if mesh is None:
        return _chunked_encoder_megakernel(x,
                                           seq_lens,
                                           weights,
                                           alibi_slopes=alibi_slopes,
                                           eps=float(eps),
                                           precision=precision,
                                           tile=tile,
                                           interpret=interpret,
                                           version=version,
                                           chunk_size=chunk_size)
    impl = functools.partial(_chunked_body,
                             alibi_slopes=alibi_slopes,
                             eps=float(eps),
                             precision=precision,
                             tile=tile,
                             interpret=interpret,
                             version=version,
                             chunk_size=chunk_size)
    return jax.shard_map(impl,
                         mesh=mesh,
                         in_specs=(P(), P(), P()),
                         out_specs=P(),
                         check_vma=False)(x, seq_lens, weights)
