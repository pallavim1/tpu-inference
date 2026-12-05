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
"""Kernel-level tests for the JinaBert v2 encoder megakernel.

Covers input validation (including the hard T <= 2048 limit), the per-step
tile metadata, weight packing, the VMEM budget, and numerics against the dense
pure-JAX reference (`reference.py`). Numerics run the compiled kernel on TPU
and the Pallas TPU interpreter elsewhere (small sizes only).

The model-level kernel-vs-XLA comparison lives in
tests/models/jax/test_jina_bert_megakernel.py.
"""

from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest, parameterized
from jax._src import test_util as jtu
from jax.experimental.pallas import tpu as pltpu

from jax.sharding import Mesh

from tpu_inference.kernels.jina_bert_megakernel import chunked
from tpu_inference.kernels.jina_bert_megakernel import kernel as mk
from tpu_inference.kernels.jina_bert_megakernel import kernel_v2 as mk_v2
from tpu_inference.kernels.jina_bert_megakernel import reference as ref

jax.config.parse_flags_with_absl()

D, H, F, L = 512, 8, 2048, 4
SLOPES = tuple(2.0**-(i + 1) for i in range(H))


def _random_layers(seed: int = 0, num_layers: int = L):
    """Random per-layer weights at realistic scales, as float32."""
    key = jax.random.key(seed)
    layers = []
    for _ in range(num_layers):
        ks = list(jax.random.split(key, 16))
        key = ks.pop()

        def n(shape, std, ks=ks):
            return std * jax.random.normal(ks.pop(), shape, jnp.float32)

        layers.append(
            dict(q_w=n((D, H, D // H), 0.05),
                 q_b=n((H, D // H), 0.1),
                 k_w=n((D, H, D // H), 0.05),
                 k_b=n((H, D // H), 0.1),
                 v_w=n((D, H, D // H), 0.05),
                 v_b=n((H, D // H), 0.1),
                 o_w=n((H, D // H, D), 0.05),
                 o_b=n((D, ), 0.1),
                 ln1_g=1.0 + n((D, ), 0.1),
                 ln1_b=n((D, ), 0.1),
                 gate_w=n((D, 2 * F), 0.05),
                 down_w=n((F, D), 0.03),
                 down_b=n((D, ), 0.1),
                 ln2_g=1.0 + n((D, ), 0.1),
                 ln2_b=n((D, ), 0.1)))
    return layers


def _effective_lens(seq_lens, num_tokens):
    """Request lengths clipped to the step's token count."""
    eff, off = [], 0
    for n in seq_lens:
        n = max(0, min(int(n), num_tokens - off))
        eff.append(n)
        off += n
    return eff


def _errors(got, want, seq_lens):
    """(max abs error, min per-token cosine, min pooled cosine), real rows."""
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    lens = _effective_lens(seq_lens, got.shape[0])
    total = sum(lens)
    g, w = got[:total], want[:total]
    cos = np.sum(
        g * w, -1) / (np.linalg.norm(g, axis=-1) * np.linalg.norm(w, axis=-1))
    pooled, off = [], 0
    for n in lens:
        if n:
            a, b = g[off:off + n].mean(0), w[off:off + n].mean(0)
            pooled.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            off += n
    return float(np.max(np.abs(g - w))), float(cos.min()), float(min(pooled))


def _reference_encoder(x, seq_lens, layers, *, alibi_slopes, mxu_dtype=None):
    """Dense reference; evaluates per request for T > 4096 to bound HBM use.

    Requests never attend to each other in `reference_jina_bert_encoder`, so
    per-request evaluation is mathematically identical to a full [H, T, T]
    call without materializing a multi-GiB attention matrix at 8K/16K tokens.
    """
    num_tokens = x.shape[0]
    if num_tokens <= 4096:
        return ref.reference_jina_bert_encoder(x,
                                               seq_lens,
                                               layers,
                                               alibi_slopes=alibi_slopes,
                                               mxu_dtype=mxu_dtype)
    lens = _effective_lens(np.asarray(seq_lens), num_tokens)
    parts, off = [], 0
    for n in lens:
        if n > 0:
            y = ref.reference_jina_bert_encoder(
                x[off:off + n],
                jnp.array([n], jnp.int32),
                layers,
                alibi_slopes=alibi_slopes,
                mxu_dtype=mxu_dtype)
            parts.append(y)
            off += n
    if off < num_tokens:
        parts.append(jnp.zeros((num_tokens - off, x.shape[1]), jnp.float32))
    return jnp.concatenate(parts, axis=0)


def _on_tpu() -> bool:
    return jax.devices()[0].platform == "tpu"


class JinaBertMegakernelTest(jtu.JaxTestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.layers = _random_layers()

    def _packed(self, precision):
        return mk.pack_jina_bert_weights(self.layers, precision=precision)

    # ------------------------------------------------------------------
    # Validation.

    def test_rejects_more_than_max_tokens(self):
        self.assertEqual(mk.MAX_TOKENS, mk.MAX_TOKENS_PER_CALL)
        packed = self._packed("default")
        x = jnp.zeros((mk.MAX_TOKENS_PER_CALL + 1, D), jnp.float32)
        seq_lens = jnp.array([mk.MAX_TOKENS_PER_CALL + 1], jnp.int32)
        with self.assertRaisesRegex(ValueError, "at most 2048 tokens"):
            mk.jina_bert_encoder_megakernel(x,
                                            seq_lens,
                                            packed,
                                            alibi_slopes=SLOPES)
        # Also when traced under an outer jit (as in the model runner).
        with self.assertRaisesRegex(ValueError, "at most 2048 tokens"):
            jax.jit(lambda x, s: mk.jina_bert_encoder_megakernel(
                x, s, packed, alibi_slopes=SLOPES))(x, seq_lens)
        # The limit itself is accepted.
        mk._check_inputs(x[:mk.MAX_TOKENS_PER_CALL], seq_lens, packed, SLOPES,
                         "default", None)

    def test_rejects_malformed_inputs(self):
        packed = self._packed("default")
        x = jnp.zeros((16, D), jnp.float32)
        seq_lens = jnp.array([16], jnp.int32)
        call = mk.jina_bert_encoder_megakernel
        with self.assertRaises(TypeError):  # bf16 activations.
            call(x.astype(jnp.bfloat16), seq_lens, packed, alibi_slopes=SLOPES)
        with self.assertRaises(TypeError):  # Packed for the other precision.
            call(x, seq_lens, packed, alibi_slopes=SLOPES, precision="highest")
        with self.assertRaises(ValueError):
            call(x, seq_lens, packed, alibi_slopes=SLOPES, precision="bf16")
        with self.assertRaises(ValueError):
            call(x, seq_lens, packed, alibi_slopes=SLOPES, tile=200)
        with self.assertRaises(ValueError):
            call(x, seq_lens, packed, alibi_slopes=SLOPES, version="v3")
        with self.assertRaises(NotImplementedError):  # head_dim != 64.
            call(x, seq_lens, packed, alibi_slopes=SLOPES[:4])

    def test_kernel_versions(self):
        self.assertEqual(mk.DEFAULT_KERNEL_VERSION, "v2")
        self.assertEqual(mk.resolve_kernel_version(None, 256), "v2")
        self.assertEqual(mk.resolve_kernel_version("v1", 256), "v1")
        self.assertEqual(mk.resolve_kernel_version("v2", 128), "v2")
        # Tile overrides v2 does not implement run v1.
        self.assertEqual(mk.resolve_kernel_version("v2", 384), "v1")
        with self.assertRaisesRegex(ValueError, "version"):
            mk.resolve_kernel_version("v3", 256)

    def test_v2_gelu_matches_v1(self):
        x = jnp.linspace(-12.0, 12.0, 200001, dtype=jnp.float32)
        got = np.asarray(mk_v2.gelu_erf(x))
        np.testing.assert_allclose(got, np.asarray(mk.gelu_erf(x)), atol=2e-6)
        exact = np.asarray(jax.nn.gelu(x, approximate=False))
        np.testing.assert_allclose(got, exact, atol=2e-6)

    def test_unsupported_geometry_reason(self):
        self.assertIsNone(
            mk.unsupported_geometry_reason(hidden_size=512,
                                           num_heads=8,
                                           intermediate_size=2048))
        self.assertIsNotNone(  # Odd number of heads.
            mk.unsupported_geometry_reason(hidden_size=448,
                                           num_heads=7,
                                           intermediate_size=2048))
        self.assertIsNotNone(  # head_dim 32.
            mk.unsupported_geometry_reason(hidden_size=512,
                                           num_heads=16,
                                           intermediate_size=2048))
        self.assertIsNotNone(
            mk.unsupported_geometry_reason(hidden_size=512,
                                           num_heads=8,
                                           intermediate_size=1000))

    @mock.patch.object(mk, "_vmem_capacity_bytes", lambda: 128 * 1024 * 1024)
    def test_unsupported_vmem_reason(self):
        # On v6e (128 MiB of VMEM), jina-embeddings-v2-small-en fits at the
        # step limit in both modes, with both kernel versions.
        for version in mk.KERNEL_VERSIONS:
            for precision in mk.PRECISIONS:
                self.assertIsNone(
                    mk.unsupported_vmem_reason(mk.MAX_TOKENS,
                                               precision=precision,
                                               version=version))
        # A 12-layer 768-wide model (jina-embeddings-v2-base geometry) with
        # fp32 weights does not.
        base = dict(hidden_size=768,
                    num_heads=12,
                    intermediate_size=3072,
                    num_layers=12)
        for version in mk.KERNEL_VERSIONS:
            self.assertIsNotNone(
                mk.unsupported_vmem_reason(mk.MAX_TOKENS,
                                           precision="highest",
                                           version=version,
                                           **base))

    # ------------------------------------------------------------------
    # Metadata, packing, VMEM.

    @parameterized.parameters(
        ([5], 16, 128),
        ([3, 0, 9, 1], 16, 128),
        ([300, 5, 150], 600, 256),
        ([256, 256], 512, 256),
        ([1009, 1009], 2048, 256),
        ([7, 33, 128, 1, 250, 64, 3, 19], 512, 128),
        ([40, 900, 7], 128, 128),  # sum(seq_lens) > T.
        ([0, 0], 32, 128),
    )
    def test_tile_metadata(self, seq_lens, num_tokens, tile):
        padded = -(-num_tokens // tile) * tile
        n_tiles = padded // tile
        meta, seg_q, seg_k = mk.build_tile_metadata(
            jnp.array(seq_lens, jnp.int32), num_tokens, padded, tile)
        meta, seg_q, seg_k = map(np.asarray, (meta, seg_q, seg_k))
        # Segment ids agree with the XLA path's definition on [0, T) ...
        seg = seg_q[:, :, 0].reshape(-1)
        want = np.asarray(
            ref.segment_ids(jnp.array(seq_lens, jnp.int32), num_tokens))
        np.testing.assert_array_equal(seg[:num_tokens], want)
        # ... the kernel's own padding joins the trailing padding segment,
        np.testing.assert_array_equal(seg[num_tokens:], len(seq_lens))
        np.testing.assert_array_equal(seg_k[:, 0, :].reshape(-1), seg)
        np.testing.assert_array_equal(seg_k, np.repeat(seg_k[:, :1], 8, 1))
        # ... and exactly the tiles holding real tokens are active.
        total = sum(_effective_lens(seq_lens, num_tokens))
        n_active = int(meta[0])
        self.assertEqual(n_active, -(-total // tile))
        # Every KV tile an active query tile needs (same segment, active) is
        # inside its [kv_lo, kv_hi) range.
        for qi in range(n_active):
            lo, hi = int(meta[1 + qi]), int(meta[1 + n_tiles + qi])
            self.assertLessEqual(hi, n_active)
            q_segs = set(seg[qi * tile:(qi + 1) * tile])
            for kj in range(n_active):
                k_segs = set(seg[kj * tile:(kj + 1) * tile])
                if q_segs & k_segs:
                    self.assertTrue(lo <= kj < hi, (qi, kj, lo, hi))

    @parameterized.parameters("default", "highest")
    def test_pack_weights(self, precision):
        packed = self._packed(precision)
        wdt = mk.mxu_dtype_for(precision)
        self.assertEqual(packed.wqkv.shape, (L, D, 3 * D))
        self.assertEqual(packed.wo.shape, (L, D, D))
        self.assertEqual(packed.wg.shape, (L, D, 2 * F))
        self.assertEqual(packed.wd.shape, (L, F, D))
        self.assertEqual(packed.vecs.shape, (L, mk.NUM_VEC_ROWS, D))
        for w in (packed.wqkv, packed.wo, packed.wg, packed.wd):
            self.assertEqual(w.dtype, wdt)
        self.assertEqual(packed.vecs.dtype, jnp.float32)
        p = self.layers[1]
        # Q columns / bias carry the (exact) 1/sqrt(64) softmax scale.
        np.testing.assert_array_equal(packed.wqkv[1, :, :D],
                                      (p["q_w"].reshape(D, D) *
                                       0.125).astype(wdt))
        np.testing.assert_array_equal(packed.wqkv[1, :, D:2 * D],
                                      p["k_w"].reshape(D, D).astype(wdt))
        np.testing.assert_array_equal(packed.vecs[1, mk.ROW_BQ],
                                      p["q_b"].reshape(D) * 0.125)
        np.testing.assert_array_equal(packed.vecs[1, mk.ROW_LN2_G], p["ln2_g"])

    def test_vmem_budget(self):
        for version in mk.KERNEL_VERSIONS:
            for precision in mk.PRECISIONS:
                sizes = [
                    mk.estimate_vmem_bytes(t,
                                           precision=precision,
                                           version=version)
                    for t in (16, 512, 2048)
                ]
                self.assertEqual(sizes, sorted(sizes))
                # Must leave headroom below v6e's 128 MiB of VMEM.
                self.assertLess(sizes[-1], 96 * 1024 * 1024)

    # ------------------------------------------------------------------
    # Numerics vs the dense reference.

    @parameterized.named_parameters([
        (f"{name}_{precision}_{version}", seq_lens, num_tokens, tile,
         interpretable, precision, version)
        for name, seq_lens, num_tokens, tile, interpretable in (
            # (name, seq_lens, num_tokens, tile override, runs in the
            # interpreter off-TPU)
            ("one_token", [1], 1, None, True),
            ("short", [5], 16, None, True),
            ("unused_slots", [3, 0, 9, 1], 16, None, True),
            ("three_seqs_tile128", [130, 70, 40], 256, 128, True),
            ("trailing_padding", [300, 5, 150], 600, None, True),
            ("lens_exceed_tokens", [40, 900, 7], 128, None, True),
            ("len129", [129], 256, None, True),
            ("eight_seqs", [7, 33, 128, 1, 250, 64, 3, 19], 512, None, True),
            # Only same-request tile pairs (v2's mask-free path), several
            # ALiBi tile offsets.
            ("len384_tile128", [384], 384, 128, True),
            ("len512", [512], 512, None, True),
            ("len1009", [1009], 1024, None, False),
            ("len2016", [2016], 2048, None, False),
            ("len1009_len1000", [1009, 1000], 2048, None, False),
            ("len2048", [2048], 2048, None, False),
        ) for precision in mk.PRECISIONS for version in mk.KERNEL_VERSIONS
    ])
    def test_matches_reference(self, seq_lens, num_tokens, tile, interpretable,
                               precision, version):
        interpret = not _on_tpu()
        if interpret and not interpretable:
            self.skipTest("Large case: TPU only (too slow for the "
                          "interpreter).")
        x = jax.random.normal(jax.random.key(num_tokens), (num_tokens, D),
                              jnp.float32)
        sl = jnp.array(seq_lens, jnp.int32)
        try:
            got = mk.jina_bert_encoder_megakernel(x,
                                                  sl,
                                                  self._packed(precision),
                                                  alibi_slopes=SLOPES,
                                                  precision=precision,
                                                  tile=tile,
                                                  interpret=interpret,
                                                  version=version)
            got = np.asarray(got)
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        self.assertEqual(got.shape, (num_tokens, D))
        total = sum(_effective_lens(seq_lens, num_tokens))
        self.assertTrue(np.all(np.isfinite(got[:total])))
        want32 = ref.reference_jina_bert_encoder(x,
                                                 sl,
                                                 self.layers,
                                                 alibi_slopes=SLOPES)
        max_abs, cos, pooled = _errors(got, want32, seq_lens)
        print(f"{self._testMethodName}: vs fp32 reference: max_abs="
              f"{max_abs:.3e} min_token_cos={cos:.7f} "
              f"min_pooled_cos={pooled:.8f}")
        if precision == "highest":
            # fp32 matmuls: agrees with the fp32 reference to rounding.
            self.assertLess(max_abs, 2e-3)
            self.assertGreater(cos, 0.99999)
        else:
            # bf16 MXU operands: compare against the reference rounding at
            # the same points, and bound the error vs fp32.
            want16 = ref.reference_jina_bert_encoder(x,
                                                     sl,
                                                     self.layers,
                                                     alibi_slopes=SLOPES,
                                                     mxu_dtype=jnp.bfloat16)
            _, cos16, pooled16 = _errors(got, want16, seq_lens)
            self.assertGreater(cos16, 0.9995)
            self.assertGreater(pooled16, 0.9999)
            self.assertGreater(cos, 0.999)
            self.assertGreater(pooled, 0.9995)

    @parameterized.parameters(*mk.KERNEL_VERSIONS)
    def test_no_real_tokens(self, version):
        # E.g. precompilation/warmup steps: every request slot is empty.
        x = jnp.ones((32, D), jnp.float32)
        interpret = not _on_tpu()
        try:
            got = mk.jina_bert_encoder_megakernel(x,
                                                  jnp.zeros((4, ), jnp.int32),
                                                  self._packed("default"),
                                                  alibi_slopes=SLOPES,
                                                  interpret=interpret,
                                                  version=version)
            got = np.asarray(got)
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        self.assertEqual(got.shape, (32, D))

    # ------------------------------------------------------------------
    # Chunked megakernel.

    @parameterized.named_parameters([
        (f"{name}_{version}", seq_lens, num_tokens, tile, interpretable,
         version)
        for name, seq_lens, num_tokens, tile, interpretable in (
            ("short", [5], 16, None, True),
            ("unused_slots", [3, 0, 9, 1], 16, None, True),
            ("three_seqs_tile128", [130, 70, 40], 256, 128, True),
            ("len2048", [2048], 2048, None, False),
            ("len1009_len1000", [1009, 1000], 2048, None, False),
        ) for version in mk.KERNEL_VERSIONS
    ])
    def test_chunked_equals_single_call_at_or_below_limit(
            self, seq_lens, num_tokens, tile, interpretable, version):
        interpret = not _on_tpu()
        if interpret and not interpretable:
            self.skipTest("Large case: TPU only.")
        x = jax.random.normal(jax.random.key(num_tokens + 11), (num_tokens, D),
                              jnp.float32)
        sl = jnp.array(seq_lens, jnp.int32)
        packed = self._packed("default")
        try:
            single = np.asarray(
                mk.jina_bert_encoder_megakernel(x,
                                                sl,
                                                packed,
                                                alibi_slopes=SLOPES,
                                                precision="default",
                                                tile=tile,
                                                interpret=interpret,
                                                version=version))
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
            got = np.asarray(
                chunked.jina_bert_encoder_megakernel_chunked(
                    x,
                    sl,
                    packed,
                    alibi_slopes=SLOPES,
                    precision="default",
                    tile=tile,
                    interpret=interpret,
                    version=version))
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        total = sum(_effective_lens(seq_lens, num_tokens))
        np.testing.assert_array_equal(got[:total], single[:total])

    @parameterized.named_parameters([
        (f"{name}_{precision}_{version}", seq_lens, num_tokens, chunk_size,
         tile, interpretable, precision, version)
        for name, seq_lens, num_tokens, chunk_size, tile, interpretable in (
            # CPU-interpretable small-chunk cases (chunk_size=256).
            ("cpu_mixed_empty_chunk", [256, 129, 0, 17, 1, 0], 512, 256, 128,
             True),
            ("cpu_worst_case_chunks", [129, 129, 129], 512, 256, 256, True),
            ("cpu_single_active_chunk", [100, 50, 0, 0], 512, 256, 128, True),
            # Full-size 2048-token chunk cases (TPU only).
            ("tpu_4k_mixed_empty", [2048, 1025, 17, 1, 0, 0], 4096, 2048, None,
             False),
            ("tpu_4k_worst_case", [1025, 1025, 1025, 0], 4096, 2048, None,
             False),
            ("tpu_8k_4x2048", [2048] * 4, 8192, 2048, None, False),
            ("tpu_8k_mixed", [2048, 1025, 1025, 17, 1, 2048, 0, 0], 8192, 2048,
             None, False),
            ("tpu_16k_8x2048", [2048] * 8, 16384, 2048, None, False),
            ("tpu_16k_mixed_empty",
             [2048, 1025, 17, 1, 2048, 1025, 1025, 2048, 17, 1, 0, 0], 16384,
             2048, None, False),
            ("tpu_16k_worst_case", [1025] * 15, 16384, 2048, None, False),
        ) for precision in mk.PRECISIONS for version in mk.KERNEL_VERSIONS
    ])
    def test_chunked_matches_reference(self, seq_lens, num_tokens, chunk_size,
                                       tile, interpretable, precision,
                                       version):
        interpret = not _on_tpu()
        if interpret and not interpretable:
            self.skipTest("Large chunked case: TPU only.")
        x = jax.random.normal(jax.random.key(num_tokens + chunk_size),
                              (num_tokens, D), jnp.float32)
        sl = jnp.array(seq_lens, jnp.int32)
        try:
            got = chunked.jina_bert_encoder_megakernel_chunked(
                x,
                sl,
                self._packed(precision),
                alibi_slopes=SLOPES,
                precision=precision,
                tile=tile,
                interpret=interpret,
                version=version,
                chunk_size=chunk_size)
            got = np.asarray(got)
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        self.assertEqual(got.shape, (num_tokens, D))
        total = sum(_effective_lens(seq_lens, num_tokens))
        self.assertTrue(np.all(np.isfinite(got[:total])))
        if total < num_tokens:
            np.testing.assert_array_equal(got[total:], 0.0)
        want32 = _reference_encoder(x, sl, self.layers, alibi_slopes=SLOPES)
        max_abs, cos, pooled = _errors(got, want32, seq_lens)
        print(f"{self._testMethodName}: vs fp32 reference: max_abs="
              f"{max_abs:.3e} min_token_cos={cos:.7f} "
              f"min_pooled_cos={pooled:.8f}")
        if precision == "highest":
            self.assertLess(max_abs, 2e-3)
            self.assertGreater(cos, 0.99999)
        else:
            want16 = _reference_encoder(x,
                                        sl,
                                        self.layers,
                                        alibi_slopes=SLOPES,
                                        mxu_dtype=jnp.bfloat16)
            _, cos16, pooled16 = _errors(got, want16, seq_lens)
            self.assertGreater(cos16, 0.9995)
            self.assertGreater(pooled16, 0.9999)
            self.assertGreater(cos, 0.999)
            self.assertGreater(pooled, 0.9995)

    @parameterized.parameters(*mk.KERNEL_VERSIONS)
    def test_chunked_no_real_tokens(self, version):
        x = jnp.ones((512, D), jnp.float32)
        interpret = not _on_tpu()
        try:
            got = np.asarray(
                chunked.jina_bert_encoder_megakernel_chunked(
                    x,
                    jnp.zeros((4, ), jnp.int32),
                    self._packed("default"),
                    alibi_slopes=SLOPES,
                    tile=128,
                    interpret=interpret,
                    version=version,
                    chunk_size=256))
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        self.assertEqual(got.shape, (512, D))
        np.testing.assert_array_equal(got, 0.0)

    def test_chunked_jit_and_shard_map(self):
        x = jax.random.normal(jax.random.key(99), (512, D), jnp.float32)
        sl = jnp.array([256, 129, 17, 1, 0], jnp.int32)
        packed = self._packed("highest")
        interpret = not _on_tpu()
        devices = np.array(jax.local_devices()[:1]).reshape((1, 1, 1, 1))
        mesh = Mesh(devices, axis_names=("data", "attn_dp", "expert", "model"))
        try:
            direct = np.asarray(
                chunked.jina_bert_encoder_megakernel_chunked(
                    x,
                    sl,
                    packed,
                    alibi_slopes=SLOPES,
                    precision="highest",
                    tile=128,
                    interpret=interpret,
                    version="v2",
                    chunk_size=256))
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
            with jax.set_mesh(mesh):
                sharded = np.asarray(
                    jax.jit(lambda x_in, s_in: chunked.
                            jina_bert_encoder_megakernel_chunked(
                                x_in,
                                s_in,
                                packed,
                                alibi_slopes=SLOPES,
                                precision="highest",
                                mesh=mesh,
                                tile=128,
                                interpret=interpret,
                                version="v2",
                                chunk_size=256))(x, sl))
        finally:
            if interpret:
                pltpu.reset_tpu_interpret_mode_state()
        np.testing.assert_array_equal(sharded, direct)

    def test_chunked_rejects_invalid_chunk_size_and_oversized_request(self):
        packed = self._packed("default")
        x = jnp.zeros((512, D), jnp.float32)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            chunked.jina_bert_encoder_megakernel_chunked(
                x,
                jnp.array([128], jnp.int32),
                packed,
                alibi_slopes=SLOPES,
                chunk_size=0)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            chunked.jina_bert_encoder_megakernel_chunked(
                x,
                jnp.array([128], jnp.int32),
                packed,
                alibi_slopes=SLOPES,
                chunk_size=mk.MAX_TOKENS_PER_CALL + 1)
        with self.assertRaisesRegex(ValueError, "Each request must be at most"):
            chunked.jina_bert_encoder_megakernel_chunked(
                x,
                jnp.array([257, 10], jnp.int32),
                packed,
                alibi_slopes=SLOPES,
                chunk_size=256)


class JinaBertChunkPlannerTest(jtu.JaxTestCase):

    def test_num_chunks_for_step(self):
        self.assertEqual(chunked.num_chunks_for_step(2048, 256, 2048), 1)
        self.assertEqual(chunked.num_chunks_for_step(4096, 256, 2048), 3)
        self.assertEqual(chunked.num_chunks_for_step(8192, 256, 2048), 7)
        self.assertEqual(chunked.num_chunks_for_step(16384, 256, 2048), 15)
        self.assertEqual(chunked.num_chunks_for_step(32768, 256, 2048), 31)
        # Capped by max_num_seqs when fewer request slots exist.
        self.assertEqual(chunked.num_chunks_for_step(16384, 8, 2048), 8)
        self.assertEqual(chunked.num_chunks_for_step(16384, 0, 2048), 0)
        with self.assertRaises(ValueError):
            chunked.num_chunks_for_step(2048, 8, 0)

    def _assert_plan_valid(self, seq_lens, num_tokens, chunk_size):
        sl = jnp.array(seq_lens, jnp.int32)
        plan = chunked.plan_chunks(sl, num_tokens, chunk_size=chunk_size)
        # Must also trace cleanly under jax.jit and agree identically.
        jitted = jax.jit(lambda s: chunked.plan_chunks(
            s, num_tokens, chunk_size=chunk_size))(sl)
        np.testing.assert_array_equal(plan.token_dest, jitted.token_dest)
        np.testing.assert_array_equal(plan.chunk_seq_lens,
                                      jitted.chunk_seq_lens)
        self.assertEqual(int(plan.num_active_chunks),
                         int(jitted.num_active_chunks))

        k = chunked.num_chunks_for_step(num_tokens, len(seq_lens), chunk_size)
        self.assertEqual(plan.token_dest.shape, (num_tokens, ))
        self.assertEqual(plan.chunk_seq_lens.shape, (k, len(seq_lens)))

        eff = _effective_lens(seq_lens, num_tokens)
        total = sum(eff)
        dest = np.asarray(plan.token_dest)
        csl = np.asarray(plan.chunk_seq_lens)
        n_active = int(plan.num_active_chunks)

        # Worst-case chunk count holds and active chunks are contiguous.
        self.assertLessEqual(n_active, k)
        for c in range(k):
            chunk_total = int(csl[c].sum())
            self.assertLessEqual(chunk_total, chunk_size)
            if c < n_active:
                self.assertGreater(chunk_total, 0)
            else:
                self.assertEqual(chunk_total, 0)

        # Every non-zero request lives in exactly one chunk, unsplit, in order.
        seen_chunks = []
        off = 0
        for r, n in enumerate(eff):
            if n == 0:
                self.assertTrue(np.all(csl[:, r] == 0))
                continue
            owners = np.where(csl[:, r] > 0)[0]
            self.assertEqual(len(owners), 1)
            c = int(owners[0])
            self.assertEqual(int(csl[c, r]), n)
            if seen_chunks:
                self.assertGreaterEqual(c, seen_chunks[-1])
            seen_chunks.append(c)
            # Token destinations for request r are contiguous inside chunk c
            # starting at the prefix sum of earlier slots in chunk c.
            chunk_off = int(csl[c, :r].sum())
            expected_dest = c * chunk_size + chunk_off + np.arange(n)
            np.testing.assert_array_equal(dest[off:off + n], expected_dest)
            off += n

        # Padding tokens get the out-of-bounds sentinel k * chunk_size.
        self.assertTrue(np.all(dest[total:] == k * chunk_size))

        # Scatter -> identity -> gather preserves exact token order.
        if k > 0:
            x = jnp.arange(num_tokens * 4, dtype=jnp.float32).reshape(
                num_tokens, 4) + 1.0
            flat = jnp.zeros((k * chunk_size, 4), jnp.float32).at[
                plan.token_dest].set(x, mode="drop")
            gathered = flat.at[plan.token_dest].get(mode="fill",
                                                    fill_value=0.0)
            np.testing.assert_array_equal(np.asarray(gathered[:total]),
                                          np.asarray(x[:total]))
            np.testing.assert_array_equal(np.asarray(gathered[total:]), 0.0)

    @parameterized.parameters(
        ([0, 0, 0, 0], 4096, 2048),
        ([0, 100, 0, 200, 0], 512, 256),
        ([2048, 0, 10, 0], 4096, 2048),
        ([2048, 0, 0], 4096, 2048),
        ([1024, 1024, 2048], 4096, 2048),
        ([2048, 1025, 17, 1, 0, 0], 4096, 2048),
        ([1025, 1025, 1025], 4096, 2048),  # tight worst case K=3
        ([1025] * 15, 16384, 2048),  # tight worst case K=15
        ([2048] * 8 + [0] * 8, 16384, 2048),  # 8 active, 7 empty chunks
        ([129] * 7 + [0, 0], 1024, 256),  # tight worst case K=7 at C=256
        ([40, 900, 7], 128, 256),  # sum(seq_lens) > T clipped at T
        ([-5, 10, 0, 250, 20], 512, 256),  # negative length clamped to 0
    )
    def test_planner_cases(self, seq_lens, num_tokens, chunk_size):
        self._assert_plan_valid(seq_lens, num_tokens, chunk_size)

    def test_planner_randomized_stress(self):
        rng = np.random.default_rng(12345)
        for _ in range(80):
            chunk_size = int(rng.choice([128, 256, 2048]))
            mult = int(rng.choice([2, 3, 4, 8]))
            num_tokens = chunk_size * mult
            max_num_seqs = int(rng.integers(1, 32))
            # Mix adversarial near-(chunk_size/2 + 1), full, tiny, and zero.
            lens = []
            rem = num_tokens
            for _ in range(max_num_seqs):
                if rem <= 0 or rng.random() < 0.2:
                    lens.append(0)
                    continue
                mode = int(rng.integers(0, 4))
                if mode == 0:
                    n = min(rem, chunk_size // 2 + 1)
                elif mode == 1:
                    n = min(rem, chunk_size)
                elif mode == 2:
                    n = int(rng.integers(1, min(rem, 32) + 1))
                else:
                    n = int(rng.integers(1, min(rem, chunk_size) + 1))
                lens.append(n)
                rem -= n
            self._assert_plan_valid(lens, num_tokens, chunk_size)

    def test_planner_rejects_oversized_request(self):
        with self.assertRaisesRegex(ValueError, "Each request must be at most"):
            chunked.plan_chunks(jnp.array([2049, 100], jnp.int32),
                                4096,
                                chunk_size=2048)
        with self.assertRaisesRegex(ValueError, "Each request must be at most"):
            chunked.plan_chunks(jnp.array([10, 257, 10], jnp.int32),
                                512,
                                chunk_size=256)

    def test_per_request_reference_matches_packed_reference(self):
        layers = _random_layers(seed=3, num_layers=2)
        x = jax.random.normal(jax.random.key(5), (300, D), jnp.float32)
        sl = jnp.array([129, 0, 17, 1, 100, 0], jnp.int32)
        full = ref.reference_jina_bert_encoder(x,
                                               sl,
                                               layers,
                                               alibi_slopes=SLOPES)
        parts, off = [], 0
        for n in _effective_lens(sl, 300):
            if n > 0:
                parts.append(
                    ref.reference_jina_bert_encoder(x[off:off + n],
                                                    jnp.array([n], jnp.int32),
                                                    layers,
                                                    alibi_slopes=SLOPES))
                off += n
        per_req = jnp.concatenate(parts, axis=0)
        np.testing.assert_allclose(np.asarray(full[:off]),
                                   np.asarray(per_req),
                                   atol=2e-5)


if __name__ == "__main__":
    absltest.main(testLoader=jtu.JaxTestLoader())
