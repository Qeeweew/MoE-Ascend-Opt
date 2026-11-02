"""DSpark fusion owns independent outputs; packed activation numerical checks."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


class ResidualLifetimes(unittest.TestCase):
    def run_model(self, *, patched, check_lifetimes, capture=False, multimodal=False, tail=False):
        """Run the installed model control flow with small CPU sublayers."""
        import ast
        import inspect
        import textwrap
        import weakref
        from contextlib import nullcontext

        from moe_ascend_npu.patches.dsv41_aux import fuse_aux_capture
        from moe_ascend_npu.patches.dsv41_mhc import _head_forward
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.models import deepseek_v4, deepseek_v4_mhc as mhc

        references = []

        def track(value):
            references.append(weakref.ref(value))
            return value

        def broadcast(value, count):
            return track(value[:, None].expand(-1, count, -1).contiguous())

        class Engram:
            layer_hash_index = 0

            def __call__(self, value, *args, **kwargs):
                return track(value + 2)

        def layer_forward(*, state, **kwargs):
            output = state.residual + 1
            state.release()
            if check_lifetimes:
                self.assertTrue(
                    all(ref() is None for ref in references),
                    "a consumed prompt residual remains referenced across layers",
                )
            return mhc.HcState(track(output), torch.ones(output.shape[:2]))

        positions = torch.arange(6)
        tail_rows = SimpleNamespace(
            rows=lambda value: value[-2:].clone(),
            positions=positions[-2:], token_indices=positions[-2:], scatter_indices=None,
        )
        backend = SimpleNamespace(
            tail_forward_metadata=SimpleNamespace(late_layer_tail=tail_rows),
            enter_late_layer_tail=lambda batch: object(),
            exit_late_layer_tail=lambda saved, batch: None,
        )
        recorder = SimpleNamespace(with_current_layer=lambda i: nullcontext())

        def scatter(*, rows, num_tokens, **kwargs):
            output = rows.new_zeros((num_tokens, *rows.shape[1:]))
            output[-2:] = rows
            return output

        replacements = dict(
            _is_npu=False, _is_hip=False,
            get_parallel=lambda: SimpleNamespace(attn_dp_size=1),
            get_forward=lambda: SimpleNamespace(sp_active=False),
            get_moe_a2a_backend=lambda: SimpleNamespace(is_none=lambda: True),
            get_attn_backend=lambda: backend,
            is_cp_active=lambda batch: False,
            is_in_breakable_cuda_graph=lambda: False,
            check_cuda_graph_backend=lambda *args: False,
            get_global_expert_distribution_recorder=lambda: recorder,
            _scatter_tail_rows=scatter,
        )

        def installed_source(function):
            # Read the installed implementation even if .pth already patched it.
            function = inspect.unwrap(function)
            source, first_line = inspect.getsourcelines(function)
            tree = ast.parse(textwrap.dedent("".join(source)))
            ast.increment_lineno(tree, first_line - 1)
            namespace = dict(function.__globals__, **replacements)
            exec(compile(tree, inspect.getfile(function), "exec"), namespace)
            return namespace[function.__name__]

        forward = installed_source(deepseek_v4.DeepseekV4Model.forward)
        loop = installed_source(deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev)
        if patched:
            forward = _head_forward(forward, fuse_norm=True)
            loop = fuse_aux_capture(loop)
        model = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1),
            config=SimpleNamespace(model_type="deepseek_v41", vision_n_layers=1, image_token_id=0),
            embed_tokens=lambda ids: torch.arange(48).reshape(6, 8).float(),
            hc_mult=4, hc_pre_from_prev_sublayer=True,
            start_layer=0, end_layer=4,
            layers=[SimpleNamespace(
                engram=Engram() if i in (0, 2) else None,
                forward_hc_pre_from_prev=layer_forward, hc_cfg=None,
            ) for i in range(4)],
            engram_hasher=lambda ids, batch: torch.zeros(len(ids), 1, dtype=torch.long),
            dspark_layers_to_capture=[0, 2] if capture else None,
            late_layer_start=3 if tail else None,
            _check_late_layer_tail_readers=lambda batch: None,
            _can_run_tbo=lambda batch: False,
            norm=lambda value: value * 0.25,
        )
        model._forward_layers_hc_pre_from_prev = loop.__get__(model)
        batch = SimpleNamespace(
            attn_cp_metadata=None,
            contains_mm_inputs=lambda: multimodal,
            forward_mode=SimpleNamespace(is_extend=lambda: True,
                                         is_extend_without_speculative=lambda: True),
        )
        with patch.object(kernels, "hc_broadcast", broadcast), patch.object(
            kernels, "hc_combine",
            lambda value, pre, count, dtype: value.view(-1, count, 8).mean(1).to(dtype),
        ), torch.no_grad():
            return forward(model, positions, positions, batch, None)

    def test_releases_prompt_aliases_without_changing_outputs(self):
        for capture in (False, True):
            for multimodal in (False, True):
                for tail in (False, True):
                    with self.subTest(capture=capture, multimodal=multimodal, tail=tail):
                        options = dict(capture=capture, multimodal=multimodal, tail=tail)
                        expected = self.run_model(patched=False, check_lifetimes=False, **options)
                        actual = self.run_model(patched=True, check_lifetimes=True, **options)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_unpatched_loop_reproduces_retention(self):
        with self.assertRaisesRegex(AssertionError, "consumed prompt residual"):
            self.run_model(patched=False, check_lifetimes=True)


class AuxPruning(unittest.TestCase):
    def test_full_capture_keeps_packed_rows_without_last_row_copies(self):
        from moe_ascend_npu.patches.dsv41_aux import install_aux_pruning
        from moe_ascend_npu.patches.dsv41_mhc import prefill_fusions
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardMode,
        )

        install_aux_pruning()
        hidden = torch.randn(12, 8)
        packed = torch.randn(12, 24)
        aux = [packed[:, start : start + 8] for start in (0, 8, 16)]
        metadata = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_return_logprob=False,
            extend_seq_lens=torch.tensor([5, 7]),
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        with prefill_fusions(True):
            pruned = LogitsProcessor._get_pruned_states(
                None, hidden, None, aux, metadata
            )
            self.assertIsNone(pruned[2])
            torch.testing.assert_close(pruned[0], hidden[[4, 11]])
            stored = LogitsProcessor._get_hidden_states_to_store(
                None, hidden, None, aux, pruned[0], None, pruned[2], None, metadata
            )
            torch.testing.assert_close(stored, packed)
            metadata.capture_hidden_mode = CaptureHiddenMode.LAST
            pruned = LogitsProcessor._get_pruned_states(
                None, hidden, None, aux, metadata
            )
            self.assertEqual(len(pruned[2]), 3)
            for actual, column in zip(pruned[2], aux):
                torch.testing.assert_close(actual, column[[4, 11]])


@unittest.skipUnless(
    os.environ.get("MOE_DSV41_TEST_NPU") == "1", "requires one mapped NPU"
)
class AuxiliaryFusion(unittest.TestCase):
    def test_auxiliary_capture_writes_final_packed_storage(self):
        from moe_ascend_npu.patches.dsv41_aux import apply, capture_aux
        from moe_ascend_npu.patches.dsv41_mhc import prefill_fusions
        from sglang.srt.layers import logits_processor

        apply()
        torch.npu.set_device(0)
        model = SimpleNamespace(dspark_layers_to_capture=[37, 38, 39])
        for rows in (6, 33, 8192):
            residual = torch.randn(rows, 4, 5120).bfloat16().npu()
            expected, captured = [], []
            with prefill_fusions(True):
                for layer in model.dspark_layers_to_capture:
                    residual.add_(0.125)
                    expected.append(residual.mean(dim=1))
                    captured.append(capture_aux(model, residual, layer))
                reference = torch.cat(expected, dim=-1)
                with patch(
                    "moe_ascend_npu.patches.dsv41_aux.torch.cat",
                    side_effect=AssertionError("packed capture copied again"),
                ):
                    packed = logits_processor.pack_aux_hidden_states(captured)
                residual.zero_()
                torch.testing.assert_close(packed, reference, atol=0, rtol=0)
                self.assertEqual(packed.data_ptr(), captured[0].data_ptr())
            # The next forward owns a new pack. Its writes cannot change a
            # previous result that an asynchronous consumer still holds.
            with prefill_fusions(True):
                repeated = capture_aux(model, residual, 37)
                self.assertNotEqual(repeated.data_ptr(), packed.data_ptr())
                torch.testing.assert_close(packed, reference, atol=0, rtol=0)

    def test_packed_activation_graph(self):
        from deepseek_v4_1_kernels.ops.elementwise import PackedClippedSwiGLU

        torch.npu.set_device(0)
        op = PackedClippedSwiGLU(dimension=2304)
        x = torch.randn(6, 4608).bfloat16().npu()
        out = torch.empty(6, 2304, dtype=torch.bfloat16, device="npu")
        op(x, out=out)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            op(x, out=out)
        x.add_(0.125)
        graph.replay()
        ref = torch.ops.npu.npu_clipped_swiglu(
            x, alpha=1, limit=10, bias=0, interleaved=False
        )
        self.assertLess(
            float((out.float() - ref.float()).norm() / ref.float().norm()), 0.003
        )

    def test_packed_activation(self):
        from deepseek_v4_1_kernels.ops.elementwise import (
            ClippedSwiGLU,
            PackedClippedSwiGLU,
        )

        torch.npu.set_device(0)
        torch.set_num_threads(1)
        packed = PackedClippedSwiGLU(dimension=2304)
        separate = ClippedSwiGLU(dimension=2304)
        for rows in (6, 33, 8192):
            x = (torch.randn(rows, 4608) * 4).bfloat16().npu()
            out = torch.empty(rows, 2304, dtype=torch.bfloat16, device="npu")
            packed(x, out=out)
            gate, up = x[:, :2304].contiguous(), x[:, 2304:].contiguous()
            torch.testing.assert_close(out, separate(gate, up), atol=0, rtol=0)
            ref = torch.ops.npu.npu_clipped_swiglu(
                x, alpha=1, limit=10, bias=0, interleaved=False
            )
            error = (out.float() - ref.float()).norm() / ref.float().norm()
            self.assertLess(float(error), 0.003)


if __name__ == "__main__":
    unittest.main(verbosity=2)
