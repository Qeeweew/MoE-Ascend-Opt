"""DSpark fusion owns independent outputs; packed activation numerical checks."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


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
