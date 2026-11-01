"""The local TP exception preserves upstream initialization and other guards."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from moe_ascend_npu.patches import dsv41_dspark


class Base:
    def __init__(self):
        self.base_initialized = True


class DSparkWorkerV2(Base):
    def __init__(self, fail_later=False):
        super().__init__()
        self.before_gate = True
        if True:
            raise ValueError("attn_tp > 1 corrupts the MoE-under-DP all-reduce.")
        if fail_later:
            raise RuntimeError("unrelated validation")
        self.after_gate = True


class PlacementTest(unittest.TestCase):
    def test_only_local_exception_skips_tp_gate(self):
        for allowed in (False, True):
            with self.subTest(allowed=allowed):
                with patch.object(
                    dsv41_dspark, "_attention_tp_enabled", return_value=allowed
                ):
                    initialize = dsv41_dspark._attention_tp_init(
                        DSparkWorkerV2.__init__
                    )
                worker = object.__new__(DSparkWorkerV2)
                if allowed:
                    initialize(worker)
                    self.assertTrue(worker.after_gate)
                    with self.assertRaisesRegex(RuntimeError, "unrelated validation"):
                        initialize(worker, fail_later=True)
                else:
                    with self.assertRaisesRegex(ValueError, "all-reduce"):
                        initialize(worker)
                    self.assertFalse(hasattr(worker, "after_gate"))
                self.assertTrue(worker.base_initialized)
                self.assertTrue(worker.before_gate)

    def test_exception_requires_exact_910b_topology(self):
        topology = {
            "tp_size": 8,
            "attn_dp_size": 4,
            "attn_tp_size": 2,
            "attn_cp_size": 1,
            "moe_ep_size": 8,
        }
        worker = SimpleNamespace(
            device="npu",
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(model_type="deepseek_v41")
                )
            ),
        )
        cases = [({}, True)] + [({key: 99}, False) for key in topology]
        for changes, expected in cases:
            with (
                self.subTest(changes=changes),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(**(topology | changes)),
                ),
            ):
                self.assertEqual(dsv41_dspark._attention_tp_enabled(worker), expected)


if __name__ == "__main__":
    unittest.main()
