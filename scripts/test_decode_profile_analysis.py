"""CPU checks for cross-rank timing and overlapping task accounting."""

import copy
import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from report_dsv41_decode_profile import hardware_memory
from analyze_dsv41_decode_profile import family, summarize_events, summarize_trace, summarize_tasks, union_us


class TimingAnalysisTest(unittest.TestCase):
    def test_native_mangled_names_keep_compute_separate_from_quantization(self):
        # Names observed in the 910B DeepJIT kernel_details.csv exports.
        expected = {
            "_Z11w8a8_kernelN4w8a87SourcesE": "dense_shared_w8a8_gemm",
            "_Z19w8a8_rolling_kernelPhS_S_S_S_S_l": "dense_shared_w8a8_gemm",
            "_Z20w8a8_quantize_kernelN4w8a815QuantizeSourcesE": "w8a8_activation_quantization",
            "w8a16_kernel": "dense_shared_w8a16_gemm",
            "_Z9qli_scorePh": "attention_indexer",
            "qli_rank_merge": "attention_indexer",
            "_Z17projection_kernelPh": "other_dense_matmul",
            "_Z16attention_kernelN9attention7SourcesE": "attention_indexer",
            "_Z16attention_kernelN9attention13DirectSourcesE": "attention_indexer",
            "_Z17mhc_project_smallPhS_S_S_mm": "mhc",
            "quant_grouped_gemm_kernel": "routed_mxfp4_gemm",
            "hcom_allGather_": "communication",
        }
        for name, group in expected.items():
            with self.subTest(name=name):
                self.assertEqual(family(name), group)

    def test_native_metadata_prefix_belongs_to_the_following_draft(self):
        rows = [
            ("4294967295", 0, "UncapturedPreparation"),
            ("4294967295", 1, "draft_page_metadata_kernel"),
            ("draft", 2, "Fill"),
            ("4294967295", 3, "quant_grouped_gemm"),
            ("draft", 4, "Fill"),
            ("target", 5, "Fill"),
            ("4294967295", 6, "quant_grouped_gemm"),
            ("4294967295", 7, "quant_grouped_gemm"),
            ("target", 8, "Fill"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_details.csv"
            with path.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["Device_id", "Model ID", "Start Time(us)", "Duration(us)", "Type"])
                writer.writerows((0, model, start, 0.2, kind) for model, start, kind in rows)
            result = summarize_trace(path)
        self.assertEqual(result["graphs"]["draft"]["families"]["page_metadata"]["calls_per_step"], 1)
        self.assertAlmostEqual(result["graphs"]["draft"]["device_span_ms"]["mean"], 0.0032)
        self.assertEqual(result["native_metadata_coverage"], dict(assigned=1, total=1))
        self.assertEqual(result["outside_graphs"]["kernels"][0]["type"], "UncapturedPreparation")

    def test_capture_inflight_target_tail_is_not_counted_as_a_ninth_step(self):
        rows = []

        def graph(model, start, end, gemms):
            rows.extend([(model, start, "Fill"), (model, end, "Fill")])
            rows.extend(("4294967295", start + i + 1, "quant_grouped_gemm") for i in range(gemms))

        graph("target", 0, 2, 1)
        graph("commit", 3, 3.5, 0)
        for base in (4, 20):
            graph("draft", base, base + 4, 1)
            graph("target", base + 6, base + 12, 2)
            graph("commit", base + 14, base + 15, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernel_details.csv"
            with path.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["Device_id", "Model ID", "Start Time(us)", "Duration(us)", "Type"])
                writer.writerows((0, model, start, 0.2, kind) for model, start, kind in rows)
            result = summarize_trace(path)
            steady = summarize_trace(path, skip_steps=1)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["native_routed_coverage"], dict(assigned=6, total=6, raw_total=7, discarded_prefix=1))
        self.assertEqual(steady["captured_steps"], 2)
        self.assertEqual(steady["steps"], 1)
        self.assertEqual(steady["graphs"]["target_verify"]["routed_gemms_per_run"], [2])

    def test_task_union_does_not_double_count_stream_overlap(self):
        self.assertEqual(union_us([
            {"start": 0, "end": 10}, {"start": 3, "end": 8},
            {"start": 8, "end": 12}, {"start": 15, "end": 20},
        ]), 17)

    def test_task_shares_use_task_sum_and_pmu_uses_duration_weights(self):
        rows = [dict(Type="w8a16_kernel", duration=10, aiv_mte3_ratio="0.2"),
                dict(Type="w8a16_kernel", duration=30, aiv_mte3_ratio="0.6"),
                dict(Type="route_kernel", duration=60)]
        result = summarize_tasks(rows, 2)
        self.assertEqual(result["families"]["dense_shared_w8a16_gemm"]["task_time_share_pct"], 40)
        self.assertAlmostEqual(result["kernels"][1]["metrics_duration_weighted"]["aiv_mte3_ratio"], 0.5)

    def test_hbm_sums_four_channels_in_matched_window_and_rejects_missing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = dict(clock_anchor=dict(unix_ns=10e9, monotonic_ns=1e9),
                        profile_started_unix_ns=10e9,
                        requests=[dict(events=[[1e9, 1], [5e9, 512]])])
            (root / "workload.json").write_text(json.dumps(work))
            for device in range(8):
                path = root / str(device)
                path.mkdir()
                with sqlite3.connect(path / "hbm.db") as conn:
                    conn.execute("CREATE TABLE HBMbwData(device_id,timestamp,bandwidth,hbmid,event_type)")
                    conn.executemany("INSERT INTO HBMbwData VALUES(?,?,?,?,?)",
                        ((device, 10e9 + i * 10e6, 1024, c, e)
                         for i in range(251) for c in range(4) for e in ("read", "write")))
            result = hardware_memory(root)
            self.assertAlmostEqual(result["read_GBps_per_rank"], 4 * 1024**3 / 1e9)
            self.assertAlmostEqual(result["window_seconds"], 2.1)
            with sqlite3.connect(root / "0/hbm.db") as conn:
                conn.execute("DELETE FROM HBMbwData WHERE hbmid=3")
            with self.assertRaises(AssertionError):
                hardware_memory(root)

    def test_pair_same_forward_and_reject_startup_and_ragged_batches(self):
        def row(step, bs, prefix, draft, target):
            return dict(
                forward_ct=step, bs=bs, reqs=[dict(prefix_len=prefix, acc_len=3)] * bs,
                draft_gpu_ms=draft, target_verify_gpu_ms=target,
                step_gpu_ms=draft + target + 2, step_cpu_ms=None,
                verify_tokens_graph_key=6,
            )
        a = [row(1, 1, 16384, 2, 20), row(2, 2, 16400, 2, 20),
             row(3, 2, 16410, 2, 20), row(4, 1, 16420, 2, 20)]
        b = [row(1, 1, 16384, 8, 10), row(2, 1, 16400, 8, 10),
             row(3, 1, 16410, 8, 10), row(4, 1, 16420, 8, 10)]
        info = dict(attn_dp_size=2, tp_size=2, internal_states=[
            {"attn_dp_rank": 0, "dspark_info_record": {"records": a}},
            {"attn_dp_rank": 1, "dspark_info_record": {"records": b}},
        ])
        result = summarize_events(info, 3, 16384)
        self.assertEqual(result["forward_ct"], [2, 3])
        self.assertEqual(summarize_events(info, 3, 16384, max_context_growth=20)["forward_ct"], [2])
        maximum = result["per_step_rank_max"]
        self.assertEqual(maximum["forward_sum_ms"]["mean"], 22)
        # max(draft+target) differs from max(draft)+max(target).
        self.assertEqual(maximum["draft_gpu_ms"]["mean"] + maximum["target_verify_gpu_ms"]["mean"], 28)
        shuffled = copy.deepcopy(info)
        for rank, state in enumerate(shuffled["internal_states"]):
            state.pop("attn_dp_rank")
            for record in state["dspark_info_record"]["records"]:
                for req in record["reqs"]:
                    req["rid"] = f"rank{rank}"
        shuffled["internal_states"].reverse()
        mapped = summarize_events(shuffled, 3, 16384, rid_to_rank={"rank0": 0, "rank1": 1})
        self.assertEqual(mapped["per_step_rank_max"], maximum)
        bad = copy.deepcopy(info)
        bad["internal_states"][1]["dspark_info_record"]["records"] = [row(7, 1, 16400, 8, 10)]
        with self.assertRaises(AssertionError):
            summarize_events(bad, 3, 16384)


if __name__ == "__main__":
    unittest.main()
