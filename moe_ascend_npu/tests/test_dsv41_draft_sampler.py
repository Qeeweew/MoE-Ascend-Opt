"""Real V4.1 checkpoint heads through the actual DSpark draft capture hook.

Only the three attention/MoE stages are omitted: their collapsed BF16 output
is supplied as input. LM head, final RMSNorm, Markov recurrence, confidence,
sampling-parameter staging and the complete upstream DsparkDraftSampler run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from moe_ascend_npu.patches.dsv41_dspark import apply
from safetensors import safe_open

from deepseek_v4_1_kernels.tests.upstream.test_dspark_markov_sampling import (
    independent_philox,
)

V, H, R, G = 129280, 5120, 256, 5


def load_heads(path):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
    from sglang.srt.models.deepseek_v4_dspark import (
        DeepseekV4ForCausalLMDSpark,
        DSparkV4MarkovHead,
    )
    from sglang.srt.models.dspark import DSparkConfidenceHead

    wm = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name):
        with safe_open(path / wm[name], framework="pt", device="cpu") as source:
            return source.get_tensor(name)

    # Construct only the real head modules, retaining the actual model methods.
    model = DeepseekV4ForCausalLMDSpark.__new__(DeepseekV4ForCausalLMDSpark)
    torch.nn.Module.__init__(model)
    model.gamma, model.sample_from_anchor = G, True
    model.hc_pre_from_prev_sublayer = True
    model._use_fp32_lm_head = False
    config = json.loads((path / "config.json").read_text())["text_config"]
    model.norm_eps = float(config["rms_norm_eps"])
    with torch.device("npu:0"):
        model.lm_head = ParallelLMHead(
            V, H, params_dtype=torch.bfloat16, enable_tp=False
        )
        model.markov_head = DSparkV4MarkovHead(
            vocab_size=V, markov_rank=R, is_dsv41=True
        )
        model._opt_markov_w2_tp_shard = model.markov_head._opt_markov_w2_tp_shard
        model.markov_head.configure_tp_shard(lm_head=model.lm_head)
        model.confidence_head = DSparkConfidenceHead(
            hidden_size=H, markov_rank=R, bias=False
        )
        stage = torch.nn.Module()
        stage.norm = RMSNorm(H, eps=model.norm_eps, weight_dtype=torch.bfloat16)
        model.stages = torch.nn.ModuleList([stage])
    weights = {
        "lm": read("head.weight"),
        "norm": read("mtp.2.norm.weight"),
        "embed": read("mtp.2.markov_head.embed.weight"),
        "markov": read("mtp.2.markov_head.head.weight"),
        "confidence": read("mtp.2.confidence_head.proj.weight"),
    }
    with torch.no_grad():
        model.lm_head.weight.copy_(weights["lm"])
        model.stages[0].norm.weight.copy_(weights["norm"])
        model.markov_head.markov_w1.weight.copy_(weights["embed"])
        model.markov_head.markov_w2.weight.copy_(weights["markov"])
        model.confidence_head.proj.weight.copy_(weights["confidence"])
    return model.eval(), weights


def fixture(batch, generation):
    rng = torch.Generator().manual_seed(908741 + generation)
    hidden = (torch.randn(batch * G, H, generator=rng) * 0.2).bfloat16()
    ids = torch.randint(0, V, (batch, G), generator=rng)
    return hidden, ids.flatten()


def oracle(model, weights, hidden, ids, base, temperatures, key, offset, greedy):
    batch = len(temperatures)
    previous = ids.view(batch, G)[:, 0]
    tokens, logits, embeddings = [], [], []
    for step in range(G):
        embed = weights["embed"][previous]
        embeddings.append(embed)
        bias = F.linear(embed.float(), weights["markov"].float())
        if model.markov_head._opt_markov_w2_bf16:
            bias = bias.bfloat16().float()
        # BF16 GEMV can straddle a rounding tie on different reduction orders.
        # Check the dense projection independently within one BF16 ULP, then
        # use the separately executed NPU projection to isolate exact sampler
        # recurrence/Philox semantics from those already-qualified GEMV ties.
        device_bias, _ = model.markov_head.step_bias(
            previous.npu(), hidden_states=None, state=None
        )
        device_bias = device_bias.cpu()
        bound = bias.abs() * torch.finfo(torch.bfloat16).eps + 1e-4
        assert bool(((device_bias - bias).abs() <= bound).all())
        bias = device_bias
        value = base[:, step].float() + bias
        scores = value.numpy().copy()
        if not greedy:
            words = independent_philox(
                key,
                np.arange((V + 3) // 4, dtype=np.uint64)[None],
                np.arange(batch, dtype=np.uint64)[:, None],
                np.uint64(step),
                np.uint64(offset & 0xFFFFFFFF),
            ).reshape(batch, -1)[:, :V]
            uniform = (words.astype(np.float32) + np.float32(0.5)) * np.float32(
                2.0**-32
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                exponential = (-np.log1p(-uniform.astype(np.float64))).astype(
                    np.float32
                )
                noise = np.log(exponential.astype(np.float64)).astype(np.float32)
                divisor = np.where(temperatures.numpy() != 0, temperatures.numpy(), 1)[
                    :, None
                ]
                noisy = (scores / divisor - noise).astype(np.float32)
            scores = np.where((temperatures.numpy() != 0)[:, None], noisy, scores)
        previous = torch.from_numpy(np.argmax(scores, axis=-1).copy())
        tokens.append(previous)
        logits.append(value)
    # Confidence uses the preceding token at each step, independently per request.
    markov_features = torch.stack(embeddings, dim=1)
    features = torch.cat(
        (hidden.view(batch, G, H), markov_features.bfloat16()), -1
    ).float()
    raw = F.linear(features, weights["confidence"].float()).squeeze(-1)
    return (
        torch.stack(tokens, dim=1),
        torch.stack(logits, dim=1),
        raw,
        torch.sigmoid(raw),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("/mnt/models/DeepSeek-V4.1-Flash-1017")
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ["MOE_DSV41_910B"] = "1"
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
        MarkovGreedyStep,
    )
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.runtime_context import get_parallel, publish
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.draft_worker_common import (
        make_draft_sampler_capture_hook,
    )
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise
    from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
        DsparkDraftSampler,
    )
    from sglang.srt.speculative.spec_tp_sync import SpecTpSync

    publish(
        ServerArgs(model_path=str(args.model), device="npu", language_model_only=True),
        role="scheduler",
    )
    apply()

    def no_triton(*args, **kwargs):
        raise AssertionError("NPU proposal entered CUDA Triton")

    MarkovSampleStep.triton = no_triton
    MarkovGreedyStep.triton = no_triton
    group = SimpleNamespace(world_size=1, rank=0, all_gather=lambda tensor, dim: tensor)
    records = []
    with (
        get_parallel().override(tp_size=1, tp_rank=0, tp_group=group),
        torch.inference_mode(),
    ):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        model, weights = load_heads(args.model)
        torch.set_default_dtype(old_dtype)
        confidence_head = model.confidence_head
        for batch in range(1, 9):
            for greedy in (True, False):
                # Default static mode has no confidence head; the sampled path
                # additionally qualifies the real optional confidence head.
                model.confidence_head = None if greedy else confidence_head
                noise = DraftNoise(
                    key=0x2D2A9C317E44B1F3,
                    offset=torch.tensor([41], dtype=torch.int64, device="npu"),
                )
                sampler = DsparkDraftSampler(
                    model=model,
                    gamma=G,
                    max_bs=8,
                    device="npu",
                    noise=noise,
                    tp_sync=SpecTpSync(group),
                    greedy_draft=greedy,
                )
                sampler.out.fill_(-1)
                if sampler.confidence_out is not None:
                    sampler.confidence_out.fill_(-7)
                    sampler.confidence_raw_out.fill_(-7)
                hook = make_draft_sampler_capture_hook(sampler)
                hidden_cpu, ids_cpu = fixture(batch, 0)
                hidden, ids = hidden_cpu.npu(), ids_cpu.npu()
                output = LogitsProcessorOutput(
                    next_token_logits=None, hidden_states=hidden
                )
                fb = SimpleNamespace(input_ids=ids)
                sampling = SimpleNamespace(
                    temperatures=torch.linspace(0.3, 1.3, batch, device="npu")[:, None],
                    top_ks=torch.where(
                        torch.arange(batch, device="npu") % 2 == 0, 1, 20
                    ).int(),
                )
                sampler.stage_sampling_params(
                    bs=batch, sampling_info=None if greedy else sampling
                )

                def execute(hook=hook, output=output, fb=fb, batch=batch):
                    hook(None, output, fb, batch * G)

                # Warm up the real complete capture hook before graph capture.
                execute()
                if sampler.step_logits is not None:
                    sampler.step_logits[batch:].fill_(-7)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.graph(graph, stream=stream):
                    execute()
                pointers = [
                    sampler.out.data_ptr(),
                    None
                    if sampler.confidence_out is None
                    else sampler.confidence_out.data_ptr(),
                    sampler.params.step_temperatures.data_ptr(),
                ]
                for generation in (1, 2):
                    hidden_cpu, ids_cpu = fixture(batch, generation)
                    hidden.copy_(hidden_cpu)
                    ids.copy_(ids_cpu)
                    # Change both values and which requests use temperature zero.
                    sampling.top_ks.copy_(
                        torch.where(
                            (torch.arange(batch, device="npu") + generation) % 2 == 0,
                            1,
                            20,
                        ).int()
                    )
                    sampling.temperatures.add_(0.1)
                    sampler.stage_sampling_params(
                        bs=batch, sampling_info=None if greedy else sampling
                    )
                    noise.offset.fill_(71 + generation)
                    torch.npu.synchronize()
                    base, _ = model.compute_base_logits(hidden)
                    reference = oracle(
                        model,
                        weights,
                        hidden_cpu,
                        ids_cpu,
                        base.cpu().view(batch, G, V),
                        sampler.params.step_temperatures[:batch].cpu(),
                        noise.key,
                        71 + generation,
                        greedy,
                    )
                    graph.replay()
                    torch.npu.synchronize()
                    torch.testing.assert_close(
                        sampler.out[: batch * G].cpu().view(batch, G),
                        reference[0],
                        rtol=0,
                        atol=0,
                    )
                    if sampler.confidence_out is not None:
                        torch.testing.assert_close(
                            sampler.confidence_raw_out[:batch].cpu().float(),
                            reference[2],
                            rtol=0.002,
                            atol=0.002,
                        )
                        torch.testing.assert_close(
                            sampler.confidence_out[:batch].cpu(),
                            reference[3],
                            rtol=0.002,
                            atol=0.0005,
                        )
                    if not greedy:
                        torch.testing.assert_close(
                            sampler.step_logits[:batch].cpu(),
                            reference[1],
                            rtol=0.003,
                            atol=0.003,
                        )
                        assert bool((sampler.step_logits[batch:].cpu() == -7).all())
                    assert bool((sampler.out[batch * G :].cpu() == -1).all())
                    if sampler.confidence_out is not None:
                        assert bool((sampler.confidence_out[batch:].cpu() == -7).all())
                        assert bool(
                            (sampler.confidence_raw_out[batch:].cpu() == -7).all()
                        )
                    assert int(noise.offset.cpu()[0]) == 71 + generation + int(
                        not greedy
                    )
                    assert pointers == [
                        sampler.out.data_ptr(),
                        None
                        if sampler.confidence_out is None
                        else sampler.confidence_out.data_ptr(),
                        sampler.params.step_temperatures.data_ptr(),
                    ]
                    # Same inputs/counter through eager and Graph must agree.
                    captured = sampler.out.clone()
                    noise.offset.fill_(71 + generation)
                    execute()
                    torch.npu.synchronize()
                    assert torch.equal(captured, sampler.out)
                records.append(
                    {
                        "batch": batch,
                        "sampler_capacity": 8,
                        "greedy_draft": greedy,
                        "confidence_head": not greedy,
                        "vocab_shard": model.markov_head.vocab_shard is not None,
                        "verify_width": 6,
                        "draft_width": G,
                        "vocab": V,
                        "replays": 2,
                        "status": "passed",
                    }
                )
                print(json.dumps(records[-1]), flush=True)
                del graph, sampler, output, hook, execute, captured
        # Qualify the other upstream one-row entry, even though V4.1's actual
        # DSparkV4MarkovHead intentionally does not advertise that fused GEMV.
        base = torch.randn(1, V, device="npu", dtype=torch.float32)
        embed = model.markov_head.get_prev_embeddings(torch.tensor([17], device="npu"))
        actual = MarkovGreedyStep.execute(
            base_logits=base,
            prev_embeds=embed,
            w2_weight=model.markov_head.markov_w2.weight,
        )
        expected = (base + F.linear(embed, model.markov_head.markov_w2.weight)).argmax(
            -1
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "status": "passed",
                "cases": records,
                "weights": "real checkpoint LM head, mtp.2 final norm, Markov embedding/head and confidence projection",
                "scope": "actual model head methods + actual upstream sampler capture hook; attention/MoE stages supplied collapsed BF16 hidden",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
