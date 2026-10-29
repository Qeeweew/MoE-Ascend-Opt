"""Opt-in SGLang local runner adapter for independently prepared MXFP4 experts.

No automatic hook is installed. Supply packed local weights after EP/TP slicing,
then set an existing Ascend MoeRunner's runner_core to this object. The official
pre/post permutations and dispatcher continue to own routing and communication.
This adapter does not invoke the A5 MXFP4/MXFP8 loader or quantized activation.
"""


class AscendFlowMXFP4RunnerCore:
    def __init__(self, experts):
        self.experts = experts

    @property
    def runner_backend(self):
        from sglang.srt.layers.moe.utils import MoeRunnerBackend

        return MoeRunnerBackend.ASCEND

    def run(
        self,
        runner_input,
        quant_info=None,
        running_state=None,
        hooks=None,
        *,
        metadata=None,
    ):
        import torch
        from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerOutput

        if hooks is not None:
            raise ValueError("the local MXFP4 adapter does not implement LoRA hooks")
        if runner_input.hidden_states_scale is not None:
            raise ValueError(
                "dispatch floating BF16/FP16 activations without quantization"
            )
        x = runner_input.hidden_states
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("dispatch activations must be BF16 or FP16")
        if metadata is not None:
            # Metadata must describe these post-dispatch, expert-major rows.
            # In EP, a sender's top-k counts cannot describe remote arrivals.
            result = self.experts(x.to(torch.float16), metadata=metadata)
            return AscendRunnerOutput(hidden_states=result.to(x.dtype))
        groups = runner_input.expert_tokens
        if runner_input.group_list_type == 1:
            groups = groups.cumsum(0, dtype=torch.int64)
        elif runner_input.group_list_type != 0:
            raise ValueError("expected type-0 cumulative ends or type-1 expert counts")
        elif groups.dtype != torch.int64:
            groups = groups.to(torch.int64)
        result = self.experts(x.to(torch.float16), groups)
        return AscendRunnerOutput(hidden_states=result.to(x.dtype))
