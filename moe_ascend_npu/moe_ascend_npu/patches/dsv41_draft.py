"""Native V4.1 DSpark checkpoint and noncausal BF16 draft attention on 910B."""

from __future__ import annotations

import copy
import logging
import os
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

from deepseek_v4_1_kernels.paths import ROOT
from moe_ascend_npu.patches.dsv41_weights import enabled, prepare_weights

logger = logging.getLogger(__name__)


class DSV41DraftBackend(AttentionBackend):
    """One stable BF16 draft KV pool; full-block visibility after all KV writes."""

    data_type = kv_cache_dtype = torch.bfloat16
    supports_ragged_verify_graph = False
    needs_cpu_seq_lens = False
    attn_backend_list = None
    forward_metadata = None
    kv_index_translator = None

    def __init__(self, runner):
        from deepseek_v4_1_kernels.ops import PositionQuant
        from deepseek_v4_1_kernels.runtime.ascendflow import default_runtime

        self.runner = runner
        self.pool = runner.token_to_kv_pool
        self.req_pool = runner.req_to_token_pool
        self.token_to_kv_pool, self.req_to_token_pool = self.pool, self.req_pool
        self.device = torch.device("npu:0")
        self.runtime = default_runtime()
        self.position = PositionQuant(device=self.device)
        self.capacity = int(os.environ.get("DSV41_DRAFT_BATCH_CAPACITY", "8"))
        self.window_capacity = int(os.environ.get("DSV41_DRAFT_WINDOW_CAPACITY", "256"))
        if (
            self.capacity < 1
            or self.window_capacity < 128
            or self.window_capacity % 128
        ):
            raise ValueError(
                "DSpark draft requires positive batch capacity and a 128-aligned window capacity"
            )
        self.root = Path(
            os.environ.get(
                "DSV41_DRAFT_DIR",
                ROOT / "build/sglang_draft",
            )
        )
        self.max_seq = ((runner.model_config.context_len + 127) // 128) * 128
        self.page_columns = torch.arange(0, self.max_seq, 128, device=self.device)
        self.buckets = {}

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 5

    def shared_read_ends(self, fm):
        from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds

        return SharedReadEnds.IN_REPLAY

    def init_forward_metadata(self, fb):
        self.init_forward_metadata_out_graph(fb)
        self.init_forward_metadata_in_graph(fb)

    def init_forward_metadata_in_graph(self, fb):
        if fb.forward_mode.is_idle():
            return
        meta = self.forward_metadata
        batch, block = meta.batch, meta.block
        requests = meta.requests[:batch]
        live = requests > 0
        cu = torch.arange(batch + 1, device=self.device, dtype=torch.int32) * block
        meta.cu[: batch + 1].copy_(cu)
        meta.cu[batch + 1 :].fill_(meta.rows)
        meta.lengths.zero_()
        meta.lengths[:batch].copy_((meta.prefix[:batch] + block).int() * live.int())
        meta.routed_rows.copy_((live.int().sum() * block).reshape(1))
        token_table = self.req_pool.req_to_token
        page_indices = (
            requests[:, None] * token_table.shape[1] + self.page_columns[None, :]
        )
        full = (
            token_table.view(-1).index_select(0, page_indices.flatten()).view(batch, -1)
        )
        pages = (self.pool.translate_loc_from_full_to_swa(full.long()) // 128).int()
        meta.table.zero_()
        meta.table[:batch].copy_(torch.where(live[:, None], pages, 0))
        valid = (meta.full_slots >= 0) & live.repeat_interleave(block)
        translated = self.pool.translate_loc_from_full_to_swa(
            meta.full_slots.clamp_min(0)
        )
        meta.slots.copy_(torch.where(valid, translated, -1))

    def _bucket(self, rows):
        from deepseek_v4_1_kernels.ops import DraftAttention, DraftWindow

        if rows not in self.buckets:
            library = self.root / f"t{rows}/draft_swa.so"
            if not library.exists():
                raise RuntimeError(
                    f"prebuild DSpark draft_swa B{self.capacity},T{rows},S{self.window_capacity} under {self.root}"
                )

            def empty(shape, dtype):
                return torch.zeros(shape, dtype=dtype, device=self.device)

            self.buckets[rows] = SimpleNamespace(
                cu=empty((self.capacity + 1,), torch.int32),
                lengths=empty((self.capacity,), torch.int32),
                table=empty((self.capacity, self.max_seq // 128), torch.int32),
                slots=empty((rows,), torch.int64),
                full_slots=empty((rows,), torch.int64),
                requests=empty((self.capacity,), torch.int64),
                prefix=empty((self.capacity,), torch.int64),
                routed_rows=empty((1,), torch.int32),
                gather=DraftWindow(
                    self.runtime,
                    self.capacity,
                    capacity=self.window_capacity,
                    library=(self.root / "window/draft_window.so").resolve(),
                    device=self.device,
                ),
                attention=DraftAttention(self.runtime, library.resolve()),
            )
        return self.buckets[rows]

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        if fb.forward_mode.is_idle():
            return
        batch, rows = fb.batch_size, fb.input_ids.numel()
        if batch > self.capacity:
            raise RuntimeError(
                f"prebuild draft B{batch} artifacts and set DSV41_DRAFT_BATCH_CAPACITY>={batch}; current offline capacity is {self.capacity}"
            )
        if batch <= 0 or rows % batch:
            raise ValueError("DSpark draft rows must form complete per-request blocks")
        block = rows // batch
        if block <= 0 or block + 128 > self.window_capacity:
            raise RuntimeError(
                "prebuild a larger draft window and set DSV41_DRAFT_WINDOW_CAPACITY for this block"
            )
        # build_replay_fb_view combines padded query/request buffers with the
        # original, potentially shorter cache locations and CPU length mirror.
        raw_batch = batch - int(getattr(fb, "num_padding", 0))
        if not 0 <= raw_batch <= batch:
            raise ValueError("invalid DSpark draft replay padding")
        real_rows = raw_batch * block
        if real_rows and (
            fb.out_cache_loc is None or fb.out_cache_loc.numel() < real_rows
        ):
            raise ValueError(
                "DSpark draft cache locations do not cover real query rows"
            )
        meta = self._bucket(rows)
        meta.batch, meta.block, meta.rows = batch, block, rows
        meta.requests.zero_()
        meta.prefix.zero_()
        meta.full_slots.fill_(-1)
        if raw_batch:
            meta.requests[:raw_batch].copy_(fb.req_pool_indices[:raw_batch])
            meta.prefix[:raw_batch].copy_(
                fb.positions.view(batch, block)[:raw_batch, 0]
            )
            meta.full_slots[:real_rows].copy_(fb.out_cache_loc[:real_rows])
        self.forward_metadata = meta

    def get_swa_out_cache_loc(self, forward_batch):
        return self.forward_metadata.slots

    def store_cache(self, *, layer_id, swa_k, forward_batch):
        self.position.scatter_bf16(
            swa_k.contiguous(),
            self.forward_metadata.slots,
            self.pool.get_swa_buffer(layer_id).squeeze(2),
        )

    def forward(self, q, k, v, layer, forward_batch, *, attn_sink, **kwargs):
        meta = self.forward_metadata
        window, visible = meta.gather.gather(
            self.pool.get_swa_buffer(layer.layer_id), meta.table, meta.cu, meta.lengths
        )
        return meta.attention(
            q.contiguous(), window, meta.cu, visible, attn_sink.contiguous()
        )


def load_draft_weights(model, weights):
    """Read native mtp.* only, decoding dense pairs and preserving raw experts."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.model_loader.weight_utils import default_weight_loader
    from sglang.srt.models.deepseek_v4 import DEEPSEEK_V4_STACKED_PARAMS_MAPPING

    params = dict(model.named_parameters())
    loaded = set()
    experts = FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=int(model.config.dspark_n_routed_experts),
    )
    # Filtering precedes decode: never convert the target's hundreds of dense
    # matrices just to discard them while loading the three draft stages.
    selected = ((name, value) for name, value in weights if name.startswith("mtp."))
    for name, value in prepare_weights(selected):
        mapped = model._remap_dspark_weight_name(name)
        if mapped is None:
            continue
        for target, source, shard in DEEPSEEK_V4_STACKED_PARAMS_MAPPING:
            candidate = mapped.replace(source, target)
            if source in mapped and candidate in params:
                param = params[candidate]
                param.weight_loader(param, value, shard)
                loaded.add(candidate)
                break
        else:
            for target, source, expert, shard in experts:
                candidate = mapped.replace(source, target)
                if source in mapped and candidate in params:
                    param = params[candidate]
                    param.weight_loader(
                        param, value, candidate, expert_id=expert, shard_id=shard
                    )
                    loaded.add(candidate)
                    break
            else:
                if mapped not in params:
                    raise ValueError(
                        f"unexpected native V4.1 DSpark weight {name} -> {mapped}"
                    )
                param = params[mapped]
                getattr(param, "weight_loader", default_weight_loader)(param, value)
                loaded.add(mapped)
    model._assert_confidence_head_loaded(params_dict=params, loaded_params=loaded)
    # The retained FP8 quant-config installs legacy RadixAttention scales.
    # BF16 draft KV never consumes them, and the native checkpoint has none.
    missing = {
        name
        for name in set(params) - loaded
        if not name.endswith((".attn.k_scale", ".attn.v_scale"))
    }
    if missing:
        raise ValueError(f"missing V4.1 DSpark weights: {sorted(missing)[:12]}")
    for stage in model.stages:
        stage.refresh_mhc_norm_weight_cache()
    logger.info(
        "Loaded %d native V4.1 DSpark parameters, 3 stages, E128/top3", len(loaded)
    )


def _register_backend(registry):
    original = registry.ATTENTION_BACKENDS["dsv4"]
    if getattr(original, "_dsv41_native_draft", False):
        return

    def factory(runner):
        if (
            getattr(runner, "is_draft_worker", False)
            and runner.spec_algorithm.is_dspark()
            and getattr(runner.model_config.hf_config, "model_type", None)
            == "deepseek_v41"
        ):
            return DSV41DraftBackend(runner)
        return original(runner)

    factory._dsv41_native_draft = True
    registry.ATTENTION_BACKENDS["dsv4"] = factory


def apply():
    if not enabled():
        return
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
    from sglang.srt.layers.attention import attention_registry
    from sglang.srt.models import deepseek_v4_dspark as module

    from moe_ascend_npu.patches.dsv41_projection import position_operator

    cls, attn = module.DeepseekV4ForCausalLMDSpark, module.DSparkAttention
    _register_backend(attention_registry)
    if getattr(cls.load_weights, "_dsv41_native_draft", False):
        return
    original_load, original_init = cls.load_weights, attn.__init__
    original_attention = attn.forward
    original_inject = cls.write_target_hidden_kv
    original_config = ModelConfig._config_draft_model

    @wraps(original_config)
    def draft_config(config):
        result = original_config(config)
        hf = config.hf_config
        if (
            getattr(hf, "model_type", None) == "deepseek_v41"
            and hf.architectures[0] == "DeepseekV4ForCausalLMDSpark"
        ):
            previous = hf
            hf = copy.copy(hf)
            config.hf_config = hf
            if config.hf_text_config is previous:
                config.hf_text_config = hf
            count = int(hf.num_nextn_predict_layers)
            hf.num_hidden_layers = count
            hf.compress_ratios = [0] * count
            hf.kv_source_layer_ids = []
            hf.index_source_layer_ids = []
            hf.candidate_source_layer_id = -1
            hf.engram_layer_ids = []
            hf.n_routed_experts = int(hf.dspark_n_routed_experts)
            hf.num_experts_per_tok = int(hf.dspark_num_experts_per_tok)
        return result

    @wraps(original_load)
    def load(model, weights):
        if getattr(model.config, "model_type", None) == "deepseek_v41":
            return load_draft_weights(model, weights)
        return original_load(model, weights)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if self.is_dsv41:
            cos, sin = Dsv4NpuRoPE.for_freqs(self.freqs_cis)._contig_real_imag()
            self.register_buffer("_dsv41_cos", cos, persistent=False)
            self.register_buffer("_dsv41_sin", sin, persistent=False)

    def rotate(self, x, positions, *, inverse=False):
        op = position_operator()
        trig = op.gather_cos_sin(self._dsv41_cos, self._dsv41_sin, positions.long())
        return op.rope(x.contiguous(), trig.cos, trig.sin, inverse=inverse)

    @wraps(original_attention)
    def forward(self, positions, hidden_states, forward_batch):
        if not self.is_dsv41 or hidden_states.device.type != "npu":
            return original_attention(self, positions, hidden_states, forward_batch)
        import torch_npu
        from sglang.srt.model_executor.forward_context import get_attn_backend

        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)
        backend = get_attn_backend()
        kv, _ = self.wkv(hidden_states)
        kv = rotate(self, self.kv_norm(kv), positions)
        backend.store_cache(
            layer_id=self.layer_id, swa_k=kv, forward_batch=forward_batch
        )
        low, _ = self.wq_a(hidden_states)
        low = self.q_norm(low)
        q, _ = self.wq_b(low)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        if self.q_head_norm:
            q = torch_npu.npu_rms_norm(q, self._q_post_norm_weight, self.eps)[0]
        q = rotate(self, q, positions)
        o = backend.forward(
            q,
            kv,
            kv,
            self.attn,
            forward_batch,
            attn_sink=self._local_attn_sink(),
            save_kv_cache=False,
        )
        o = rotate(self, o, positions, inverse=True)
        grouped = o.view(o.shape[0], self.n_local_groups, -1)
        weight = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("tgd,grd->tgr", grouped, weight)
        return self.wo_b(o.reshape(o.shape[0], -1))[0]

    @wraps(original_inject)
    def inject(model, *, main_hidden, swa_loc, positions, pool):
        if getattr(model.config, "model_type", None) != "deepseek_v41":
            return original_inject(
                model,
                main_hidden=main_hidden,
                swa_loc=swa_loc,
                positions=positions,
                pool=pool,
            )
        if (
            main_hidden.shape[0] != swa_loc.numel()
            or positions.numel() != swa_loc.numel()
        ):
            raise ValueError(
                "V4.1 draft injection requires aligned hidden, positions and SWA locations"
            )
        main = model.project_target_hidden(main_hidden)
        op = position_operator()
        for stage in model.stages:
            layer = stage.self_attn
            kv = rotate(layer, layer.kv_norm(layer.wkv(main)[0]), positions)
            op.scatter_bf16(
                kv, swa_loc.long(), pool.get_swa_buffer(layer.layer_id).squeeze(2)
            )

    load._dsv41_native_draft = True
    ModelConfig._config_draft_model = draft_config
    cls.uses_own_vocab_modules = False
    cls.load_weights = load
    cls.write_target_hidden_kv = inject
    attn.__init__ = init
    attn.forward = forward
    logger.info(
        "V4.1 DSpark native mtp loader and BF16 noncausal draft backend installed"
    )
