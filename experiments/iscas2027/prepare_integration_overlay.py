#!/usr/bin/env python3
"""Prepare an isolated Python integration correction, reusing identical kernels."""
import difflib,hashlib,json,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
SRC=ROOT/'moe_ascend_npu/moe_ascend_npu'
DEST=BASE/'integration_overlay/moe_ascend_npu'
OUT=BASE/'results/phase_integration'
OUT.mkdir(parents=True,exist_ok=True)
assert not DEST.exists(),'Preserve prior overlays instead of overwriting them'
shutil.copytree(SRC,DEST,ignore=shutil.ignore_patterns('__pycache__'))
context='''"""Actual model-forward phase for expert-cache dispatch."""
from contextvars import ContextVar

_PREFILL_PHASE = ContextVar("moe_prefill_phase", default=None)

def is_prefill_phase():
    value = _PREFILL_PHASE.get()
    if value is not None:
        return value
    # Direct graph capture happens outside ModelRunner.forward and explicitly
    # sets the upstream flag to false. Retain that capture behavior.
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    return get_is_extend_in_batch()

def install_model_forward_phase():
    from functools import wraps
    from sglang.srt.model_executor.model_runner import ModelRunner
    original = ModelRunner.forward
    @wraps(original)
    def forward(self, forward_batch, *args, **kwargs):
        mode = forward_batch.forward_mode
        is_prefill = (mode.is_extend(include_draft_extend_v2=True)
                      or mode.is_split_prefill())
        token = _PREFILL_PHASE.set(is_prefill)
        try:
            return original(self, forward_batch, *args, **kwargs)
        finally:
            _PREFILL_PHASE.reset(token)
    ModelRunner.forward = forward
'''
(DEST/'patches/execution_context.py').write_text(context)
changes={}
p=DEST/'patches/expert_cache_method.py';before=p.read_text()
assert before.count('from sglang.srt.layers.dp_attention import get_is_extend_in_batch')==1
after=before.replace('from sglang.srt.layers.dp_attention import get_is_extend_in_batch',
    'from moe_ascend_npu.patches.execution_context import is_prefill_phase')
assert after.count('if get_is_extend_in_batch():')==1
after=after.replace('if get_is_extend_in_batch():','if is_prefill_phase():')
anchor='    num_routes = routed_hidden.shape[0]\n'
assert after.count(anchor)==1
after=after.replace(anchor,anchor+'''
    # Prefill groups only the resident experts used by this layer. Global pool
    # slot numbers must not define the grouped operator's expert count.
    unique_slots, inverse = torch.unique(
        hit_slot_ids.flatten(), sorted=True, return_inverse=True
    )
    gather_ids = unique_slots.to(torch.int64)
    w13 = w13.index_select(0, gather_ids)
    s13 = s13.index_select(0, gather_ids)
    w2 = w2.index_select(0, gather_ids)
    s2 = s2.index_select(0, gather_ids)
    hit_slot_ids = inverse.reshape(-1, 1).to(torch.int32)
''')
p.write_text(after);changes[str(p.relative_to(DEST))]=(before,after)
p=DEST/'patches/cache_graph.py';before=p.read_text()
anchor='def apply():\n'
assert before.count(anchor)==1
after=before.replace(anchor,anchor+'    from moe_ascend_npu.patches.execution_context import install_model_forward_phase\n    install_model_forward_phase()\n\n')
p.write_text(after);changes[str(p.relative_to(DEST))]=(before,after)
patch=''.join(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),
    fromfile='original/'+name,tofile='corrected/'+name)) for name,(a,b) in changes.items())
patch+=''.join(difflib.unified_diff([],context.splitlines(True),fromfile='/dev/null',tofile='corrected/patches/execution_context.py'))
(OUT/'integration.patch').write_text(patch)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={str(p.relative_to(DEST)):sha(p) for p in DEST.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
original_files={str(p.relative_to(SRC)):sha(p) for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
shutil.copytree(DEST,OUT/'package',ignore=shutil.ignore_patterns('__pycache__'))
(OUT/'manifest.json').write_text(json.dumps({'purpose':'correct expert-cache prefill detection using actual forward mode',
    'upstream_unchanged':True,'installed_package_unchanged':True,'original':str(SRC),'overlay':str(DEST),
    'files':files,'original_files':original_files,'prepare_script_sha256':sha(Path(__file__))},indent=2)+'\n')
print('PHASE_OVERLAY_PREPARED',str(DEST),flush=True)
