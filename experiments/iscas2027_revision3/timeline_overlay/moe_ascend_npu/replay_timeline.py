"""Profile actual graph replay; capture-time timing events are not valid on this runtime.

This hook runs only in a separate diagnostic process. It profiles eight forwards
in the math phase after 32 decode forwards, including active cache maintenance.
"""
import json,time
from contextlib import nullcontext
from pathlib import Path
import torch,torch_npu
STATES={}

def forward_scope(valid_tokens,is_prefill):
    for state in STATES.values():
        if state['profile'] is not None and not state['done']:
            phase='prefill' if is_prefill else 'decode'
            label=f"AKMoE_profile_{phase}_{len(state['steps'])}_B{valid_tokens}"
            return torch.autograd.profiler.record_function(label)
    return nullcontext()


def after_forward(runner,batch,is_prefill):
    if is_prefill:return
    from moe_ascend_npu.cache import get_expert_cache_manager
    manager=get_expert_cache_manager()
    controller=getattr(manager,'_revision_controller',None)
    if controller is None or not controller.measurement_started or controller.flushed:return
    case=controller.trace.parent
    if not (case/'phase_math.start').exists():return
    state=STATES.setdefault(str(case),{'seen':0,'done':False,'profile':None,'steps':[]})
    if state['done']:return
    state['seen']+=1
    if state['profile'] is None:
        if state['seen']<32:return
        torch.npu.synchronize()
        state['profile']=torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],
            record_shapes=False,profile_memory=False,with_stack=False,
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone))
        state['profile'].start();state['start_monotonic_ns']=time.monotonic_ns()
        return
    state['steps'].append({'step':controller.step,'valid_tokens':int(batch.batch_size),'exchanges':controller.swaps})
    if len(state['steps'])<8:return
    torch.npu.synchronize();state['end_monotonic_ns']=time.monotonic_ns()
    state['profile'].stop()
    state['profile'].export_chrome_trace(str(case/'runtime_trace.json'))
    assert (case/'runtime_trace.json').exists(),'Profiler failed to export actual runtime trace'
    state['done']=True
    metadata={k:v for k,v in state.items() if k!='profile'}
    metadata['scope']='Separate instrumented service: actual replay device/runtime trace, including maintenance; never use its serving throughput as a performance result.'
    metadata['markers']='No captured timing events. Layer attribution must be validated against actual profiler task names and graph execution boundaries.'
    (case/'profile_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('AKMOE_RUNTIME_PROFILE_EXPORTED',case,flush=True)
