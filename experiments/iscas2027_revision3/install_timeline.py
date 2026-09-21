"""Create an isolated profiler overlay without changing the formal graph body."""
import shutil
from pathlib import Path
BASE=Path(__file__).resolve().parent
target=BASE/'timeline_overlay/moe_ascend_npu'
shutil.copytree(BASE/'overlay/moe_ascend_npu',target,dirs_exist_ok=False,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
shutil.copy2(BASE/'replay_timeline.py',target/'replay_timeline.py')
p=target/'patches/execution_context.py';s=p.read_text().replace('            return result',
    '            from moe_ascend_npu.replay_timeline import after_forward as timeline_after\n            timeline_after(self,forward_batch,is_prefill)\n            return result')
s=s.replace('            result = original(self, forward_batch, *args, **kwargs)',
    '            from moe_ascend_npu.replay_timeline import forward_scope\n            with forward_scope(int(forward_batch.batch_size),is_prefill):\n                result = original(self, forward_batch, *args, **kwargs)')
assert 'timeline_after(self' in s and 'with forward_scope' in s;p.write_text(s)
s=(BASE/'run_shift_suite.py').read_text().replace("BASE/'overlay'","BASE/'timeline_overlay'")
s=s.replace('                    phase_start=time.monotonic_ns()',
            "                    (run/('phase_'+phase+'.start')).touch()\n                    phase_start=time.monotonic_ns()")
assert "phase_'+phase" in s
(BASE/'run_timeline_suite.py').write_text(s)
print('TIMELINE_PROFILER_OVERLAY_READY',target,flush=True)
