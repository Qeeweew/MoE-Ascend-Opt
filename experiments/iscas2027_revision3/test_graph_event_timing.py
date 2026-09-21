"""Functional check for live timing events inside an NPU graph; no performance claim."""
import json,time
from pathlib import Path
import torch,torch_npu
BASE=Path(__file__).resolve().parent
torch.npu.set_device(0)
x=torch.ones((1,1024),device='npu',dtype=torch.float32)
for _ in range(3):y=torch.cos(torch.sin(x))
torch.npu.synchronize()
graph=torch.npu.NPUGraph()
with torch.npu.graph(graph):
    start=torch.npu.Event(enable_timing=True);end=torch.npu.Event(enable_timing=True)
    start.record();y=torch.cos(torch.sin(x));end.record()
observations=[]
for _ in range(3):
    graph.replay();torch.npu.synchronize()
    timestamp=start.recorded_time();elapsed=start.elapsed_time(end)
    assert timestamp>0 and elapsed>0,(timestamp,elapsed)
    assert not observations or timestamp>observations[-1]['device_timestamp'],'Captured event timestamp did not advance on replay'
    observations.append(dict(device_timestamp=timestamp,elapsed_ms=elapsed))
output=dict(status='passed',purpose=__doc__,observations=observations)
(BASE/'results/graph_event_timing.json').write_text(json.dumps(output,indent=2))
print(json.dumps(output),flush=True)
