"""Post-hoc tail diagnostics from completed logs; no new model execution."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, default=Path(__file__).resolve().parent)
a = p.parse_args()
summary = json.loads((a.base / 'results/formal_summary.json').read_text())
assert summary['status'] == 'complete' and len(summary['cells']) == 27
rows = []
for cell in summary['cells']:
    for phase in ['software', 'math']:
        path = a.base / cell['result_path'] / (phase + '.json')
        raw = json.loads(path.read_text())
        gaps = [c['dt_ms'] for r in raw['request_details'] for c in r['stream_chunks']]
        tpot = [r['tpot_ms'] for r in raw['request_details']]
        assert np.isclose(np.percentile(gaps, 99), raw['p99_stream_gap_ms'])
        assert np.isclose(np.percentile(tpot, 99), raw['p99_tpot_ms'])
        row = {k: cell[k] for k in ['trial', 'concurrency', 'mode']}
        row.update(phase=phase, requests=len(tpot), stream_chunks=len(gaps),
                   multi_token_chunks=sum(c['tokens'] != 1 for r in raw['request_details'] for c in r['stream_chunks']),
                   source=str(path.relative_to(a.base)))
        for q in [95, 99]:
            row[f'p{q}_stream_gap_ms'] = float(np.percentile(gaps, q))
            row[f'p{q}_request_mean_tpot_ms'] = float(np.percentile(tpot, q))
        rows.append(row)
aggregate = []
for C in [1, 4, 8]:
    for mode in ['layer', 'static', 'dynamic']:
        for phase in ['software', 'math']:
            cells = [r for r in rows if (r['concurrency'], r['mode'], r['phase']) == (C, mode, phase)]
            assert len(cells) == 3
            row = dict(concurrency=C, mode=mode, phase=phase)
            for key in [k for k in cells[0] if k.startswith('p95_') or k.startswith('p99_')]:
                values = [r[key] for r in cells]
                row[key] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)), trials=values)
            aggregate.append(row)
report = dict(status='complete', analysis='Post-hoc descriptive analysis of all 27 frozen formal cells.',
              scope='Streaming inter-chunk gaps include client/runtime effects; not device token latency. Request-mean TPOT percentiles are a different metric. Three trial quantiles are averaged; requests/chunks are not independent trial replicates. Logs cannot reliably attribute individual gaps to replacement windows.',
              cells=rows, aggregate=aggregate)
(a.base / 'results/tail_diagnostics.json').write_text(json.dumps(report, indent=2))
lines = ['# 尾部时延：已有正式日志的补充分析', '', report['analysis'], '', report['scope'], '',
         '| C | 配置 | 数学阶段 P99 请求平均 TPOT (ms) | 数学阶段 P99 流式 chunk 间隔 (ms) |',
         '|---|---|---|---|']
for row in aggregate:
    if row['phase'] != 'math':
        continue
    values = [row[k] for k in ['p99_request_mean_tpot_ms', 'p99_stream_gap_ms']]
    lines.append(f"| {row['concurrency']} | {row['mode']} | " + ' | '.join(f"{v['mean']:.2f} ± {v['sd']:.2f}" for v in values) + ' |')
lines += ['', '均值吞吐/TPOT 的改善不能扩展成所有尾部指标改善。C1 的请求平均 TPOT 的 P99 基本不变，而 chunk 间隔 P99 增大；C4 的后者也略高。不能仅凭这些日志归因于某一个导出或替换窗口，也不能把 chunk 间隔直接称为 token ITL。未筛选试验、请求或窗口。']
(a.base / 'results/tail_diagnostics.md').write_text('\n'.join(lines) + '\n')
print('Audited tail diagnostics for all 27 cells and both phases.')
