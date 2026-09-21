#!/usr/bin/env python3
"""Generate every numerical paper macro and vector plot from archived JSON."""
import argparse, json, statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

P=Path(__file__).resolve().parents[1];R=P/'experiments/results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.labelsize':7,
                     'axes.titlesize':8,'xtick.labelsize':6.5,'ytick.labelsize':6.5,
                     'legend.fontsize':6.5,'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})

from draw_architecture import architecture
from summarize_graph_residency import summarize as summarize_graph_residency

def ablation(data,official):
    fig,axes=plt.subplots(2,1,figsize=(3.5,3.55))
    ax=axes[0];x=np.arange(6)
    sources=[(data,'unfused_vector','Separate vector ops','#0072b2','o')]
    if official:sources.append((official,'official_grouped','Built-in grouped ops','#d55e00','s'))
    for j,(source,key,label,color,marker) in enumerate(sources):
        rows=source[1]['kernel']+source[0]['kernel']
        ratios=[np.array(r['times_us'][key])/np.array(r['times_us']['fused_vector']) for r in rows]
        v=np.array([st.median(r['times_us'][key])/st.median(r['times_us']['fused_vector']) for r in rows])
        err=np.array([[v[i]-min(z) for i,z in enumerate(ratios)],[max(z)-v[i] for i,z in enumerate(ratios)]])
        ax.errorbar(x+(j-.5)*.15,v,yerr=err,fmt=marker,color=color,label=label,capsize=2,markersize=4,elinewidth=.7)
    ax.set_xticks(x,['M:1','M:4','M:8','Q:1','Q:4','Q:8']);ax.set_ylabel('Decode path speedup (log scale)')
    ax.set_yscale('log',base=2);ax.axhline(1,color='#777777',linewidth=.6,linestyle='--')
    ax.set_title('(a) Baseline time / decode path time',loc='left',pad=5)
    ax.legend(loc='center right',bbox_to_anchor=(1,.57),frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    ax=axes[1];width=.19;x=np.arange(3)
    modes=[('unfused_serial','Separate, serial','#7f7f7f'),('unfused_async','Separate, async','#e69f00'),
           ('fused_serial','Fused, serial','#0072b2'),('fused_async','Fused, async','#009e73')]
    rows=[r for r in data[1]['execution'] if r['hits']==4]
    for j,(key,label,color) in enumerate(modes):
        samples=[np.array(r['times_us'][key])/1000 for r in rows];v=np.array([st.median(z) for z in samples])
        err=np.array([[v[i]-min(z) for i,z in enumerate(samples)],[max(z)-v[i] for i,z in enumerate(samples)]])
        ax.bar(x+(j-1.5)*width,v,width,label=label,color=color,yerr=err,capsize=1.8,error_kw={'elinewidth':.6})
    ax.set_xticks(x,['Batch 1','Batch 4','Batch 8']);ax.set_ylabel('Layer time (ms)')
    ax.set_title('(b) MiniMax shape, 4 NPU / 4 CPU routes',loc='left',pad=5)
    ax.legend(loc='upper left',frameon=False,ncol=2,columnspacing=.7,handlelength=1.2)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout(pad=.6,h_pad=1.5);fig.savefig(P/'figures/ablation.pdf');plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--draft',action='store_true');args=p.parse_args()
    data=[json.loads((R/f'ablation_{n}.json').read_text()) for n in ['qwen3','minimax']]
    assert all(d.get('protocol_revision','').startswith('v3-') for d in data), 'Superseded buffer-lifetime measurements must not enter the paper'
    assert all(d.get('cpu_tp')=='4' for d in data), 'Only the fixed four-NUMA protocol is eligible'
    med=lambda r,k:st.median(r['times_us'][k])
    fusion=[med(r,'unfused_vector')/med(r,'fused_vector') for d in data for r in d['kernel']]
    middle=[r for d in data for r in d['execution'] if r['hits'] in [2,4,6]]
    overlap=[med(r,'fused_serial')/med(r,'fused_async') for r in middle]
    combined=[med(r,'unfused_serial')/med(r,'fused_async') for r in middle]
    macro={}
    def span(vals):return f'${min(vals):.2f}$--${max(vals):.2f}\\times$'
    macro['FusionRange']=span(fusion);macro['OverlapMax']=f'${max(overlap):.2f}\\times$'
    macro['OverlapRange']=span(overlap);macro['CombinedRange']=span(combined)
    macro['QwenOneSpeedup']=f'${fusion[0]:.2f}\\times$'
    macro['QwenFusionRange']=span(fusion[:3]);macro['MiniFusionRange']=span(fusion[3:])
    mini_middle=[r for r in data[1]['execution'] if r['hits'] in [2,4,6]]
    macro['MiniOverlapRange']=span([med(r,'fused_serial')/med(r,'fused_async') for r in mini_middle])
    macro['MiniCombinedRange']=span([med(r,'unfused_serial')/med(r,'fused_async') for r in mini_middle])
    route_control={r['hits']:r for r in mini_middle if r['batch']==8}
    route_speedups={h:med(r,'fused_serial')/med(r,'fused_async') for h,r in route_control.items()}
    macro['OverlapRouteText']=f"At batch eight, the overlap speedup is ${route_speedups[2]:.2f}\\times$ with two resident routes and ${route_speedups[6]:.2f}\\times$ with six resident routes."
    corr=[r for d in data for r in d['correctness']]
    macro['MixedError']=f"{max(r['metrics']['relative_l2'] for r in corr if r['comparison']=='mixed_vs_all_npu')*100:.2f}\\%"
    eq=max(r['metrics']['relative_l2'] for r in corr if r['comparison']=='fused_async_vs_serial')
    macro['ScheduleAgreement']='bitwise in all tested cases' if eq==0 else (r'to within $0.001\%$ relative $\ell_2$ error' if eq*100<0.001 else f'to a maximum relative error of {eq*100:.3g}\\%')
    unfused_noise=max(r['metrics']['same_graph_replay_relative_l2'] for r in corr if r['comparison']=='unfused_async_vs_serial')
    macro['UnfusedReplayError']=f'{unfused_noise*100:.2f}\\%'
    summary={'fusion_speedups':fusion,'overlap_speedups':overlap,'combined_speedups':combined,
        'mixed_max_relative_l2':max(r['metrics']['relative_l2'] for r in corr if r['comparison']=='mixed_vs_all_npu'),
        'fused_schedule_max_relative_l2':eq,'unfused_repeat_max_relative_l2':unfused_noise}
    official_paths=[R/f'official_{n}.json' for n in ['qwen3','minimax']]
    official=None
    if all(p.exists() for p in official_paths):
        official=[json.loads(p.read_text()) for p in official_paths]
        assert all(len(d['kernel'])==3 for d in official)
        ratios=[med(r,'official_grouped')/med(r,'fused_vector') for d in official for r in d['kernel']]
        rows=[]
        for label,d in zip(['Qwen','MiniMax'],official):
            for r in d['kernel']:
                rows.append(f"{label} & {r['batch']} & {med(r,'official_grouped'):.1f} & {med(r,'fused_vector'):.1f} "+r'\\')
        macro['OfficialRange']=span(ratios)
        macro['MiniOfficialRange']=span(ratios[3:])
        macro['OfficialRows']='\n'.join(rows)
        summary['official_to_fused_speedups']=ratios
        summary['official_max_relative_l2']=max(r['metrics']['relative_l2'] for d in official for r in d['correctness'] if r['comparison']=='official_vs_fused')
    elif not args.draft:
        raise RuntimeError('Official operator comparisons have not completed')
    else:
        macro['OfficialRange']='[experiment in progress]'
        macro['MiniOfficialRange']='[measurement pending]'
        macro['OfficialRows']=r'Measurement running & --- & --- & --- \\'
    scope=json.loads((R/'publication_scope.json').read_text())
    assert scope['main_trial_ids']==[0] and scope['resident_performance_included'] is False
    trials=scope['main_trial_ids']
    summary['publication_scope']=scope
    serving={};missing=[]
    manifest_path=R/'serving/manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        assert manifest['cpu_tp']==4, 'Superseded CPU configuration'
        assert manifest.get('integration_revision')=='prefill-phase-v1','Superseded prefill/decode phase handling'
    for c in [1,8]:
        for mode in ['cpu','layer','cache']:
            rows=[]
            for t in trials:
                path=R/f'serving/trial{t}_{mode}/c{c}.json'
                if path.exists():rows.append(json.loads(path.read_text()))
                else:missing.append(str(path))
            serving[c,mode]=rows
    if missing and not args.draft:raise RuntimeError('Incomplete serving results: '+str(missing))
    if missing:
        for name in ['ServingEightGain','ServingEightCpuGain','ServingFocusText','ServingDecodeInterpretation']:
            macro[name]='[experiment in progress]'
        macro['ServingTableRows']=r'1 & Measurement running & --- & --- \\'
    else:
        def value(c,mode,key):return serving[c,mode][0][key]
        gains=[(value(c,'cache','output_throughput')/value(c,'layer','output_throughput')-1)*100 for c in [1,8]]
        cpu_gains=[(value(c,'cache','output_throughput')/value(c,'cpu','output_throughput')-1)*100 for c in [1,8]]
        if min(gains[1],cpu_gains[1])<=0:
            raise ValueError(f'Concurrency-eight benefit wording is not supported. Revise the narrative, retaining all measurements: fixed={gains}, CPU={cpu_gains}')
        macro['ServingFocusText']=f'At concurrency eight, the expert pool delivers {value(8,"cache","output_throughput"):.2f} output tokens/s, improving throughput by {gains[1]:.1f}\\% over fixed layers and {cpu_gains[1]:.1f}\\% over CPU experts (Table~\\ref{{tab:serving}}).'
        macro['ServingEightGain']=f'{gains[1]:.1f}\\%'
        macro['ServingEightCpuGain']=f'{cpu_gains[1]:.1f}\\%'
        tpot_reduction=(1-value(8,'cache','mean_tpot_ms')/value(8,'layer','mean_tpot_ms'))*100
        macro['ServingDecodeInterpretation']=f"At concurrency eight, mean TPOT falls from {value(8,'layer','mean_tpot_ms'):.2f} to {value(8,'cache','mean_tpot_ms'):.2f}~ms, a {tpot_reduction:.1f}\\% reduction, while mean time to first token falls from {value(8,'layer','mean_ttft_ms')/1000:.2f} to {value(8,'cache','mean_ttft_ms')/1000:.2f}~s."
        lines=[]
        for c in [1,8]:
            for mode,label in [('cpu','CPU experts'),('layer','Fixed layers'),('cache','Expert pool')]:
                vals=[f'{value(c,mode,key):.2f}' for key in ['output_throughput','mean_tpot_ms']]
                lines.append(f'{c} & {label} & '+ ' & '.join(vals)+r' \\')
        macro['ServingTableRows']='\n'.join(lines)
        summary['serving']={f'{c}_{mode}':{key:{'value':value(c,mode,key),'trial_count':1,'inter_trial_sd':None} for key in ['output_throughput','mean_tpot_ms','mean_ttft_ms']} for c,mode in serving}
        summary['serving_gain_percent']=gains
        summary['serving_cpu_gain_percent']=cpu_gains
        summary['mean_tpot_reduction_percent']=[(1-value(c,'cache','mean_tpot_ms')/value(c,'layer','mean_tpot_ms'))*100 for c in [1,8]]
        summary['stream_gap_p99_ms']={f'{c}_{mode}':value(c,mode,'p99_stream_gap_ms') for c,mode in serving}
        summary['paired_request_tpot']={}
        for c in [1,8]:
            ratios=[]
            for a,b in zip(serving[c,'layer'][0]['request_details'],serving[c,'cache'][0]['request_details']):
                assert a['source_sha256']==b['source_sha256']
                ratios.append(a['tpot_ms']/b['tpot_ms'])
            summary['paired_request_tpot'][str(c)]={'pool_faster_count':sum(v>1 for v in ratios),'requests':len(ratios),'median_paired_speedup':st.median(ratios)}
    cpu_root=R/'cpu_schedule'
    if (cpu_root/'complete.json').exists():
        cpu_rows={(t,m):json.loads((cpu_root/f'trial{t}_{m}/data.json').read_text()) for t in range(3) for m in ['decode','generic','installed']}
        cpu_medians={m:{n:st.mean(st.median(cpu_rows[t,m]['times_us'][str(n)]) for t in range(3)) for n in [1,2,4,8]} for m in ['decode','generic','installed']}
        cpu_speedups=[cpu_medians['generic'][n]/cpu_medians['decode'][n] for n in [1,2,4,8]]
        if min(cpu_speedups)<=1:raise ValueError('CPU schedule benefit wording needs review: '+str(cpu_speedups))
        macro['CpuScheduleText']='A controlled CPU build retains the same Q4/Q8 kernels and four-NUMA topology, comparing generic per-expert tasks with specialized decode work sharing at batch one. Table~\\ref{tab:cpu_schedule} reports the mean of the three trial medians; each trial uses 32 input/route variants and five timing blocks. Outputs match the installed runtime on every tested input.'
        macro['CpuScheduleTableRows']='\n'.join(f"{n} & {cpu_medians['generic'][n]:.2f} & {cpu_medians['decode'][n]:.2f} & ${speedup:.2f}\\times$ "+r'\\' for n,speedup in zip([1,2,4,8],cpu_speedups))
        summary['cpu_schedule']={'mean_of_trial_median_us':cpu_medians,'generic_over_decode_speedups':cpu_speedups,
                                'numerical_checks':json.loads((cpu_root/'complete.json').read_text())['numerical_checks']}
    elif args.draft:
        macro['CpuScheduleText']='[Four-NUMA CPU scheduling control pending.]'
        macro['CpuScheduleTableRows']=r'--- & --- & --- & --- \\'
    else:raise RuntimeError('CPU scheduling control is incomplete')
    paths=[R/f'quality/{mode}/scores.json' for mode in ['full','cache']]
    if all(path.exists() for path in paths):
        full,cache=[json.loads(path.read_text()) for path in paths]
        a={r['id']:r for r in full['predictions']};b={r['id']:r for r in cache['predictions']}
        assert a.keys()==b.keys()
        assert len(a)==128 and full['count']==cache['count']==128
        if full['correct']-cache['correct']>0.05*128:
            raise RuntimeError('Task-path consistency requires investigation before paper generation; '
                               'do not interpret completed scoring as successful validation. '
                               f"Observed reference={full['correct']}/128, heterogeneous={cache['correct']}/128.")
        agree=sum(a[k]['prediction']==b[k]['prediction'] for k in a)
        macro['QualityText']=f"On a seeded 128-question ARC-Challenge test subset~\\cite{{arc}}, character-normalized answer likelihood gives {full['correct']}/128 correct for a four-NPU all-resident reference and {cache['correct']}/128 for the single-NPU expert pool, using the same 4-bit checkpoint. Predictions agree on {agree}/128 questions. Both runs use the same raw question/answer prompt and answer-token scoring protocol."
        summary['quality']={'full_correct':full['correct'],'cache_correct':cache['correct'],'agreement':agree,'count':128,
            'full_only_correct':sum(a[k]['correct'] and not b[k]['correct'] for k in a),
            'cache_only_correct':sum(b[k]['correct'] and not a[k]['correct'] for k in a)}
        fchoices={(r['id'],r['label']):r for r in full['choice_scores']}
        cchoices={(r['id'],r['label']):r for r in cache['choice_scores']}
        assert fchoices.keys()==cchoices.keys()
        deltas=[]
        for key,f in fchoices.items():
            c=cchoices[key]
            assert len(f['token_logprobs'])==len(c['token_logprobs'])
            deltas.extend(abs(x-y) for x,y in zip(f['token_logprobs'],c['token_logprobs']))
        summary['quality']['mean_absolute_answer_token_logprob_delta']=st.mean(deltas)
    elif args.draft:
        macro['QualityText']=r'[Paired ARC-Challenge~\cite{arc} measurement pending.]'
    else:
        raise RuntimeError('Paired quality diagnostics have not completed')
    summary['fully_resident_performance']='Not measured; no performance claim in the paper.'
    graph_evidence,macro['GraphResidencyText']=summarize_graph_residency()
    summary['graph_residency']=graph_evidence
    architecture();ablation(data,official)
    (P/'results.tex').write_text('% Auto-generated from archived experiment results. Do not edit numerical values manually.\n'+
        '\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macro.items())+'\n')
    (R/'paper_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
