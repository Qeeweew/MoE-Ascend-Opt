#!/usr/bin/env python3
"""Independent completeness and pairing checks before paper generation."""
import hashlib, json, math
import numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent/'results'
scope=json.loads((R/'publication_scope.json').read_text())
assert scope['main_trial_ids']==[0] and scope['resident_performance_included'] is False
assert scope==json.loads(Path(__file__).with_name('publication_scope.json').read_text())
stop=json.loads((R/'publication_scope_stop.json').read_text())
assert stop['actions'] and 'repeated testing' in stop['reason']
trials=scope['main_trial_ids']
manifest=json.loads((R/'serving/manifest.json').read_text())
assert manifest['expert_capacity']['layer']==manifest['expert_capacity']['cache_active']+manifest['expert_capacity']['cache_spare']==4096
assert manifest['cpu_tp']==4 and manifest['cpu_workers']==80 and manifest['cpu_numa_nodes']==[0,1,2,3]
phase_path=R/'phase_integration/manifest.json'
phase=json.loads(phase_path.read_text())
assert manifest['integration_revision']=='prefill-phase-v1'
assert manifest['integration_manifest_sha256']==hashlib.sha256(phase_path.read_bytes()).hexdigest()
for name,digest in phase['files'].items():
    assert hashlib.sha256((R/'phase_integration/package'/name).read_bytes()).hexdigest()==digest
assert phase['upstream_unchanged'] and phase['installed_package_unchanged']
pool_test=json.loads((R/'phase_integration/large_pool_prefill.json').read_text())
assert pool_test['status']=='passed' and pool_test['slots']==4096 and pool_test['slot_max']==4095
assert pool_test['cached_vs_reference']['relative_l2']<0.01
assert pool_test['script_sha256']==hashlib.sha256(Path(__file__).with_name('test_large_pool_prefill.py').read_bytes()).hexdigest()
def check_cpu_topology(d):
    assert d['expected_nodes']==[0,1,2,3] and d['workers_per_node']==20
    assert all(d['bound_thread_counts'][str(n)]>=20 for n in range(4))
    assert len({socket for sockets in d['node_sockets'].values() for socket in sockets})==2
    assert d['verification_script_sha256']==hashlib.sha256(Path(__file__).with_name('cpu_topology.py').read_bytes()).hexdigest()
assert manifest['kv_tokens']==8192 and manifest['radix_cache'] is False
calibration=set();trial_sets=[];pids=[];total=0
for t in trials:
    reference=None
    for mode in ['cpu','layer','cache']:
        p=R/f'serving/trial{t}_{mode}'
        assert (p/'done.json').exists(),p
        check_cpu_topology(json.loads((p/'cpu_topology.json').read_text()))
        env=json.loads((p/'environment_overrides.json').read_text())
        assert env['NANOVLLM_TP_SIZE']=='4' and env['NANOVLLM_TP_THREADS_PER_NODE']=='20'
        cmd=json.loads((p/'server_command.json').read_text())
        assert cmd[cmd.index('--random-seed')+1]=='20260919'
        assert '--disable-radix-cache' in cmd
        assert cmd[cmd.index('--max-total-tokens')+1]=='8192'
        pids.append(json.loads((p/'owned_process.json').read_text())['pid'])
        warm=json.loads((p/'calibration.json').read_text())
        now={r['source_sha256'] for r in warm['request_details']}
        assert len(now)==16
        if calibration:assert calibration==now
        calibration=now
        for c in [1,8]:
            r=json.loads((p/f'c{c}.json').read_text())
            assert r['completed']==32 and r['output_tokens']==4096
            assert abs(r['output_throughput']-4096/r['duration_s'])<1e-9
            detail=r['request_details'];ids=[z['source_sha256'] for z in detail]
            assert len(ids)==len(set(ids))==32
            assert not set(ids)&calibration
            if reference is None:reference=ids
            assert ids==reference,(t,mode,c,'unpaired inputs')
            for row in detail:
                assert row['input_tokens']==256 and row['output_tokens']==128
                assert all(math.isfinite(row[k]) and row[k]>0 for k in ['ttft_ms','tpot_ms','e2e_ms'])
                # TPOT uses count-1: the first observed chunk must hold one token.
                assert sum(chunk['tokens'] for chunk in row['stream_chunks'])==127
            total+=len(detail)
    trial_sets.append(set(reference))
assert len(set(pids))==3
assert len(set.union(*trial_sets))==32
assert total==scope['main_timed_requests']==192
extra_cells={str(p.relative_to(R)):json.loads(p.read_text())['completed']
             for p in sorted((R/'serving').glob('trial*/c*.json'))
             if not p.parent.name.startswith('trial0_') and p.stem in ['c1','c8']}
device_selection=json.loads((R/'reference_devices.json').read_text())
devices=device_selection['physical_npu_devices']
assert len(devices)==len(set(devices))==4
assert device_selection['selector_sha256']==hashlib.sha256(Path(__file__).with_name('reference_devices.py').read_bytes()).hexdigest()
for model in ['qwen3','minimax']:
    d=json.loads((R/f'ablation_{model}.json').read_text())
    assert d['protocol_revision'].startswith('v3-')
    assert d['cpu_tp']=='4' and d['cpu_threads_per_node']=='20'
    check_cpu_topology(d['cpu_topology'])
    assert d['settings']['batches']==[1,4,8] and d['settings']['hits']==[0,2,4,6,8]
    assert (d['settings']['repeats'],d['settings']['iterations'],d['settings']['variants'])==(5,30,8)
    assert d['script_sha256']==hashlib.sha256(Path(__file__).with_name('benchmark_ablation.py').read_bytes()).hexdigest()
    assert len(d['kernel'])==3 and len(d['execution'])==15
    assert len(d['correctness'])==48
    assert len(d['replay_validation'])==6
    assert max(r['same_graph_relative_l2'] for r in d['replay_validation'])<0.01
    assert max(r['relative_l2_vs_eager'] for r in d['replay_validation'])<0.05
    assert max(r['metrics']['same_graph_replay_relative_l2'] for r in d['correctness'] if 'same_graph_replay_relative_l2' in r['metrics'])<0.01
    assert all(math.isfinite(r['metrics']['relative_l2']) for r in d['correctness'])
    assert max(r['metrics']['relative_l2'] for r in d['correctness'] if r['comparison']=='mixed_vs_all_npu')<0.08
    assert max(r['metrics']['relative_l2'] for r in d['correctness'] if r['comparison'].endswith('async_vs_serial'))<0.01
    for row in d['kernel']+d['execution']:
        for vals in row['times_us'].values():assert len(vals)==5 and all(math.isfinite(v) and v>0 for v in vals)
    official=json.loads((R/f'official_{model}.json').read_text())
    assert official['protocol_revision'].startswith('v3-')
    assert official['cpu_tp']=='4' and official['cpu_threads_per_node']=='20'
    assert official['script_sha256']==d['script_sha256']
    assert (official['settings']['repeats'],official['settings']['iterations'],official['settings']['variants'])==(5,30,8)
    assert len(official['kernel'])==3 and len(official['correctness'])==6
    assert len(official['replay_validation'])==9
    assert max(r['same_graph_relative_l2'] for r in official['replay_validation'])<0.01
    assert max(r['relative_l2_vs_eager'] for r in official['replay_validation'])<0.05
    for row in official['kernel']:
        assert 'official_grouped' in row['times_us']
        for vals in row['times_us'].values():
            assert len(vals)==5 and all(math.isfinite(v) and v>0 for v in vals)
    assert max(r['metrics']['relative_l2'] for r in official['correctness'])<0.05
cpu_root=R/'cpu_schedule'
cpu_build=json.loads((cpu_root/'build_manifest.json').read_text())
cpu_complete=json.loads((cpu_root/'complete.json').read_text())
assert cpu_complete['status']=='passed' and len(cpu_complete['numerical_checks'])==6
assert cpu_complete['driver_sha256']==hashlib.sha256(Path(__file__).with_name('run_cpu_schedule_ablation.py').read_bytes()).hexdigest()
assert cpu_build['prepare_script_sha256']==hashlib.sha256(Path(__file__).with_name('prepare_cpu_schedule_ablation.py').read_bytes()).hexdigest()
assert cpu_build['installed_runtime_unchanged'] is True
cpu_binary=next(cpu_root.glob('nanovllm_ext*.so'))
assert hashlib.sha256(cpu_binary.read_bytes()).hexdigest()==cpu_build['isolated_binary_sha256']
for name,digest in cpu_build['controlled_source_sha256'].items():
    assert hashlib.sha256((cpu_root/'source'/name).read_bytes()).hexdigest()==digest
cpu_pids=[]
for t in range(3):
    paired=[];outputs={}
    for mode in ['decode','generic','installed']:
        p=cpu_root/f'trial{t}_{mode}'
        d=json.loads((p/'data.json').read_text())
        assert d['cpu_tp']==4 and d['workers_per_node']==20 and d['route_counts']==[1,2,4,8]
        assert (d['variants'],d['repeats'],d['iterations'])==(32,5,30)
        assert d['shape']=={'E':256,'H':3072,'I':1536,'topk':8,'batch':1}
        check_cpu_topology(d['cpu_topology'])
        assert d['script_sha256']==hashlib.sha256(Path(__file__).with_name('benchmark_cpu_schedule.py').read_bytes()).hexdigest()
        assert d['binary_sha256']==cpu_build['installed_binary_sha256' if mode=='installed' else 'isolated_binary_sha256']
        for v in d['times_us'].values():assert len(v)==5 and all(math.isfinite(z) and z>0 for z in v)
        paired.append(d['input_sha256']);cpu_pids.append(d['pid'])
        outputs[mode]=np.load(p/'outputs.npy')
        assert outputs[mode].shape==(128,1,3072) and np.isfinite(outputs[mode]).all()
    assert len(set(paired))==1
    ref=outputs['installed'].reshape(128,-1)
    for mode in ['decode','generic']:
        delta=(outputs[mode]-outputs['installed']).reshape(128,-1)
        assert np.max(np.linalg.norm(delta,axis=1)/np.maximum(np.linalg.norm(ref,axis=1),1e-12))<0.01
assert len(set(cpu_pids))==9
assert (R/'cpu_schedule.exit').read_text().strip()=='0'
for mode in ['full','cache']:
    d=json.loads((R/f'quality/{mode}/scores.json').read_text())
    assert d['count']==128 and len({r['id'] for r in d['predictions']})==128
    assert d['correct']==sum(r['correct'] for r in d['predictions'])
    assert all(math.isfinite(v) for r in d['choice_scores'] for v in r['token_logprobs'])
    assert all(r['answer_tokens']==len(r['token_logprobs']) for r in d['choice_scores'])
quality_protocol=json.loads((R/'quality/protocol.json').read_text())
assert quality_protocol['cpu_tp']==4 and quality_protocol['cpu_numa_nodes']==[0,1,2,3]
assert quality_protocol['integration_revision']==manifest['integration_revision']
assert quality_protocol['integration_manifest_sha256']==manifest['integration_manifest_sha256']
assert json.loads((R/'quality/validation.json').read_text())['status']=='passed'
assert quality_protocol['reference_npu_devices']==devices
for mode in ['full','cache']:
    env=json.loads((R/f'quality/{mode}/environment_overrides.json').read_text())
    assert env['ASCEND_RT_VISIBLE_DEVICES']==(','.join(map(str,devices)) if mode=='full' else '0')
    assert env['NANOVLLM_TP_SIZE']=='4' and env['NANOVLLM_TP_THREADS_PER_NODE']=='20'
    assert env['NPU_W4A16_SMALL_BS_THRESHOLD']=='8'
check_cpu_topology(json.loads((R/'quality/cache/cpu_topology.json').read_text()))
assert quality_protocol['script_sha256']==hashlib.sha256(Path(__file__).with_name('run_quality.py').read_bytes()).hexdigest()
assert quality_protocol['dataset_sha256']==hashlib.sha256(Path(__file__).with_name('arc_challenge_128.json').read_bytes()).hexdigest()
quality_rows=[json.loads((R/f'quality/{mode}/scores.json').read_text()) for mode in ['full','cache']]
assert [(r['id'],r['gold']) for r in quality_rows[0]['predictions']]==[(r['id'],r['gold']) for r in quality_rows[1]['predictions']]
input_audit=json.loads((R/'provenance/input_audit.json').read_text())
w=set(input_audit['warmup_actual_input_hashes'])
t=[set(s) for s in input_audit['test_actual_input_hashes']]
assert len(w)==16 and len(set.union(*t))==96 and not w&set.union(*t)
environment=json.loads((R/'provenance/environment.json').read_text())
assert environment['git_commit']==manifest['code_commit']
assert environment['integration_revision']==manifest['integration_revision']
snapshot=json.loads((R/'runtime_snapshot/manifest.json').read_text())
for original,row in snapshot.items():
    assert environment['files'][original]['sha256']==row['sha256']
    assert hashlib.sha256((R/'runtime_snapshot'/row['saved']).read_bytes()).hexdigest()==row['sha256']
assert manifest['script_sha256']==hashlib.sha256(Path(__file__).with_name('run_serving.py').read_bytes()).hexdigest()
checkpoint=json.loads((R/'provenance/checkpoint_weights.json').read_text())
assert len(checkpoint)>0 and all(v['bytes']>0 and len(v['sha256'])==64 for v in checkpoint.values())
for stage in ['correctness_initial','correctness_phase','ablation_qwen3_v3','ablation_minimax_v3','quality','quality_validation','official_qwen3','official_minimax','provenance']:
    assert (R/f'{stage}.exit').read_text().strip()=='0', stage
files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(R.rglob('*')) if p.is_file() and p.name not in {'audit.json','paper_summary.json'}}
report={'status':'passed','serving_completed_requests':total,'timed_output_tokens':total*128,
        'cpu_schedule_processes':9,'cpu_schedule_cells':36,
        'publication_scope':scope,'preserved_extra_unpaired_cells':extra_cells,
        'fully_resident_performance_included':False,
        'independent_server_starts':3,'unique_test_prompts':32,'disjoint_calibration_prompts':16,
        'microbenchmark_kernel_cells':6,'microbenchmark_schedule_cells':120,
        'official_baseline_cells':6,'actual_truncated_inputs_disjoint':True,
        'quality_subset_questions':128,'sha256':files}
(R/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='sha256'})
