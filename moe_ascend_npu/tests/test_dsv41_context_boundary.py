"""Real target metadata/QLI Graph across the user context's final page.

No model weights are loaded. Assign one physical NPU explicitly.
"""

import os
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from deepseek_v4_1_kernels.tests.references.qli import compare, oracle


def main():
    assert len(os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')) == 1
    os.environ['DSV41_ENABLE_CED'] = '0'
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    from moe_ascend_npu.patches.dsv41_attention import DSV41AttentionBackend
    from moe_ascend_npu.patches.dsv41_verify import _metadata, _metadata_in_graph

    context, extra, pages, rows = 256, 10, 5, 6
    table = torch.zeros((2, context+extra), dtype=torch.int32)
    logical = torch.arange(context+extra)
    physical = torch.tensor([1, 4, 2])[logical//128]*128+logical%128
    table[1] = physical
    pool = SimpleNamespace(
        num_req_slots=2, request_window=None,
        register_request_state_owner=lambda owner: None,
        translate_loc_from_full_to_swa=lambda value: value,
        full_to_swa_index_mapping=torch.arange(pages * 128, dtype=torch.int64, device='npu'),
        index_pools={r: SimpleNamespace(index_k_buffer=[torch.empty(
            (pages,128//r,128), dtype=torch.int8, device='npu')]) for r in (1,2)},
    )
    config = SimpleNamespace(index_source_layer_ids=[0,1], compress_ratios=[1,2],
                             candidate_source_layer_id=-1, num_attention_heads=64)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, context_len=context),
        server_args=SimpleNamespace(tp_size=1,attn_dp_size=1,
                                    max_running_requests=1,chunked_prefill_size=128),
        token_to_kv_pool=pool,req_to_token_pool=SimpleNamespace(req_to_token=table.npu()),
        device='npu:0')
    backend = DSV41AttentionBackend(runner)
    assert backend.max_seq == 384
    fb = SimpleNamespace(batch_size=1,input_ids=torch.ones(rows,dtype=torch.int64,device='cpu').npu(),
        spec_info=SimpleNamespace(draft_token_num=rows),
        req_pool_indices=torch.ones(1,dtype=torch.int64,device='cpu').npu(),
        positions=torch.arange(254,260,dtype=torch.int64,device='npu'),
        out_cache_loc=physical[254:260].long().npu())
    _metadata(backend,fb)
    meta = backend.forward_metadata
    generator = torch.Generator().manual_seed(612)
    inputs = {}
    for layer,r in enumerate((1,2)):
        inputs[layer] = (
            torch.randint(-100,101,(rows,32,128),generator=generator,dtype=torch.int8).npu(),
            torch.randint(-100,101,(pages,128//r,128),generator=generator,dtype=torch.int8).npu(),
            (torch.rand(rows,32,generator=generator)+.1).half().npu(),
            torch.full((rows,32),.01,dtype=torch.float16,device='npu'),
            torch.full((pages,128//r),.01,dtype=torch.float16,device='npu'))

    def run():
        _metadata_in_graph(backend,fb)
        return [meta.plans[layer].run(*inputs[layer])[0] for layer in (0,1)]

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()
    pointers = [meta.table.data_ptr(),meta.compressed_table.data_ptr()]
    for prefix in (254,252,255):
        fb.positions.copy_(torch.arange(prefix,prefix+rows))
        fb.out_cache_loc.copy_(physical[prefix:prefix+rows])
        _metadata(backend,fb)
        graph.replay()
        torch.npu.synchronize()
        assert pointers == [meta.table.data_ptr(),meta.compressed_table.data_ptr()]
        assert meta.lengths.item() == prefix+rows
        torch.testing.assert_close(meta.compressed_table.cpu(),torch.tensor([[1,4,2]],dtype=torch.int32))
        for layer,r in enumerate((1,2)):
            score,valid,_ = oracle(*(v.cpu() for v in inputs[layer]),
                meta.compressed_table.cpu(),[0,rows],[(prefix+rows)//r],
                [(prefix+rows)%r],r,'off')
            compare(outputs[layer],score,valid)
    print('PASS: context boundary, ratios 1/2, remapped final page, updated Graph metadata',flush=True)
    from moe_ascend_npu.patches.dsv41_draft import DSV41DraftBackend
    from deepseek_v4_1_kernels.tests.references.draft import oracle_attention, oracle_window

    cache_cpu = (torch.randn((pages,128,1,512),generator=generator)*.1).bfloat16()
    cache_npu = cache_cpu.npu()
    pool.get_swa_buffer = lambda layer: cache_npu
    draft = DSV41DraftBackend(runner)
    assert draft.max_seq == 384
    block = 5
    fb.input_ids = fb.input_ids[:block]
    fb.positions = fb.positions[:block]
    fb.out_cache_loc = fb.out_cache_loc[:block]
    fb.forward_mode = SimpleNamespace(is_idle=lambda:False)
    draft.init_forward_metadata_out_graph(fb)
    q = (torch.randn((block,64,512),generator=generator)*.1).bfloat16().npu()
    sinks = torch.zeros(64,dtype=torch.float32,device='npu')

    def draft_run():
        draft.init_forward_metadata_in_graph(fb)
        return draft.forward(q,None,None,SimpleNamespace(layer_id=0),fb,attn_sink=sinks)

    draft_stream = torch.npu.Stream()
    with torch.npu.stream(draft_stream):
        draft_run()
    draft_stream.synchronize()
    draft_graph = torch.npu.NPUGraph()
    with torch.npu.graph(draft_graph,stream=draft_stream):
        draft_out = draft_run()
    for prefix in (254,252,255):
        fb.positions.copy_(torch.arange(prefix,prefix+block))
        fb.out_cache_loc.copy_(physical[prefix:prefix+block])
        draft.init_forward_metadata_out_graph(fb)
        draft_graph.replay()
        torch.npu.synchronize()
        dm = draft.forward_metadata
        window,visible = oracle_window(cache_cpu,dm.table.cpu(),dm.cu.cpu(),dm.lengths.cpu(),256)
        expected = oracle_attention(q.cpu(),window,dm.cu.cpu(),visible,sinks.cpu())
        torch.testing.assert_close(draft_out.cpu().float(),expected.float(),rtol=.02,atol=.005)
    print('PASS: draft context boundary, final page, independent attention reference, Graph',flush=True)
    backend.runtime.close()


if __name__ == '__main__':
    main()
