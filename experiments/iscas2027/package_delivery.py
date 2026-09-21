#!/usr/bin/env python3
"""Package the existing paper and evidence; never starts experiments."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output'
def digest(data):return hashlib.sha256(data).hexdigest()
def main():
    members={}
    for folder in ('iscas-paper','docs','IEEEtran'):
        for p in sorted((ROOT/folder).rglob('*')):
            if not p.is_file():continue
            rel=p.relative_to(ROOT)
            if any(x.startswith('.') or x=='__pycache__' for x in rel.parts):continue
            if p.suffix=='.pyc' or p.name.endswith('.inspect.ndjson'):continue
            if rel.parts[:2]==('iscas-paper','build') and p.name not in ('main.pdf','main.bbl','main.log','main.blg'):continue
            members[str(rel)]=p.read_bytes()
    pdf='ISCAS2027_MoE_Decoding_Ascend_Kunpeng.pdf'
    members['论文PDF/'+pdf]=(OUT/'pdf'/pdf).read_bytes()
    for p in sorted((ROOT/'tmp/iscas_review').glob('final-*.png')):members['版面与格式检查/'+p.name]=p.read_bytes()
    for name in ('document-check.json','compile-final.log','authorinfo.html'):
        members['版面与格式检查/'+name]=(ROOT/'tmp/iscas_review'/name).read_bytes()
    members['原始材料/项目事实与数据.md']=(ROOT/'claude_ppt_workspace/项目事实与数据.md').read_bytes()
    original=Path('/Users/xix/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_bgqhq5wgjulm22_6d7c/temp/drag/Conference_LaTeX_template_10_17_19.pdf')
    if original.exists():members['原始材料/'+original.name]=original.read_bytes()
    members['README_总包说明.md']=('''# ISCAS 2027 论文与实验材料总包

最新更新：2026-09-20。论文保留原标题 Decoding-Aware CPU--NPU Cooperation for Low-Bit Mixture-of-Experts Inference，整体定位为面向解码的 CPU/NPU 协同设计；动态专家驻留与 Graph 兼容是核心创新。已补充 EMA-LFU 决策、备用槽准备、有序发布与安全复用，并重绘架构图。4 页正文 + 1 页参考文献，共 5 页、22 篇引用。

## 阅读顺序

1. `论文PDF/ISCAS2027_MoE_Decoding_Ascend_Kunpeng.pdf`：最新论文。
2. `docs/ISCAS逐项审稿记录.md`：最新逐项审核、已修问题和剩余证据缺口。
3. `docs/ISCAS缓存替换与Graph兼容修改.md`：创新定位和证据来源。
4. `docs/ISCAS论文复审与五页版修改.md`：此前复审及证据边界。
5. `iscas-paper/README.md`：编译、实验范围与版本说明。

## 内容

- `iscas-paper/`：LaTeX、矢量图及绘图源码、实验脚本、原始结果、历史诊断与冻结运行文件。
- `docs/`：论文分析和原有中期、结题、答辩材料。
- `IEEEtran/`：使用说明和原模板。
- `原始材料/`：项目事实记录和原始论文 PDF（本地可取得时收录）。
- `版面与格式检查/`：当前五页渲染、格式检查、编译日志和官方说明副本。
- `文件清单_SHA256.json`：包内每个材料的字节数和哈希（清单自身除外）。

## 编译

在 `iscas-paper/` 执行：

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

编译不需要服务器或模型。图表已生成；新架构图由 `experiments/draw_architecture.py` 生成 PDF、SVG、PNG。

## 实验范围

以 `iscas-paper/experiments/publication_scope.json`、`results/audit.json` 和 `results/paper_summary.json` 为准。主模型为 MiniMax-M2.5；Qwen 仅作第二种专家形状。有效 CPU 性能证据统一使用四 NUMA 节点、每节点 20 worker。

主服务为修正集成后的一个完整配对轮次，保留全部六个配置/并发单元。额外轮次、失败诊断、旧协议在归档中保留但不混入现稿。四 NPU 质量参考已完成；没有宣称未完成的四 NPU 全驻留性能对照。旧文档和脚本里的实验计划不代表已完成结果，也不是自动续跑要求。

本次没有追加性能实验。运行二进制与可用源码的差异及替换策略核对说明保留在 README 和 cache_policy_review 中。模型权重、ShareGPT 原文及服务器完整环境不在包内；本包不是容器镜像。排除了系统隐藏文件、Python 缓存与无用编译缓存。未执行投稿。
''').encode()
    manifest={'files':[dict(path=n,bytes=len(v),sha256=digest(v)) for n,v in sorted(members.items())]}
    members['文件清单_SHA256.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    big=OUT/'ISCAS2027_完整论文与实验材料.zip';temp=big.with_suffix('.tmp.zip');prefix=big.stem+'/'
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,v in sorted(members.items()):z.writestr(prefix+n,v)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for n,v in members.items():assert digest(z.read(prefix+n))==digest(v),n
    temp.replace(big)
    source_names=['main.tex','paper-body.tex','references.bib','results.tex','IEEEtran.cls','IEEEtran.bst','figures/architecture.pdf','figures/architecture.svg','figures/architecture.png','figures/ablation.pdf','build/main.bbl','experiments/draw_architecture.py','experiments/publication_scope.json','experiments/results/paper_summary.json','README.md']
    small=OUT/'ISCAS2027_LaTeX_Source.zip'
    with zipfile.ZipFile(small,'w',zipfile.ZIP_DEFLATED) as z:
        for n in source_names:z.write(ROOT/'iscas-paper'/n,'iscas-paper/'+n)
    with zipfile.ZipFile(small) as z:
        assert z.testzip() is None
        for n in source_names:assert z.read('iscas-paper/'+n)==(ROOT/'iscas-paper'/n).read_bytes()
    print(json.dumps({'big_zip':str(big),'bytes':big.stat().st_size,'files':len(members),'sha256':digest(big.read_bytes()),'source_zip':str(small),'all_members_verified':True},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
