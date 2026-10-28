The six headers under this directory are byte-for-byte copies from
[vllm-ascend](https://github.com/vllm-project/vllm-ascend), commit
`2581a69bcc16ee6af56e72985a15799bb5f61808`. Their original per-file copyright
and CANN Open Software License Agreement Version 2.0 notices are retained.
`SOURCE.json` records paths and SHA256 hashes. The license text is copied from
Ascend's asc-devkit v9.1.0; the upstream repository's Apache-2.0 license is also
included because its root license differs from these files' explicit notices.

No kernel arithmetic changes have been made. The standalone `../../qli.asc`
imports the upstream tiling name and supplies EVENT_ID4/5 only to CANN's host
compilation shim. The device event IDs and arithmetic are unchanged.

The local `DirectQli` adapter sets protected query-tile ranges from blockIdx
and live device Cu/lengths/residuals before invoking the upstream Init with a
null metadata pointer. No CPU scheduling table is built or uploaded. 910B
keeps supportFd=false, so complete K reductions remain local to a Cube group.
Empty-K requests use the per-request clear path, which fills their actual TND
rows and candidate output; it avoids the all-empty B*maxQ fallback. No vendor
header is modified, and no A5 dispatcher or ACLNN registration is copied.
