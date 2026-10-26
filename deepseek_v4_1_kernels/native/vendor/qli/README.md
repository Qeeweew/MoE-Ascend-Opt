The six headers under this directory are byte-for-byte copies from
[vllm-ascend](https://github.com/vllm-project/vllm-ascend), commit
`2581a69bcc16ee6af56e72985a15799bb5f61808`. Their original per-file copyright
and CANN Open Software License Agreement Version 2.0 notices are retained.
`SOURCE.json` records paths and SHA256 hashes. The license text is copied from
Ascend's asc-devkit v9.1.0; the upstream repository's Apache-2.0 license is also
included because its root license differs from these files' explicit notices.

No kernel arithmetic changes have been made. The standalone `../../qli.asc`
imports the upstream tiling name and supplies EVENT_ID4/5 only to CANN's host
compilation shim. The device event IDs and arithmetic are unchanged. It also
intercepts the all-empty-K path: upstream ProcessInvalid() sizes TND output as
B*maxQ and leaves candidate output uninitialized. The standalone wrapper fills
exactly cu_q[B] rows of indices/candidates, avoiding an overflow for variable
query lengths. The branch reads device metadata so Graph0/nonzero transitions
remain correct. No vendor header needs a patch for this fix.

`../../qli_schedule.{h,cpp}` derives the upstream AICPU metadata scheduler into
a plain host C++ function. Changes are removal of framework contexts/attribute
parsing and the thin Tensor stub; Generate() supplies 910B/TND/paged-K/H32/D128,
causal mask, ratio1/2 and supportFd=false directly. The original scheduling
methods remain. No A5 kernel, general layout dispatcher or ACLNN registration
is copied. Provenance for the derived scheduler is in SOURCE.json.
