"""Compact launch bounds preserve the full signed INT32 metadata domain."""

import subprocess
from pathlib import Path


def test_compact_metadata_bounds(tmp_path):
    native = Path(__file__).resolve().parents[2] / "native"
    source = tmp_path / "commit_dimensions.cpp"
    source.write_text(r"""
#include <engram_ops/layout.h>
#include <array>
#include <limits>
int main() {
    using namespace engram_ops;
    const auto i32 = int64_t(std::numeric_limits<int32_t>::max());
    const auto i64 = std::numeric_limits<int64_t>::max();
    const std::array<int64_t,7> extents{0,1,7,i32-1,i32,i32+1,i64};
    const std::array<int32_t,6> indices{INT32_MIN,-1,0,1,INT32_MAX-1,INT32_MAX};
    for (auto rows:extents) for(auto history_rows:extents) {
        auto p=commit_dimensions(rows,i64,history_rows,7);
        if(p.batch!=i64 || p.history_tokens!=7) return 1;
        for(auto end:indices) if((int64_t(end)>rows)!=(int64_t(end)>p.rows)) return 2;
        for(auto slot:indices) if((int64_t(slot)>=history_rows)!=(int64_t(slot)>=p.history_rows)) return 3;
        for(auto slot:indices) for(auto n:indices) for(auto begin:indices) for(auto end:indices) {
            const bool reference=!(slot<0 || int64_t(slot)>=history_rows || n<=0 ||
                int64_t(n)>int64_t(end)-begin || begin<0 || int64_t(end)>rows);
            if(reference!=valid_commit(slot,n,begin,end,p.rows,p.history_rows)) return 4;
        }
    }
}
""")
    executable = tmp_path / "commit_dimensions"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-I",
            str(native),
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
