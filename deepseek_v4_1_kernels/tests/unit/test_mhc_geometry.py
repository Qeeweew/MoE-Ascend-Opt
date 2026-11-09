"""Pure C++ host tiling across runtime dimensions and synthetic core grids."""

import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    native = Path(__file__).resolve().parents[2] / "native"
    directory = tmp_path_factory.mktemp("mhc_host_plan")
    source = directory / "probe.cpp"
    source.write_text(r"""
#include <mhc/params.h>
#include <cstdlib>
int main(int argc,char** argv) {
    using namespace mhc;
    auto rows=std::strtoull(argv[1],nullptr,10);
    unsigned b=std::strtoul(argv[2],nullptr,10),h=std::strtoul(argv[3],nullptr,10);
    unsigned aic=std::strtoul(argv[4],nullptr,10),aiv=std::strtoul(argv[5],nullptr,10);
    auto p=project_plan(rows,b,h,aic,aiv);
    if(!p.panel_k || p.panel_k%kPanelKAlignment) return 1;
    if(rows>kStatsRowCapacity && (!p.l1_tile_k || p.l1_tile_k%kMmadK)) return 1;
    if(p.padded_rows<rows || p.padded_rows%p.tile_rows || p.projection_columns!=b*(b+2)) return 2;
    if(rows<=kStatsRowCapacity) {
        if(SmallProjectionLayout(p.panel_k).bytes>arch2201::kUbBytes) return 3;
        if(SmallProjectionLayout(2*p.panel_k).bytes<=arch2201::kUbBytes) return 3;
    } else {
        if(ProjectionVectorLayout(p.tile_rows,p.panel_k,p.projection_stride).bytes>arch2201::kUbBytes) return 3;
        if(uint64_t(kSlots)*p.tile_rows*p.l1_tile_k*sizeof(float)+uint64_t(p.projection_stride)*p.panel_k*sizeof(float)>arch2201::kL1Bytes) return 4;
    }
    if(p.vector_groups>aiv || !p.vector_groups) return 5;
    if(rows>kStatsRowCapacity && (!p.cube_groups || p.cube_groups>aic || p.cube_groups!=p.splits*p.row_groups)) return 6;
    auto t=combine_tile(b,h);
    if(!t || CombineLayout(b,h,t).bytes>arch2201::kUbBytes) return 7;
    t=post_tile(rows?rows:1,b,h,aiv,true);
    if(!t || PostLayout(b,h,t).bytes>arch2201::kUbBytes) return 8;
}
""")
    executable = directory / "probe"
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
    return executable


@pytest.mark.parametrize("cores", [(1, 2), (7, 14), (12, 24), (20, 40)])
@pytest.mark.parametrize(
    "branches,width", [(1, 128), (3, 768), (4, 5120), (5, 768), (8, 8192)]
)
def test_resource_bounds_and_runtime_grid(probe, cores, branches, width):
    for rows in (0, 1, 6, 9, 33, 129, 257, 2048, 131073):
        subprocess.run(
            [str(probe), str(rows), str(branches), str(width), *map(str, cores)],
            check=True,
        )
