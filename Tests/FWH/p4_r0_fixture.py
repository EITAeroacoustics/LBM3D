"""Create an isolated manufactured-moment build. Never edit the production tree."""

from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[2]
INJECT = """
    // Test-only moments in finest-level cell units, upstream of the EB mask.
    const char* mode_text=std::getenv("FWH_R0_MODE");
    int mode=mode_text ? std::atoi(mode_text) : 0;
    if(mode && N==4 && !direct){
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
        const bool back=mode==1 ? i<128 : mode==2 ? i>=128 : false;
        output(i,j,k)=back?1.003:1.;
        output(i,j,k,1)=back?.03:0.;
        output(i,j,k,2)=0.;
        output(i,j,k,3)=0.;
        if(mode==4 && i==129 && j==128 && k==128)
          output(i,j,k)=std::numeric_limits<double>::quiet_NaN();
        if(mode==5 && i!=129)
          output(i,j,k)=std::numeric_limits<double>::quiet_NaN();
      });
    }
"""


# Manufactured smooth fields in physical coordinates, R4 isolated build only.
R4_INJECT = """
    if constexpr (N==4 && !direct) {
      double h=1.0/(1<<finest_level);
      bool curved=solver.Step()>(1<<finest_level);
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i,int j,int k) noexcept {
        double x=(i+.5)*h-16, y=(j+.5)*h-16, z=(k+.5)*h-16;
        double q=curved ? x*x+2*y*y+3*z*z : 0.;
        output(i,j,k)=1.+.003*(x-2*y+3*z+q);
        output(i,j,k,1)=.02+.002*(2*x+y-z+q);
        output(i,j,k,2)=-.01+.001*(x+2*y+z-2*q);
        output(i,j,k,3)=.005+.001*(x-y+2*z+3*q);
      });
    }
"""


def stage(path, r4=False):
    path = path.resolve()
    path.mkdir()
    for name in ("Tests", "Examples", "Benchmarks", "cmake", "Tools"):
        (path / name).symlink_to(ROOT / name, target_is_directory=True)
    shutil.copytree(ROOT / "Source", path / "Source")
    cmake = (ROOT / "CMakeLists.txt").read_text()
    target = "exaflow_p4_r4_test" if r4 else "exaflow_p4_r0_test"
    (path / "CMakeLists.txt").write_text(
        cmake + f"\nset_target_properties(exaflow PROPERTIES OUTPUT_NAME {target})\n"
    )
    file = path / "Source/Sampling/SurfelSampler.cpp"
    text = file.read_text()
    # Inject after computing physical moments and before invalidating EB slots.
    marker = "    auto const local = mfi.LocalIndex();\n    auto const start = work.starts[local];"
    if text.count(marker) != 1:
        raise RuntimeError("review moment injection point")
    file.write_text(
        "#include <cstdlib>\n"
        + text.replace(marker, (R4_INJECT if r4 else INJECT) + marker)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--r4", action="store_true")
    args = parser.parse_args()
    stage(args.directory, args.r4)
