// Only the archive adapter needs MPI and HDF5. The frame producer below can
// also be compiled separately with just the public C++ data contract.
#include <SurfaceSeries.H>
#include <cassert>
#include <functional>
#include <string_view>

using namespace lbm3d::surface;

QuadSurface Tile(std::string name) {
  return {std::move(name),
          1,
          4,
          {0, 0, 0},
          {1, 1, 0},
          {1, 1, 1},
          [](std::int64_t i) {
            return Point{double(i == 1 || i == 2), double(i >= 2), 0};
          },
          [](std::int64_t i) {
            return Panel{i, {.5, .5, 0}, {0, 0, 1}, 1, {}, {0, 1, 2, 3}};
          }};
}
void Produce(bool owner, std::string_view mode,
             std::function<void()> const& switch_driver) {
  std::string record;
  SamplingWindow window{1, 1, mode == "late" ? 1 : 2};
  auto save = [&](std::string text) { record = std::move(text); };
  auto receiver = MakeSeries("pair", window, .25, {Tile("a"), Tile("b")}, 0,
                             false, "", save);
  receiver->Prepare(false);
  Values value{1, 2, 3, 4, 0};
  std::vector<RowView> views;
  for (auto name : {"a", "b"})
    views.push_back({name, 0, owner ? 1u : 0u, owner ? &value : nullptr});
  receiver->Frame(1, .25, views);
  value[1] = 7;
  receiver->Flush(1, false);
  assert(!record.empty());
  if (switch_driver || mode == "restart-missing" || mode == "late") {
    if (switch_driver)
      switch_driver();
    receiver = MakeSeries("child", window, .25, {Tile("a"), Tile("b")}, 1, true,
                          record, save);
    receiver->Prepare(false);
  }
  if (owner && (mode == "missing" || mode == "restart-missing"))
    views.pop_back();
  receiver->Frame(2, .5, views);
  receiver->Flush(2, true);
}
#ifndef FRAME_ONLY
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <mpi.h>
#include <ParallelSeries.H>
#include <type_traits>
int main(int argc, char** argv) {
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) !=
      MPI_SUCCESS)
    return 1;
  amrex::Initialize(argc, argv, false);
  using namespace lbm3d::series;
  static_assert(!std::is_copy_constructible_v<File> &&
                !std::is_move_constructible_v<File>);
  assert(mpi::NProcs() == 2);
  File f;
  f.Create("axis.h5");
  f.WriteAxis("/step", 0, std::int64_t(4));
  f.End();
  f.End();
  f.Append("axis.h5");
  f.WriteAxis("/step", 1, std::int64_t(8));
  f.End();
  f.Read("axis.h5", lbm3d::archive_io::Detect("axis.h5"));
  auto step = f.ReadAxis("/step", 1, std::int64_t(0));
  assert(step == 8);
  f.End();
  std::string_view mode = argc > 1 ? argv[1] : "";
  std::function<void()> change;
  if (mode == "restart" || mode == "from-subfiling" || mode == "to-subfiling") {
    auto select = [](bool split) {
      amrex::ParmParse("io").add("hdf5_driver",
                                 std::string(split ? "subfiling" : "mpio"));
    };
    select(mode == "from-subfiling");
    change = [=] { select(mode == "to-subfiling"); };
  }
  if (mode == "mixed-drivers")
    amrex::ParmParse("io").add(
        "hdf5_driver", std::string(mpi::MyProc() ? "subfiling" : "mpio"));
  Produce(mpi::MyProc() == 1, mode, change);
  amrex::Finalize();
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
#endif
