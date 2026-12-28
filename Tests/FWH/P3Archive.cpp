// Only the archive adapter needs MPI and HDF5. The frame producer below can
// also be compiled separately with just the public C++ data contract.
#include <SurfaceSeries.H>
#include <cassert>
#include <cstdio>
#include <stdexcept>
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
void Produce(bool owner, std::string_view mode) {
  std::string record;
  SamplingWindow window{1, 1, mode == "late" ? 1 : 2};
  auto save = [&](std::string text) { record = std::move(text); };
  auto path = mode == "lookup-error" ? "loop/pair" : "pair";
  auto receiver =
      MakeSeries(path, window, .25, {Tile("a"), Tile("b")}, 0, false, "", save);
  receiver->Prepare(false);
  Values value{1, 2, 3, 4, 0};
  std::vector<RowView> views;
  for (auto name : {"a", "b"})
    views.push_back({name, 0, owner ? 1u : 0u, owner ? &value : nullptr});
  receiver->Frame(1, .25, views);
  value[1] = 7;
  receiver->Flush(1, false);
  assert(!record.empty());
  if (mode == "restart" || mode == "restart-missing" || mode == "late") {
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
#include <AMReX_ParallelDescriptor.H>
#include <SurfaceCollectives.H>
#include <ParallelSeries.H>
#include <SurfaceRows.H>
#include <type_traits>
#if defined(__linux__)
#include <hdf5.h>
// Only the isolated CPU contract links this wrapper. Fail before the
// private child's schema exists, when cleanup must already own its inode.
namespace {
bool fail_stage = false;
}
extern "C" herr_t __real_H5Awrite(hid_t, hid_t, void const*);
extern "C" herr_t __wrap_H5Awrite(hid_t attr, hid_t type, void const* data) {
  if (fail_stage) {
    char path[256]{}, name[32]{};
    if (H5Fget_name(attr, path, sizeof(path)) > 0 &&
        std::string_view(path).find(".fwh-history-") !=
            std::string_view::npos &&
        H5Aget_name(attr, sizeof(name), name) > 0 &&
        std::string_view(name) == "exaflow_mpio") {
      std::fprintf(stderr, "P3_INJECT stage-attribute\n");
      std::fflush(stderr);
      return -1;
    }
  }
  return __real_H5Awrite(attr, type, data);
}
#endif

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv, false);
  using namespace lbm3d::series;
  namespace mpi = amrex::ParallelDescriptor;
  static_assert(!std::is_copy_constructible_v<File> &&
                !std::is_move_constructible_v<File>);
  assert(mpi::NProcs() == 2);
  // Empty, full and short batches share the same reduction as the writer.
  // Check the inactive tail as well as high bits and cross-lane carries.
  for (int n : {0, 1, 255, 256, 7}) {
    std::array<std::uint64_t, 256> words;
    for (int i = 0; i < 256; ++i)
      words[i] =
          mpi::MyProc() ? ~std::uint64_t(0) : std::uint64_t(1) << (i % 64);
    auto expected = words;
    for (int i = 0; i < n; ++i)
      expected[i] = ~(std::uint64_t(1) << (i % 64));
    ReduceSurfaceXor(std::span(words).first(n));
    assert(words == expected);
  }
  // Verify ragged and empty intervals against an independent running cursor.
  for (int ranks = 1; ranks <= 32; ++ranks) {
    for (int total = 0; total <= 127; ++total) {
      int cursor = 0;
      for (int r = 0; r < ranks; ++r) {
        auto const rows = SurfaceRows::ForRank(total, r, ranks);
        assert(rows.first == cursor && rows.Count() >= 0);
        for (; cursor < rows.end; ++cursor)
          assert(SurfaceRows::Owner(cursor, total, ranks) == r);
      }
      assert(cursor == total);
    }
  }
  static_assert(SurfaceRows::ForRank(INT_MAX, INT_MAX - 1, INT_MAX).end ==
                INT_MAX);
  static_assert(SurfaceRows::Owner(INT_MAX - 1, INT_MAX, INT_MAX) ==
                INT_MAX - 1);
  File f;
  f.Create("axis.h5");
  f.WriteAxis("/step", 0, std::int64_t(4));
  f.End();
  f.End();
  f.Append("axis.h5");
  f.WriteAxis("/step", 1, std::int64_t(8));
  f.End();
  f.Read("axis.h5", lbm3d::case_io::Driver::Mpio);
  std::int64_t step = 0;
  f.ReadAxisBlock("/step", 1, 1, &step);
  assert(step == 8);
  f.End();
  std::string_view mode = argc > 1 ? argv[1] : "";
#if defined(__linux__)
  if (mode == "restart-attribute") {
    fail_stage = true;
    mode = "restart";
  }
#endif
  if (mode == "invalid-driver")
    amrex::ParmParse("io").add("hdf5_driver", std::string("invalid"));
  try {
    Produce(mpi::MyProc() == 1, mode);
  } catch (std::invalid_argument const& error) {
    if (mode != "invalid-driver")
      throw;
    std::fprintf(stderr, "%s\n", error.what());
    amrex::Finalize();
    return 2;
  }
  amrex::Finalize();
  return 0;
}
#endif
