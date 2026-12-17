#ifndef LBM3D_FWH_SERIES_H_
#define LBM3D_FWH_SERIES_H_
#include "FwhSampling.H"
#include <AMReX_GpuContainers.H>
#include <hdf5.h>
namespace lbm3d::fwh {
using Count = std::int64_t;
struct Span {
  Count start, size, link_start, links;
};
struct IoStats {
  // Rows distinguish field, axis, and empty selections.
  Count modes[3][5]{};
  unsigned cause[3]{};
  double copy = 0, write = 0, prepare = 0, select = 0, store = 0;
  Count batches = 0;
};
struct Prefix {
  std::string run, layout, directory;
  std::string seal = "legacy";
  Count parts = 0, frames = 0, last = -1;
};
// Checkpoint metadata has no dependency on the current MPI row layout.
struct Authorization {
  Prefix parent;
  std::string names, geometry, previous;
  Count level, end, sequence, inherited;
  std::uint64_t history;
};
struct Series {
  Prefix parent;
  Count restart = -1, sequence = 0, begin = 0, inherited = 0;
  bool checkpointing = false;
  std::uint64_t history = 0, local_digest = 0;
  std::uint64_t seal = 0;
  std::vector<std::uint64_t> checksums;
  void Accumulate(Macro const* data, Count n, Count part, Count frame,
                  Count row);
  void BindGeometry();
  void CheckPrefix(int coarse_step) const;
  std::string name, run, geometry, layout, directory;
  int level = 0;
  double dt = 0;
  Clock clock{};
  std::vector<Span> spans;
  Count local = 0, peak = 0, rows = 0, width = 0, capacity = 0, batch = 0,
        limit = 0;
  bool auto_volume = false;
  Count resident = 0; // Maximum frames buffered before flush or seal.
  Count parts = 0, total = 0, last = -1;
  Count written = 0, buffered = 0, first = -1, round = 0;
  amrex::Gpu::PinnedVector<Macro> buffer;
  hid_t file = -1, samples = -1, transfer = -1;
  IoStats stats;
  Count frame_bytes = 0, planned = -1;
  std::function<void(Count)> before_open;
  std::string Path() const;
  void Geometry(Group const&, input::FwhOutput const&, double);
  void Receive(Group const&, LBM3D const&, Macro const*, std::size_t);
  void Write(Count frames, Count offset, Count count, bool extend);
  void Seal();
};
void RootAction(std::function<void()> const& action);
void Publish(std::string const& path);
} // namespace lbm3d::fwh
#endif
