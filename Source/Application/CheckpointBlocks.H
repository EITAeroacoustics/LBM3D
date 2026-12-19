#pragma once
#include <OddBoundaryLinks.H>
#include <BlockArchive.H>
#include <LBM3D.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <cmath>
#include <cstring>

namespace lbm3d::checkpoint_blocks {
namespace {
// On odd completed steps an incoming population at a physical boundary
// may have no valid slot in its owning FAB. In particular x extrapolation
// precedes fine-to-coarse restriction. Replaying it with the restricted
// donor would change the trajectory. Preserve only these off-box links.
struct Segment {
  amrex::Box box;
  int component;
  amrex::Long offset;
};
// Archive sizing needs only the population count. Materialize segments
// solely when packing or restoring the payload, in the same traversal order.
amrex::Long BoundaryCount(amrex::Box const& box, amrex::Geometry const& geom,
                          int step, std::vector<Segment>* segments = nullptr) {
  amrex::Long count = 0;
  if (step % 2 != 0)
    detail::VisitOddBoundaryLinks(
        box, geom, [&](amrex::Box const& region, int slot) {
          if (segments)
            segments->push_back({region, slot, count});
          count += region.numPts();
        });
  return count;
}
struct BoundaryLinks {
  int id;
  std::vector<Segment> segments;
  amrex::Long count;
  std::string data;
  BoundaryLinks(int index, amrex::Box const& box, amrex::Geometry const& geom,
                int step)
      : id(index), count(BoundaryCount(box, geom, step, &segments)) {}
  void Apply(DistributionFab& state) const {
    amrex::Gpu::DeviceVector<Population> incoming(count);
    amrex::Gpu::htod_memcpy(incoming.data(), data.data(), data.size());
    for (auto const& segment : segments)
      state[id].copyFromMem<amrex::RunOn::Device>(
          segment.box, segment.component, 1, incoming.data() + segment.offset);
    amrex::Gpu::streamSynchronize();
  }
};
case_io::BlockBytes Sizes(DistributionFab const& state,
                          amrex::Geometry const& geom, int step) {
  return [&state, &geom, step](int id) {
    auto box = state.boxArray()[id];
    return (box.numPts() * d3q19::ndir + BoundaryCount(box, geom, step)) *
           sizeof(Population);
  };
}
void CheckRaw(std::string const& data) {
  for (std::size_t offset = 0; offset < data.size();
       offset += sizeof(Population)) {
    Population value;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    if (!std::isfinite(value))
      throw std::runtime_error("Nonfinite raw AA checkpoint slot");
  }
}
case_io::StateStorage Storage() {
  return sizeof(Population) == sizeof(float)
             ? case_io::StateStorage::Hdf5Float
             : case_io::StateStorage::Hdf5Double;
}
std::function<void()> Restore(case_io::StateDriver driver,
                              std::uint64_t identity, DistributionFab& state,
                              std::string const& path,
                              amrex::Geometry const& geom, int step) {
  BL_PROFILE("LBM.CheckpointRead");
  double start = amrex::second();
  std::vector<BoundaryLinks> pending;
  case_io::ReadStateArchive(
      Storage(), driver, identity, path, state, Sizes(state, geom, step),
      [&](int id, std::string const& data) {
        auto box = state.boxArray()[id];
        BoundaryLinks links(id, box, geom, step);
        auto count = box.numPts() * d3q19::ndir;
        CheckRaw(data);
        amrex::Gpu::DeviceVector<Population> packed(count);
        amrex::Gpu::htod_memcpy(packed.data(), data.data(),
                                count * sizeof(Population));
        state[id].copyFromMem<amrex::RunOn::Device>(box, 0, d3q19::ndir,
                                                    packed.data());
        amrex::Gpu::streamSynchronize();
        if (links.count) {
          links.data = data.substr(count * sizeof(Population));
          pending.push_back(std::move(links));
        }
      });
  amrex::Print() << "LBM_RESTART_LEVEL path=" << path
                 << " seconds=" << amrex::second() - start << '\n';
  return [&state, pending = std::move(pending)]() {
    for (auto const& links : pending)
      links.Apply(state);
  };
}
std::uint64_t Write(LBM3D const& level, case_io::StateDriver driver,
                    std::string const& path, amrex::Long& extra_bytes) {
  auto const& state = level.DistributionState();
  return case_io::WriteStateArchive(
      Storage(), driver, path, state,
      Sizes(state, level.DomainGeometry(), level.Step()), [&](int id) {
        auto box = state.boxArray()[id];
        BoundaryLinks links(id, box, level.DomainGeometry(), level.Step());
        auto count = box.numPts() * d3q19::ndir;
        amrex::Gpu::DeviceVector<Population> packed(count + links.count);
        state[id].copyToMem<amrex::RunOn::Device>(box, 0, d3q19::ndir,
                                                  packed.data());
        for (auto const& segment : links.segments)
          state[id].copyToMem<amrex::RunOn::Device>(
              segment.box, segment.component, 1,
              packed.data() + count + segment.offset);
        extra_bytes += links.count * sizeof(Population);
        std::string data(packed.size() * sizeof(Population), '\0');
        amrex::Gpu::dtoh_memcpy(data.data(), packed.data(), data.size());
        CheckRaw(data);
        return data;
      });
}
} // namespace
} // namespace lbm3d::checkpoint_blocks
