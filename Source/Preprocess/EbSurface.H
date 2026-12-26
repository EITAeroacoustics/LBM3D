#ifndef LBM3D_EB_SURFACE_H_
#define LBM3D_EB_SURFACE_H_

#include "CapacityLimits.H"
#include "EbGuards.H"
#include "StlSurface.H"
#include <BodyRegion.H>

#include <AMReX_EB2.H>
#include <AMReX_EB_STL_utils.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_BaseFab.H>
#include <AMReX_PODVector.H>
#include <AMReX_RealBox.H>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace lbm3d::preprocess {

// Coordinates are in units of the finest EB lattice, with global indices.
// Only node signs and edge intercepts are supplied to AMReX.
struct EbSpan {
  double lower;
  double upper;
};

struct EbSurface {
  using Key = std::array<int, 3>; // axis, cyclic transverse indices
  std::map<Key, std::vector<EbSpan>> lines;
  amrex::Box bounds;
  int subdivisions;
  std::uint64_t triangles = 0;
  // The line index uses closed integer coordinates. EB2 nodal boxes
  // include their high nodes even when the cache is clipped to bounds.
  struct NodeRange {
    amrex::Box inside;
    bool outside;
  };
  NodeRange ClipNodes(amrex::Box const& nodes) const {
    amrex::Box const coordinates(nodes.smallEnd(), nodes.bigEnd());
    return {coordinates & bounds, !bounds.contains(coordinates)};
  }

  int Sign(amrex::IntVect const& node) const;
  amrex::BaseFab<signed char> NodeSigns(amrex::Box const& domain) const;
  double Intercept(amrex::IntVect const& node, int axis) const;
};

// One cursor per traversal of an immutable surface. Adjacent AMReX cells
// in x share a line. The next query may also jump to another box or row.
class EbXLineCursor {
public:
  explicit EbXLineCursor(EbSurface const& surface) : surface_(surface) {}
  int XSign(amrex::IntVect const& node);

private:
  EbSurface const& surface_;
  EbSurface::Key line_{-1, 0, 0};
  std::span<EbSpan const> remaining_;
  int last_x_ = 0;
};

class EbSolidCenters {
public:
  EbSolidCenters(EbSurface const& surface, EbLevelScale scale)
      : cursor_(surface), scale_(scale) {}
  bool Contains(amrex::IntVect const& cell);
  std::optional<amrex::IntVect> FirstNonSolid(amrex::Box const& region);

private:
  EbXLineCursor cursor_;
  EbLevelScale scale_;
};

struct EbSurfaceInput {
  std::string path;
  std::optional<std::string> body;
  std::array<double, 3> translation{};
};

class RecordExchangeWorkspace;

// One slot per input during a single solid-coarsening operation. Never
// retain AMReX layout handles, lattice coordinates or rank routing here.
class EbValidationCache {
public:
  explicit EbValidationCache(std::size_t files) : files_(files) {}

  // Collective. Check the original binary STL vertices before translation.
  // A second visit consumes the snapshot, including on a collective miss.
  amrex::RealBox TranslateAndValidate(std::size_t slot,
                                      EbSurfaceInput const& input,
                                      StlShard& shard,
                                      RecordExchangeWorkspace& all_ranks);

private:
  using Vertices = std::array<std::uint32_t, 9>;
  struct Snapshot {
    EbSurfaceInput input;
    amrex::Long total = 0, first = 0;
    bool complete = false;
    amrex::RealBox bounds{};
    amrex::PODVector<Vertices> vertices;
  };
  std::vector<Snapshot> files_;
  // Cap the combined vertex payload across all bodies on this rank.
  std::size_t remaining_ = (8 * 1024 * 1024) / sizeof(Vertices);
};

// A single anonymous STL or an ordered assembly. Always read the file
// and rebuild intersections, guards and routing against the current mesh.
EbSurface PrepareEbSurface(std::span<EbSurfaceInput const> inputs,
                           std::optional<std::uint64_t> expected,
                           amrex::AmrMesh const& mesh, int subdivisions,
                           EbGuardFlags* guards,
                           std::vector<BodyRegion>& bodies,
                           EbValidationCache* reuse = nullptr);

// Geometry shop protocol names are defined by AMReX.
struct EbShop {
  using FunctionType = EbSurface;
  static constexpr int allregular = -1, mixedcells = 0, allcovered = 1;
  EbSurface const* surface;
  // The tile owns the sign storage through classification and EB2 construction.
  amrex::Array4<signed char const> signs{};
  int Sign(amrex::IntVect const& node) const;
  static constexpr bool isGPUable() { return false; }
  int getBoxType(amrex::Box const&, amrex::Geometry const&, amrex::RunOn,
                 amrex::Box const&) const;
  void fillFab(amrex::BaseFab<double>&, amrex::Geometry const&, amrex::RunOn,
               amrex::Box const&) const;
  void
  getIntercept(amrex::Array<amrex::Array4<double>, 3> const&,
               amrex::Array<amrex::Array4<amrex::EB2::Type_t const>, 3> const&,
               amrex::Array4<double const> const&, amrex::Geometry const&,
               amrex::RunOn, amrex::Box const&) const;
  static constexpr auto updateIntercept = &amrex::STLtools::updateIntercept;
};
} // namespace lbm3d::preprocess
#endif
