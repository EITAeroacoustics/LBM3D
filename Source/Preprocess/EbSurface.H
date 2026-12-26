#ifndef LBM3D_EB_SURFACE_H_
#define LBM3D_EB_SURFACE_H_

#include "EbGuards.H"
#include "StlSurface.H"
#include <BodyRegion.H>

#include <AMReX_EB2.H>
#include <AMReX_EB_STL_utils.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_BaseFab.H>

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
  EbSolidCenters(EbSurface const& surface, int ratio)
      : cursor_(surface), ratio_(ratio) {}
  bool Contains(amrex::IntVect const& cell);
  std::optional<amrex::IntVect> FirstNonSolid(amrex::Box const& region);

private:
  EbXLineCursor cursor_;
  int ratio_;
};

// Facet IDs address the entire EB2 lattice, including unallocated regions.
int CheckedEbScale(amrex::Box const& domain, int levels_to_finest,
                   int subdivisions);

struct EbSurfaceInput {
  std::string path;
  std::optional<std::string> body;
  std::array<double, 3> translation{};
};

// A single anonymous STL or an ordered assembly. Only the input descriptors
// survive a layout change. Revalidate and route every file on each call.
EbSurface PrepareEbSurface(std::span<EbSurfaceInput const> inputs,
                           std::optional<std::uint64_t> expected,
                           amrex::AmrMesh const& mesh, int subdivisions,
                           EbGuardFlags* guards,
                           std::vector<BodyRegion>& bodies);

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
