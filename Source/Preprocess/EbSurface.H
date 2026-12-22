#ifndef LBM3D_EB_SURFACE_H_
#define LBM3D_EB_SURFACE_H_

#include "StlSurface.H"

#include <AMReX_EB2.H>
#include <AMReX_EB_STL_utils.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_BaseFab.H>

#include <map>
#include <optional>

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

// Facet IDs address the entire EB2 lattice, including unallocated regions.
int CheckedEbScale(amrex::Box const& domain, int levels_to_finest,
                   int subdivisions);

EbSurface PrepareEbSurface(std::string const& path,
                           std::optional<std::uint64_t> expected,
                           amrex::AmrMesh const& mesh, int subdivisions,
                           std::vector<int>* guards = nullptr,
                           std::array<double, 3> translation = {});

// Geometry shop protocol names are defined by AMReX.
struct EbShop {
  using FunctionType = EbSurface;
  static constexpr int allregular = -1, mixedcells = 0, allcovered = 1;
  EbSurface const* surface;
  // Optional read-only view, owned by the mixed tile during EB2 construction.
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
