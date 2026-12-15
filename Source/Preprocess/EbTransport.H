#ifndef LBM3D_PREPROCESS_EB_TRANSPORT_H_
#define LBM3D_PREPROCESS_EB_TRANSPORT_H_

#include <EbTransportData.H>

#include <AMReX_EBFabFactory.H>
#include <AMReX_MFIter.H>

#include <array>
#include <unordered_map>
#include <vector>

namespace lbm3d::preprocess {

using case_io::EbDirection;
using case_io::EbRoute;
using case_io::EbTransportCell;

#ifdef LBM_TRACE_WALL_EVENTS
// Test target only. Coordinates and volumes are in fine lattice units.
void TraceWallPath(int q, amrex::IntVect const& fine, amrex::IntVect const& end,
                   case_io::Point3 const& start, double volume, int hits,
                   std::array<int, 8> const& offsets);
#endif

// The EB2 grid has subdivisions cells along each transport cell axis.
// Requires full EB2 support with one transport cell of valid geometry ghosts.
// The caller owns the factory. Its grid indices and physical spacing define
// the fine-to-transport mapping. No STL or triangulation is involved.
class EbTransportView {
public:
  EbTransportView(amrex::EBFArrayBoxFactory const& factory,
                  amrex::MFIter const& tile, int subdivisions,
                  double length_unit = 1.);

  EbTransportCell Build(amrex::IntVect const& source,
                        case_io::WallSpin* spin = nullptr,
                        bool response = false) const;
#ifdef LBM_TRACE_WALL_EVENTS
  std::array<double, 8> TraceWeights(amrex::IntVect const& cell) const {
    return Weights(cell);
  }
#endif

private:
  std::array<double, 8> Weights(amrex::IntVect const& cell) const;
  amrex::Array4<amrex::EBCellFlag const> m_flags;
  amrex::Array4<double const> m_fraction;
  amrex::Array4<double const> m_centroid;
  amrex::Array4<double const> m_boundary_area;
  amrex::Box m_valid;
  amrex::Box m_halo;
  std::unordered_map<amrex::Long, std::array<double, 8>> m_cut_weights;
  case_io::Point3 m_width;
  int m_subdivisions;
};

// Check an independently accumulated source or target row.
void CheckEbRow(case_io::TransportMoment const& sum,
                case_io::TransportMoment const& fluid,
                case_io::Point3 const& cell_size, int contributions);

} // namespace lbm3d::preprocess
#endif
