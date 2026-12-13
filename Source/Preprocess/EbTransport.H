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

// The EB2 grid has subdivisions cells along each transport cell axis.
// Requires volume support with one transport cell of valid geometry ghosts.
// The caller owns the factory. Its grid indices and physical spacing define
// the fine-to-transport mapping. No STL or triangulation is involved.
class EbTransportView {
public:
  EbTransportView(amrex::EBFArrayBoxFactory const& factory,
                  amrex::MFIter const& tile, int subdivisions,
                  double length_unit = 1.);

  EbTransportCell Build(amrex::IntVect const& source) const;

private:
  std::array<double, 8> Weights(amrex::IntVect const& cell) const;
  amrex::Array4<amrex::EBCellFlag const> m_flags;
  amrex::Array4<double const> m_fraction;
  amrex::Array4<double const> m_centroid;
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
