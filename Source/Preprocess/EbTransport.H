#ifndef LBM3D_PREPROCESS_EB_TRANSPORT_H_
#define LBM3D_PREPROCESS_EB_TRANSPORT_H_

#include <EbTransportData.H>

#include <AMReX_BaseFab.H>
#include <AMReX_EBData.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MFIter.H>
#include <AMReX_PODVector.H>

#include <array>

namespace lbm3d::preprocess {

using case_io::EbDirection;
using case_io::EbRoute;
using case_io::EbTransportCell;

// Both EB2 cells must admit the same link. Callers choose axial or diagonal
// neighbors and ensure both cells are in the flag array.
inline bool EbLinkConnected(amrex::Array4<amrex::EBCellFlag const> const& flags,
                            amrex::IntVect const& from,
                            amrex::IntVect const& to) {
  auto const step = to - from;
  return flags(from).isConnected(step) && flags(to).isConnected(step * (-1));
}

// The EB2 grid has subdivisions cells along each transport cell axis.
// Flags, volume fractions and cut-cell centroids must cover one transport
// cell beyond the valid box. No boundary, face or edge ghosts are needed.
// The caller owns the factory. Its grid indices and physical spacing define
// the fine-to-transport mapping. No STL or triangulation is involved.
class EbTransportView {
public:
  EbTransportView(amrex::EBFArrayBoxFactory const& factory,
                  amrex::MFIter const& tile, int subdivisions,
                  double length_unit = 1.);

  // Borrow the same factory-backed tile for independent moment and
  // boundary assembly. The factory must outlive every use of the view.
  amrex::EBData Data() const noexcept { return m_data; }

  // Nonregular means at least one flag in the one-cell halo (including
  // the source) was already found to be nonregular on this same EB2 tile.
  enum class Halo { Unchecked, Nonregular };
  EbTransportCell Build(amrex::IntVect const& source,
                        Halo halo = Halo::Unchecked) const;

private:
  EbTransportCell Trace(amrex::IntVect const& source,
                        amrex::Box const& fine_box,
                        case_io::Point3 const& cell_size) const;
  std::array<double, 8> Weights(amrex::IntVect const& cell) const;
  amrex::EBData m_data;
  amrex::Box m_valid;
  // Only single-valued cells use the tile-local index, including ghosts.
  amrex::BaseFab<int> m_cut_index;
  amrex::PODVector<std::array<double, 8>> m_cut_weights;
  case_io::Point3 m_width;
  int m_subdivisions;
};

// Check an independently accumulated source or target row.
void CheckEbRow(case_io::TransportMoment const& sum,
                case_io::TransportMoment const& fluid,
                case_io::Point3 const& cell_size, int contributions);

} // namespace lbm3d::preprocess
#endif
