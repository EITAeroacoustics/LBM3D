#ifndef LBM3D_PREPROCESS_EB_TRANSPORT_H_
#define LBM3D_PREPROCESS_EB_TRANSPORT_H_

#include <EbTransportData.H>

#include <AMReX_BaseFab.H>
#include <AMReX_EBData.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MFIter.H>
#include <AMReX_PODVector.H>
#include <AMReX_Orientation.H>

#include <array>

namespace lbm3d::preprocess {

using case_io::EbDirection;
using case_io::EbRoute;
using case_io::EbTransportCell;

// V24 alternates low/high within each axis. AMReX's integer orientation
// instead groups all low faces together. Never use that integer as a slot.
inline constexpr std::array<amrex::Orientation, 6> eb_faces{{
    {amrex::Direction::x, amrex::Orientation::low},
    {amrex::Direction::x, amrex::Orientation::high},
    {amrex::Direction::y, amrex::Orientation::low},
    {amrex::Direction::y, amrex::Orientation::high},
    {amrex::Direction::z, amrex::Orientation::low},
    {amrex::Direction::z, amrex::Orientation::high},
}};

// Both EB2 cells must admit the same link. Callers choose axial or diagonal
// neighbors and ensure both cells are in the flag array.
inline bool EbLinkConnected(amrex::Array4<amrex::EBCellFlag const> const& flags,
                            amrex::IntVect const& from,
                            amrex::IntVect const& to) {
  auto const step = to - from;
  return flags(from).isConnected(step) && flags(to).isConnected(step * (-1));
}

// Read-only EB2 cell fields shared by transport, connectivity and geometry.
// Centroids may be absent on a grid with no cut cells in its halo.
struct EbCellFields {
  amrex::Array4<amrex::EBCellFlag const> flags;
  amrex::Array4<double const> fraction, centroid;
};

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

  // Borrow the validated box in transport cells and the corresponding
  // EB2 subcell data. Both the view and its factory must remain alive.
  amrex::Box const& ValidBox() const noexcept { return m_valid; }
  int Subdivisions() const noexcept { return m_subdivisions; }
  EbCellFields const& Cells() const noexcept { return m_cells; }
  amrex::EBData const& Data() const noexcept { return m_data; }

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
  EbCellFields m_cells;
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
