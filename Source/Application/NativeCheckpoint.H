#pragma once

#include <AMReX_Geometry.H>
#include <BlockArchive.H>

// Internal ordinary-AA checkpoint format. Geometry and odd slots belong to
// the solver. Only the storage component sees the packed integer FABs.
namespace lbm3d::native_aa {
using Word = std::uint64_t;
inline constexpr char Magic[] = "LBM3D_RESTART_IFAB_1";
inline constexpr Word HardLimit = Word(256) << 20;

Word BlockSize(amrex::Box const& box, amrex::Geometry const& geom, int step);
void Check(std::string const& path, amrex::BoxArray const& boxes,
           amrex::Geometry const& geom, int step, Word identity);
Word Write(std::string const& path, amrex::FabArrayBase const& state,
           amrex::Geometry const& geom, int step,
           case_io::BlockBytes const& bytes,
           case_io::StatePacking const& source);
void Read(std::string const& path, amrex::FabArrayBase const& state,
          amrex::Geometry const& geom, int step, Word identity,
          case_io::BlockBytes const& bytes, case_io::RecordView const& consume);
// On the I/O rank only. Complete is always the last entry published.
bool Publish(std::string const& path, std::string const& header,
             std::string const& marker);
} // namespace lbm3d::native_aa
