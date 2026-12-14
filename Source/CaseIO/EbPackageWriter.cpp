#include <AMReX_BLProfiler.H>
#include "EbPackageWriter.H"
#include "EbBlockCodec.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include "BlockArchive.H"
#include <sstream>

namespace lbm3d {
void WriteEbBlocks(std::string const& directory, int level, int subdivisions,
                   amrex::Geometry const& geometry,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   std::vector<case_io::EbBlock> const& plans) {
  BL_PROFILE("LBM.WriteEbBlocks");
  namespace mpi = amrex::ParallelDescriptor;
  int failed = 0;
  // Store rank-independent counts, including arrivals owned by a different box.
  amrex::Vector<amrex::Long> counts(2 * boxes.size(), 0);
  for (auto const& block : plans) {
    counts.at(2 * block.box_id) = block.sources.size();
    for (auto const& source : block.sources)
      for (auto const& direction : source.directions)
        for (auto const& route : direction.routes) {
          amrex::IntVect const iv(route.target);
          auto hits = boxes.intersections(amrex::Box(iv, iv));
          AMREX_ALWAYS_ASSERT(hits.size() == 1);
          ++counts[2 * hits.front().first + 1];
        }
  }
  mpi::ReduceLongSum(counts.data(), counts.size(), mpi::IOProcessorNumber());
  if (mpi::IOProcessor()) {
    std::ofstream out(directory + "/EbWork");
    for (int b = 0; b < boxes.size(); ++b)
      out << b << " " << counts[2 * b] << " " << counts[2 * b + 1] << "\n";
    out.close();
    failed = !out;
  }
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot write EB2 work counts.");
  std::vector<case_io::EbBlock const*> records(boxes.size());
  for (auto const& block : plans) {
    AMREX_ALWAYS_ASSERT(block.box_id >= 0 && block.box_id < boxes.size() &&
                        mapping[block.box_id] == mpi::MyProc() &&
                        !records[block.box_id]);
    records[block.box_id] = &block;
  }
  try {
    case_io::WriteArchive(directory + "/EB2", mapping, [&](int id) {
      if (!records[id])
        throw std::runtime_error("Missing EB2 block.");
      std::ostringstream stream;
      case_io::detail::EbBlockCodec codec(stream);
      codec.Transfer(*records[id], level, subdivisions, geometry, boxes);
      return std::move(stream).str();
    });
  } catch (std::exception const& error) {
    throw std::runtime_error(std::string("V23 EB2 write failed. ") +
                             error.what());
  }
}
} // namespace lbm3d
