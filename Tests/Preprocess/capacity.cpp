#include "CapacityLimits.H"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using amrex::Box;
using amrex::IntVect;
using namespace lbm3d::preprocess;

// Descriptors only. Even the rejected shapes must never reach BoxArray,
// AmrMesh, STL, MPI-IO or a field allocator.
Box Domain(int x, int y, int z) {
  return {IntVect(0), IntVect(x - 1, y - 1, z - 1)};
}

void Require(bool passed, char const* what) {
  if (!passed)
    throw std::runtime_error(what);
}

bool EbFits(Box const& domain, int finest, int subdivisions) {
  try {
    return CheckedEbScale(domain, finest, subdivisions) ==
           subdivisions * (1 << finest);
  } catch (std::invalid_argument const&) {
    return false;
  }
}
} // namespace

int main() {
  constexpr int last = std::numeric_limits<int>::max();
  auto const large = Domain(2500, 2000, 2000);
  Require(lbm3d::grid::CanRefine(large, 1) &&
              large.numPts() == 10'000'000'000LL &&
              MacroFieldFits(large.numPts()) &&
              large.numPts() * MacroCellBytes == 320'000'000'000ULL,
          "ten billion macro cells");
  int const edge = 1 << 21;
  Require(lbm3d::grid::CanRefine(Domain(edge, edge, edge - 1), 1) &&
              !lbm3d::grid::CanRefine(Domain(edge, edge, edge), 1),
          "full domain signed point count");
  Require(lbm3d::grid::CanRefine(large, 256) && EbFits(large, 7, 4) &&
              !EbFits(large, 8, 4) && !EbFits(Domain(2048, 2048, 2048), 8, 4),
          "sparse AMR level fits but EB2 subcell volume does not");
  constexpr int axis = (last - 64) / 4;
  Require(EbFits(Domain(axis, 8, 8), 1, 2) &&
              !EbFits(Domain(axis + 1, 8, 8), 1, 2) &&
              !EbFits(Domain(3, 3, 3), 17, 8) && !EbFits(large, 1, 3),
          "EB2 coordinate reserve, depth and subdivisions");
  IntVect const limit(32);
  Require(
      MinimumBoxesFit(large, limit) &&
          MinimumBoxesFit(Domain(32768, 32768, 65504), limit) &&
          !MinimumBoxesFit(Domain(32768, 32768, 65512), limit) &&
          MinimumBoxesFit(Domain(32768, 32768, 65536), IntVect(64, 32, 32)) &&
          MinimumBoxesFit(Domain(last - 7, 8, 8), limit),
      "per-axis tiling bound including partial blocks");
  auto const tagged = Domain(16384, 16384, 32768);
  Require(!MinimumBoxesFit(amrex::refine(tagged, 2), limit) &&
              UnionVolumeFits(amrex::Long(last) * 32768, limit) &&
              !UnionVolumeFits(amrex::Long(last) * 32768 + 1, limit),
          "tagged rectangle and disjoint union before clustering");
  constexpr auto max_cells = std::numeric_limits<MPI_Offset>::max() / 32;
  Require(MacroFieldFits(max_cells) && !MacroFieldFits(max_cells + 1) &&
              !MacroFieldFits(amrex::Long(1) << 59) && !MacroFieldFits(0),
          "per-file byte range before multiplication");
  std::cout << "CAPACITY_LIMITS_OK cells=" << large.numPts()
            << " macro_bytes=" << large.numPts() * MacroCellBytes << '\n';
}
