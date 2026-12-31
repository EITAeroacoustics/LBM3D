// Serial adapter for historical layout studies. No solver or case entry point.
// stdin: operation, edge, level count, then counts and half-open boxes.
#include <RefinementBoxLimits.H>
#include "../Source/Input/MpiRuntime.H"
#include <AMReX_BoxList.H>
#include <AMReX_ParallelDescriptor.H>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace amrex;

BoxArray ReadBoxes(bool allow_negative) {
  int count;
  if (!(std::cin >> count) || count <= 0)
    throw std::invalid_argument("Expected a nonempty level");
  BoxList list;
  for (int i = 0; i < count; ++i) {
    IntVect lo, hi;
    for (int d = 0; d < 3; ++d)
      if (!(std::cin >> lo[d]) || (!allow_negative && lo[d] < 0))
        throw std::invalid_argument("Invalid lower coordinate");
    for (int d = 0; d < 3; ++d)
      if (!(std::cin >> hi[d]) || hi[d] <= lo[d] ||
          static_cast<long long>(hi[d]) - lo[d] >
              std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid upper coordinate");
    list.push_back(Box(lo, hi - 1));
  }
  return BoxArray(std::move(list));
}

void Check(std::vector<BoxArray> const& levels, int edge) {
  for (int i = 0; i < static_cast<int>(levels.size()); ++i) {
    auto const& boxes = levels[i];
    auto const name = "L" + std::to_string(i);
    if (!boxes.isDisjoint())
      throw std::invalid_argument(name + " boxes overlap");
    if (i > 0) {
      if (!boxes.coarsenable(2))
        throw std::invalid_argument(name + " box is not parent aligned");
      if (!lbm3d::grid::HasParentGuard(levels[i - 1], coarsen(boxes, 2)))
        throw std::invalid_argument(name +
                                    " lacks two parent cells around its boxes");
    }
  }
  if (!levels.back().coarsenable(edge))
    throw std::invalid_argument(
        "Finest box is not aligned to its audit block edge");
}

BoxList Difference(BoxArray const& requested, BoxArray const& existing) {
  BoxList pieces;
  for (int i = 0; i < requested.size(); ++i) {
    BoxList missing;
    existing.complementIn(missing, requested[i]);
    pieces.catenate(missing);
  }
  return pieces;
}

// The two shell studies cap a patch at eight sampling blocks per axis.
BoxList Compact(BoxList result, int limit) {
  while (result.simplify() > 0) {
  }
  result.maxSize(limit);
  return result;
}

BoxList Evaluate() {
  std::string op;
  int edge, count;
  if (!(std::cin >> op >> edge >> count) || edge < 1 || count < 1 || count > 17)
    throw std::invalid_argument("Invalid layout request");
  std::vector<BoxArray> levels;
  for (int i = 0; i < count; ++i)
    levels.push_back(ReadBoxes(op == "project"));
  std::string extra;
  if (std::cin >> extra)
    throw std::invalid_argument("Unexpected layout data");
  auto const& boxes = levels.front();
  if (op == "check") {
    Check(levels, edge);
    return {};
  }
  if (count == 1 && op == "tile") {
    BoxList result(boxes);
    result.maxSize(edge);
    return result;
  }
  if (count == 1 && op == "merge") {
    return Compact(BoxList(boxes), edge);
  }
  if (count == 1 && op == "cover") {
    // Snap the union to the common audit lattice before splitting. All
    // returned edges are exact multiples of the study's sampling width.
    BoxList projected(boxes);
    projected.coarsen(edge);
    // Use a common sampling lattice so source patch seams do not force
    // fragmentation when coalescing this fixed-resolution study.
    auto samples = removeOverlap(projected);
    samples.maxSize(1);
    auto result = Compact(std::move(samples), 8);
    result.refine(edge);
    return result;
  }
  if (count == 1 && op == "project")
    return BoxList(coarsen(boxes, edge));
  if (count == 2 && op == "extend") {
    auto missing = Difference(boxes, levels[1]);
    missing.maxSize(edge);
    return missing;
  }
  if (op == "guard" && (count == 1 || count == 2)) {
    if (!boxes.coarsenable(2))
      throw std::invalid_argument("Child box is not parent aligned");
    if (edge > std::numeric_limits<int>::max() / 4)
      throw std::invalid_argument("Guard exceeds index range");
    auto required = coarsen(boxes, 2);
    required.grow(edge);
    if (count == 1)
      return BoxList(required);
    // Preserve the existing parents and add only missing aligned 2^3 blocks.
    if (!levels[1].coarsenable(2))
      throw std::invalid_argument(
          "Guard extension needs aligned parent blocks");
    auto missing = Difference(required, levels[1]);
    if (missing.isEmpty())
      return {};
    missing.coarsen(2);
    auto result = Compact(removeOverlap(missing), 8);
    result.refine(2);
    return result;
  }
  throw std::invalid_argument(
      "Unknown layout operation or wrong number of levels");
}
} // namespace

int main(int argc, char** argv) {
  if (!lbm3d::input::CheckMpiRuntime())
    return 1;
  amrex::Initialize(argc, argv, false, MPI_COMM_WORLD, {}, std::cerr);
  int status = 0;
  try {
    if (amrex::ParallelDescriptor::NProcs() != 1)
      throw std::invalid_argument("Layout studies require one process");
    auto const result = Evaluate();
    std::cout << result.size() << "\n";
    for (auto const& box : result) {
      for (int d = 0; d < 3; ++d)
        std::cout << box.smallEnd(d) << ' ';
      for (int d = 0; d < 3; ++d)
        std::cout << static_cast<long long>(box.bigEnd(d)) + 1
                  << (d == 2 ? '\n' : ' ');
    }
  } catch (std::exception const& e) {
    std::cerr << "Layout error: " << e.what() << "\n";
    status = 1;
  }
  amrex::Finalize();
  return status;
}
