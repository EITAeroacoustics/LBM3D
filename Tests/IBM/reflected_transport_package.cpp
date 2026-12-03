#include "ReflectedTransportPackage.H"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using lbm3d::case_io::GradientStencilData;
using lbm3d::case_io::MergeTransportSourceFragments;
using lbm3d::case_io::ReadReflectedTransportBox;
using lbm3d::case_io::ReflectedRouteData;
using lbm3d::case_io::ReflectedSupportData;
using lbm3d::case_io::ReflectedTransportBoxData;
using lbm3d::case_io::TargetRowVolumeCloses;
using lbm3d::case_io::TransportSourceFragment;
using lbm3d::case_io::WriteReflectedTransportBox;

namespace {

std::string Contents(std::filesystem::path const& path) {
  std::ifstream input(path, std::ios::binary);
  assert(input);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

TransportSourceFragment FragmentA() {
  return {
      7,
      {0, 0, 0},
      1,
      {1, 0, 0},
      {1.0, {0.5, 0.5, 0.5}},
      {ReflectedRouteData{10, {0, 0, 0}, {0, 0, 0}, {0.2, {0.07, 0.08, 0.09}}}},
      {ReflectedSupportData{
          10, {0, 0, 0}, {0.01, 0.001, 0.002, 0.02, 0.003, 0.03}}}};
}

TransportSourceFragment FragmentB() {
  return {
      8,
      {0, 0, 0},
      1,
      {1, 0, 0},
      {1.0, {0.5, 0.5, 0.5}},
      {ReflectedRouteData{11, {1, 0, 0}, {0, 0, 0}, {0.15, {0.08, 0.07, 0.07}}},
       ReflectedRouteData{11, {1, 0, 0}, {1, 0, 0}, {0.1, {0.05, 0.04, 0.05}}}},
      {ReflectedSupportData{
          11, {1, 0, 0}, {0.015, 0.0015, 0.0025, 0.025, 0.0035, 0.035}}}};
}

TransportSourceFragment FragmentC() {
  return {
      8,
      {1, 0, 0},
      1,
      {2, 0, 0},
      {0.75, {0.375, 0.375, 0.375}},
      {ReflectedRouteData{
          12, {1, 0, 0}, {1, 0, 0}, {0.65, {0.325, 0.325, 0.325}}}},
      {ReflectedSupportData{12, {1, 0, 0}, {0.01, 0.0, 0.0, 0.01, 0.0, 0.01}}}};
}

GradientStencilData Gradient(int x) {
  return {{x, 0, 0},
          {-1.0, -1.0, -1.0},
          {{{x, 0, 1}, {0.0, 0.0, 1.0}},
           {{x + 1, 0, 0}, {1.0, 0.0, 0.0}},
           {{x, 1, 0}, {0.0, 1.0, 0.0}}}};
}

void CheckSplitAndRemap(std::filesystem::path const& directory) {
  TransportSourceFragment whole = FragmentA();
  TransportSourceFragment split = FragmentB();
  whole.reflected.insert(whole.reflected.end(), split.reflected.begin(),
                         split.reflected.end());
  whole.supports.insert(whole.supports.end(), split.supports.begin(),
                        split.supports.end());
  auto const unsplit = MergeTransportSourceFragments({whole}, {1.0, 1.0, 1.0});
  auto const pieces = MergeTransportSourceFragments({FragmentB(), FragmentA()},
                                                    {1.0, 1.0, 1.0});
  assert(unsplit.size() == 1 && pieces.size() == 1);
  assert(unsplit.front().hit.volume == pieces.front().hit.volume);
  assert(unsplit.front().hit.first_moment == pieces.front().hit.first_moment);
  assert(unsplit.front().hit_second_moment == pieces.front().hit_second_moment);
  assert(std::abs(unsplit.front().hit.volume - 0.45) < 1.0e-15);
  assert(unsplit.front().targets.size() == 3);
  assert(std::abs(unsplit.front().hit_second_moment[0] - 0.1171) < 1.0e-15);
  double outgoing = 0.0;
  for (auto const& target : unsplit.front().targets) {
    outgoing += target.moment.volume;
  }
  assert(std::abs(outgoing - unsplit.front().fluid.volume) < 1.0e-15);

  ReflectedTransportBoxData box{
      3, 7, {-1, -1, -1}, {0, 0, 0}, {1.0, 1.0, 1.0}, pieces, {Gradient(0)}};
  WriteReflectedTransportBox(directory.string(), box);
  auto const path = directory / "ReflectedTransport/Level_3/Box_7";
  std::string const initial_bytes = Contents(path);
  assert(initial_bytes.find("LBM3D_REFLECTED_TRANSPORT_V1 dimensionless 3 7") ==
         0);
  box.sources = unsplit;
  WriteReflectedTransportBox(directory.string(), box);
  assert(Contents(path) == initial_bytes);

  auto const other_source =
      MergeTransportSourceFragments({FragmentC()}, {1.0, 1.0, 1.0});
  ReflectedTransportBoxData other{3,
                                  8,
                                  {1, -1, -1},
                                  {1, 0, 0},
                                  {1.0, 1.0, 1.0},
                                  other_source,
                                  {Gradient(1)}};
  WriteReflectedTransportBox(directory.string(), other);
  ReflectedTransportBoxData empty{
      3, 9, {2, -1, -1}, {2, 0, 0}, {1.0, 1.0, 1.0}, {}, {}};
  WriteReflectedTransportBox(directory.string(), empty);
  auto const remapped_empty =
      ReadReflectedTransportBox(directory.string(), 3, 9);
  auto const remapped_other =
      ReadReflectedTransportBox(directory.string(), 3, 8);
  auto const remapped_source =
      ReadReflectedTransportBox(directory.string(), 3, 7);
  assert(remapped_empty.sources.empty() && remapped_empty.gradients.empty());
  assert(remapped_source.sources.size() == 1);
  assert(remapped_source.sources.front().targets.size() == 3);
  assert(remapped_source.gradients.front().neighbors.size() == 3);
  double target_volume = 0.0;
  for (auto const& source :
       {remapped_source.sources.front(), remapped_other.sources.front()}) {
    for (auto const& target : source.targets) {
      if (target.target_cell == lbm3d::case_io::CellIndex{1, 0, 0} &&
          target.outgoing_direction == 2) {
        target_volume += target.moment.volume;
      }
    }
  }
  assert(std::abs(target_volume - 0.75) < 1.0e-15);
  WriteReflectedTransportBox(directory.string(), remapped_source);
  assert(Contents(path) == initial_bytes);
}

void CheckInvalidFragmentAndHeader(std::filesystem::path const& directory) {
  assert(TargetRowVolumeCloses(1.0, 1.0));
  assert(TargetRowVolumeCloses(0.0, 0.0));
  assert(!TargetRowVolumeCloses(1.0e-30, 0.0));
  assert(!TargetRowVolumeCloses(1.0e-12 * (1.0 + 1.0e-8), 1.0e-12));

  TransportSourceFragment duplicate = FragmentA();
  bool rejected = false;
  try {
    MergeTransportSourceFragments({duplicate, duplicate}, {1.0, 1.0, 1.0});
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  assert(rejected);

  auto thin = FragmentA();
  thin.fluid.volume *= 1.0e-12;
  for (double& component : thin.fluid.first_moment) {
    component *= 1.0e-12;
  }
  thin.reflected.front().moment.volume *= 1.0e-12;
  for (double& component : thin.reflected.front().moment.first_moment) {
    component *= 1.0e-12;
  }
  for (double& component : thin.supports.front().central_second_moment) {
    component *= 1.0e-12;
  }
  auto thin_sources = MergeTransportSourceFragments({thin}, {1.0, 1.0, 1.0});
  for (auto& target : thin_sources.front().targets) {
    if (target.outgoing_direction == 1) {
      target.moment.volume += 1.0e-20;
    }
  }
  rejected = false;
  try {
    WriteReflectedTransportBox(directory.string(), {3,
                                                    10,
                                                    {-1, -1, -1},
                                                    {0, 0, 0},
                                                    {1.0, 1.0, 1.0},
                                                    thin_sources,
                                                    {Gradient(0)}});
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  assert(rejected);

  auto impossible = FragmentA();
  impossible.reflected.front().target_cell = {0, 1, 0};
  rejected = false;
  try {
    MergeTransportSourceFragments({impossible}, {1.0, 1.0, 1.0});
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  assert(rejected);

  auto const path = directory / "ReflectedTransport/Level_3/Box_7";
  std::ofstream output(path, std::ios::trunc);
  output << "broken\n";
  output.close();
  rejected = false;
  try {
    ReadReflectedTransportBox(directory.string(), 3, 7);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  assert(rejected);
}

} // namespace

int main() {
  auto const suffix =
      std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path const directory =
      std::filesystem::temp_directory_path() /
      ("lbm3d_reflected_transport_contract_" + std::to_string(suffix));
  CheckSplitAndRemap(directory);
  CheckInvalidFragmentAndHeader(directory);
  std::filesystem::remove_all(directory);
}
