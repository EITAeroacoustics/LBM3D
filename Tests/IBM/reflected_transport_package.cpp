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

using lbm3d::case_io::CellIndex;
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
  assert(TargetRowVolumeCloses(1.0, 1.0, 1.0));
  assert(TargetRowVolumeCloses(0.0, 0.0, 1.0));
  assert(!TargetRowVolumeCloses(1.0e-30, 0.0, 1.0));
  assert(!TargetRowVolumeCloses(1.0e-12 * (1.0 + 1.0e-8), 1.0e-12, 1.0e-12));
  assert(!TargetRowVolumeCloses(0.1 * (1.0 + 1.0e-8), 0.1, 1.0));
  assert(TargetRowVolumeCloses(1.4160090863746255e-8, 1.4160091101404025e-8,
                               0.015625));
  assert(!TargetRowVolumeCloses(1.0e-8 * (1.0 + 1.0e-6), 1.0e-8, 0.015625));
  assert(!TargetRowVolumeCloses(1.0e-12 * (1.0 + 2.0e-3), 1.0e-12, 1.0));
  double constexpr fine_cell_volume = 0.125 * 0.125 * 0.125;
  double constexpr thin_target = 4.8575949562554869e-13;
  assert(TargetRowVolumeCloses(thin_target + 5.1331704797618994e-17,
                               thin_target, fine_cell_volume));
  assert(TargetRowVolumeCloses(thin_target - 1.3720425489210194e-17,
                               thin_target, fine_cell_volume));
  assert(TargetRowVolumeCloses(thin_target * (1.0 + 9.0e-4), thin_target,
                               fine_cell_volume));
  assert(TargetRowVolumeCloses(thin_target * (1.0 - 9.0e-4), thin_target,
                               fine_cell_volume));
  assert(!TargetRowVolumeCloses(thin_target * (1.0 + 1.0e-3), thin_target,
                                fine_cell_volume));
  assert(!TargetRowVolumeCloses(thin_target * (1.0 - 1.0e-3), thin_target,
                                fine_cell_volume));
  assert(!TargetRowVolumeCloses(thin_target * 1.002, thin_target,
                                fine_cell_volume));
  assert(!TargetRowVolumeCloses(0.0, thin_target, fine_cell_volume));

  TransportSourceFragment duplicate = FragmentA();
  bool rejected = false;
  try {
    MergeTransportSourceFragments({duplicate, duplicate}, {1.0, 1.0, 1.0});
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  assert(rejected);

  auto rounded = FragmentC();
  rounded.fluid.volume *= 1.0e-12;
  for (double& component : rounded.fluid.first_moment) {
    component *= 1.0e-12;
  }
  rounded.reflected.front().moment.volume =
      rounded.fluid.volume * (1.0 + 1.126e-10);
  for (int d = 0; d < 3; ++d) {
    rounded.reflected.front().moment.first_moment[d] =
        rounded.fluid.first_moment[d] * (1.0 + 1.126e-10);
  }
  auto const merged_roundoff =
      MergeTransportSourceFragments({rounded}, {1.0, 1.0, 1.0});
  assert(merged_roundoff.size() == 1);
  assert(merged_roundoff.front().hit.volume == rounded.fluid.volume);
  assert(merged_roundoff.front().targets.size() == 1);
  assert(merged_roundoff.front().targets.front().moment.volume ==
         rounded.fluid.volume);

  auto positive_direct = FragmentC();
  double const direct_volume = 5.0e-10 * positive_direct.fluid.volume;
  positive_direct.reflected.front().moment.volume =
      positive_direct.fluid.volume - direct_volume;
  for (int d = 0; d < 3; ++d) {
    positive_direct.reflected.front().moment.first_moment[d] =
        0.5 * positive_direct.reflected.front().moment.volume;
  }
  auto const merged_positive =
      MergeTransportSourceFragments({positive_direct}, {1.0, 1.0, 1.0});
  assert(merged_positive.size() == 1);
  assert(merged_positive.front().targets.size() == 2);
  double reflected_volume = 0.0;
  double preserved_direct_volume = 0.0;
  for (auto const& target : merged_positive.front().targets) {
    if (target.outgoing_direction == 1) {
      preserved_direct_volume = target.moment.volume;
    } else if (target.outgoing_direction == 2) {
      reflected_volume = target.moment.volume;
    }
  }
  assert(preserved_direct_volume > 0.0);
  assert(preserved_direct_volume < 1.0e-9 * positive_direct.fluid.volume);
  assert(reflected_volume == positive_direct.reflected.front().moment.volume);
  assert(reflected_volume + preserved_direct_volume ==
         positive_direct.fluid.volume);
  assert(TargetRowVolumeCloses(reflected_volume + preserved_direct_volume,
                               positive_direct.fluid.volume, 1.0));
  assert(
      !TargetRowVolumeCloses(reflected_volume + 2.0 * preserved_direct_volume,
                             positive_direct.fluid.volume, 1.0));

  auto const zero_fluid_target = [](CellIndex const& target) {
    return target == CellIndex{2, 0, 0};
  };
  auto positive_roundoff = positive_direct;
  positive_roundoff.reflected.front().moment.volume =
      positive_roundoff.fluid.volume - 1.0e-13;
  for (int d = 0; d < 3; ++d) {
    positive_roundoff.reflected.front().moment.first_moment[d] =
        0.5 * positive_roundoff.reflected.front().moment.volume;
  }
  auto const merged_zero_target = MergeTransportSourceFragments(
      {positive_roundoff}, {1.0, 1.0, 1.0}, zero_fluid_target);
  assert(merged_zero_target.size() == 1);
  assert(merged_zero_target.front().targets.size() == 1);
  assert(merged_zero_target.front().targets.front().target_cell ==
         CellIndex({1, 0, 0}));
  assert(merged_zero_target.front().hit.volume ==
         positive_roundoff.fluid.volume);
  assert(merged_zero_target.front().targets.front().moment.volume ==
         positive_roundoff.fluid.volume);

  auto significant_direct = positive_roundoff;
  significant_direct.reflected.front().moment.volume =
      significant_direct.fluid.volume - 1.0e-12;
  for (int d = 0; d < 3; ++d) {
    significant_direct.reflected.front().moment.first_moment[d] =
        0.5 * significant_direct.reflected.front().moment.volume;
  }
  rejected = false;
  try {
    MergeTransportSourceFragments({significant_direct}, {1.0, 1.0, 1.0},
                                  zero_fluid_target);
  } catch (std::invalid_argument const& error) {
    rejected = std::string(error.what()).find("zero-fluid target") !=
               std::string::npos;
  }
  assert(rejected);

  rounded.reflected.front().moment.volume =
      rounded.fluid.volume * (1.0 + 1.0e-8);
  for (int d = 0; d < 3; ++d) {
    rounded.reflected.front().moment.first_moment[d] =
        rounded.fluid.first_moment[d] * (1.0 + 1.0e-8);
  }
  rejected = false;
  try {
    MergeTransportSourceFragments({rounded}, {1.0, 1.0, 1.0});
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
