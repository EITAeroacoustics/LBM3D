#pragma once
#include <ArchiveDriver.H>
#include <BlockArchive.H>
#include <LBM3D.H>
#include <cstdint>
#include <functional>
#include <future>
#include <optional>
#include <string>
#include <vector>
namespace lbm3d::checkpoint_blocks {
case_io::StateStorage Storage();
std::function<void()> Restore(std::uint64_t identity, DistributionFab& state,
                              std::string const& path,
                              amrex::Geometry const& geom, int step,
                              case_io::Driver driver,
                              std::optional<int> report_level = std::nullopt);
std::uint64_t Write(LBM3D const& level, std::string const& path,
                    amrex::Long& extra_bytes, std::vector<char>& buffer,
                    case_io::Driver driver,
                    std::optional<int> report_level = std::nullopt,
                    std::future<bool>* persistence = nullptr,
                    bool writeback = false);
} // namespace lbm3d::checkpoint_blocks
