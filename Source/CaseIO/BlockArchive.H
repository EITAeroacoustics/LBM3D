#ifndef LBM3D_BLOCK_ARCHIVE_H_
#define LBM3D_BLOCK_ARCHIVE_H_
#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>
#include <AMReX_FabArrayBase.H>
#include <cstdint>
#include <functional>
#include <string>
namespace lbm3d::case_io {
std::uint64_t Digest(char const* data, std::size_t size,
                     std::uint64_t seed = 14695981039346656037ULL);
// The format determines the dataset type. Offsets in Index always count bytes.
enum class StateStorage { Hdf5Float, Hdf5Double };
enum class StateDriver { Hdf5V1, Mpio, Subfiling };
StateDriver AutoCheckpointDriver();
void ValidateDriver(StateDriver driver);
// Collective metadata check. Payload digests remain the responsibility of
// the owning ranks during restoration.
void CheckStateArchive(StateStorage storage, StateDriver driver,
                       std::string const& path, std::uint64_t boxes,
                       std::uint64_t minimum_values);
using BlockBytes = std::function<std::uint64_t(int)>;
std::uint64_t WriteStateArchive(StateStorage storage, StateDriver driver,
                                std::string const& path,
                                amrex::FabArrayBase const& layout,
                                BlockBytes const& bytes,
                                std::function<std::string(int)> const& encode);
void ReadStateArchive(
    StateStorage storage, StateDriver driver, std::uint64_t identity,
    std::string const& path, amrex::FabArrayBase const& layout,
    BlockBytes const& bytes,
    std::function<void(int, std::string const&)> const& decode);
void WriteField(std::string const& path, amrex::MultiFab const& field);
void ReadField(std::string const& path, amrex::MultiFab& field);
void ReadArchive(std::string const& path,
                 amrex::DistributionMapping const& mapping,
                 std::function<void(int, std::string const&)> const& decode);
void WriteArchive(std::string const& path,
                  amrex::DistributionMapping const& mapping,
                  std::function<std::string(int)> const& encode,
                  unsigned threads = 1);
std::string ReadBlock(std::string const& path, int id,
                      std::uint64_t expected_bytes = 0);
} // namespace lbm3d::case_io
#endif
