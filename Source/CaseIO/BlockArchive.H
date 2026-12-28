#ifndef LBM3D_BLOCK_ARCHIVE_H_
#define LBM3D_BLOCK_ARCHIVE_H_
#include "ArchiveDriver.H"
#include <ArchiveCollectives.H>
#include "RecordView.H"
#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>
#include <AMReX_FabArrayBase.H>
#include <cstdint>
#include <functional>
#include <future>
#include <span>
#include <string>
#include <vector>
namespace lbm3d::case_io {
std::uint64_t Digest(char const* data, std::size_t size,
                     std::uint64_t seed = 14695981039346656037ULL);
// The format determines the dataset type. Offsets in Index always count bytes.
enum class StateStorage { Hdf5Float, Hdf5Double };
// Collective. Only the I/O rank creates the directory. An existing path
// is a failure on every rank, with error handling left to the caller.
[[nodiscard]] bool TryCreateArchiveDirectory(std::string const& path);
// Collective metadata check. Payload digests remain the responsibility of
// the owning ranks during restoration.
void CheckStateArchive(StateStorage storage, std::string const& path,
                       std::uint64_t boxes, std::uint64_t minimum_values,
                       Driver driver);
using BlockBytes = std::function<std::uint64_t(int)>;
std::uint64_t WriteStateArchive(StateStorage storage, std::string const& path,
                                amrex::FabArrayBase const& layout,
                                BlockBytes const& bytes,
                                std::function<std::string(int)> const& encode,
                                Driver driver);
// Writer owns scratch across sequential calls. Fill exactly one complete
// block in archive order. The borrowed range expires on return. Throw on
// failure; all ranks must finish the archive before publication.
struct StatePacking {
  HostBuffer<char>& scratch;
  std::function<void(int, std::span<char>)> fill;
  // Optional single closed archive. The caller must join and agree on
  // success across ranks before publishing any restart marker.
  std::future<bool>* persistence = nullptr;
};
std::uint64_t WritePackedState(StateStorage storage, std::string const& path,
                               amrex::FabArrayBase const& layout,
                               BlockBytes const& bytes,
                               StatePacking const& packing, Driver driver);
void ReadStateArchive(
    StateStorage storage, std::uint64_t identity, std::string const& path,
    amrex::FabArrayBase const& layout, BlockBytes const& bytes,
    std::function<void(int, std::string const&)> const& decode, Driver driver);
// Borrow each complete, checksum-verified AA block until consume returns.
// Copy only the portions needed after the synchronous callback.
void ReadStateViews(StateStorage storage, std::uint64_t identity,
                    std::string const& path, amrex::FabArrayBase const& layout,
                    BlockBytes const& bytes, RecordView const& consume,
                    Driver driver);
// Noncollective file-layout check for sealing a complete package on the I/O
// rank.
void CheckBlockArchive(std::string const& name, bool verify_marker = false);
// Borrow a host-accessible field with no ghost cells. Keep every FAB alive
// and immutable until this blocking call returns.
void WriteField(std::string const& path, amrex::MultiFab const& field);
void ReadField(std::string const& path, amrex::MultiFab& field);
void WriteArchive(std::string const& path, RecordLayout const& layout,
                  std::function<std::string(int)> const& encode,
                  unsigned threads = 1);
// V24 records use the same bounded scratch as AA writes. The size and fill
// callbacks run once per owned record. A record larger than the transfer
// window is filled once in separate contiguous storage and sent in slices.
// Publication is synchronous: packing.persistence must be null on every rank.
void WritePackedRecords(std::string const& path, RecordLayout const& layout,
                        BlockBytes const& bytes, StatePacking const& packing);
std::string ReadBlock(std::string const& path, int id,
                      std::uint64_t expected_bytes = 0);
} // namespace lbm3d::case_io
#endif
