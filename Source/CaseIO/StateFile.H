#ifndef LBM3D_STATE_FILE_H_
#define LBM3D_STATE_FILE_H_
#include "BlockArchive.H"
#include <mpi.h>

namespace lbm3d::case_io {
using StateTransfer = std::function<void(MPI_Offset, std::string&)>;
using StateOperation = std::function<void(MPI_Offset, StateTransfer const&)>;
std::string ReadLegacyBlock(std::string const&, int, std::uint64_t);
std::uint64_t
Hdf5Archive(StateStorage storage, StateDriver driver, std::string const& path,
            amrex::FabArrayBase const& layout, BlockBytes const& bytes,
            std::function<std::string(int)> const& encode,
            std::function<void(int, std::string const&)> const& decode,
            std::uint64_t identity);
void ReadHdf5V1(StateStorage storage, std::string const& path,
                StateOperation const& operation);
} // namespace lbm3d::case_io
#endif
