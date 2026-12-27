#include "FieldArchive.H"
#include "ArchiveSync.H"
#include "CasePackagePrivate.H"
#include "MemoryInputBuffer.H"

#include <AMReX_FPC.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>

namespace lbm3d::case_io::detail {
namespace {
namespace pd = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
using amrex::Long;
using amrex::VisMF;
using Word = std::uint64_t;
static_assert(sizeof(amrex::Real) == 8 && sizeof(Long) == sizeof(Word));
constexpr char Magic[] = "LBM3D_VISMF_1";

void Require(bool ok, std::string const& path) {
  if (!ok)
    throw std::runtime_error("Invalid VisMF field: " + path);
}

// No AMReX collective inside the callback. All ranks agree before entering
// VisMF, reducing digests or exposing a finished archive to another phase.
template <class F> void Local(std::string const& path, F&& work) {
  std::string reason;
  try {
    work();
  } catch (std::exception const& e) {
    reason = *e.what() ? e.what() : "unknown error";
  } catch (...) {
    reason = "unknown error";
  }
  int failed = FirstFailure(!reason.empty());
  if (failed != pd::NProcs())
    throw std::runtime_error(path + " on rank " + std::to_string(failed) +
                             ": " + FailureMessage(failed, reason));
}

// Only FP64, valid cells, one FArrayBox at a time. AMReX stages an entire
// FAB for a device destination, so check the upper bound before any read.
struct Layout {
  amrex::BoxArray const& boxes;
  int components;
  Word total = 0, largest = 0;
  Word Bytes(int id) const {
    return Word(boxes[id].numPts()) * components * sizeof(amrex::Real);
  }
  Layout(amrex::BoxArray const& ba, int nc) : boxes(ba), components(nc) {
    Require(!boxes.empty() && boxes.size() <= std::numeric_limits<int>::max() &&
                (nc == 1 || nc == 4),
            "field dimensions");
    for (int i = 0; i < boxes.size(); ++i) {
      auto b = boxes[i];
      Word bytes = nc * sizeof(amrex::Real);
      for (int d = 0; d < 3; ++d) {
        auto len = Long(b.bigEnd(d)) - b.smallEnd(d) + 1;
        Require(len > 0 && Word(len) <= (256ULL << 20) / bytes,
                "field FAB exceeds capacity");
        bytes *= len;
      }
      Require(bytes <= Word(std::numeric_limits<Long>::max()) - total,
              "field length overflow");
      total += bytes;
      largest = std::max(largest, bytes);
    }
  }
};

// This is a synchronous operation. Disable rank-wide combining and
// redistribution, and restore every process-wide option before returning.
class FieldOptions {
  VisMF::Header::Version version = VisMF::GetHeaderVersion();
  int files = VisMF::GetNOutFiles();
  bool read = VisMF::GetUseSingleRead(), write = VisMF::GetUseSingleWrite();
  bool sync = VisMF::GetUseSynchronousReads();
  bool persistent = VisMF::GetUsePersistentIFStreams();

public:
  explicit FieldOptions(Word bytes) {
    VisMF::SetHeaderVersion(VisMF::Header::NoFabHeader_v1);
    VisMF::SetUseSingleRead(false);
    VisMF::SetUseSingleWrite(false);
    VisMF::SetUseSynchronousReads(false);
    VisMF::SetUsePersistentIFStreams(false);
    // Leave the caller's limit in force on large fields. Do not split
    // small fields into one file per participating rank.
    VisMF::SetNOutFiles(
        int(std::min<Word>(files, 1 + (bytes - 1) / (64ULL << 20))));
  }
  ~FieldOptions() {
    VisMF::SetNOutFiles(files);
    VisMF::SetUsePersistentIFStreams(persistent);
    VisMF::SetUseSynchronousReads(sync);
    VisMF::SetUseSingleWrite(write);
    VisMF::SetUseSingleRead(read);
    VisMF::SetHeaderVersion(version);
  }
  FieldOptions(FieldOptions const&) = delete;
  FieldOptions& operator=(FieldOptions const&) = delete;
};

Word FileSize(std::string const& file) {
  Require(fs::is_regular_file(fs::symlink_status(file)), file);
  return fs::file_size(file);
}

std::string Header(std::string const& path, Layout const& layout) {
  auto const name = path + "/Data_H";
  Word n = FileSize(name);
  Require(n > 0 && n <= 1024 + 256ULL * layout.boxes.size() &&
              n < Word(std::numeric_limits<int>::max()),
          name);
  std::string header(n, '\0');
  std::ifstream in(name, std::ios::binary);
  Require(in.read(header.data(), n) && in.peek() == EOF && !in.bad(), name);
  return header;
}

void BroadcastHeader(std::string const& path, std::string& header) {
  int length = int(header.size());
  pd::Bcast(&length, 1, pd::IOProcessorNumber());
  Local(path, [&] { header.resize(length); });
  pd::Bcast(header.data(), length, pd::IOProcessorNumber());
}

struct Piece {
  Long offset;
  int id;
};
using Files = std::map<std::string, amrex::Vector<Piece>>;

// Never let sizes from an untrusted header drive a BoxArray allocation.
// Compare AMReX's own serialization against the expected case geometry,
// then use its file locations, including nonconsecutive file numbers.
Files Locations(std::string const& path, Layout const& layout,
                std::string_view text, bool writing = false) {
  std::ostringstream prefix;
  prefix << int(VisMF::Header::NoFabHeader_v1) << '\n'
         << int(VisMF::NFiles) << '\n'
         << layout.components << "\n0\n";
  layout.boxes.writeOn(prefix);
  prefix << '\n' << layout.boxes.size() << '\n';
  Require(text.starts_with(prefix.view()), path + "/Data_H layout");
  MemoryInputBuffer buffer(text.substr(prefix.view().size()));
  std::istream in(&buffer);
  Files files;
  for (int i = 0; i < layout.boxes.size(); ++i) {
    VisMF::FabOnDisk fd;
    in >> fd;
    auto const& name = fd.m_name;
    Require(in && name.starts_with("Data_D_") && name.size() > 7 &&
                name.find_first_not_of("0123456789", 7) == std::string::npos &&
                fd.m_head >= 0,
            path + "/Data_H location");
    files[name].push_back({fd.m_head, i});
  }
  std::ostringstream suffix;
  suffix << "\n\n" << amrex::FPC::NativeRealDescriptor() << '\n';
  auto pos = in.tellg();
  Require(pos >= 0 && text.substr(prefix.view().size() + std::size_t(pos)) ==
                          suffix.view(),
          path + "/Data_H FP64 descriptor");
  for (auto& [name, parts] : files) {
    std::sort(parts.begin(), parts.end(),
              [](auto a, auto b) { return a.offset < b.offset; });
    Word end = 0;
    for (auto p : parts) {
      Require(Word(p.offset) == end, path + "/" + name + " invalid offset");
      end += layout.Bytes(p.id);
    }
    if (!writing)
      Require(FileSize(path + "/" + name) == end,
              path + "/" + name + " invalid size");
  }
  return files;
}

using Digests = amrex::Vector<Long>;
Word Checksum(amrex::FArrayBox const& fab, Word bytes) {
  auto const* ptr = reinterpret_cast<char const*>(fab.dataPtr());
  if (fab.arena()->isHostAccessible())
    return Digest(ptr, bytes);
  // No second device field or whole-level copy to verify device sponge data.
  std::array<char, 65536> part;
  Word value = Digest("", 0);
  while (bytes) {
    auto n = std::min<Word>(bytes, part.size());
    amrex::Gpu::dtoh_memcpy(part.data(), ptr, n);
    value = Digest(part.data(), n, value);
    ptr += n;
    bytes -= n;
  }
  return value;
}

// The case Manifest binds Identity. Identity in turn binds the precise
// VisMF header and the original, unmodified FP64 bytes of every global FAB.
template <typename Accept>
void ReadIdentity(std::string const& path, Layout const& l,
                  std::string const& header, Accept&& accept) {
  auto name = path + "/Identity";
  Require(FileSize(name) <= 256 + 80ULL * l.boxes.size(), name);
  std::ifstream in(name);
  std::string magic;
  int nc, n;
  Word total, hash;
  Require((in >> magic >> nc >> n >> total >> hash) && magic == Magic &&
              nc == l.components && n == l.boxes.size() && total == l.total &&
              hash == Digest(header.data(), header.size()),
          name);
  for (int i = 0; i < n; ++i) {
    int id;
    Word bytes, sum;
    Require((in >> id >> bytes >> sum) && id == i && bytes == l.Bytes(i), name);
    accept(i, std::bit_cast<Long>(sum));
  }
  in >> std::ws;
  Require(in.eof() && !in.bad(), name);
}

std::string CheckedHeader(std::string const& path, Layout const& layout,
                          Digests* sums = nullptr) {
  auto header = Header(path, layout);
  ReadIdentity(path, layout, header, [&](int id, Long sum) {
    if (sums)
      (*sums)[id] = sum;
  });
  Locations(path, layout, header);
  return header;
}

void Seal(std::string const& path, Layout const& l, std::string const& header,
          Digests const& sums) {
  Sync(path + "/Data_H");
  Require(Header(path, l) == header, path + "/Data_H changed");
  auto name = path + "/Identity";
  std::ofstream out(name);
  out << Magic << ' ' << l.components << ' ' << l.boxes.size() << ' ' << l.total
      << ' ' << Digest(header.data(), header.size()) << '\n';
  for (int i = 0; i < l.boxes.size(); ++i)
    out << i << ' ' << l.Bytes(i) << ' ' << std::bit_cast<Word>(sums[i])
        << '\n';
  out.close();
  Require(bool(out), name);
  Sync(name);
  ReadIdentity(path, l, header,
               [&](int id, Long sum) { Require(sums[id] == sum, name); });
  Sync(path, true);
}
} // namespace

void WritePackageField(std::string const& path, amrex::MultiFab const& field,
                       bool vismf) {
  if (!vismf) {
    WriteField(path, field);
    return;
  }
  auto const start = amrex::second();
  Layout const layout(field.boxArray(), field.nComp());
  Digests sums;
  Local(path, [&] {
    Require(field.nGrowVect() == amrex::IntVect(0) &&
                field.arena()->isHostAccessible() &&
                amrex::FArrayBox::getFormat() == amrex::FABio::FAB_NATIVE,
            path + " source");
    sums.resize(field.size(), 0);
    for (int id : field.IndexArray())
      sums[id] = std::bit_cast<Long>(Checksum(field[id], layout.Bytes(id)));
  });
  // Exactly one owner contributes the bits of each digest.
  pd::ReduceLongSum(sums.data(), int(sums.size()));
  Require(TryCreateArchiveDirectory(path), path);
  auto const transfer = amrex::second();
  try {
    FieldOptions options(layout.total);
    VisMF::Write(field, path + "/Data");
  } catch (...) {
    // A peer can still be in AMReX file scheduling. Do not attempt a vote.
    amrex::Abort("VisMF write failed on rank " + std::to_string(pd::MyProc()) +
                 " " + path);
  }
  pd::Barrier();
  auto const persisted = amrex::second();
  std::string header;
  Local(path, [&] {
    if (pd::IOProcessor())
      header = Header(path, layout);
  });
  BroadcastHeader(path, header);
  int count = 0;
  Local(path, [&] {
    auto files = Locations(path, layout, header, true);
    count = int(files.size());
    int owner = pd::IOProcessorNumber();
    for (auto const& [name, parts] : files) {
      // Start with a peer because the I/O rank also owns the metadata.
      owner = (owner + 1) % pd::NProcs();
      if (owner != pd::MyProc())
        continue;
      auto file = path + "/" + name;
      auto const last = parts.back();
      Require(FileSize(file) == Word(last.offset) + layout.Bytes(last.id),
              file + " invalid size");
      Sync(file);
      std::ifstream in(file, std::ios::binary);
      for (auto p : parts)
        Require(StreamDigest(in, layout.Bytes(p.id)) ==
                    std::bit_cast<Word>(sums[p.id]),
                file + " checksum block " + std::to_string(p.id));
      Require(in.peek() == EOF && !in.bad(), file);
    }
  });
  Local(path, [&] {
    if (pd::IOProcessor())
      Seal(path, layout, header, sums);
  });
  amrex::Print() << "LBM_CASE_VISMF write=" << path << " bytes=" << layout.total
                 << " max_block=" << layout.largest << " files=" << count
                 << " prepare_s=" << transfer - start
                 << " write_s=" << persisted - transfer
                 << " verify_sync_s=" << amrex::second() - persisted << '\n';
}

void CheckNativeFieldLayout(amrex::BoxArray const& boxes, int components) {
  (void)Layout(boxes, components);
}

void CheckNativeField(std::string const& path, int nc,
                      amrex::BoxArray const& boxes) {
  Require(!fs::exists(path + "/Blocks.h5"), path + " mixed archives");
  CheckedHeader(path, Layout(boxes, nc));
}

void ReadPackageField(std::string const& directory, std::string const& name,
                      amrex::MultiFab& field) {
  auto const path = directory + "/" + name;
  if (ReadCaseVersion(directory) == case_version_v24) {
    ReadField(path, field);
    return;
  }
  auto const start = amrex::second();
  Layout const layout(field.boxArray(), field.nComp());
  Digests sums;
  std::string header;
  Local(path, [&] {
    Require(field.nGrowVect() == amrex::IntVect(0), path);
    sums.resize(field.size());
    if (pd::IOProcessor())
      header = CheckedHeader(path, layout, &sums);
  });
  BroadcastHeader(path, header);
  pd::Bcast(sums.data(), int(sums.size()), pd::IOProcessorNumber());
  auto const transfer = amrex::second();
  try {
    FieldOptions options(layout.total);
    VisMF::Read(field, path + "/Data", header.c_str());
  } catch (...) {
    amrex::Abort("VisMF read failed on rank " + std::to_string(pd::MyProc()) +
                 " " + path);
  }
  auto const verify = amrex::second();
  Local(path, [&] {
    for (int id : field.IndexArray())
      Require(Checksum(field[id], layout.Bytes(id)) ==
                  std::bit_cast<Word>(sums[id]),
              path + " checksum block " + std::to_string(id));
  });
  amrex::Print() << "LBM_CASE_VISMF read=" << path << " bytes=" << layout.total
                 << " max_block=" << layout.largest
                 << " prepare_s=" << transfer - start
                 << " read_s=" << verify - transfer
                 << " verify_s=" << amrex::second() - verify << '\n';
}
} // namespace lbm3d::case_io::detail
