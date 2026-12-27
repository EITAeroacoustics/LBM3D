#include "NativeCheckpoint.H"
#include <ArchiveSync.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>
#include <CollectiveCallback.H>
#include <StagedTextFile.H>
#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <cstdio>
#include <OwnedBoxes.H>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <span>
#include <stdexcept>
#include <utility>
#include <fcntl.h>
#include <unistd.h>

namespace lbm3d::native_aa {
namespace {
namespace pd = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
using amrex::Long;
using amrex::Vector;
using case_io::StreamDigest;
using case_io::Sync;
using case_io::SyncTime;
static_assert(sizeof(Long) == sizeof(Word));

constexpr Word BatchLimit = 32ULL << 20;
constexpr Word WindowLimit = 128ULL << 20;
constexpr int MaxBoxes = 1024;

void Require(bool condition, std::string const& reason) {
  if (!condition)
    throw std::runtime_error("Native AA: " + reason);
}

// Interleave equal contiguous runs. The first remainder runs have one
// extra item, so the final partial row is a bijection too. No global ID
// table, no change in the solver's DistributionMapping.
int BlockId(int pos, int n, int width) {
  int lane = pos % width;
  return lane * (n / width) + std::min(lane, n % width) + pos / width;
}
int FileLimit() { return std::min(amrex::VisMF::GetNOutFiles(), 2); }

// A dry run and the actual allocation use the same capacity decisions.
// The owner map contains at most MaxBoxes entries, even on a large mesh.
enum class Cut { End, Owner, Window, Count, Large };
struct Span {
  int end, active = 0;
  Word bytes = 0, peak = 0;
  Cut cut = Cut::End;
  bool stream = false;
};

Span Walk(int first, amrex::BoxArray const& mesh, amrex::Geometry const& geom,
          int step, Word target, int width, int saved_end,
          amrex::FabArrayBase const* state, amrex::BoxList* flat) {
  Span span{first};
  std::map<int, Word> load;
  // V1 had deterministic limits. Continue to validate its exact cuts.
  int end = saved_end && target > BatchLimit ? saved_end : int(mesh.size());
  for (int i = first; i < end; ++i) {
    if (i - first == MaxBoxes) {
      span.cut = Cut::Count;
      break;
    }
    int id = BlockId(i, int(mesh.size()), width);
    Word bytes = BlockSize(mesh[id], geom, step);
    if (i != first && (bytes > BatchLimit || bytes > target - span.bytes)) {
      span.cut = bytes > BatchLimit ? Cut::Large : Cut::Window;
      break;
    }
    if (state) {
      int rank = state->DistributionMap()[id];
      auto& assigned = load[rank];
      if (i != first && assigned + bytes > BatchLimit) {
        if (!saved_end) {
          span.cut = Cut::Owner;
          break;
        }
        span.stream = true;
      }
      if (!assigned)
        ++span.active;
      assigned += bytes;
      span.peak = std::max(span.peak, assigned);
    }
    if (flat)
      flat->push_back(
          amrex::Box({0, id, 0}, {int(bytes / sizeof(int)) - 1, id, 0}));
    span.bytes += bytes;
    span.end = i + 1;
    if (span.end < end && (bytes > BatchLimit || span.bytes >= target)) {
      span.cut = bytes > BatchLimit ? Cut::Large : Cut::Window;
      break;
    }
  }
  Require(!saved_end || span.end == saved_end, "batch range exceeds capacity");
  return span;
}

struct Plan {
  int batches = 0, owner = 0, window = 0, count = 0, large = 0;
  Word active = 0, bytes = 0, peak = 0, data_files = 0;
  Word min_file = 0, max_file = 0, estimated = 0;
  Word singletons = 0, ordinary = 0;
  void Add(Span const& span) {
    ++batches;
    estimated += 1 + std::min(FileLimit(), span.active);
    if (span.peak > BatchLimit)
      ++singletons;
    else
      ordinary += span.bytes;
    active += span.active;
    bytes += span.bytes;
    peak = std::max(peak, span.peak);
    owner += span.cut == Cut::Owner;
    window += span.cut == Cut::Window;
    count += span.cut == Cut::Count;
    large += span.cut == Cut::Large;
  }
  void File(Word n) {
    min_file = data_files ? std::min(min_file, n) : n;
    max_file = std::max(max_file, n);
    ++data_files;
  }
  void Report(int step, Word limit, int width, Plan const& base,
              double planning) const {
    if (!batches)
      return;
    amrex::Print() << "LBM_NATIVE_PLAN step=" << step << " batches=" << batches
                   << " width=" << width << " baseline_batches="
                   << (base.batches ? base.batches : batches)
                   << " baseline_active_avg="
                   << (base.batches ? double(base.active) / base.batches
                                    : double(active) / batches)
                   << " baseline_owner_cuts="
                   << (base.batches ? base.owner : owner)
                   << " baseline_estimated_files="
                   << (base.batches ? base.estimated : estimated)
                   << " estimated_files=" << estimated
                   << " planning_s=" << planning
                   << " active_avg=" << double(active) / batches
                   << " active_fraction="
                   << double(active) / batches / pd::NProcs()
                   << " avg_active_bytes=" << double(bytes) / active
                   << " max_owner_bytes=" << peak << " payload_bytes=" << bytes
                   << " window_bytes=" << limit << " owner_cuts=" << owner
                   << " window_cuts=" << window << " count_cuts=" << count
                   << " large_cuts=" << large << " data_files=" << data_files
                   << " min_file_payload=" << min_file
                   << " max_file_payload=" << max_file << '\n';
  }
};

// Evaluate candidate orders on the I/O rank. Only the window and the chosen
// width are broadcast. In particular, never broadcast an array of box IDs.
int ChooseWidth(amrex::FabArrayBase const& state, amrex::Geometry const& geom,
                int step, Word& limit, Plan& original) {
  auto const& mesh = state.boxArray();
  if (pd::NProcs() == 1 || mesh.size() < 2)
    return 1;
  auto evaluate = [&](int width) {
    Plan result;
    for (int first = 0; first < mesh.size();) {
      auto span =
          Walk(first, mesh, geom, step, WindowLimit, width, 0, &state, nullptr);
      result.Add(span);
      first = span.end;
    }
    return result;
  };
  original = evaluate(1);
  if (original.bytes <= BatchLimit)
    return 1;
  limit = WindowLimit;
  // A batch cannot exceed the combined owner budgets. Large blocks are
  // always singletons. A mixture of small/large blocks may still benefit
  // from an interleave even without an owner cut.
  Word cap = std::min(WindowLimit, BatchLimit * pd::NProcs());
  Word lower = original.singletons + (original.ordinary + cap - 1) / cap;
  if (Word(original.batches) <= lower)
    return 1;
  int chosen = 1;
  Plan best = original;
  for (int w : {4, 8}) {
    if (w > mesh.size())
      continue;
    auto candidate = evaluate(w);
    if (candidate.batches < original.batches &&
        candidate.estimated <= original.estimated &&
        (candidate.batches < best.batches ||
         (candidate.batches == best.batches &&
          candidate.estimated < best.estimated))) {
      chosen = w;
      best = candidate;
    }
  }
  return chosen;
}

using Files = std::map<std::string, std::map<Long, int>>;

// All ranks see the complete mapping. Replay the saved ranges on restore.
struct Batch {
  int first, number;
  amrex::BoxArray boxes;
  Vector<Long> digests;
  Word header_digest = 0;
  Span span;
  Files files;

  Batch(int begin, int index, amrex::BoxArray const& mesh,
        amrex::Geometry const& geom, int step, Word target, int width,
        int saved_end, amrex::FabArrayBase const* state)
      : first(begin), number(index) {
    amrex::BoxList flat;
    span =
        Walk(first, mesh, geom, step, target, width, saved_end, state, &flat);
    boxes = amrex::BoxArray(flat);
    digests.resize(boxes.size(), 0);
  }
  int End() const { return first + int(boxes.size()); }
  int Id(int local) const { return boxes[local].smallEnd(1); }
  Word Bytes(int local) const {
    return Word(boxes[local].numPts()) * sizeof(int);
  }
  std::string Stem() const { return "Batch_" + std::to_string(number); }
};

// Metadata callbacks never contain collectives. The first failing rank
// supplies the error before the next AMReX file operation starts.
template <class F> void Local(char const* context, int step, F&& fn) {
  detail::CollectiveCallback(pd::Communicator(), context, step, fn);
}

void SizeLocal(amrex::FabArrayBase const& state, amrex::Geometry const& geom,
               int step, case_io::BlockBytes const& bytes) {
  Local("AA capacity", step, [&] {
    grid::ForEachOwnedBox(state, [&](int id) {
      auto size = BlockSize(state.boxArray()[id], geom, step);
      Require(size == bytes(id),
              "unsafe workspace for block " + std::to_string(id));
    });
  });
}

struct Counters {
  SyncTime data;
  double header_read = 0, header_parse = 0, header_sync = 0, payload_read = 0;
  double index_close = 0, index_sync = 0, index_read = 0, index_dir = 0;
  Plan plan;
  Word peak = 0;
  Word files = 0, bytes = 0, reread_bytes = 0;
  int streamed = 0, groups = 0;
  double transfer = 0, sync = 0, pack = 0, digest = 0, barrier = 0;
  double stream_vote = 0;
  double metadata = 0, file_sync = 0, verify = 0, manifest = 0, vote = 0;
  void Report(bool write, int step, int count) const {
    amrex::AllPrint() << "LBM_NATIVE_AA phase=" << (write ? "write" : "read")
                      << " step=" << step << " rank=" << pd::MyProc()
                      << " batches=" << count << " peak_payload_bytes=" << peak
                      << " transfer_s=" << transfer << " verify_sync_s=" << sync
                      << " streamed_batches=" << streamed
                      << " files_checked=" << files << " file_bytes=" << bytes
                      << " reread_bytes=" << reread_bytes << " pack_s=" << pack
                      << " digest_s=" << digest << " barrier_s=" << barrier
                      << " header_read_s=" << header_read
                      << " header_parse_s=" << header_parse
                      << " batch_header_sync_s=" << header_sync
                      << " data_open_s=" << data.open
                      << " data_sync_s=" << data.wait
                      << " data_max_s=" << data.longest
                      << " data_close_s=" << data.close
                      << " payload_read_s=" << payload_read
                      << " index_close_s=" << index_close
                      << " index_sync_s=" << index_sync
                      << " index_read_s=" << index_read
                      << " index_dir_s=" << index_dir << " meta_s=" << metadata
                      << " fsync_s=" << file_sync << " reread_s=" << verify
                      << " manifest_finish_s=" << manifest
                      << " stream_vote_s=" << stream_vote
                      << " sync_groups=" << groups << " file_vote_s=" << vote
                      << '\n';
  }
};

// VisMF's output-file setting is process global. Only the synchronous
// checkpoint writer may override it, and a smaller caller limit wins.
class OutputFiles {
  int const previous = amrex::VisMF::GetNOutFiles();

public:
  OutputFiles() { amrex::VisMF::SetNOutFiles(FileLimit()); }
  ~OutputFiles() { amrex::VisMF::SetNOutFiles(previous); }
  OutputFiles(OutputFiles const&) = delete;
  OutputFiles& operator=(OutputFiles const&) = delete;
};

// Exactly one owner supplies each digest, including during a remapped read.
// Check a full batch before releasing any of its borrowed slots to the solver.
void Transfer(Batch& batch, std::string const& path,
              amrex::FabArrayBase const& state, int step,
              case_io::StatePacking const* source,
              case_io::RecordView const& consume, Counters& stats) {
  Vector<int> owners;
  Local("AA partition", step, [&] {
    owners.reserve(batch.boxes.size());
    Word staged = 0;
    for (int i = 0; i < batch.boxes.size(); ++i) {
      int owner = state.DistributionMap()[batch.Id(i)];
      owners.push_back(owner);
      if (owner == pd::MyProc())
        staged += batch.Bytes(i);
    }
    Require(staged <= BatchLimit || batch.boxes.size() == 1,
            "local batch exceeds staging budget");
    stats.peak = std::max(stats.peak, staged);
  });
  amrex::iMultiFab slots;
  std::string file;
  Local("AA allocation", step, [&] {
    file = path + "/" + batch.Stem();
    slots.define(batch.boxes, amrex::DistributionMapping(owners), 1, 0,
                 amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    amrex::Gpu::streamSynchronize();
  });
  auto transfer = [&] {
    double start = amrex::second();
    try {
      if (source) {
        OutputFiles scope;
        amrex::Write(slots, file);
      } else
        amrex::Read(slots, file);
    } catch (...) {
      // A peer may still be in the AMReX file scheduler. A failure vote
      // would deadlock here. No completion marker has been published.
      std::fprintf(stderr, "Native AA transfer rank=%d file=%s\n", pd::MyProc(),
                   file.c_str());
      amrex::Abort("Native AA transfer failed");
    }
    auto fence = amrex::second();
    pd::Barrier();
    stats.barrier += amrex::second() - fence;
    stats.transfer += amrex::second() - start;
  };
  if (!source)
    transfer();
  Local(source ? "AA pack" : "AA checksum", step, [&] {
    grid::ForEachOwnedBox(slots, [&](int i) {
      auto& fab = slots[i];
      int id = batch.Id(i);
      Require(fab.box() == batch.boxes[i] && fab.nComp() == 1,
              "invalid FAB " + file);
      auto* data = reinterpret_cast<char*>(fab.dataPtr());
      auto n = batch.Bytes(i);
      if (source) {
        auto start = amrex::second();
        source->fill(id, {data, n});
        stats.pack += amrex::second() - start;
      }
      auto start = amrex::second();
      auto digest = std::bit_cast<Long>(case_io::Digest(data, n));
      stats.digest += amrex::second() - start;
      if (source)
        batch.digests[i] = digest;
      else
        Require(batch.digests[i] == digest,
                "payload checksum " + file + " block " + std::to_string(id));
    });
  });
  if (source) {
    pd::ReduceLongSum(batch.digests.data(), int(batch.digests.size()));
    transfer();
  } else {
    Local("AA restore", step, [&] {
      grid::ForEachOwnedBox(slots, [&](int i) {
        consume(batch.Id(i), {reinterpret_cast<char const*>(slots[i].dataPtr()),
                              batch.Bytes(i)});
      });
    });
  }
}

// Flush the two private files together so the filesystem can write their
// contents in the same transaction. Each still gets its own fsync. Finish
// rechecks the original descriptor and path before the exclusive link.
class PendingText {
  StagedTextFile staged;
  std::string target, part;

public:
  double prepare = 0, persist = 0, publish = 0;

  PendingText(std::string name, std::string const& text)
      : target(std::move(name)), part(target + ".tmp") {
    auto start = amrex::second();
    Require(staged.Create(part), "cannot create " + part);
    staged.Stream() << text;
    Require(staged.FlushAndCheck() > 0, "cannot stage " + part);
    prepare = amrex::second() - start;
  }
  void Commit() {
    persist = Sync(part);
    auto start = amrex::second();
    if (!staged.Finish(target))
      throw std::runtime_error("Native AA: cannot publish " + target);
    publish = amrex::second() - start;
  }
};

Word FileBytes(std::string const& name) {
  Require(fs::is_regular_file(fs::symlink_status(name)),
          "missing file " + name);
  return fs::file_size(name);
}

// Validate AMReX metadata before the native reader can resize a FAB.
// AMReX generates the expected boxes/IFAB descriptors and parses offsets.
Files Locations(Batch const& batch, std::string const& header) {
  std::ostringstream layout;
  layout << "amrex::FabArray<" << amrex::IArrayBox::getClassName()
         << "> v1.0\n1\n"
         << amrex::IntVect(0) << '\n';
  batch.boxes.writeOn(layout);
  layout << '\n';
  Require(header.starts_with(layout.view()),
          "invalid AMReX layout " + batch.Stem());
  std::istringstream input(header.substr(layout.view().size()));
  int count = 0;
  Require((input >> count) && count == batch.boxes.size(), "wrong FAB count");
  Files result;
  auto prefix = batch.Stem() + "_D_";
  for (int i = 0; i < count; ++i) {
    amrex::VisMF::FabOnDisk loc;
    Require(bool(input >> loc), "invalid AMReX file offset");
    auto const& name = loc.m_name;
    Require(name.starts_with(prefix) && name.size() > prefix.size() &&
                name.find_first_not_of("0123456789", prefix.size()) ==
                    std::string::npos &&
                loc.m_head >= 0 && result[name].emplace(loc.m_head, i).second,
            "invalid FAB file name or duplicate offset");
  }
  input >> std::ws;
  Require(input.eof(), "trailing AMReX header information");
  return result;
}

void VerifyFile(Batch const& batch, std::string const& name,
                std::map<Long, int> const& offsets, bool writing,
                Counters& stats) {
  Word size = FileBytes(name);
  ++stats.files;
  stats.bytes += size;
  if (writing) {
    auto start = amrex::second();
    Sync(name, false, &stats.data);
    stats.file_sync += amrex::second() - start;
  }
  std::ifstream input(name, std::ios::binary);
  Word cursor = 0;
  for (auto [offset, i] : offsets) {
    amrex::IArrayBox fab(batch.boxes[i], 1, false);
    std::ostringstream expected;
    amrex::IFABio::write_header(expected, fab, 1);
    std::string actual(expected.view().size(), '\0');
    // The write-side verification consumes every byte in physical order.
    // Only metadata-only inspections need to jump over a previous payload.
    Require(Word(offset) == cursor && (writing || input.seekg(offset)) &&
                input.read(actual.data(), actual.size()) &&
                actual == expected.view(),
            "invalid IFAB extent " + name);
    cursor += actual.size() + batch.Bytes(i);
    Require(cursor <= size, "truncated " + name);
    if (writing) {
      auto start = amrex::second();
      Require(StreamDigest(input, batch.Bytes(i), &stats.payload_read) ==
                  std::bit_cast<Word>(batch.digests[i]),
              "persisted block checksum " + name + " block " +
                  std::to_string(batch.Id(i)));
      stats.reread_bytes += batch.Bytes(i);
      stats.verify += amrex::second() - start;
    }
  }
  Require(cursor == size, "wrong length " + name);
}

// Only closed, immutable files enter this group. Transfer has released
// all pinned payloads; the two slots keep just shapes, offsets and digests.
constexpr int MaxGroup = 2;
using Group = std::span<std::optional<Batch>>;
void Inspect(std::string const& dir, Group group, int step, bool writing,
             Counters& stats) {
  auto start = amrex::second();
  ++stats.groups;
  // Exchange lengths and coordinate allocation once for the whole group.
  // Each header is bounded independently before any remote allocation.
  std::array<int, MaxGroup> lengths{};
  std::array<std::string, MaxGroup> headers;
  Local("AA metadata", step, [&] {
    if (!pd::IOProcessor())
      return;
    auto t = amrex::second();
    for (std::size_t i = 0; i < group.size(); ++i) {
      auto& batch = *group[i];
      auto name = dir + "/" + batch.Stem() + "_H";
      Word size = FileBytes(name);
      Require(size > 0 && size <= 512ULL * (1 + batch.boxes.size()),
              "invalid header length " + name);
      lengths[i] = int(size);
      auto& header = headers[i];
      header.resize(size);
      std::ifstream in(name, std::ios::binary);
      Require(bool(in.read(header.data(), size)), "cannot read " + name);
      auto digest = case_io::Digest(header.data(), size);
      if (writing)
        batch.header_digest = digest;
      else
        Require(digest == batch.header_digest, "header checksum " + name);
    }
    stats.header_read += amrex::second() - t;
  });
  pd::Bcast(lengths.data(), int(group.size()), pd::IOProcessorNumber());
  Local("AA index allocation", step, [&] {
    for (std::size_t i = 0; i < group.size(); ++i)
      headers[i].resize(lengths[i]);
  });
  for (std::size_t i = 0; i < group.size(); ++i)
    pd::Bcast(headers[i].data(), lengths[i], pd::IOProcessorNumber());
  Local("AA files", step, [&] {
    auto parsing = amrex::second();
    for (std::size_t i = 0; i < group.size(); ++i)
      group[i]->files = Locations(*group[i], headers[i]);
    stats.header_parse += amrex::second() - parsing;
    stats.metadata += amrex::second() - start;
    // All ranks derive the same schedule. The file name includes the
    // physical batch number, so equal weights have a unique tie break.
    struct Job {
      Batch const* batch;
      Files::value_type const* file;
      Word bytes;
    };
    Vector<Job> jobs;
    for (auto const& item : group) {
      for (auto const& file : item->files) {
        Word bytes = 0;
        for (auto const& x : file.second)
          bytes += item->Bytes(x.second);
        if (writing && pd::IOProcessor())
          stats.plan.File(bytes);
        jobs.push_back({&*item, &file, bytes});
      }
    }
    std::sort(jobs.begin(), jobs.end(), [](Job const& a, Job const& b) {
      return a.bytes == b.bytes ? a.file->first < b.file->first
                                : a.bytes > b.bytes;
    });
    int peers = std::min(4, pd::NProcs());
    std::array<Word, 4> work{};
    // In a tie start with a peer. The I/O rank has already read and
    // checked the headers. Reuse the same placement rule for both kinds
    // of file, without exchanging a second task list.
    if (writing)
      work[0] = 1;
    auto assigned = [&](Word bytes) {
      auto slot = std::min_element(work.begin(), work.begin() + peers);
      int k = int(slot - work.begin());
      *slot += bytes;
      int rank = pd::IOProcessorNumber();
      if (k != 0) {
        rank = int((Long(rank) + 1 +
                    (Long(stats.groups) + k - 2) % (pd::NProcs() - 1)) %
                   pd::NProcs());
      }
      return rank == pd::MyProc();
    };
    for (auto const& job : jobs)
      if (assigned(job.bytes))
        VerifyFile(*job.batch, dir + "/" + job.file->first, job.file->second,
                   writing, stats);
    // A slow header sync must not block the first data file on the same
    // rank. Both remain private until the enclosing failure vote succeeds.
    if (writing) {
      for (std::size_t i = 0; i < group.size(); ++i) {
        if (assigned(lengths[i])) {
          double t = Sync(dir + "/" + group[i]->Stem() + "_H");
          stats.file_sync += t;
          stats.header_sync += t;
        }
      }
    }
    start = amrex::second();
  });
  stats.vote += amrex::second() - start;
}

// amrex::Read requires the entire on-disk BoxArray. If an owner would
// exceed its budget after repartitioning, use AMReX's public single-FAB
// reader on the same validated file offsets. Never retain two payloads.
void StreamRead(Batch const& batch, std::string const& path,
                amrex::FabArrayBase const& state, int step,
                case_io::RecordView const& consume, Counters& stats) {
  ++stats.streamed;
  double finished = 0;
  Local("AA streamed restore", step, [&] {
    for (auto const& [file, offsets] : batch.files) {
      std::ifstream input;
      for (auto it = offsets.begin(); it != offsets.end(); ++it) {
        auto [offset, i] = *it;
        int id = batch.Id(i);
        if (state.DistributionMap()[id] != pd::MyProc())
          continue;
        auto start = amrex::second();
        if (!input.is_open())
          input.open(path + "/" + file, std::ios::binary);
        Require(bool(input.seekg(offset)), "seek " + file);
        auto bytes = batch.Bytes(i);
        stats.peak = std::max(stats.peak, bytes);
        amrex::IArrayBox fab(batch.boxes[i], 1, amrex::The_Pinned_Arena());
        amrex::Gpu::streamSynchronize();
        fab.readFrom(input);
        auto next = std::next(it);
        Require(input.good() && fab.box() == batch.boxes[i] &&
                    fab.nComp() == 1 && fab.arena()->isHostAccessible() &&
                    (next == offsets.end()
                         ? input.peek() == std::char_traits<char>::eof() &&
                               !input.bad()
                         : input.tellg() == std::streampos(next->first)),
                "invalid streamed FAB " + file);
        stats.transfer += amrex::second() - start;
        auto data = reinterpret_cast<char const*>(fab.dataPtr());
        start = amrex::second();
        Require(batch.digests[i] ==
                    std::bit_cast<Long>(case_io::Digest(data, bytes)),
                "payload checksum " + path + "/" + batch.Stem() + " block " +
                    std::to_string(id));
        stats.digest += amrex::second() - start;
        consume(id, {data, bytes});
      }
    }
    finished = amrex::second();
  });
  stats.stream_vote += amrex::second() - finished;
}

} // namespace

bool Publish(std::string const& path, std::string const& header,
             std::string const& marker) {
  auto start = amrex::second();
  auto parent = fs::path(path).parent_path();
  auto complete = path + "/Complete";
  PendingText h(path + "/Header", header);
  PendingText m(complete, marker);
  h.Commit();
  double header_dir = Sync(path, true);
  double parent_dir = Sync(parent.empty() ? "." : parent.string(), true);
  auto cut = amrex::second();
  m.Commit();
  double complete_dir;
  try {
    complete_dir = Sync(path, true);
  } catch (...) {
    // The exclusive link succeeded in this call. Never unlink a pre-existing
    // completion marker after a competing publisher wins.
    if (::unlink(complete.c_str()) != 0)
      std::fprintf(stderr,
                   "Failed to retract %s after directory sync failure; "
                   "publication uncertain\n",
                   complete.c_str());
    else
      Sync(path, true);
    throw;
  }
  // Attribute preparation to the corresponding file even though both
  // temporary files are now prepared before the first directory sync.
  double done = amrex::second();
  amrex::Print() << "LBM_NATIVE_PUBLISH path=" << path
                 << " header_s=" << cut - start - m.prepare
                 << " complete_s=" << done - cut + m.prepare
                 << " header_tmp_s=" << h.prepare
                 << " header_sync_s=" << h.persist
                 << " header_link_s=" << h.publish
                 << " header_dir_s=" << header_dir
                 << " parent_dir_s=" << parent_dir
                 << " complete_tmp_s=" << m.prepare
                 << " complete_sync_s=" << m.persist
                 << " complete_link_s=" << m.publish
                 << " complete_dir_s=" << complete_dir << '\n';
  return true;
}

namespace {
// Stream one bounded record group at a time. The identity in the parent
// Header binds the exact Manifest, including the AMReX header of every batch.
struct Index {
  std::string file;
  std::ifstream input;
  StagedTextFile output;
  Word digest = case_io::Digest("", 0);

  explicit Index(std::string const& path) : file(path + "/Manifest") {}

  void Append(std::string const& text) {
    output.Stream() << text;
    Require(output.Stream().good(), "cannot write " + file);
    digest = case_io::Digest(text.data(), text.size(), digest);
  }

  void Create(int step, int boxes, Word limit, int width) {
    Require(output.Create(file + ".tmp"), "cannot create " + file);
    // V3 ranges are physical ordinals. The signed width determines the
    // global identity of every ordinal independently of the reader layout.
    int version = width != 1 ? 3 : (limit > BatchLimit ? 2 : 1);
    Append("LBM3D_IFAB_INDEX_" + std::to_string(version) + " " +
           std::to_string(step) + " " + std::to_string(boxes) + " " +
           std::to_string(limit) +
           (width != 1 ? " " + std::to_string(width) : "") + "\n");
  }

  void Store(Batch const& batch) {
    std::ostringstream rows;
    rows << batch.number << ' ' << batch.first << ' ' << batch.End() << ' '
         << batch.header_digest << '\n';
    for (int i = 0; i < batch.boxes.size(); ++i)
      rows << batch.Id(i) << ' ' << batch.Bytes(i) << ' '
           << std::bit_cast<Word>(batch.digests[i]) << '\n';
    Append(rows.str());
  }

  void Finish(Counters& stats) {
    auto t = amrex::second();
    Require(output.Finish(file), "cannot close " + file);
    stats.index_close = amrex::second() - t;
    stats.index_sync = Sync(file);
    t = amrex::second();
    std::ifstream in(file, std::ios::binary);
    Require(StreamDigest(in, FileBytes(file)) == digest,
            "persisted index checksum " + file);
    stats.index_read = amrex::second() - t;
    stats.index_dir = Sync(fs::path(file).parent_path().string(), true);
  }

  Word Open(int step, int boxes, Word identity, int& width) {
    Word length = FileBytes(file);
    Require(length > 0 && length <= 128ULL * (Word(boxes) + 1),
            "invalid manifest length " + file);
    input.open(file, std::ios::binary);
    Require(StreamDigest(input, length) == identity,
            "manifest checksum " + file);
    input.seekg(0);
    input.width(32);
    std::string magic;
    int clock, count;
    Word target;
    Require((input >> magic >> clock >> count >> target) && clock == step &&
                count == boxes &&
                ((magic == "LBM3D_IFAB_INDEX_1" && target > 0 &&
                  target <= BatchLimit) ||
                 (magic == "LBM3D_IFAB_INDEX_2" && target > BatchLimit &&
                  target <= WindowLimit) ||
                 (magic == "LBM3D_IFAB_INDEX_3" && target == WindowLimit &&
                  (input >> width) && (width == 4 || width == 8) &&
                  width <= count)),
            "incompatible manifest " + file);
    return target;
  }

  int Range(int number, int first, int boxes) {
    int n, begin, end;
    Require((input >> n >> begin >> end) && n == number && begin == first &&
                end > first && end <= boxes && end - first <= MaxBoxes,
            "batch range " + file);
    return end;
  }
  void Load(Batch& batch) {
    Require(bool(input >> batch.header_digest), "batch digest " + file);
    for (int i = 0; i < batch.boxes.size(); ++i) {
      int id;
      Word bytes, value;
      Require((input >> id >> bytes >> value) && id == batch.Id(i) &&
                  bytes == batch.Bytes(i),
              "block identity " + file);
      batch.digests[i] = std::bit_cast<Long>(value);
    }
  }
};

// A check pass does not allocate a payload. Recheck the catalog at restore
// because preflight and actual loading may be separated by initialization.
Word Run(std::string const& path, amrex::BoxArray const& boxes,
         amrex::Geometry const& geom, int step, Word identity,
         amrex::FabArrayBase const* state = nullptr,
         case_io::StatePacking const* source = nullptr,
         case_io::RecordView const& consume = {}) {
  Index index(path);
  Word limit = BatchLimit;
  int width = 1;
  Plan original;
  double planning = 0;
  if (source) {
    Require(!source->persistence,
            "background native persistence not supported");
    Require(case_io::TryCreateArchiveDirectory(path), "cannot create " + path);
  }
  Local("AA manifest", step, [&] {
    if (!pd::IOProcessor())
      return;
    if (source) {
      double t = amrex::second();
      width = ChooseWidth(*state, geom, step, limit, original);
      planning = amrex::second() - t;
      index.Create(step, boxes.size(), limit, width);
    } else
      limit = index.Open(step, boxes.size(), identity, width);
  });
  pd::Bcast(&limit, 1, pd::IOProcessorNumber());

  if (limit > BatchLimit)
    pd::Bcast(&width, 1, pd::IOProcessorNumber());
  Counters stats;
  std::array<std::optional<Batch>, MaxGroup> queue;
  // A single writer can group closed files too. A read must consume
  // the current batch before the next one can borrow its staging space.
  int const depth = source ? MaxGroup : 1;
  int count = 0, pending = 0;
  for (int first = 0; first < boxes.size(); ++count) {
    int end = 0;
    if (!source) {
      Local("AA range", step, [&] {
        if (pd::IOProcessor())
          end = index.Range(count, first, boxes.size());
      });
      pd::Bcast(&end, 1, pd::IOProcessorNumber());
    }
    auto& item = queue[pending];
    Local("AA batch plan", step, [&] {
      item.emplace(first, count, boxes, geom, step, limit, width, end, state);
      if (!source && pd::IOProcessor())
        index.Load(*item);
    });
    auto& batch = *item;
    if (source && pd::IOProcessor())
      stats.plan.Add(batch.span);
    if (source)
      Transfer(batch, path, *state, step, source, {}, stats);
    else if (state)
      pd::Bcast(batch.digests.data(), int(batch.digests.size()),
                pd::IOProcessorNumber());
    first = batch.End();
    if (++pending < depth && first < boxes.size())
      continue;
    auto group = Group(queue).first(pending);
    auto start = amrex::second();
    Inspect(path, group, step, source != nullptr, stats);
    stats.sync += amrex::second() - start;
    if (source)
      Local("AA batch receipt", step, [&] {
        if (pd::IOProcessor())
          for (auto const& finished : group)
            index.Store(*finished);
      });
    else if (state && batch.span.stream)
      StreamRead(batch, path, *state, step, consume, stats);
    else if (state)
      Transfer(batch, path, *state, step, nullptr, consume, stats);
    for (auto& finished : group)
      finished.reset();
    pending = 0;
  }
  auto finish = amrex::second();
  Local("AA finalize", step, [&] {
    if (!pd::IOProcessor())
      return;
    if (source)
      index.Finish(stats);
    else {
      index.input >> std::ws;
      Require(index.input.eof(), "trailing data " + index.file);
    }
  });
  stats.manifest = amrex::second() - finish;
  if (source && pd::IOProcessor())
    stats.plan.Report(step, limit, width, original, planning);
  if (state)
    stats.Report(source != nullptr, step, count);
  // Only the I/O rank builds the signed parent header.
  return index.digest;
}
} // namespace

void Check(std::string const& path, amrex::BoxArray const& boxes,
           amrex::Geometry const& geom, int step, Word identity) {
  auto start = amrex::second();
  Run(path, boxes, geom, step, identity);
  amrex::Print() << "LBM_NATIVE_PREFLIGHT path=" << path
                 << " seconds=" << amrex::second() - start << '\n';
}

Word Write(std::string const& path, amrex::FabArrayBase const& state,
           amrex::Geometry const& geom, int step,
           case_io::BlockBytes const& bytes,
           case_io::StatePacking const& source) {
  SizeLocal(state, geom, step, bytes);
  return Run(path, state.boxArray(), geom, step, 0, &state, &source);
}
void Read(std::string const& path, amrex::FabArrayBase const& state,
          amrex::Geometry const& geom, int step, Word identity,
          case_io::BlockBytes const& bytes,
          case_io::RecordView const& consume) {
  SizeLocal(state, geom, step, bytes);
  Run(path, state.boxArray(), geom, step, identity, &state, nullptr, consume);
}
} // namespace lbm3d::native_aa
