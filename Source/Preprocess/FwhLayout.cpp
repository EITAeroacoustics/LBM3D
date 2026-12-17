#include "FwhLayout.H"
#include "DistributedRecords.H"
#include "FwhTopology.H"
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <bit>
#include <climits>
#include <unordered_map>

namespace lbm3d::preprocess::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace {
struct Claim {
  Id vertex, face;
  int block;
};
struct Address {
  Id vertex, row;
};
using Buffers = std::vector<std::vector<char>>;
void Extend(Selection& rows, Id start, Id count) {
  if (!count)
    return;
  if (!rows.empty() && rows.back().start + rows.back().count == start)
    rows.back().count += count;
  else
    rows.push_back({start, count});
}

// A lattice vertex can be shared only by the cells incident to its
// node or open edge. Decode the stable key instead of routing by FP bounds.
std::vector<int> Neighbors(Id id, InitialGrid const& grid, int l, int ratio) {
  auto const& domain = grid.Geom(l).Domain();

  int const axis = int(id % 4) - 1;
  auto lo = domain.smallEnd(), hi = lo;
  id /= 4;
  for (int d = 0; d < 3; ++d) {
    int const stride = domain.length(d) * ratio + 1;
    int const node = id % stride;
    id /= stride;
    hi[d] += node / ratio;
    lo[d] = hi[d] - (axis != d && node % ratio == 0);
  }
  std::vector<int> ranks;
  for (int k = l; k >= 0; --k)
    for (auto const& hit : grid.boxArray(k).intersections(
             amrex::coarsen(amrex::Box(lo, hi), 1 << (l - k)))) {
      auto rank = grid.DistributionMap(k)[hit.first];
      if (rank != mpi::MyProc() &&
          std::find(ranks.begin(), ranks.end(), rank) == ranks.end())
        ranks.push_back(rank);
    }
  return ranks;
}
// Only nonempty blocks participate in the directory. The owner has all
// three counts. Use one MPI item per AMReX box so displacements stay in
// box units even when the face and vertex row counts exceed INT_MAX.
using Counts = std::array<Id, 5>;
std::vector<Counts> Directory(std::vector<Counts> const& local) {
  std::vector<int> sizes(mpi::NProcs()), starts(mpi::NProcs());
  int const n = static_cast<int>(local.size());
  BL_MPI_REQUIRE(MPI_Allgather(&n, 1, MPI_INT, sizes.data(), 1, MPI_INT,
                               mpi::Communicator()));
  int total = 0;
  for (int rank = 0; rank < mpi::NProcs(); ++rank) {
    if (sizes[rank] > INT_MAX - total)
      amrex::Abort("FW-H block index overflow");
    starts[rank] = total;
    total += sizes[rank];
  }
  std::vector<Counts> global(total);
  MPI_Datatype record;
  static_assert(sizeof(Counts) == 5 * sizeof(Id));
  BL_MPI_REQUIRE(MPI_Type_contiguous(5, MPI_INT64_T, &record));
  BL_MPI_REQUIRE(MPI_Type_commit(&record));
  BL_MPI_REQUIRE(MPI_Allgatherv(local.data(), n, record, global.data(),
                                sizes.data(), starts.data(), record,
                                mpi::Communicator()));
  BL_MPI_REQUIRE(MPI_Type_free(&record));
  std::sort(global.begin(), global.end());
  return global;
}
std::uint64_t RowDigest(Surface const& s) {
  // Combine independently hashed oriented rings, never rank-local row numbers.
  std::uint64_t value = 0;
  for (auto const& face : s.facets) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto add = [&](std::uint64_t word) {
      hash = (hash ^ word) * 1099511628211ULL;
    };
    add(s.level);
    add(s.base);
    add(face.level);
    add(face.stencil.mixed);
    add(face.stencil.count);
    for (int k = 0; k < face.stencil.count; ++k) {
      auto const& src = face.stencil.sources[k];
      add(src.level);
      for (int d = 0; d < 3; ++d)
        add(src.cell[d]);
      add(std::bit_cast<std::uint64_t>(src.weight));
    }
    add(s.request.half_cell);
    add(static_cast<int>(s.request.shape));
    add(face.id);
    add(face.patch);
    add(std::bit_cast<std::uint64_t>(face.area));
    for (int d = 0; d < 3; ++d) {
      add(face.cell[d]);
      add(std::bit_cast<std::uint64_t>(face.centroid[d]));
    }
    for (std::size_t j = 0; j < face.count; ++j) {
      auto const& v = s.vertices[s.connectivity[face.first + j]];
      add(v.id);
      for (double x : v.position)
        add(std::bit_cast<std::uint64_t>(x));
    }
    value ^= hash;
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  return value;
}
} // namespace
Layout Order(Surface& s, InitialGrid const& grid) {
  Layout layout;
  std::vector<int> mapping;
  for (int k = 0; k <= s.level; ++k)
    for (int i = 0; i < grid.boxArray(k).size(); ++i)
      mapping.push_back(grid.DistributionMap(k)[i]);
  std::sort(s.facets.begin(), s.facets.end(), [](auto const& a, auto const& b) {
    return std::tie(a.block, a.id) < std::tie(b.block, b.id);
  });
  std::vector<Claim> claims(s.vertices.size(), {-1, INT64_MAX, -1});
  std::vector<Counts> counts;
  for (auto const& f : s.facets) {
    if (counts.empty() || counts.back()[0] != f.block)
      counts.push_back({f.block, 0, 0, 0});
    ++counts.back()[1];
    counts.back()[3] += f.count;
    counts.back()[4] += f.stencil.count;
    for (std::size_t j = 0; j < f.count; ++j) {
      auto const i = s.connectivity[f.first + j];
      if (f.id < claims[i].face)
        claims[i] = {s.vertices[i].id, f.id, f.block};
    }
  }
  Buffers outgoing(mpi::NProcs());
  std::unordered_map<Id, std::size_t> shared;
  if (mpi::NProcs() > 1) {
    for (std::size_t i = 0; i < claims.size(); ++i) {
      auto const& c = claims[i];
      for (int peer :
           Neighbors(c.vertex, grid, s.level, s.request.half_cell ? 2 : 1)) {
        shared.emplace(c.vertex, i);
        AppendRecord(outgoing[peer], c);
      }
    }
    auto const received = ExchangeByteChunks(std::move(outgoing));
    for (std::size_t pos = 0; pos < received.bytes.size();) {
      auto const claim =
          ReadRecord<Claim>(received.bytes, pos, received.bytes.size());
      auto it = shared.find(claim.vertex);
      if (it != shared.end() && claim.face < claims[it->second].face)
        claims[it->second] = claim;
    }
  }
  for (std::size_t i = 0; i < claims.size(); ++i) {
    auto const b = claims[i].block;
    if (mapping[b] == mpi::MyProc()) {
      layout.owned.push_back(i);
    }
  }
  std::sort(layout.owned.begin(), layout.owned.end(), [&](auto i, auto j) {
    auto const& a = claims[i];
    auto const& b = claims[j];
    return std::tie(a.block, a.vertex) < std::tie(b.block, b.vertex);
  });
  std::size_t cursor = 0;
  for (auto& count : counts) {
    while (cursor < layout.owned.size() &&
           claims[layout.owned[cursor]].block == count[0]) {
      ++count[2];
      ++cursor;
    }
  }
  layout.row.assign(claims.size(), -1);
  cursor = 0;
  for (auto const& [b, nf, nv, nc, ns] : Directory(counts)) {
    Id const f = layout.faces.back(), v = layout.vertices.back(),
             c = layout.references.back();
    layout.blocks.push_back(b);
    if (mapping[b] == mpi::MyProc()) {
      Extend(layout.support_rows, layout.supports.back(), ns);
      Extend(layout.face_rows, f, nf);
      Extend(layout.vertex_rows, v, nv);
      Extend(layout.reference_rows, c, nc);
      Extend(layout.mixed_rows, c + 2 * f, nc + 2 * nf);
      for (Id j = 0; j < nv; ++j)
        layout.row[layout.owned.at(cursor++)] = v + j;
    }
    layout.supports.push_back(layout.supports.back() + ns);
    layout.faces.push_back(f + nf);
    layout.vertices.push_back(v + nv);
    layout.references.push_back(c + nc);
  }
  if (mpi::NProcs() > 1) {
    Buffers addresses(mpi::NProcs());
    for (auto [id, i] : shared)
      if (layout.row[i] >= 0)
        for (int rank :
             Neighbors(id, grid, s.level, s.request.half_cell ? 2 : 1))
          AppendRecord(addresses[rank], Address{id, layout.row[i]});
    auto const received = ExchangeByteChunks(std::move(addresses));
    for (std::size_t pos = 0; pos < received.bytes.size();) {
      auto const address =
          ReadRecord<Address>(received.bytes, pos, received.bytes.size());
      auto it = shared.find(address.vertex);
      if (it != shared.end())
        layout.row[it->second] = address.row;
    }
  }
  CheckCollectively(s, std::find(layout.row.begin(), layout.row.end(), -1) !=
                               layout.row.end()
                           ? "unresolved shared vertex"
                           : "");
  layout.row_digest = RowDigest(s);
  return layout;
}
} // namespace lbm3d::preprocess::fwh
