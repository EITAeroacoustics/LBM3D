#include "FwhTopology.H"
#include "DistributedRecords.H"

#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace lbm3d::preprocess::fwh {
namespace mpi = amrex::ParallelDescriptor;

// A local EB failure must be reported before anyone enters the next exchange.
void CheckCollectively(Surface const& surface, std::string const& error) {
  int source = error.empty() ? mpi::NProcs() : mpi::MyProc();
  mpi::ReduceIntMin(source);
  if (source == mpi::NProcs())
    return;
  int length = static_cast<int>(std::min<std::size_t>(4096, error.size()));
  mpi::Bcast(&length, 1, source);
  std::string message = error;
  message.resize(length);
  mpi::Bcast(message.data(), length, source);
  throw std::invalid_argument("FW-H surface=" + surface.request.name +
                              " level=" + std::to_string(surface.level) + " " +
                              message);
}

namespace {
using Edge = std::pair<Id, Id>;
using Buffers = std::vector<std::vector<char>>;

struct Border {
  Vertex from, to;
  Id component;
  int rank;
};

struct Link {
  Id local, remote;
  int rank;
};

template <typename Record, typename Visit>
void Exchange(Buffers&& outgoing, Visit visit) {
  auto const incoming = ExchangeByteChunks(std::move(outgoing));
  for (std::size_t cursor = 0; cursor < incoming.bytes.size();)
    visit(ReadRecord<Record>(incoming.bytes, cursor, incoming.bytes.size()));
}

// Adjacent local facets collapse to one component before MPI routing.
// The rendezvous rank sees only unpaired edges, never the whole mesh.
std::map<int, std::set<Edge>> Neighbors(Surface const& surface,
                                        std::map<Id, Id>& labels) {
  std::vector<std::size_t> parents(surface.facets.size());
  std::iota(parents.begin(), parents.end(), std::size_t{0});
  auto root = [&](std::size_t row) {
    while (parents[row] != row) {
      parents[row] = parents[parents[row]];
      row = parents[row];
    }
    return row;
  };
  struct Side {
    std::size_t row, from, to;
    bool paired = false;
  };
  std::map<Edge, Side> edges;
  std::string failure;
  for (std::size_t row = 0; row < surface.facets.size(); row++) {
    auto const& face = surface.facets[row];
    for (std::size_t i = 0; i < face.count; i++) {
      auto from = surface.connectivity[face.first + i];
      auto to = surface.connectivity[face.first + (i + 1) % face.count];
      auto const key =
          std::minmax(surface.vertices[from].id, surface.vertices[to].id);
      auto [entry, inserted] = edges.try_emplace(key, Side{row, from, to});
      if (inserted)
        continue;
      auto& first = entry->second;
      if (first.paired || first.from != to || first.to != from ||
          first.row == row) {
        failure = "non-manifold or misoriented edge at surfel " +
                  std::to_string(face.id);
        continue;
      }
      first.paired = true;
      auto a = root(row), b = root(first.row);
      if (surface.facets[a].id > surface.facets[b].id)
        std::swap(a, b);
      parents[b] = a;
    }
  }
  CheckCollectively(surface, failure);
  for (std::size_t row = 0; row < parents.size(); row++) {
    auto const id = surface.facets[root(row)].id;
    labels.try_emplace(id, id);
  }
  Buffers outgoing(mpi::NProcs());
  for (auto const& [key, edge] : edges) {
    if (edge.paired)
      continue;
    auto const hash = std::uint64_t(key.first) * 0x9e3779b97f4a7c15ULL ^
                      (std::uint64_t(key.second) >> 2);
    AppendRecord(outgoing[hash % mpi::NProcs()],
                 Border{surface.vertices[edge.from], surface.vertices[edge.to],
                        surface.facets[root(edge.row)].id, mpi::MyProc()});
  }
  edges.clear();
  std::map<Edge, Border> pending;
  Buffers replies(mpi::NProcs());
  Exchange<Border>(std::move(outgoing), [&](Border const& edge) {
    auto const key = std::minmax(edge.from.id, edge.to.id);
    auto [entry, inserted] = pending.try_emplace(key, edge);
    if (inserted)
      return;
    auto& other = entry->second;
    if (other.rank < 0 || other.from.id != edge.to.id ||
        other.from.position != edge.to.position ||
        other.to.position != edge.from.position) {
      failure = "inconsistent distributed edge " + std::to_string(key.first) +
                " " + std::to_string(key.second);
      return;
    }
    AppendRecord(replies[edge.rank],
                 Link{edge.component, other.component, other.rank});
    AppendRecord(replies[other.rank],
                 Link{other.component, edge.component, edge.rank});
    other.rank = -1;
  });
  for (auto const& [key, edge] : pending)
    if (edge.rank >= 0) {
      std::ostringstream message;
      message << "open edge " << key.first << " " << key.second << " at ("
              << edge.from.position[0] << "," << edge.from.position[1] << ","
              << edge.from.position[2] << ")";
      failure = message.str();
      break;
    }
  CheckCollectively(surface, failure);
  std::map<int, std::set<Edge>> neighbors;
  Exchange<Link>(std::move(replies), [&](Link const& link) {
    // Both peers sort the smaller rank's component first. That fixes the
    // order once, so repeated exchanges carry only labels, no edge keys.
    neighbors[link.rank].insert(mpi::MyProc() < link.rank
                                    ? Edge{link.local, link.remote}
                                    : Edge{link.remote, link.local});
  });
  return neighbors;
}

void Propagate(Surface const& surface, std::map<Id, Id>& labels) {
  auto const neighbors = Neighbors(surface, labels);
  struct Peer {
    int rank;
    std::vector<Id*> destinations;
    std::vector<Id> send, receive;
  };
  std::vector<Peer> peers;
  for (auto const& [rank, links] : neighbors) {
    auto& peer = peers.emplace_back();
    peer.rank = rank;
    for (auto const& [low, high] : links)
      peer.destinations.push_back(
          &labels.at(mpi::MyProc() < rank ? low : high));
    peer.send.resize(links.size());
    peer.receive.resize(links.size());
  }
  auto const tag = mpi::SeqNum();
  int changed;
  do {
    std::vector<MPI_Request> requests;
    for (auto& peer : peers) {
      auto const size = peer.destinations.size();
      for (std::size_t i = 0; i < size; i++)
        peer.send[i] = *peer.destinations[i];
      constexpr std::size_t chunk = 1 << 20;
      for (std::size_t start = 0; start < size; start += chunk) {
        int const count = static_cast<int>(std::min(size - start, chunk));
        BL_MPI_REQUIRE(MPI_Irecv(
            peer.receive.data() + start, count, MPI_INT64_T, peer.rank, tag,
            mpi::Communicator(), &requests.emplace_back()));
        BL_MPI_REQUIRE(MPI_Isend(peer.send.data() + start, count, MPI_INT64_T,
                                 peer.rank, tag, mpi::Communicator(),
                                 &requests.emplace_back()));
      }
    }
    for (auto& request : requests)
      BL_MPI_REQUIRE(MPI_Wait(&request, MPI_STATUS_IGNORE));
    changed = 0;
    for (auto const& peer : peers)
      for (std::size_t i = 0; i < peer.destinations.size(); i++) {
        auto& current = *peer.destinations[i];
        if (peer.receive[i] < current) {
          current = peer.receive[i];
          changed = 1;
        }
      }
    mpi::ReduceIntMax(changed);
  } while (changed);
}
} // namespace

void ValidateTopology(Surface& surface) {
  surface.global_count = static_cast<amrex::Long>(surface.facets.size());
  mpi::ReduceLongSum(surface.global_count);
  if (!surface.global_count)
    throw std::invalid_argument("FW-H surface=" + surface.request.name +
                                " empty or unresolved surface");
  // Integrate with a nearby origin, so large translations do not change
  // the orientation test. Compensate local sums before MPI reduction.
  double total[5]{}, correction[5]{};
  auto add = [&](int index, double term) {
    double const adjusted = term - correction[index];
    double const sum = total[index] + adjusted;
    correction[index] = (sum - total[index]) - adjusted;
    total[index] = sum;
  };
  for (auto const& face : surface.facets) {
    add(0, face.area);
    for (int d = 0; d < 3; d++) {
      double const vector = face.area * face.normal[d];
      add(d + 1, vector);
      add(4, vector * (face.centroid[d] - surface.actual.lower[d]));
    }
  }
  mpi::ReduceRealSum(total, 5);
  surface.global_area = total[0];

  std::map<Id, Id> labels;
  Propagate(surface, labels);
  amrex::Long count = 0;
  for (auto const& [key, label] : labels)
    count += key == label;
  mpi::ReduceLongSum(count);
  if (count != 1) {
    std::ostringstream message;
    for (auto const& face : surface.facets) {
      auto const entry = labels.find(face.id);
      if (entry != labels.end() && entry->second == face.id) {
        message << "components=" << count << " at cell " << face.cell
                << "; define connected surfaces separately";
        break;
      }
    }
    CheckCollectively(surface, message.str());
  }
  if (!(total[4] > 0. && std::isfinite(total[0]) &&
        std::hypot(total[1], total[2], total[3]) <= 1.e-11 * total[0]))
    throw std::invalid_argument("FW-H surface=" + surface.request.name +
                                " invalid outward volume or net area vector");
}
} // namespace lbm3d::preprocess::fwh
