#pragma once
#include "Series.H"

namespace eit {
using Bytes = std::uint64_t;
// Largest per-rank slab, including the short final collective round.
inline Index AxisRows(Index frames) {
  return std::min<Index>(4096, frames / ranks + (frames % ranks != 0));
}
void CheckGeometryBudget(std::string const& name, Job const& job, Bytes panels,
                         Bytes links);
struct Budget {
  Bytes payload = 0, allowance = 65536, peak = 0;
  // Local count, indexed by surface. Never use the rank maximum for allocation.
  std::map<std::string, std::size_t> cached_receivers;
  void Surface(std::string const&, Job const&, Index panels, Index links,
               Index batch, Index width, Index frames,
               std::vector<Receiver> const&, bool);
  void CheckOutput(fs::path const&) const;
};

std::string Location(std::string const& surface, std::size_t index, Job const&);
struct Winding {
  double angle = 0, boundary = 0;
  void Add(Point const&, double const*, double const*, double const*);
};
void CheckWinding(std::string const&, Job const&, std::vector<Winding> const&);
} // namespace eit
