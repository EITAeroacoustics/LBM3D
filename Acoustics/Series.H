#pragma once
#include "Farassat.H"
#include <mpi.h>
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace eit {
namespace fs = std::filesystem;
using Index = std::int64_t;
using Point = std::array<double, 3>;
using Fields = std::map<std::string, std::string>;
inline int rank = 0, ranks = 1;
inline void Require(bool ok, std::string const& reason) {
  if (!ok)
    throw std::runtime_error(reason);
}
inline void Check(herr_t status) {
  Require(status >= 0, "HDF5 operation failed");
}
struct Handle {
  hid_t id;
  herr_t (*close)(hid_t);
  Handle(hid_t value, herr_t (*release)(hid_t)) : id(value), close(release) {
    Require(id >= 0, "invalid HDF5 object");
  }
  Handle(Handle const&) = delete;
  ~Handle() {
    // Fatal errors abort MPI. Do not block unwinding on a collective close.
    if (std::uncaught_exceptions())
      return;
    if (id >= 0 && close(id) < 0)
      MPI_Abort(MPI_COMM_WORLD, 2);
  }
  operator hid_t() const { return id; }
  void Finish() {
    auto status = close(id);
    id = -1;
    Check(status);
  }
};
inline Handle File(fs::path const& path, bool create = false) {
  Handle props(H5Pcreate(H5P_FILE_ACCESS), H5Pclose);
  Check(H5Pset_fapl_mpio(props, MPI_COMM_WORLD, MPI_INFO_NULL));
  auto file = create ? H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, props)
                     : H5Fopen(path.c_str(), H5F_ACC_RDONLY, props);
  Require(file >= 0, "cannot open " + path.string());
  return {file, H5Fclose};
}
inline Handle Transfer() {
  auto id = H5Pcreate(H5P_DATASET_XFER);
  Check(H5Pset_dxpl_mpio(id, H5FD_MPIO_COLLECTIVE));
  return {id, H5Pclose};
}
inline Index Integer(std::string const& text) {
  std::size_t n = 0;
  auto value = std::stoll(text, &n);
  Require(n == text.size() && value >= -1 && value <= (Index(1) << 53),
          "invalid integer " + text);
  return value;
}
inline std::vector<std::string> Words(std::string const& text) {
  std::istringstream stream(text);
  std::vector<std::string> result;
  for (std::string item; stream >> item;)
    result.push_back(item);
  return result;
}
using FieldLines = std::map<std::string, int>;
Fields Parse(fs::path const& path, FieldLines* lines = nullptr);
struct Segment {
  fs::path folder;
  std::string run, geometry, layout;
  int level = 0, version = 1;
  Index start = 0, count = 0, parts = 0;
  std::string seal = "legacy";
  std::uint64_t anchor = 0;
};
struct Span {
  Index first, count;
};
struct Sequence {
  std::string group;
  std::vector<Segment> chain;
  std::vector<std::string> names;
  std::map<std::string, Span> spans;
  Index total = 0, rows = 0, first = 0, interval = 0;
  double density = 0, sound = 0, dt = 0;
  Point stream{};
  Sequence(fs::path root, std::string const& group_name);
};
struct Receiver {
  std::string id;
  Point position;
  double bounds[2] = {};
  Index first = 0, last = 0;
  std::vector<double> pressure;
};
struct Job {
  std::uint64_t limit = 0, csv_peak = 0;
  Scheme scheme;
  std::vector<Index> bins;
  std::vector<Point> observers;
  std::vector<std::string> observer_ids;
  fs::path observer_file;
  std::vector<int> observer_lines;
  Index batch;
  bool check, verify;
};
void ReadObservers(fs::path const&, Job&);
void PublishSpectrum(hid_t, std::string const&, Receiver const&, int,
                     Job const&, double);
void Begin(hid_t, std::string const&, Receiver const&);
void Write(hid_t, std::string const&, int, Index, Index, double, Index, double,
           double const*);
struct Budget;
void Process(Sequence const&, std::string const&, Job const&, hid_t, Budget&);
} // namespace eit
