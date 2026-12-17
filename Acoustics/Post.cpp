#include "Resources.H"
#include <iostream>
#include <iomanip>
#include <unistd.h>

namespace eit {
namespace {
Handle Group(hid_t file, std::string const& name) {
  return {H5Gcreate2(file, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
          H5Gclose};
}
void Attribute(hid_t object, char const* key, hid_t type, void const* value,
               hsize_t count = 1) {
  Handle space(H5Screate_simple(count == 1 ? 0 : 1, &count, nullptr), H5Sclose);
  Handle attr(H5Acreate2(object, key, type, space, H5P_DEFAULT, H5P_DEFAULT),
              H5Aclose);
  Check(H5Awrite(attr, type, value));
}
void Text(hid_t object, char const* name, std::string const& value) {
  Handle type(H5Tcopy(H5T_C_S1), H5Tclose);
  Check(H5Tset_size(type, value.size()));
  Attribute(object, name, type, value.data());
}
void Count(hid_t object, char const* name, Index value) {
  Attribute(object, name, H5T_NATIVE_INT64, &value);
}
constexpr char const* columns[] = {"time", "p_thickness", "p_loading",
                                   "p_total"};
} // namespace
void Begin(hid_t file, std::string const& path, Receiver const& receiver) {
  auto group = Group(file, path);
  Text(group, "observer_id", receiver.id);
  Attribute(group, "position", H5T_NATIVE_DOUBLE, receiver.position.data(), 3);
  Attribute(group, "delay_range", H5T_NATIVE_DOUBLE, receiver.bounds, 2);
  Count(group, "first_valid_index", receiver.first);
  hsize_t n = receiver.last - receiver.first;
  Handle space(H5Screate_simple(1, &n, nullptr), H5Sclose);
  for (auto name : columns) {
    Handle dataset(H5Dcreate2(group, name, H5T_IEEE_F64LE, space, H5P_DEFAULT,
                              H5P_DEFAULT, H5P_DEFAULT),
                   H5Dclose);
  }
}
void Write(hid_t file, std::string const& path, int owner, Index offset,
           Index frames, double origin, Index begin, double dt,
           double const* local) {
  std::vector<double> sum(rank == owner ? 2 * frames : 0),
      data(rank == owner ? frames : 0);
  MPI_Reduce(local, sum.data(), 2 * frames, MPI_DOUBLE, MPI_SUM, owner,
             MPI_COMM_WORLD);
  hsize_t start = offset, n = frames;
  Handle memory(H5Screate_simple(1, &n, nullptr), H5Sclose);
  if (rank != owner)
    Check(H5Sselect_none(memory));
  auto transfer = Transfer();
  for (int col = 0; col < 4; ++col) {
    Handle dataset(
        H5Dopen2(file, (path + "/" + columns[col]).c_str(), H5P_DEFAULT),
        H5Dclose);
    Handle space(H5Dget_space(dataset), H5Sclose);
    if (rank == owner) {
      for (Index i = 0; i < frames; ++i) {
        data[i] = col == 0   ? origin + (begin + i) * dt
                  : col == 3 ? sum[2 * i] + sum[2 * i + 1]
                             : sum[2 * i + col - 1];
        Require(std::isfinite(data[i]), "invalid receiver output");
        if (col == 0 && offset + i > 0)
          Require(data[i] > origin + (begin + i - 1) * dt,
                  "insufficient receiver time resolution " + path);
      }
      Check(H5Sselect_hyperslab(space, H5S_SELECT_SET, &start, nullptr, &n,
                                nullptr));
    } else
      Check(H5Sselect_none(space));
    Check(H5Dwrite(dataset, H5T_NATIVE_DOUBLE, memory, space, transfer,
                   data.data()));
  }
}
// Interleaved real/imaginary components are reduced before forming totals.
void PublishSpectrum(hid_t output, std::string const& path,
                     Receiver const& receiver, int owner, Job const& job,
                     double spacing) {
  auto group = Group(output, path);
  Text(group, "observer_id", receiver.id);
  Attribute(group, "position", H5T_NATIVE_DOUBLE, receiver.position.data(), 3);
  Attribute(group, "delay_range", H5T_NATIVE_DOUBLE, receiver.bounds, 2);
  hsize_t n = job.bins.size();
  std::vector<double> sum(rank == owner ? 4 * n : 0),
      column(rank == owner ? n : 0);
  MPI_Reduce(receiver.pressure.data(), sum.data(), 4 * n, MPI_DOUBLE, MPI_SUM,
             owner, MPI_COMM_WORLD);
  Handle space(H5Screate_simple(1, &n, nullptr), H5Sclose);
  auto transfer = Transfer();
  if (rank != owner)
    Check(H5Sselect_none(space));
  auto write = [&](char const* name, hid_t type, void const* data) {
    Handle dataset(H5Dcreate2(group, name, type, space, H5P_DEFAULT,
                              H5P_DEFAULT, H5P_DEFAULT),
                   H5Dclose);
    Check(H5Dwrite(dataset, type, space, space, transfer, data));
  };
  write("bin", H5T_NATIVE_INT64, job.bins.data());
  constexpr char const* names[] = {"p_thickness_real", "p_thickness_imag",
                                   "p_loading_real",   "p_loading_imag",
                                   "p_total_real",     "p_total_imag",
                                   "frequency"};
  for (int field = 0; field < 7; ++field) {
    if (rank == owner)
      for (std::size_t k = 0; k < n; ++k) {
        column[k] = field == 6 ? spacing * job.bins[k]
                    : field < 4
                        ? sum[4 * k + field]
                        : sum[4 * k + field - 4] + sum[4 * k + field - 2];
        Require(std::isfinite(column[k]), "non-finite frequency result");
      }
    write(names[field], H5T_NATIVE_DOUBLE, column.data());
  }
}
void Run(std::string const& mode, fs::path const& config) {
  auto const start = MPI_Wtime();
  Job job{};
  job.verify = mode == "--verify";
  job.check = job.verify || mode == "--check-config";
  Require(job.check || mode == "--config", "unknown postprocessing mode");
  FieldLines lines;
  auto fields = Parse(config, &lines);
  auto where = [&](std::string const& key) {
    auto line = lines.find(key);
    return config.string() +
           (line == lines.end() ? "" : ":" + std::to_string(line->second)) +
           " ";
  };
  auto integer = [&](std::string const& key, std::string const& value) {
    try {
      return Integer(value);
    } catch (std::exception const&) {
      throw std::runtime_error(where(key) + key + " invalid integer " + value);
    }
  };
  auto get = [&](std::string const& key) {
    auto entry = fields.extract(key);
    Require(!entry.empty(), where(key) + "missing " + key);
    return entry.mapped();
  };
  auto module = get("post.module");
  Require(module == "eitfwh", where("post.module") + "unknown post.module " +
                                  module + " expected eitfwh");
  auto root = get("input.directory");
  bool const explicit_group = fields.count("input.group");
  auto group = explicit_group ? get("input.group") : std::string{};
  bool const explicit_surfaces = fields.count("input.surfaces");
  auto surfaces = explicit_surfaces ? Words(get("input.surfaces"))
                                    : std::vector<std::string>{};
  Require(!fields.count("observer.positions"),
          where("observer.positions") +
              "use observer.file with CSV header id,x,y,z");
  auto observer_file = get("observer.file");
  bool const explicit_domain = fields.count("eitfwh.domain");
  auto domain = explicit_domain
                    ? get("eitfwh.domain")
                    : (fields.count("eitfwh.bins") ? "frequency" : "time");
  Require(domain == "time" || domain == "frequency",
          where("eitfwh.domain") + "invalid eitfwh.domain " + domain +
              " expected time or frequency");
  bool spectral = domain == "frequency";
  Require(!fields.count(spectral ? "eitfwh.derivative" : "eitfwh.bins"),
          spectral
              ? where("eitfwh.derivative") +
                    "eitfwh.derivative requires time domain"
              : where("eitfwh.bins") + "eitfwh.bins requires frequency domain");
  std::string method;
  if (spectral) {
    for (auto const& token : Words(get("eitfwh.bins"))) {
      auto bin = integer("eitfwh.bins", token);
      Require(bin >= 0 && (job.bins.empty() || bin > job.bins.back()),
              where("eitfwh.bins") +
                  "expected increasing nonnegative eitfwh.bins at " + token);
      job.bins.push_back(bin);
    }
    Require(!job.bins.empty() &&
                job.bins.size() <= std::numeric_limits<int>::max() / 4,
            "invalid spectrum size");
  } else {
    method = fields.count("eitfwh.derivative") ? get("eitfwh.derivative")
                                               : "central4";
    Require(method == "central4" || method == "central2",
            where("eitfwh.derivative") + "invalid eitfwh.derivative " + method +
                " expected central2 or central4");
    job.scheme = method == "central4" ? Scheme::Central4 : Scheme::Central2;
  }
  job.batch = fields.count("input.batch_frames")
                  ? integer("input.batch_frames", get("input.batch_frames"))
                  : 16;
  Require(job.batch > 0 && job.batch <= (1 << 25),
          where("input.batch_frames") + "invalid input.batch_frames " +
              std::to_string(job.batch) + " expected 1..33554432");
  if (fields.count("resources.max_memory_mib_per_rank")) {
    auto value = get("resources.max_memory_mib_per_rank");
    Index limit = 0;
    try {
      limit = Integer(value);
    } catch (std::exception const&) {
      limit = 0;
    }
    Require(limit > 0 && limit <= Index(UINT64_MAX >> 20),
            where("resources.max_memory_mib_per_rank") +
                "invalid resources.max_memory_mib_per_rank " + value);
    job.limit = Bytes(limit) << 20;
  }
  auto target = job.verify && !fields.count("output.file") ? std::string{}
                                                           : get("output.file");
  if (!fields.empty())
    throw std::runtime_error(where(fields.begin()->first) +
                             "unknown parameter " + fields.begin()->first);
  Require(job.verify || (!target.empty() && fs::path(target).has_filename()),
          where("output.file") + "invalid output.file " + target);
  Require(job.verify || fs::is_directory(fs::absolute(target).parent_path()),
          where("output.file") + "missing output directory for " + target);
  if (!job.verify && !rank) {
    // Inspect the directory entry itself, including a dangling link.
    // Exclusive create and hard-link publication still arbitrate races.
    for (auto const& path : {target, target + ".partial"})
      Require(fs::symlink_status(path).type() == fs::file_type::not_found,
              where("output.file") + "output exists " + path);
    auto parent = fs::absolute(target).parent_path();
    Require(::access(parent.c_str(), W_OK | X_OK) == 0,
            "output directory not writable " + parent.string());
  }
  ReadObservers(observer_file, job);
  Sequence series(root, group);
  group = series.group;
  Require(job.verify || series.total > 0, "no samples in group " + group);
  if (spectral && !job.verify)
    Require(series.total >= 2 && job.bins.back() <= series.total / 2 &&
                std::isfinite(series.total * series.dt * series.interval),
            where("eitfwh.bins") +
                "frequency bin exceeds Nyquist or invalid period: requested=" +
                std::to_string(job.bins.back()) +
                " maximum=" + std::to_string(series.total / 2));
  if (surfaces.empty())
    surfaces = series.names;
  std::set<std::string> selected;
  for (auto const& name : surfaces)
    Require(series.spans.count(name) && selected.insert(name).second,
            where("input.surfaces") + "invalid or duplicate surface " + name +
                " group=" + group);
  if (job.verify)
    surfaces = series.names;
  if (!rank)
    std::cout << "FWH_INTEGRITY mode="
              << (job.verify  ? "full"
                  : job.check ? "structure"
                              : "selected")
              << " coverage="
              << (std::any_of(series.chain.begin(), series.chain.end(),
                              [](auto const& s) { return s.seal == "legacy"; })
                      ? "legacy_missing_digest"
                      : "sealed")
              << "\n";
  if (!rank)
    std::cout << "EITFWH ranks=" << ranks
              << " domain=" << (job.verify ? "not_applicable" : domain)
              << (job.verify ? ""
                  : spectral ? " bins=" + std::to_string(job.bins.size())
                             : " derivative=" + method)
              << " batch=" << job.batch << " group=" << group
              << " group_source=" << (explicit_group ? "input" : "manifest")
              << " domain_source="
              << (job.verify        ? "not_applicable"
                  : explicit_domain ? "input"
                  : spectral        ? "bins"
                                    : "default")
              << " surfaces=" << surfaces.size()
              << " observers=" << job.observers.size()
              << " frames=" << series.total
              << " sample_dt=" << series.dt * series.interval
              << " nyquist=" << .5 / (series.dt * series.interval)
              << " observer_exterior="
              << (job.verify ? "not_applicable" : "required") << "\n";
  if (!rank && spectral && !job.verify)
    std::cout << "EITFWH_DFT df="
              << 1. / (series.total * series.dt * series.interval)
              << " first_bin=" << job.bins.front()
              << " last_bin=" << job.bins.back() << "\n";
  Budget budget;
  auto process = [&](std::string const& name, hid_t output) {
    try {
      Process(series, name, job, output, budget);
    } catch (std::exception const& error) {
      std::string detail = error.what();
      if (detail.find("surface=") == std::string::npos)
        detail = "surface=" + name + " " + detail;
      throw std::runtime_error("input.directory=" + root + " group=" + group +
                               " " + detail);
    }
  };
  auto const prepared = MPI_Wtime();
  for (auto const& name : surfaces)
    process(name, -1);
  if (!job.verify)
    budget.CheckOutput(target);
  // Keep large lists in the existing surface, receiver and bin datasets.
  // The same small provenance record is printed in check mode and archived
  // with the result. Never write files from a check or verification.
  std::ostringstream effective;
  effective << "module=eitfwh input=" << std::quoted(root) << " group=" << group
            << " group_source=" << (explicit_group ? "input" : "manifest")
            << " surfaces_source="
            << (job.verify          ? "full_group"
                : explicit_surfaces ? "input"
                                    : "manifest")
            << " surface_count=" << surfaces.size()
            << " observers=" << job.observers.size()
            << " observer_file=" << std::quoted(observer_file)
            << " domain=" << (job.verify ? "not_applicable" : domain)
            << " domain_source="
            << (job.verify        ? "not_applicable"
                : explicit_domain ? "input"
                : spectral        ? "bins"
                                  : "default")
            << " derivative="
            << (job.verify ? "not_applicable"
                : spectral ? "i_omega"
                           : method)
            << " derivative_source="
            << (job.verify                         ? "not_applicable"
                : spectral                         ? "domain"
                : lines.count("eitfwh.derivative") ? "input"
                                                   : "default")
            << " bins=" << (job.verify ? 0 : job.bins.size())
            << " batch_frames="
            << std::max<Index>(1, std::min(job.batch, series.total))
            << " requested_batch=" << job.batch << " batch_source="
            << (lines.count("input.batch_frames") ? "input" : "default")
            << " limit_bytes=" << job.limit
            << " limit_source=" << (job.limit ? "input" : "default")
            << " peak_rank_bytes=" << budget.peak
            << " source_segments=" << series.chain.size()
            << " source_frames=" << series.total << " reference_source=archive"
            << " output=" << std::quoted(job.verify ? std::string{} : target);
  if (!rank) {
    std::cout << "EITFWH_EFFECTIVE " << effective.str() << "\n";
    for (auto const& part : series.chain)
      std::cout << "EITFWH_AUTHORIZED run=" << part.run
                << " layout_id=" << part.layout << " parts=" << part.parts
                << " frames=" << part.count << " seal=" << part.seal
                << " directory=" << part.folder << "\n";
  }
  auto const planned = MPI_Wtime();
  auto report = [&]() {
    if (!rank)
      std::cout << "EITFWH_RUN segments=" << series.chain.size()
                << " open_s=" << prepared - start
                << " plan_s=" << planned - prepared
                << " total_s=" << MPI_Wtime() - start << "\n";
  };
  if (job.check) {
    report();
    if (!rank)
      std::cout << "CONFIG_OK\n";
    return;
  }
  auto output = File(target + ".partial", true);
  Text(output, "format",
       spectral ? "LBM3D_EITFWH_FREQUENCY" : "LBM3D_EITFWH_TIME");
  Count(output, "layout_version", 1);
  Text(output, "effective_config", effective.str());
  Text(output, "units", "dimensionless");
  Text(output, "group", group);
  Text(output, "method", "Farassat1A");
  if (spectral) {
    Text(output, "derivative", "i_omega");
    Text(output, "window", "rectangular");
    Text(output, "normalization", "single_sided_peak");
    Text(output, "transform", "exp(-i omega t)");
    double origin = series.first * series.dt;
    Attribute(output, "phase_origin", H5T_NATIVE_DOUBLE, &origin);
  } else
    Text(output, "derivative", method);
  Text(output, "geometry_id", series.chain.back().geometry);
  std::string runs;
  for (auto const& part : series.chain)
    runs += (runs.empty() ? "" : " ") + part.run;
  Text(output, "source_runs", runs);
  Count(output, "source_frames", series.total);
  Count(output, "first_step", series.first);
  Count(output, "interval_steps", series.interval);
  Count(output, "level", series.chain.back().level);
  double dt = series.interval * series.dt;
  Attribute(output, "dt", H5T_NATIVE_DOUBLE, &dt);
  Attribute(output, "sound_speed", H5T_NATIVE_DOUBLE, &series.sound);
  Attribute(output, "density", H5T_NATIVE_DOUBLE, &series.density);
  Attribute(output, "velocity", H5T_NATIVE_DOUBLE, series.stream.data(), 3);
  for (auto const& name : surfaces) {
    auto surface = Group(output, name);
    Count(surface, "panels", series.spans.at(name).count);
    process(name, output);
  }
  Count(output, "complete", 1);
  output.Finish();
  MPI_Barrier(MPI_COMM_WORLD);
  if (!rank) {
    std::error_code error;
    fs::create_hard_link(target + ".partial", target, error);
    Require(!error, "cannot publish output.file=" + target + " (" +
                        error.message() +
                        "), check concurrent jobs and remove "
                        "the unpublished " +
                        target + ".partial before retrying");
    fs::remove(target + ".partial");
    report();
    std::cout << "published " << target << "\n";
  }
}
} // namespace eit
int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &eit::rank);
  MPI_Comm_size(MPI_COMM_WORLD, &eit::ranks);
  try {
    eit::Require(
        argc == 3,
        "usage: lbm3d_post --check-config|--verify|--config post.inputs");
    eit::Run(argv[1], argv[2]);
  } catch (std::exception const& error) {
    std::cerr << "lbm3d_post rank " << eit::rank
              << " config=" << (argc >= 3 ? argv[2] : "missing") << ": "
              << error.what() << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
