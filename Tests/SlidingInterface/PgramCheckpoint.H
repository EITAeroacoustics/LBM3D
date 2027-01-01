#ifndef LBM3D_SI_PGRAM_CHECKPOINT_H_
#define LBM3D_SI_PGRAM_CHECKPOINT_H_
#include "PgramFlow.H"
#include <BlockArchive.H>
#include <CaseInput.H>
#include <StagedTextFile.H>
#include <AMReX_BoxList.H>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace lbm3d::sliding::pgram {
// Rank-change test for the two native domains. Records are ordered by
// Eulerian index and domain, independent of local numbering. Store raw AA
// slots (including reversed links), not reconstructed populations.
class DomainCheckpoint {
  using Word = std::uint64_t;
  static constexpr auto storage = case_io::StateStorage::Hdf5Double;
  static constexpr auto driver = case_io::Driver::Mpio;
  amrex::MultiFab blocks;
  Word size[2]{};
  int step = 0;
  Word identity = 0;
  double initial, spin;
  Relax law;
  bool incident;
  int shape;
  std::string marker() const {
    std::ostringstream out;
    out << std::setprecision(17) << step << " " << identity
        << (incident ? "\nPG_PAIR_INCIDENT_MID_V1 " : "\nPG_PAIR_V1 ")
        << "36 48 48 12 80 " << law.tau << " " << law.cs << " " << spin << " "
        << initial;
    // Preserve the sphere fixture's existing marker byte for byte.
    if (shape == 2)
      out << " cap";
    out << "\n";
    auto text = out.str();
    return text + std::to_string(case_io::Digest(text.data(), text.size())) +
           "\n";
  }
  template <class T> static void restore(Device<T>& dst, Host<T> const& src) {
    if (!src.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                       dst.begin());
  }
  template <class T> static Host<T> take(Device<T> const& src) {
    Host<T> v(src.size());
    if (!v.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, src.begin(), src.end(),
                       v.begin());
    return v;
  }

public:
  DomainCheckpoint(Layout const& l, Relax model, double omega, double phase,
                   bool incoming)
      : initial(phase), spin(omega), law(model), incident(incoming),
        shape(l.profile.shape) {
    AMREX_ALWAYS_ASSERT(shape == 1 || shape == 2);
    AMREX_ALWAYS_ASSERT(l.owner < 0 && l.grid.nx == 36 && l.grid.ny == 48 &&
                        l.grid.nz == 48 && l.sectors == 80);
    for (auto const& n : l.nodes)
      size[n.side] += 32 * sizeof(double);
    for (auto& v : size)
      v += 3 * sizeof(double);
    amrex::BoxList boxes;
    for (int i = 0; i < 2; ++i) {
      amrex::IntVect cell(i, 0, 0);
      boxes.push_back(amrex::Box(cell, cell));
    }
    amrex::Vector<int> owner{0, amrex::ParallelDescriptor::NProcs() - 1};
    blocks.define(amrex::BoxArray(std::move(boxes)),
                  amrex::DistributionMapping(std::move(owner)), 1, 0,
                  amrex::MFInfo().SetAlloc(false));
  }
  // Staging lives only for this operation. The scratch fluxes, slopes,
  // readback rows and MPI queues are rebuilt from the restored native data.
  int transfer(std::string const& path, Layout const& l, Flow& f, int end,
               bool read) {
    namespace pd = amrex::ParallelDescriptor;
    step = end;
    if (read) {
      amrex::Vector<char> raw;
      case_io::detail::ReadArchiveText(path + "/Complete", raw);
      if (raw.size() < 2)
        throw std::runtime_error("Pgram missing marker");
      std::string text(raw.data(), raw.size() - 1);
      std::istringstream in(text);
      if (!(in >> step >> identity) || step < 1 || step >= end ||
          text != marker())
        throw std::runtime_error("Pgram checkpoint mismatch");
      case_io::CheckStateArchive(storage, path + "/state", 2,
                                 (size[0] + size[1]) / sizeof(double), driver);
    } else if (!case_io::TryCreateArchiveDirectory(path))
      throw std::runtime_error("Pgram checkpoint already exists");
    auto nodes = take(f.nodes);
    auto aa = read ? Host<double>(f.aa.size()) : take(f.aa);
    auto old = read ? Host<State>(f.old.size()) : take(f.old);
    auto tensor = read ? Host<Stress>(f.tensors.size()) : take(f.tensors);
    double peak[2]{f.worst.dataValue(), f.readback.dataValue()};
    double wrap = f.wrap.dataValue();
    pd::ReduceRealMax(peak, 2);
    auto record = [&](int side, auto bytes) {
      if (bytes.size() != size[side] || (l.owner >= 0 && side != l.owner))
        throw std::runtime_error("Pgram domain archive length or owner");
      std::size_t pos = 0;
      auto scalar = [&](double& value) {
        if (pos + sizeof(double) > bytes.size())
          throw std::runtime_error("Pgram archive overflow");
        if constexpr (std::is_same_v<decltype(bytes), std::string_view>)
          std::memcpy(&value, bytes.data() + pos, sizeof(value));
        else
          std::memcpy(bytes.data() + pos, &value, sizeof(value));
        if (!std::isfinite(value))
          throw std::runtime_error("Pgram nonfinite checkpoint");
        pos += sizeof(value);
      };
      double w = side ? 0 : wrap;
      scalar(w);
      if (!side)
        wrap = w;
      for (auto& v : peak)
        scalar(v);
      for (std::size_t i = 0; i < nodes.size(); ++i) {
        auto const n = nodes[i];
        if (n.side != side)
          continue;
        int const k = tensor.empty() ? -1 : n.stress;
        double index = n.index, volume = l.nodes[i].volume, valid = k >= 0;
        scalar(index);
        scalar(volume);
        scalar(valid);
        if (index != n.index || volume != l.nodes[i].volume ||
            valid != double(k >= 0))
          throw std::runtime_error("Pgram checkpoint grid mismatch");
        auto& a = old[i];
        scalar(a.r);
        scalar(a.x);
        scalar(a.y);
        scalar(a.z);
        Stress empty{};
        auto& b = k >= 0 ? tensor[k] : empty;
        scalar(b.xx);
        scalar(b.yy);
        scalar(b.zz);
        scalar(b.xy);
        scalar(b.xz);
        scalar(b.yz);
        for (int q = 0; q < 19; ++q)
          scalar(aa[q * nodes.size() + i]);
      }
      if (pos != bytes.size())
        throw std::runtime_error("Pgram incomplete domain archive");
    };
    auto length = [&](int side) { return size[side]; };
    if (read) {
      case_io::ReadStateViews(
          storage, identity, path + "/state", blocks, length,
          [&](int i, std::string_view v) { record(i, v); }, driver);
      restore(f.aa, aa);
      restore(f.old, old);
      restore(f.tensors, tensor);
      amrex::Gpu::htod_memcpy(f.wrap.dataPtr(), &wrap, sizeof(double));
      amrex::Gpu::htod_memcpy(f.worst.dataPtr(), peak, sizeof(double));
      amrex::Gpu::htod_memcpy(f.readback.dataPtr(), peak + 1, sizeof(double));
    } else {
      auto scratch = case_io::HostStorage<char>();
      case_io::StatePacking packing{
          scratch, [&](int i, std::span<char> v) { record(i, v); }};
      identity = case_io::WritePackedState(storage, path + "/state", blocks,
                                           length, packing, driver);
      case_io::RunLocalArchiveStep(path, [&] {
        if (!pd::IOProcessor())
          return;
        StagedTextFile out;
        auto name = path + "/Complete";
        if (!out.Create(name + ".tmp") || !(out.Stream() << marker()) ||
            !out.Finish(name))
          throw std::runtime_error("Pgram checkpoint publication failed");
      });
    }
    amrex::Print() << (read ? "PG_RESTORED " : "PG_CHECKPOINT ") << step << " "
                   << identity << std::endl;
    return step;
  }
};
} // namespace lbm3d::sliding::pgram
#endif
