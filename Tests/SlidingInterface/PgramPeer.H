#ifndef LBM3D_SLIDING_PGRAM_PEER_H_
#define LBM3D_SLIDING_PGRAM_PEER_H_
#include "PgramFlow.H"
#include <PopulationMessages.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <cstring>
#include <type_traits>

namespace lbm3d::sliding::pgram {
// Two native domains, one rank each. Only surface-sized messages use
// pinned staging. All records have the same type on both endpoints.
class DomainPeer final : public SurfacePeer {
  int side, faces, tag;
  bool first = true;
  // Send the nine amplitudes and valid-direction mask, not structure padding.
  static constexpr std::size_t predictionSize(bool stress, bool incoming) {
    return sizeof(Jet) + (stress ? sizeof(TensorJet) : 0) +
           (incoming ? sizeof(Incident::mean) + sizeof(Incident::mask) : 0);
  }
  lbm3d::detail::ExchangeStaging<char> stage;
  std::uint64_t sent = 0;
  template <class T>
  AMREX_GPU_DEVICE static void field(char*& out, T& a, bool sending) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (sending)
      std::memcpy(out, &a, sizeof(T));
    else
      std::memcpy(&a, out, sizeof(T));
    out += sizeof(T);
  }

public:
  // CUDA requires a public enclosing function for extended device lambdas.
  // A single in-order stream owns the reusable packing area. Finish
  // the outbound copy before the receive can reuse the same device bytes.
  template <class Pack> void move(int sender, int width, Pack pack) {
    int const s = side;
    bool const send = sender < 0 || s == sender,
               receive = sender < 0 || s != sender;
    int const bytes = width * faces, n = faces;
    AMREX_ALWAYS_ASSERT(bytes > 0 && bytes <= int(stage.device.size()));
    auto* data = stage.device.data();
    if (send) {
      amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int i) noexcept {
        pack(i, s, data + i * width, true);
      });
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, data, data + bytes,
                       stage.send.begin());
      sent += bytes;
    }
    auto comm = amrex::ParallelContext::CommunicatorSub();
    if (receive) {
      auto incoming = amrex::ParallelDescriptor::Arecv(stage.receive.data(),
                                                       bytes, 1 - s, tag, comm);
      if (send) {
        auto outgoing = amrex::ParallelDescriptor::Asend(
            stage.send.data(), bytes, 1 - s, tag, comm);
        outgoing.wait();
      }
      incoming.wait();
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, stage.receive.begin(),
                       stage.receive.begin() + bytes, data);
      amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int i) noexcept {
        pack(i, 1 - s, data + i * width, false);
      });
    } else {
      auto outgoing = amrex::ParallelDescriptor::Asend(stage.send.data(), bytes,
                                                       1 - s, tag, comm);
      outgoing.wait();
    }
  }

  DomainPeer(int rank, std::size_t patches, bool stress, bool incoming)
      : side(rank), faces(int(patches)),
        tag(amrex::ParallelDescriptor::SeqNum()) {
    auto const width = predictionSize(stress, incoming);
    AMREX_ALWAYS_ASSERT(amrex::ParallelContext::NProcsSub() == 2 &&
                        side == amrex::ParallelContext::MyProcSub() &&
                        patches > 0 &&
                        patches <= std::numeric_limits<int>::max() / width);
    // The first stator message also carries the 15 Gram entries.
    int const a = int(width * patches), b = int(20 * sizeof(double) * patches);
    stage.Grow(side ? a : std::max(a, b), side ? std::max(a, b) : a);
  }
  auto capacity() const { return stage.Capacity(); }
  std::uint64_t bytes() const { return sent; }
  void predictions(Exchange const& x) override {
    auto* jets = x.jets;
    auto* stress = x.faceK;
    auto* incident = x.incident;
    move(-1, predictionSize(stress != nullptr, incident != nullptr),
         [=] AMREX_GPU_DEVICE(int i, int s, char* p, bool send) noexcept {
           int const k = 2 * i + s;
           field(p, jets[k], send);
           if (stress)
             field(p, stress[k], send);
           if (incident) {
             field(p, incident[k].mean, send);
             field(p, incident[k].mask, send);
           }
         });
  }
  void constraints(Exchange const& x) override {
    // The stator basis and its arrival columns are time invariant.
    bool const geometry = first;
    auto* sys = x.systems;
    move(0, (geometry ? 20 : 5) * sizeof(double),
         [=] AMREX_GPU_DEVICE(int i, int, char* p, bool send) noexcept {
           auto& a = sys[2 * i];
           field(p, a.flux, send);
           if (geometry)
             for (int k = 0; k < 5; ++k)
               for (int j = 0; j <= k; ++j)
                 field(p, a.gram[k][j], send);
         });
    first = false;
  }
  void transfer(Exchange const& x, bool returning) {
    int active = 0;
    for (int k = 0; k < 3; ++k)
      if (x.span.part(k))
        active |= 1 << k;
    auto* a = returning ? x.applied : x.correction;
    int const stride = returning ? 6 : 3;
    int const count = (active & 1) + ((active >> 1) & 1) + (active >> 2);
    move(returning ? 0 : 1, count * sizeof(Column),
         [=] AMREX_GPU_DEVICE(int i, int, char* p, bool send) noexcept {
           for (int k = 0; k < 3; ++k)
             if (active & (1 << k))
               field(p, a[stride * i + k], send);
         });
  }
  void multipliers(Exchange const& x) override { transfer(x, false); }
  void readback(Exchange const& x) override { transfer(x, true); }
};
} // namespace lbm3d::sliding::pgram
#endif
