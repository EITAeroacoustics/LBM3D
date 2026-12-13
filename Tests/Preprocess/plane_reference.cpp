#include <AMReX.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Print.H>
#include <fstream>
using namespace amrex;
int main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  std::ifstream in(argv[1]);
  std::string version;
  int levels, n;
  if (!(in >> version >> levels >> n) ||
      version != "LBM3D_REFINEMENT_LAYOUT_V1" || levels != 5 || n != 197)
    return 2;
  Vector<Vector<Box>> boxes(levels);
  for (int b = 0; b < n; b++) {
    int l, x, y, z, i, j, k;
    if (!(in >> l >> x >> y >> z >> i >> j >> k) || l < 0 || l >= levels ||
        x >= i || y >= j || z >= k)
      return 2;
    boxes[l].emplace_back(IntVect(x, y, z), IntVect(i - 1, j - 1, k - 1));
  }
  for (auto const& level : boxes)
    if (level.empty())
      return 2;
  amrex::Initialize(argc, argv, false);
  {
    Vector<BoxArray> ba;
    for (auto& v : boxes)
      ba.emplace_back(v.data(), int(v.size()));
    RealBox rb({0., 0., 0.}, {384., 192., 192.});
    Box dom(IntVect(0), IntVect(191, 95, 95));
    int per[3] = {0, 0, 0};
    Real total[2] = {};
    for (int l = 0; l < levels; l++, dom.refine(2)) {
      Geometry g(dom, &rb, 0, per);
      DistributionMapping dm(ba[l]);
      MultiFab field(ba[l], dm, 1, 0);
      field.setVal(1.0);
      if (l + 1 < levels) {
        auto mask = makeFineMask(ba[l], dm, ba[l + 1], IntVect(2), 1, 0);
        for (MFIter m(field); m.isValid(); ++m) {
          auto a = field.array(m);
          auto b = mask.const_array(m);
          LoopOnCpu(m.validbox(),
                    [=](int i, int j, int k) { a(i, j, k) = b(i, j, k); });
        }
      }
      for (int dir : {1, 2}) {
        auto plane = get_slice_data(dir, 96.0625, field, g, 0, 1, false);
        if (plane)
          total[dir - 1] += plane->sum(0);
      }
    }
    Print() << "ranks " << ParallelDescriptor::NProcs() << " y=" << total[0]
            << " z=" << total[1] << "\n";
    AMREX_ALWAYS_ASSERT(total[0] == 54816 && total[1] == 54816);
  }
  amrex::Finalize();
}
