// Independent event integrals for the test-only fine-lattice trace.
#include "EbTransport.H"
#include "TestCheck.H"
#include "WallAffine.H"
#include "WallFacetAudit.H"
#include "WallReplay.H"
#include "WallStudy.H"
#include "WallSupport.H"
#include "WallFlux.H"
#include "WallSamplingAudit.H"
#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Union.H>
#include <AMReX_EB2_IF_Sphere.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <cmath>
#include <iomanip>
#include <map>
#include <tuple>

namespace lbm3d::preprocess {
namespace {
using case_io::Point3;
using Key = std::tuple<int, case_io::CellIndex, int>;
struct Integral {
  double volume = 0;
  Point3 first{};
  double mixed = 0;
};
// Avoid partition-dependent roundoff in the million-path diagnostics.
void AddWeight(double& total, double& correction, double weight) {
  double const adjusted = weight - correction;
  double const next = total + adjusted;
  correction = (next - total) - adjusted;
  total = next;
}

struct Audit {
  bool inspect_facets = false;
  bool interior_only = false;
  bool replay = false;
  bool flux = false;
  int study_steps = 0;
  bool support_test = false;
  bool affine_test = false;
  tests::WallAffine affine;
  tests::WallSupport slots;
  std::vector<unsigned char> in_half;
  tests::WallFlux control;
  tests::WallReplay moving;
  tests::WallFacetAudit facets;
  int steps = 0;
  std::map<Key, Integral> paths;
  std::array<long, 9> counts{};
  std::array<double, 9> volumes{}, volume_correction{};
  double max_covariance = 0;
  double max_error = 0;
  long distinct_hits = 0;
  amrex::Array4<amrex::EBCellFlag const> flags;
  std::array<long, 3> local_facets{};
  std::array<double, 3> support{}, support_correction{};
  long records = 0;
  long reflected_paths = 0;
  void Check(EbTransportCell const& cell) {
    for (int q = 1; q < d3q19::ndir; ++q) {
      for (auto const& route : cell.directions[q].routes) {
        if (!route.reflections)
          continue;
        Key const key{q, route.target, route.reflections};
        ++records;
        auto const& point = paths.at(key);
        auto const& contact = route.first_contact;
        max_error =
            std::max(max_error, std::abs(point.volume - contact.volume));
        for (int d = 0; d < 3; ++d)
          max_error = std::max(
              max_error, std::abs(point.first[d] - contact.first_moment[d]));
        // Linear density 1+y, wall velocity proportional to contact y.
        // Replacing E[y*h_y] by E[y]*E[h_y] loses this integral.
        double const separable = route.departure.first_moment[1] *
                                 contact.first_moment[1] / contact.volume;
        max_covariance =
            std::max(max_covariance, std::abs(point.mixed - separable));
        paths.erase(key);
      }
    }
    LBM_TEST_CHECK(paths.empty());
  }
};
thread_local Audit audit;
} // namespace

void TraceWallPath(int q, amrex::IntVect const& fine, amrex::IntVect const& end,
                   Point3 const& start, double volume, int hits,
                   std::array<int, 8> const& offsets) {
  int const steps = audit.steps;
  auto const target = amrex::coarsen(end, steps);
  double const weight = volume / (steps * steps * steps);
  if (audit.affine_test)
    audit.affine.Trace(q, fine, end, start, weight, hits, offsets);
  if (audit.replay)
    audit.moving.Trace(q, fine, end, start, weight, hits, offsets);
  auto& path = audit.paths[{q, {target[0], target[1], target[2]}, hits}];
  path.volume += weight;
  ++audit.reflected_paths;
  ++audit.counts[hits];
  AddWeight(audit.volumes[hits], audit.volume_correction[hits], weight);
  int const velocity[]{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
  for (int event = 0; event < hits; ++event) {
    amrex::IntVect const direction(velocity[0], velocity[1], velocity[2]);
    auto const here = fine + direction * offsets[event];
    auto const there = here + direction * (event % 2 ? -1 : 1);
    if (audit.study_steps)
      audit.in_half.push_back(here.min() >= steps && here.max() < 11 * steps &&
                              here[1] < 6 * steps);
    int const cuts = int(audit.flags(here).isSingleValued()) +
                     int(audit.flags(there).isSingleValued());
    if (audit.support_test)
      audit.slots.Trace(fine, here, start, q, hits, offsets[event], weight,
                        int(audit.flags(here).isSingleValued()) +
                            2 * int(audit.flags(there).isSingleValued()));
    ++audit.local_facets[cuts];
    AddWeight(audit.support[cuts], audit.support_correction[cuts], weight);
    double const offset = offsets[event] + (event % 2 ? -0.5 : 0.5);
    auto retained = [&](amrex::IntVect const& cell) {
      return cell.min() >= 2 * steps && cell.max() < 10 * steps;
    };
    if (audit.flux ||
        (audit.inspect_facets &&
         (!audit.interior_only || retained(here) || retained(there)))) {
      Point3 contact{};
      auto const lower = amrex::coarsen(fine, steps) * steps;
      for (int d = 0; d < 3; ++d)
        contact[d] = lower[d] + start[d] + offset * velocity[d];
      if (audit.flux)
        audit.control.Hit(here, there, contact,
                          event % 2 ? d3q19::opposite[q] : q, weight);
      if (audit.interior_only)
        audit.facets.RecordEvent(here, there, target,
                                 hits % 2 ? d3q19::opposite[q] : q, weight);
      if (!audit.flux)
        audit.facets.Add(here, there, contact,
                         event % 2 ? d3q19::opposite[q] : q, weight);
    }
    if (event > 0 && offset != offsets[0] + 0.5)
      ++audit.distinct_hits;
    if (event == 0) {
      for (int d = 0; d < 3; ++d) {
        double const position = (start[d] + offset * velocity[d]) / steps;
        path.first[d] += weight * position;
        if (d == 1)
          path.mixed += weight * position * start[d] / steps;
      }
    }
  }
}

void RunAudit(int sample_index) {
  using namespace amrex;
  ParmParse params("test");
  std::string shape = "sphere";
  double shift = 0;
  int steps = 2;
  params.query("shape", shape, sample_index);
  bool moments = false;
  params.query("moments", moments);
  bool shear = false;
  params.query("shear", shear);
  moments |= shear;
  params.query("facets", audit.inspect_facets);
  params.query("replay", audit.replay);
  bool shear_replay = false;
  params.query("shear_replay", shear_replay);
  int coupled_steps = 0;
  params.query("coupled_steps", coupled_steps);
  LBM_TEST_CHECK(coupled_steps >= 0);
  shear_replay |= coupled_steps > 0;
  audit.replay |= shear_replay;
  LBM_TEST_CHECK(!audit.inspect_facets || shape == "sphere");
  audit.interior_only = moments && shape != "sphere";
  audit.inspect_facets |= moments;
  params.query("flux", audit.flux);
  double spin = 0.03;
  params.query("spin", spin);
  LBM_TEST_CHECK(!audit.flux ||
                 (!audit.inspect_facets && !audit.replay && shape != "corner"));
  params.query("study_steps", audit.study_steps);
  LBM_TEST_CHECK(audit.study_steps >= 0);
  if (audit.study_steps) {
    LBM_TEST_CHECK(shape == "sphere" && !audit.replay && !audit.flux &&
                   !audit.inspect_facets);
    audit.replay = audit.flux = true;
  }
  params.query("shift", shift, sample_index);
  params.query("subdivisions", steps, sample_index);
  LBM_TEST_CHECK(steps == 1 || steps == 2 || steps == 4 || steps == 8);
  bool guard = false;
  params.query("positivity", guard);
  audit.steps = steps;
  Box const domain(IntVect(0), IntVect(11));
  Geometry const fine(amrex::refine(domain, steps),
                      RealBox({0., 0., 0.}, {12., 12., 12.}), 0, {0, 0, 0});
  BoxArray boxes(domain);
  boxes.maxSize(5);
  boxes.refine(steps);
  DistributionMapping const mapping(boxes);
  if (shape == "slit") {
    LBM_TEST_CHECK(steps == 4);
    EB2::Build(EB2::makeShop(EB2::makeUnion(
                   EB2::BoxIF({-2., -2., -2.}, {4.85, 14., 14.}, false),
                   EB2::BoxIF({5.1, -2., -2.}, {5.8, 14., 14.}, false))),
               fine, 0, 0);
  } else if (shape == "corner") {
    EB2::Build(EB2::makeShop(EB2::makeUnion(
                   EB2::BoxIF({3.21, 3.21, 3.21}, {8.71, 5.71, 8.71}, false),
                   EB2::BoxIF({3.21, 3.21, 3.21}, {5.71, 8.71, 8.71}, false))),
               fine, 0, 0);
  } else if (shape == "sphere") {
    EB2::Build(
        EB2::makeShop(EB2::SphereIF(3.17, {6.1 + shift, 6.2, 5.95}, false)),
        fine, 0, 0);
  } else {
    LBM_TEST_CHECK(shape == "plane" || shape == "gap" || shape == "oblique");
    RealArray const normal =
        shape != "oblique" ? RealArray{1., 0., 0.} : RealArray{1., 0.5, -0.25};
    EB2::Build(EB2::makeShop(EB2::PlaneIF({6.25 + shift, 6., 6.}, normal)),
               fine, 0, 0);
  }
  bool sampling = false;
  params.query("sampling", sampling);
  LBM_TEST_CHECK(!sampling || !audit.replay);
  params.query("support", audit.support_test);
  params.query("affine", audit.affine_test);
  if (audit.affine_test) {
    LBM_TEST_CHECK((shape == "plane" || shape == "oblique") &&
                   !audit.inspect_facets && !audit.flux && !audit.replay &&
                   !guard && !sampling && !audit.support_test);
    audit.affine.Initialize(steps, shift, shape == "oblique");
  }
  if (audit.support_test) {
    LBM_TEST_CHECK(shape == "sphere" && !audit.inspect_facets && !audit.flux &&
                   !audit.replay && !guard && !sampling);
    audit.slots.Initialize(steps, shift);
  }
  int const halo = (sampling || coupled_steps > 0)
                       ? tests::WallSampling::reach * steps
                       : steps;
  auto factory = makeEBFabFactory(fine, boxes, mapping, {halo, halo, halo},
                                  EBSupport::full);
  if (sampling) {
    tests::AuditSampling(*factory, steps, fine.Domain(), shape, sample_index);
    return;
  }
  if (audit.flux)
    audit.control.Initialize(*factory, steps, shape, shift, spin);
  if (audit.replay)
    audit.moving.Build(*factory, steps, shape, {6.1 + shift, 6.2, 5.95},
                       shear_replay, coupled_steps);
  if (audit.inspect_facets)
    audit.facets.Build(*factory);
  for (MFIter tile(factory->getVolFrac()); tile.isValid(); ++tile) {
    audit.flags = factory->getMultiEBCellFlagFab().const_array(tile);
    EbTransportView view(*factory, tile, steps);
    if (audit.affine_test)
      audit.affine.OpenFlux(view, tile.validbox(), audit.flags);
    if (audit.flux)
      audit.control.Collect(view, tile.validbox(), audit.flags);
    Box const coarse = amrex::coarsen(tile.validbox(), steps);
    for (BoxIterator it(coarse); it.ok(); ++it) {
      case_io::WallSpin spin_row;
      auto cell = view.Build(it(), guard ? &spin_row : nullptr, guard);
      audit.Check(cell);
      if (audit.affine_test)
        audit.affine.Collect(cell);
      if (audit.support_test)
        audit.slots.Flush(cell, view, audit.flags);
      if (audit.interior_only)
        audit.facets.RecordTarget(cell);
      if (audit.replay)
        audit.moving.Add(std::move(cell), std::move(spin_row));
    }
  }
  if (audit.affine_test)
    audit.affine.Report();
  if (audit.flux)
    audit.control.Report();
  if (audit.study_steps)
    audit.moving.Study(spin, audit.study_steps, audit.control.HalfBoundary(),
                       audit.in_half);
  else if (audit.replay)
    audit.moving.Run();
  if (audit.interior_only) {
    LBM_TEST_CHECK(shape == "plane" || shape == "oblique");
    audit.facets.CheckTargets(shape == "plane" ? Point3{0., 0.05, 0.}
                                               : Point3{0.02, -0.04, 0.});
  }
  if (moments)
    audit.facets.WriteSupports(steps, audit.interior_only, shear);
  else if (audit.inspect_facets)
    for (double omega : {0., 0.005, -0.005, 0.03, -0.03})
      for (bool exact_arm : {false, true})
        audit.facets.Report({6.1 + shift, 6.2, 5.95}, steps, exact_arm, omega);
  MPI_Allreduce(MPI_IN_PLACE, audit.counts.data(), 9, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, audit.volumes.data(), 9, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &audit.distinct_hits, 1, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, audit.local_facets.data(), 3, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, audit.support.data(), 3, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &audit.records, 1, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &audit.reflected_paths, 1, MPI_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  long expected = 0;
  for (int i = 1; i <= steps; ++i)
    expected += i * audit.counts[i];
  LBM_TEST_CHECK(expected == audit.local_facets[0] + audit.local_facets[1] +
                                 audit.local_facets[2]);
  ParallelDescriptor::ReduceRealMax(audit.max_error);
  ParallelDescriptor::ReduceRealMax(audit.max_covariance);
  LBM_TEST_CHECK(audit.max_error < 1.e-12 && audit.counts[1] > 0);
  LBM_TEST_CHECK(audit.max_covariance > 1.e-8);
  if (ParallelDescriptor::IOProcessor()) {
    std::cout << std::setprecision(16) << "events " << shape << " " << steps
              << " " << shift << " error=" << audit.max_error
              << " mixed_gap=" << audit.max_covariance
              << " later=" << audit.distinct_hits << " routes=" << audit.records
              << " paths=" << audit.reflected_paths;
    for (int i = 0; i < 3; ++i)
      std::cout << " cuts" << i << "=" << audit.local_facets[i] << " support"
                << i << "=" << audit.support[i];
    for (int i = 1; i <= steps; ++i)
      std::cout << " hits" << i << "=" << audit.counts[i] << " volume" << i
                << "=" << audit.volumes[i];
    std::cout << '\n';
  }
}
} // namespace lbm3d::preprocess

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  {
    amrex::ParmParse params("test");
    bool sampling = false;
    params.query("sampling", sampling);
    int const count =
        sampling && params.contains("shape") ? params.countval("shape") : 1;
    if (count > 1) {
      LBM_TEST_CHECK(params.countval("shift") == count &&
                     params.countval("subdivisions") == count);
    }
    // Sampling has no path replay. Destroy the factory and pop its EB2
    // geometry before allocating the next case on the same communicator.
    for (int i = 0; i < count; ++i) {
      lbm3d::preprocess::RunAudit(i);
      amrex::EB2::IndexSpace::pop();
    }
  }
  amrex::Finalize();
}
