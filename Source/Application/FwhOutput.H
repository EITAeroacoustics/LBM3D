#ifndef LBM3D_FWH_OUTPUT_H_
#define LBM3D_FWH_OUTPUT_H_
#include "FwhSampling.H"
#include <map>
#include <functional>
namespace lbm3d {
struct SolverParameters;
namespace fwh {
struct Series;
struct Authorization;
class Output {
public:
  Output(input::FwhOutput const& settings, LoadedCasePackage const& package,
         SolverParameters const& parameters, bool check,
         std::function<void(std::string const&)> report = {});
  ~Output();
  Request const& SamplingRequest() const { return m_request; }
  void Finish(int coarse_step);

private:
  std::function<void(std::string const&)> m_report;
  std::vector<input::FwhGroup> m_requested;
  void Configure(std::vector<Group*> const& groups);
  void Start(std::vector<Group*> const& groups);
  void Seal();
  bool m_sealing = false;
  void CheckStorage(std::string const& stage, std::int64_t step = -1);
  std::string m_prefix;
  std::int64_t m_even = 0, m_extra = 0, m_static = 0, m_planned = 0, m_rate = 0,
               m_files = 0;
  bool m_unknown = false;
  void Bind(Checkpoint&);
  void ValidateReferences() const;
  void Restore();
  std::string Segments(int step);
  input::FwhOutput m_options;
  Request m_request;
  std::map<std::string, std::unique_ptr<Series>> m_series;
  std::string m_run;
  std::map<std::string, std::unique_ptr<Authorization>> m_authorized;
  void Inherit(std::string const& record);
  int m_restart = -1;
  bool m_saving = false;
  double m_dt;
  std::int64_t m_stop = -1, m_checkpoint = 0;
  bool m_check, m_explicit;
};
} // namespace fwh
} // namespace lbm3d
#endif
