#include "UserInput.H"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace lbm3d::input {
namespace {

// Views live only while parsing one line. Entries own their keys and values.
std::string_view TakeWord(std::string_view& text) {
  constexpr std::string_view spaces = " \t\r\v\f";
  auto const start = text.find_first_not_of(spaces);
  if (start == std::string_view::npos)
    return {};
  text.remove_prefix(start);
  auto const word = text.substr(0, text.find_first_of(spaces));
  text.remove_prefix(word.size());
  return word;
}

std::string Join(Values const& words) {
  std::string result;
  for (auto const& word : words) {
    if (!result.empty())
      result += ' ';
    result += word;
  }
  return result;
}

// Only suggest a single insertion, deletion or substitution.
bool Similar(std::string_view left, std::string_view right) {
  while (!left.empty() && !right.empty() && left.front() == right.front()) {
    left.remove_prefix(1);
    right.remove_prefix(1);
  }
  if (left.size() < right.size())
    std::swap(left, right);
  if (left.empty())
    return false;
  return left.substr(1) ==
         (left.size() == right.size() ? right.substr(1) : right);
}

} // namespace

void Entry::Fail(std::string const& message) const {
  throw std::runtime_error(location + " = " + Join(words) + " — " + message);
}

OptionReader::OptionReader(std::string const& path, std::string const& text)
    : m_path(path) {
  std::istringstream lines(text);
  std::string buffer;
  for (int number = 1; std::getline(lines, buffer); ++number) {
    std::string_view line(buffer);
    if (number == 1 && line.starts_with("\xef\xbb\xbf"))
      line.remove_prefix(3);
    auto const location = path + ":" + std::to_string(number) + "  ";
    if (line.find('\0') != std::string::npos)
      throw std::runtime_error(location +
                               "unexpected NUL byte in configuration");
    line = line.substr(0, line.find('#'));
    if (line.find_first_not_of(" \t\r") == std::string::npos)
      continue;
    auto const split = line.find('=');
    auto name = line.substr(0, split);
    std::string key(TakeWord(name));
    if (split == std::string::npos || key.empty() || !TakeWord(name).empty() ||
        line.find('=', split + 1) != std::string::npos)
      throw std::runtime_error(location + "expected key = value");
    auto values = line.substr(split + 1);
    Entry entry{location + key, {}};
    for (auto word = TakeWord(values); !word.empty(); word = TakeWord(values))
      entry.words.emplace_back(word);
    if (entry.words.empty())
      entry.Fail("missing value");
    if (!m_entries.try_emplace(std::move(key), std::move(entry)).second)
      entry.Fail("duplicate key");
  }
}

Entry const& OptionReader::Read(std::string const& key,
                                std::string const& target, int count,
                                Values defaults) {
  auto found = m_entries.find(key);
  if (found == m_entries.end()) {
    if (defaults.empty())
      FailMissing(key);
    // The effective configuration must be accepted by the same tokenizer.
    auto const invalid = [](std::string const& word) {
      return word.empty() ||
             word.find_first_of(" \t\r\n\v\f#=") != std::string::npos ||
             word.find('\0') != std::string::npos;
    };
    if (invalid(key) || std::any_of(defaults.begin(), defaults.end(), invalid))
      throw std::runtime_error(m_path +
                               " invalid default configuration entry: " + key);
    found = m_entries.emplace(key, Entry{"default " + key, std::move(defaults)})
                .first;
    m_summary << "# default\n";
  }
  auto const& entry = found->second;
  if (!m_keys.insert(key).second)
    entry.Fail("module configuration conflict: key already read");
  if (count && static_cast<int>(entry.words.size()) != count)
    entry.Fail("expected " + std::to_string(count) + " value(s)");
  m_summary << key << " = " << Join(entry.words) << '\n';
  if (!target.empty())
    Set(target, entry.words);
  return entry;
}

void OptionReader::Set(std::string const& target, Values values) {
  if (target.empty() || values.empty())
    throw std::runtime_error(m_path +
                             " module configuration error: empty parameter "
                             "name or value list for '" +
                             target + "'");
  if (!m_parameters.try_emplace(target, std::move(values)).second)
    throw std::runtime_error(m_path + " module configuration conflict: " +
                             target + " already assigned");
}

Configuration OptionReader::Finish() {
  for (auto const& [key, entry] : m_entries) {
    if (!m_keys.count(key)) {
      for (auto const& known : m_keys)
        if (Similar(key, known))
          entry.Fail("did you mean " + known + "?");
      entry.Fail("unknown or inactive key for this stage");
    }
  }
  return {std::move(m_parameters), std::move(m_summary).str(),
          std::move(m_files)};
}

void OptionReader::FailMissing(std::string const& key) const {
  for (auto const& [name, entry] : m_entries) {
    if (!m_keys.count(name) && !name.starts_with("boundary.") &&
        Similar(name, key))
      entry.Fail("did you mean " + key + "?");
  }
  throw std::runtime_error(m_path + " missing required key " + key);
}

namespace {
class Reader final : public OptionReader {
public:
  Reader(std::string const& path, std::string const& text)
      : OptionReader(path, text) {}
  using OptionReader::Finish;
  void Solve(ReadOptions extra);
};

void Reader::Solve(ReadOptions extra) {
  // Registered application options apply to both ordinary and timing runs.
  if (extra)
    extra(*this);
  if (Has("run.benchmark")) {
    auto const& benchmark = Read("run.benchmark");
    if (benchmark.words[0] != "t16")
      benchmark.Fail("expected t16");
    Read("fluid.kinematic_viscosity", "physics.nu").Positive();
    auto const& steps = Read("run.max_steps", "max_step", 1, {"30"});
    if (steps.Integer(1) != 30)
      steps.Fail("t16 requires exactly 30 steps");
    Set("lbm3d.timing", {"1"});
    Set("lbm3d.progress_interval", {"30"});
    Set("package.mapping_detail", {"1"});
    Set("amrex.the_arena_init_size", {"0"});
    m_summary << "# T16 warmup=10 measured=20 mapping_detail=1 "
                 "arena_init_size=0 result_output=off\n";
    return;
  }
  if (Has("loads.interval_steps"))
    Read("loads.interval_steps", "ibm.load_interval").Integer(0);
  if (Has("restart.path"))
    Read("restart.path", "restart.path");
  if (Has("checkpoint.prefix"))
    Read("checkpoint.prefix", "checkpoint.prefix");
  if (Has("checkpoint.hdf5_driver")) {
    auto const& driver =
        Read("checkpoint.hdf5_driver", "checkpoint.hdf5_driver");
    if (!Has("checkpoint.prefix") ||
        (driver.words[0] != "auto" && driver.words[0] != "mpio" &&
         driver.words[0] != "subfiling"))
      driver.Fail("set checkpoint.prefix and select auto, mpio or subfiling");
  }
  if (Has("checkpoint.interval"))
    Read("checkpoint.interval", "checkpoint.interval").Integer(1);
  if (Has("run.population_budget_mib"))
    Read("run.population_budget_mib", "lbm3d.population_budget_mib").Integer(1);
  if (Has("run.mapping"))
    Read("run.mapping", "lbm3d.mapping");
  if (Has("run.mapping_weights"))
    Read("run.mapping_weights", "lbm3d.mapping_weights", 4);
  Read("fluid.kinematic_viscosity", "physics.nu").Positive();
  if (Has("run.max_steps"))
    Read("run.max_steps", "max_step").Integer(0);
  if (Has("run.stop_simulation_time"))
    Read("run.stop_simulation_time", "stop_time").Positive();
  auto const& limit =
      Read("run.wall_time_limit_seconds", "lbm3d.wall_time_limit_s", 1, {"0"});
  double const seconds = limit.NumberAt<double>();
  if (seconds < 0)
    limit.Fail("expected nonnegative seconds");
  Read("log.progress_interval_steps", "lbm3d.progress_interval", 1, {"100"})
      .Integer(1);
  Read("log.planar_profile_interval_steps", "lbm3d.planar_profile_interval", 1,
       {"0"})
      .Integer(0);
  if (Has("log.open_mass_balance")) {
    auto const& balance =
        Read("log.open_mass_balance", "lbm3d.open_mass_balance");
    if (balance.Integer(0) > 1)
      balance.Fail("expected 0 or 1");
  }
  Read("log.wall_interval_steps", "lbm3d.wall_interval", 1, {"0"}).Integer(0);
  Read("log.metrics_interval_steps", "lbm3d.metrics_interval", 1, {"0"})
      .Integer(0);
  if (!Has("run.max_steps") && !Has("run.stop_simulation_time") && seconds == 0)
    throw std::runtime_error(m_path +
                             " set run.max_steps, run.stop_simulation_time or "
                             "a positive run.wall_time_limit_seconds");
}
} // namespace

Configuration Parse(std::string const& path, std::string const& text,
                    Stage stage, ReadOptions extra) {
  Reader reader(path, text);
  reader.Read("package.directory", "package.path");
  if (reader.Has("io.hdf5_driver")) {
    auto const& driver = reader.Read("io.hdf5_driver", "io.hdf5_driver");
    if (driver.words[0] != "auto" && driver.words[0] != "mpio" &&
        driver.words[0] != "subfiling")
      driver.Fail("select auto, mpio or subfiling");
  }
  if (reader.Has("log.resource_usage")) {
    auto const& option =
        reader.Read("log.resource_usage", "lbm3d.resource_usage");
    if (option.Integer(0) > 1 || reader.Has("run.benchmark"))
      option.Fail("expected 0 or 1 outside benchmark mode");
  }
  if (stage == Stage::Preprocess) {
    if (!extra)
      throw std::logic_error("Preprocessing requires a case input reader.");
    extra(reader);
  } else {
    reader.Solve(extra);
  }
  return reader.Finish();
}
} // namespace lbm3d::input
