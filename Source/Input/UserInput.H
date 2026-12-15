#ifndef LBM3D_USER_INPUT_H_
#define LBM3D_USER_INPUT_H_

#include "FilePlan.H"

#include <charconv>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d::input {

enum class Stage { Preprocess, Solve };
using Values = std::vector<std::string>;
using Settings = std::map<std::string, Values>;

struct Configuration {
  Settings parameters;
  std::string summary;
  FilePlan files;
};

struct Entry {
  std::string location;
  Values words;

  [[noreturn]] void Fail(std::string const& message) const;

  template <class Number> Number NumberAt(int index = 0) const {
    auto const& text = words.at(index);
    auto const end = text.data() + text.size();
    auto const start = text.data() + (text.front() == '+');
    Number value{};
    auto const parsed = std::from_chars(start, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end ||
        !std::isfinite(value) || (start != text.data() && *start == '-')) {
      Fail("expected a finite number of the correct type");
    }
    return value;
  }

  int Integer(int minimum, int index = 0) const {
    int const value = NumberAt<int>(index);
    if (value < minimum)
      Fail("expected an integer >= " + std::to_string(minimum));
    return value;
  }

  double Positive() const {
    double const value = NumberAt<double>();
    if (value <= 0)
      Fail("expected a positive value");
    return value;
  }
};

// Each active key has one reader, and each internal parameter one writer.
// Keep the returned Entry for reuse. Has() does not consume the key.
class OptionReader {
public:
  bool Has(std::string const& key) const { return m_entries.count(key) != 0; }
  Entry const& Read(std::string const& key, std::string const& target = {},
                    int count = 1, Values defaults = {});
  void Set(std::string const& target, Values values);
  FilePlan& Files() { return m_files; }
  // Enumerate named groups without consuming their entries. Read() remains
  // responsible for key ownership and inclusion in the replay record.
  std::map<std::string, Entry> const& Entries() const { return m_entries; }
  void Report(std::string const& comment) {
    m_summary << "# " << comment << '\n';
  }

protected:
  OptionReader(std::string const& path, std::string const& text);
  Configuration Finish();
  std::string m_path;
  std::map<std::string, Entry> m_entries;
  std::ostringstream m_summary;

private:
  [[noreturn]] void FailMissing(std::string const& key) const;
  Settings m_parameters;
  std::set<std::string> m_keys;
  FilePlan m_files;
};

using ReadOptions = void (*)(OptionReader&);

// Preprocess requires its stage reader. Solve may supply extra options.
// Parse one stage only. No filesystem, MPI or accelerator state is needed.
Configuration Parse(std::string const& path, std::string const& text,
                    Stage stage, ReadOptions extra = nullptr);

} // namespace lbm3d::input
#endif
