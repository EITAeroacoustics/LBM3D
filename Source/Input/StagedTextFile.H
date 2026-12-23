#ifndef LBM3D_STAGED_TEXT_FILE_H_
#define LBM3D_STAGED_TEXT_FILE_H_

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <ostream>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

namespace lbm3d {

// Only the I/O rank writes text. Keep the exclusively opened descriptor
// through flush and identity checks, without storing an entire plane in RAM.
class StagedTextFile final : private std::streambuf {
public:
  // In-process evidence for callers that close between appends.
  struct Snapshot {
    dev_t device{};
    ino_t inode{};
    off_t bytes = -1;
  };

  StagedTextFile() : m_stream(this) {}
  StagedTextFile(StagedTextFile const&) = delete;
  StagedTextFile& operator=(StagedTextFile const&) = delete;
  ~StagedTextFile() override {
    if (m_file)
      std::fclose(m_file);
  }

  std::ostream& Stream() { return m_stream; }

  bool Create(std::string const& path) {
    return OpenForAppend(path, O_WRONLY | O_CREAT | O_EXCL);
  }

  // A later frame must find a complete prior frame. Open without O_CREAT,
  // do not follow symlinks, and never block the writer on a stray FIFO.
  bool Resume(std::string const& path, std::string_view prefix,
              std::string_view suffix, Snapshot const* previous = nullptr) {
    if (!OpenForAppend(path, O_RDWR | O_NOFOLLOW | O_NONBLOCK))
      return false;
    int const fd = ::fileno(m_file);
    struct stat info{};
    if (::fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_nlink != 1 ||
        info.st_size <= static_cast<off_t>(prefix.size() + suffix.size()))
      return false;
    if (previous &&
        (info.st_dev != previous->device || info.st_ino != previous->inode ||
         info.st_size != previous->bytes))
      return false;
    auto matches = [&](off_t offset, std::string_view expected) {
      std::string data(expected.size(), '\0');
      return ::pread(fd, data.data(), data.size(), offset) ==
                 static_cast<ssize_t>(data.size()) &&
             data == expected;
    };
    if (!matches(0, prefix) ||
        !matches(info.st_size - static_cast<off_t>(suffix.size()), suffix))
      return false;
    m_expected_bytes = static_cast<std::uintmax_t>(info.st_size);
    return true;
  }

  // Return a checkpoint offset only while the name still identifies our file.
  off_t FlushAndCheck() {
    struct stat file{};
    return FlushFile(file) && MatchesPath(file) ? file.st_size : -1;
  }

  // No target means this frame is complete but the series remains private.
  // Keep the temporary file for diagnosis if a competing writer won.
  bool Finish(std::string const& target = {}, Snapshot* snapshot = nullptr) {
    if (!m_file)
      return false;
    struct stat file{};
    bool const ready = FlushFile(file);
    int const status = std::fclose(m_file);
    m_file = nullptr;
    if (!ready || status || !MatchesPath(file))
      return false;
    if (target.empty()) {
      if (snapshot)
        *snapshot = {file.st_dev, file.st_ino, file.st_size};
      return true;
    }
    if (::link(m_path.c_str(), target.c_str()) != 0)
      return false;
    // The exclusive link commits the target. Cleanup cannot undo publication.
    if (::unlink(m_path.c_str()) != 0) {
      int const error = errno;
      std::fprintf(stderr,
                   "Warning: published '%s' but could not remove temporary "
                   "link '%s' (errno=%d)\n",
                   target.c_str(), m_path.c_str(), error);
    }
    return true;
  }

private:
  // Append at the actual EOF, not at a stale offset. If a prior chunk was
  // truncated, flushing buffered bytes must not silently fill the gap.
  bool OpenForAppend(std::string const& path, int flags) {
    if (m_file)
      return false;
    m_path = path;
    int const fd = ::open(path.c_str(), flags | O_APPEND, 0666);
    if (fd < 0)
      return false;
    m_file = ::fdopen(fd, "a");
    if (!m_file) {
      ::close(fd);
      return false;
    }
    m_expected_bytes = 0;
    return true;
  }

  bool FlushFile(struct stat& file) {
    return m_file && m_stream.good() && std::fflush(m_file) == 0 &&
           !std::ferror(m_file) && ::fstat(::fileno(m_file), &file) == 0 &&
           S_ISREG(file.st_mode) && file.st_nlink == 1 && file.st_size > 0 &&
           static_cast<std::uintmax_t>(file.st_size) == m_expected_bytes;
  }

  bool MatchesPath(struct stat const& file) const {
    struct stat entry{};
    return ::lstat(m_path.c_str(), &entry) == 0 &&
           file.st_dev == entry.st_dev && file.st_ino == entry.st_ino &&
           entry.st_nlink == 1 && entry.st_size == file.st_size;
  }

  std::streamsize xsputn(char const* data, std::streamsize count) override {
    if (!m_file || count <= 0)
      return 0;
    auto const size = static_cast<std::size_t>(count);
    auto const written = std::fwrite(data, 1, size, m_file);
    m_expected_bytes += written;
    return static_cast<std::streamsize>(written);
  }
  int_type overflow(int_type ch) override {
    if (traits_type::eq_int_type(ch, traits_type::eof()))
      return traits_type::not_eof(ch);
    if (!m_file || std::fputc(ch, m_file) == EOF)
      return traits_type::eof();
    ++m_expected_bytes;
    return ch;
  }
  int sync() override { return m_file && std::fflush(m_file) == 0 ? 0 : -1; }

  std::FILE* m_file = nullptr;
  std::uintmax_t m_expected_bytes = 0;
  std::string m_path;
  std::ostream m_stream;
};
} // namespace lbm3d
#endif
