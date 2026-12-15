#include <InputSession.H>

namespace lbm3d::input {
InputSession::InputSession(int& argc, char**& argv, Stage stage,
                           ReadOptions extra,
                           CheckRestartLocation check_restart_location) {
  Configure(argc, argv, stage, extra, check_restart_location);
}
} // namespace lbm3d::input
