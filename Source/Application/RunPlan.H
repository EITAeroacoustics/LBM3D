#ifndef LBM3D_RUN_PLAN_H_
#define LBM3D_RUN_PLAN_H_

namespace lbm3d {
struct CaseInput;
namespace input {
class InputSession;
}

// Collective on the full AMReX communicator, with the default parallel
// context active. Mapping, IBM routes and run control share its rank IDs.
// Both user entry points plan the same run. Only execution allocates AA state.
void RunPackage(CaseInput&& source, input::InputSession const& session);
} // namespace lbm3d
#endif
