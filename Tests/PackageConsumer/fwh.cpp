#include <JointSurfacePlan.H>

int main() {
  // Pull the installed implementation into the link without a flow fixture.
  volatile auto publish = &lbm3d::surface::JointSurfacePlan::Publish;
  volatile auto finish = &lbm3d::surface::JointSurfacePlan::Finish;
  return publish == nullptr || finish == nullptr;
}
