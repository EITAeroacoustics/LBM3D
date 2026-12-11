#include <CompositeFluidVolumeCorrection.H>
#include <ReflectedTransportCorrection.H>

#include <type_traits>

static_assert(std::is_base_of_v<lbm3d::PopulationStepCorrection,
                                lbm3d::ibm::ReflectedTransportCorrection>);

int main() {
  volatile auto set_collect =
      &lbm3d::ibm::ReflectedTransportCorrection::SetCollectLoads;
  volatile auto missing_mass =
      &lbm3d::ibm::CompositeFluidVolumeCorrection::MissingFluidMass;
  return set_collect == nullptr || missing_mass == nullptr;
}
