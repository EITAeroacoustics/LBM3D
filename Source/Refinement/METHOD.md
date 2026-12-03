# Fixed local refinement: working contract

This branch starts an independent P2-VR path while Surfel IBM development is
paused. A V9 case package stores a fixed, rectangular 2:1 region and a separate
four-component `InitialMacros_1` VisMF. Each level is read with its current
`DistributionMapping`; the package's saved mapping is used only when rank
hardware signatures match. The fine region stays at least two coarse cells
inside the physical domain. There is no runtime regridding.

Each level owns one 19-component AA distribution and its own step count. The
coarse level advances once for every two fine steps. With acoustic scaling,
`dt_f = dt_c/2`; the same dimensionless viscosity gives
`tau_f - 1/2 = 2(tau_c - 1/2)`. The current coarse-to-fine prototype reconstructs
physical populations from each AA parity, interpolates the coarse old/new
states in time and space, and scales the nonequilibrium part by
`tau_f/(2 tau_c)`. It writes only missing incoming fine populations at the
correct odd/even AA storage locations. Fine-to-coarse restriction averages
eight physical fine populations per coarse cell and writes them through the
coarse level's current AA storage mapping. The prototype currently requires
zero body force.

**This is not yet a usable multilevel solver.** The two fine substeps' outgoing
directional fluxes are not matched to the coarse incoming fluxes. A 64³ TGV
development run with a central 32³ coarse-cell region shows a composite
relative mass drift of `1.75e-7` after 100 coarse steps. The current executable
rejects V9 packages. A periodic uniform field is only a basic indexing/parity
check; it does not validate interface conservation.

## Selected interface route

The target is a cell-centred, conservative volumetric interface, following the
publicly documented Explode/Coalesce principle rather than accepting the
interpolation prototype above. A physical D3Q19 population is a density per
voxel; its conserved amount is voxel volume times that population. At 2:1,
one coarse voxel contains eight fine voxel volumes and one coarse step contains
two fine steps. Transfer each directional population by volume, so summing over
the eight children or the two substeps preserves mass and momentum before
FP32 deviation encoding. Collision remains the existing BGK operator.

`VolumetricTransfer.H` now supplies a conservative uniform or linear
Explode formula and eight-child Coalesce for physical FP64 populations. The
GPU contract checks per-direction mass/momentum, two fine advections against
one coarse advection for all D3Q19 directions, and device execution. The
existing diagnostic restriction uses Coalesce, but the current coarse/fine
path still uses interpolated incoming populations and is **not** a conservative
interface.

The full interface must add a one-coarse-voxel overlap band, including edge
and corner cells. Fine populations in that band advect during both fine
substeps but do not collide; only the inner fine voxels collide. Coarse
post-collision populations whose next coarse voxel is represented by the
fine grid are removed from coarse evolution and Exploded into the overlap.
After two fine advections, outgoing fine populations are Coalesced into their
coarse interface voxels and removed from the fine evolution. This routing
must use physical `f_q` at the correct AA parity, with interface-only scratch
and one writer per destination slot. A one-layer ghost fill or averaging the
whole covered coarse region cannot replace the overlap band: diagonal
directions can enter and leave near an interface corner within the two fine
substeps.

Next: implement and test the overlap-band directional routing; require a
closed per-direction volume ledger for faces, edges and corners before
connecting it to the AA step schedule. Then check static uniform flow,
traveling populations, TGV composite mass/momentum and full-fine reference,
1/2/4-rank field consistency, and peak memory. Only after those gates should
the production Driver accept V9 packages. A linear conservative Explode
profile is the accuracy target; uniform Explode is only the first routing
check.

The [AMReX fixed hierarchy tutorial](https://amrex-codes.github.io/amrex/tutorials_html/AMR.html)
provides mesh, distributed data, and time-step structure. The conservative
cell-centred transfer principles are documented by
[Chen et al.](https://www.sciencedirect.com/science/article/pii/S0378437105009696)
for PowerFLOW and by
[Rohde et al.](https://sites.ualberta.ca/~jos/pbl/ijnmf51p439.pdf). Neither a
generic scalar `FillPatchTwoLevels` nor scalar reflux alone defines the D3Q19
AA interface algorithm.
