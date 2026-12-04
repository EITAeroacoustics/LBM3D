# Fixed local refinement: numerical contract

V10 and V11 case packages store one or more fixed, rectangular, nested 2:1
regions and a separate four-component `InitialMacros_<level>` VisMF for each
fine level. Each level is read with its current `DistributionMapping`; the
package's saved mapping is used only when rank hardware signatures match.
Each child region stays at least two parent-level cells inside its parent's
valid region. V10 contains no Surfel; V11 places static Surfels only on the
finest level. There is no runtime regridding.

V12 permits a fixed sparse set of aligned boxes on each fine level. The
coarsened child footprint, rather than its bounding box, defines which parent
cells are covered. `CoarseFineBoundary` constructs a one-parent-cell shell on
both the exterior and any interior coarse islands. Local device masks mark
valid parent storage, uncovered parent donors, and valid fine cells separately;
the distinction matters because an even AA outgoing slot may lie in a parent
cell covered by the child while its donor remains uncovered. All fine boxes
must consist of complete 2×2×2 children, and every covered parent cell must
have two valid parent cells of margin. Sparse shell numerics and performance
must pass the same 1/2/4-rank AA and conservation gates before a V12 sphere
run is considered accepted.

The donor gradient may use neighbors within one parent cell of the complete
interface shell. Its eligibility mask is built from the shell union, not the
individual shell box, so repartitioning the same coverage cannot change the
linear reconstruction near a box seam.

At a concave fine boundary, a directional population can leave the valid fine
region for one virtual fine cell and reenter on the second fine hop. The
half-step ghost fill uses the coarse virtual-cell outgoing population: the
first fine-step outgoing value from the valid source has only reached the
virtual cell at that time. The full-step incoming route carries that saved
value across the virtual cell to the reentry target. Using it already in the
half-step fill would advance the same value one fine step too early. This
distinction does not arise for a single filled rectangular patch.

The two-cell inset is a stencil and routing requirement, not a universal
minimum patch width. Adjacent ratios are fixed at 2:1; the number of levels
sets the finest time step and the sum of level substeps. Patch width and the
distance from a feature to an interface must be chosen from that case's flow
length scale and error study. The four-level 16-cell patch checks hierarchy
correctness; it does not meet the TGV density accuracy gate. A 32-cell patch
reduces that error at fixed physical times, while the four-level 64-cell TGV
passes the documented full-fine reference gate. This does not establish a
universal cell-count threshold for other flows.

An extreme four-level layout with a 2³-cell finest patch (one covered parent
cell per axis) passed 0/1/2/10 coarse-step, 1/2/4-rank byte-identity,
composite conservation, and active-population positivity checks. This tests
the implementation at that narrow layout; it is not a physical-resolution
recommendation.

For `L` total levels, the finest spacing and time step are `2^(L-1)` times
smaller than on L0. Refining a fixed physical volume once gives eight times
as many cells and two substeps per parent step, so its local advance work can
grow about sixteenfold. The preprocessor requires explicit nested regions and
does not add levels automatically; keep them around the resolved flow feature
and measure both interface error and memory cost for the target case.

Each level owns one 19-component AA distribution and its own step count. Each
adjacent pair uses the same interface module: a parent level advances once
for every two child steps, recursively through the hierarchy. With acoustic scaling,
`dt_f = dt_c/2`; the same dimensionless viscosity gives
`tau_f - 1/2 = 2(tau_c - 1/2)`. The interface requires
zero body force and retains the fine patch as the entire active fine region.

The previous interpolation/restriction prototype had a composite relative
mass drift of `+1.75e-7` after 100 coarse TGV steps. Uniform volumetric
transfer reduced that diagnostic to about `+2.50e-11` on 1/2/4 ranks, but
its 64³ TGV density and velocity errors against a full-fine 128³ reference
exceeded even the single-level coarse errors. The accepted interface uses
a conservative linear donor reconstruction. Its full-fine TGV accuracy gate
applies to fixed, all-periodic, unforced refinement without Surfels. V11 has
passed a separate short-run structural and numerical gate with a finest-level
Surfel and an x-open/y,z-periodic boundary combination; sphere flow accuracy
and dynamic regridding remain unvalidated.

## Finest-level Surfel in V11

The preprocessor generates each level's macro field in turn. On the finest
level it also clips a complete convex surface, checks that the surface lies
more than two fine cells inside the patch, and writes per-box Surfel records
under `Level<N>/Surfels` before the package `Complete` marker. The Header
records `surfel_level=N`; distributed reads use the current mapping. Fluid
volume records stay two fine cells from the patch edge, while support and AA
slot cells stay inside the finest valid region. IBM sampling, bounce, and
scattering are applied only on that level. Cross-level Surfel routing is not
implemented.

For x-low velocity inlet and x-high density outlet, y and z remain periodic.
The optional sponge width is stored in L0 cells and applied only on L0. The
first refined patch is separated from both sponge layers by at least one
undamped L0 cell, so the fine solver does not cover damped coarse cells with
an undamped model.
All levels still use zero body force. These are current V11 interface and
geometry constraints, not a universal minimum patch thickness. The width of
each physical patch and the surface-to-interface distance must be selected
using interface location, flow features, and convergence of force and wake
diagnostics.

The [V11 refined sphere contract](../../Benchmarks/RefinedSphere3D/README.md)
passed on the GPU workstation for 0/1/2/10 coarse steps and 1/2/4 MPI ranks:
all 19 stored populations of every valid level are byte-identical across
ranks, composite fluid mass and accumulated loads pass the contract, and the
V10 zero-Surfel regression passes. Integrated T23/T24 regressions also pass.
This does not establish Re=250/100/300 sphere accuracy, drag, wake, or
shedding behavior.

## Selected interface route

The target is a cell-centred, conservative volumetric interface, following the
publicly documented Explode/Coalesce principle rather than accepting the
interpolation prototype above. A physical D3Q19 population is a density per
voxel; its conserved amount is voxel volume times that population. At 2:1,
one coarse voxel contains eight fine voxel volumes and one coarse step contains
two fine steps. Transfer each directional population by volume, so summing over
the eight children or the two substeps preserves mass and momentum before
FP32 deviation encoding. Collision remains the existing BGK operator.

`VolumetricTransfer.H` supplies conservative uniform or linear Explode and
eight-child Coalesce for physical FP64 populations. The GPU contract checks
per-direction conservation, two fine advections against one coarse advection,
and device execution. The coupled implementation now uses linear Explode,
with centered coarse donor gradients where both neighbors are outside the
fine-covered region and one-sided gradients next to that region. No gradient
reads a covered coarse cell as its donor. A common slope factor per donor and
direction keeps all eight reconstructed child populations positive when the
donor is positive, without changing their mean. It captures the coarse
post-collision outgoing `f_q` from the completed AA storage parity; the first
and second fine substeps receive the
appropriate one-hop and two-hop coarse donors. The first fine step's outgoing
`f_q` is saved before the next collision. The second step's outgoing
`f_q` is gathered from the unique FAB that owns its valid source, then
routed by direction. Generic copying from overlapping fine ghost cells is
invalid: an unwritten duplicate caused nondeterministic mass drift.

For each coarse cell immediately outside the fine patch and each `q`, the
eight target fine subvolumes are traced backward through two fine steps.
Their sources are either a second-step fine outgoing population, a
first-step fine outgoing population, or an Exploded coarse outgoing
population. Coalescing these eight values overwrites the coarse cell's
physical `q` at its AA parity-specific slot. This also replaces false
coarse populations propagated from coarse cells covered by fine cells.
The coordinate trace includes face, edge, corner, and enter-then-exit paths.
The virtual one-coarse-cell outer band does not collide at the fine time
step; only the active fine patch collides. Coarse donor snapshots, fine
outgoing staging, and incoming routes now use only this outer interface shell.
Their storage grows with patch surface area; the active 19-component fine
distribution still grows with patch volume. Directional one-component route
buffers are allocated once per interface and reused each step. Independent
direction buffers are produced before one GPU synchronization, then copied in
their original direction order; AA storage values are unchanged.

The shell owner is chosen from the ranks that supply its coarse and fine
19-component snapshots. For each shell box, the plan counts source valid
cells inside the two-cell snapshot reach and selects the rank with the most
cells. A tie keeps the initial AMReX owner when it is among the maxima;
otherwise the lowest-rank maximum wins. This uses the actual level
mapping and applies to any partition direction. The shell geometry and AA
slots do not change. During plan construction, coverage differences use the
existing `BoxArray` objects instead of rebuilding them for each box.
The owner choice is local to each shell box; it does not limit shell work or
memory per rank, so performance must be checked for each new layout.

On a coarse step that completes in even AA storage, all 19 restricted
directions target the same unshifted shell layout. One GPU kernel evaluates
each direction in its original order for every shell cell, then copies the
19-component shell to the coarse level once. Odd AA restriction keeps its
direction-specific buffers and copies because each destination is shifted by
that direction; all buffers are produced before one synchronization.

The coarse shell has two ghost cells. During the half step, each coarse donor
lies in its shell box, so the current one-neighbor gradient and AA slot shift
reach at most two cells beyond that box. During the full step, the donor can
be one coarse cell from the routing shell box, in the direction opposite `q`;
the AA shift cancels that offset before the one-neighbor gradient is read.
During Coalesce, donor `s=target-q` is at most one cell from the shell target,
and its gradient reaches at most two. A three-point one-sided stencil can
reach a third ghost cell and requires a larger snapshot or a new route.

The [refinement validation record](../../Benchmarks/Refinement/README.md)
covers the directional volume ledger, face/edge/corner perturbations at all
three interfaces of four levels, composite conservation, positive active
populations, full-fine reference and spatial convergence, 1/2/4-rank
whole-field byte identity, memory, and pure-step performance. The 16-cell
TGV density failure remains recorded alongside the 64-cell passing case.

The [AMReX fixed hierarchy tutorial](https://amrex-codes.github.io/amrex/tutorials_html/AMR.html)
provides mesh, distributed data, and time-step structure. The conservative
cell-centred transfer principles are documented by
[Chen et al.](https://www.sciencedirect.com/science/article/pii/S0378437105009696)
for PowerFLOW and by
[Rohde et al.](https://sites.ualberta.ca/~jos/pbl/ijnmf51p439.pdf). Neither a
generic scalar `FillPatchTwoLevels` nor scalar reflux alone defines the D3Q19
AA interface algorithm.
