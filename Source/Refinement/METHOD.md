# Fixed local refinement: numerical contract

Refined V25 case packages store fixed nested 2:1 regions and a separate
four-component `InitialMacros_<level>/Blocks.h5` field for each fine level. Each level is read with its current `DistributionMapping`.
The package stores geometry and boxes independently of rank ownership.
Each child region stays at least two parent-level cells inside its parent's
valid region. Only the EB2 variant stores static Surfels and reflected
transport records, all on the finest level. There is no runtime regridding.

Sparse Surfel packages permit a fixed set of aligned boxes on each fine level. The
coarsened child footprint, rather than its bounding box, defines which parent
cells are covered. `CoarseFineInterface` constructs a one-parent-cell shell on
both the exterior and any interior coarse islands. AMReX `GetBndryCells`
forms the union. `BoxArray::maxSize` bounds each slab by the maximum child
block dimensions in parent cells. `MakeSimilarDM` assigns the shell near
the parent snapshot donors. Refining the shell preserves its block order
and mapping. Device masks mark valid fine cells and eligible
gradient axes. AA storage may lie in a covered parent cell even when its
physical donor is uncovered. All fine boxes
must consist of complete 2×2×2 children, and every covered parent cell must
have two valid parent cells of margin. Sparse shell numerics and performance
must pass the same 1/2/4-rank AA and conservation gates before a sphere run is considered accepted.

The gradient mask uses the global union of AMReX shell boxes, including
remote segments. One mask ghost cell covers donors for both substeps.
The outgoing snapshot retains two ghost cells for axial differences and AA
storage shifts. Repartitioning does not change the stencil.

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
reduces that error at fixed physical times, while the historical second-order
four-level 64-cell TGV passes the documented full-fine reference gate. This
does not establish a universal cell-count threshold for other flows.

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
exceeded even the single-level coarse errors. Production now uses the Chen reconstruction below. Its full-fine TGV accuracy gate
applies to fixed, all-periodic, unforced refinement without Surfels. Sparse
Surfel packages have passed separate short-run structural and numerical gates
with a finest-level Surfel and x-open boundaries, with either periodic or
far-field y/z faces. Sphere flow accuracy and dynamic regridding remain
unvalidated.

## Finest-level Surfel

The preprocessor writes per-box Surfel, fluid-cell and reflected-transport
records under the finest level before publishing `Complete`. Distributed
reads use the current mapping. Surfel support and AA target slots must remain
inside the finest valid region; cross-level Surfel routing is not implemented.
For x-open cases, V25 can store sparse L0 strengths on open faces and
transverse mirrors with zero normal reference speed. No sponge acts on fine
levels. The first refined patch stays at least one undamped L0 cell from each
sponge region.

## Selected interface route

Production uses the volumetric construction of
[Chen et al. (2006), Eqs. (4)–(7)](https://doi.org/10.1016/j.physa.2005.09.036).
A physical D3Q19 population is a density per
voxel; its conserved amount is voxel volume times that population. At 2:1,
one coarse voxel contains eight fine voxel volumes and one coarse step contains
two fine steps. Transfer each directional population by volume, so summing over
the eight children or the two substeps preserves mass and momentum before
FP32 deviation encoding. Collision remains the existing BGK operator.

`VolumetricTransfer.H` supplies conservative uniform or linear Explode and
eight-child Coalesce for physical FP64 populations. The GPU contract checks
per-direction conservation, two fine advections against one coarse advection,
and device execution. For each outgoing physical population, compute
a centered difference C along each axis only when both neighbors belong to
the interface shell. Missing components are zero. Project before splitting

    G = C - e_q (e_q · C) / (e_q · e_q)
    f_child = f_parent + (±G_x ±G_y ±G_z)/4

The rest direction splits uniformly. Our discrete 3D corner rule also splits
uniformly when at least two face neighbors are covered, including opposite
faces in a one-cell gap. The eight offsets sum to zero. There is no slope
limiter or general positivity guarantee for steep gradients. Monitor the
minimum physical population independently.

The reconstruction captures the coarse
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
Their storage grows with patch surface area. The active fine distribution,
coarse snapshot and restriction result retain all 19 directions. The two
outgoing phases share a ghost-free fine staging array. Only moving directions
cross the interface, so physical direction `q` in 1 through 18 occupies
component `q - 1`. Incoming interpolation writes directly to the local fine
state or to a peer buffer.

### Fine interface exchange

For each non-rest direction q, let A be a valid fine source, B = A + e_q
a virtual cell outside fine coverage, and C = B + e_q. The plans enumerate
intersections of shifted fine boxes with the disjoint shell. Each rank
examines its own fine boxes and fine boxes within two cells of a local shell
box. Global box order, direction order and x-fast traversal agree at both
endpoints. Each link moves one encoded population in each of four phases.

| Phase | Read | Write |
| --- | --- | --- |
| First outgoing | A, opposite(q) in A's FAB | C, q on the shell owning C, or B, q on the shell owning B if C is fine |
| Half incoming | Interpolated at B in direction opposite(q) | B, q in A's FAB ghost |
| Full incoming | Interpolated from C towards A, or the saved population crossing a gap from C | A, opposite(q) in A's valid FAB |
| Second outgoing | B, q in A's FAB ghost | B, q on the shell owning B |

Incoming interpolation traverses the same crossing tiles as the exchange.
The owner of B visits local A links and incoming remote A links together.
For each (B,q), A = B-e_q is unique. Reconstruct opposite(q) from B at
half time and from C at full time unless C is fine. Ranks with no such
tiles skip interpolation and still participate in the exchange.

When C is exterior, the predecessor of the snapshot slot is exterior.
For a reentry slot its predecessor is fine. These cases are disjoint,
even on concave boundaries. Full incoming uses the reverse link's saved
population for reentry before the second outgoing phase can overwrite
that staging slot. The full incoming writes to valid cells and the second
outgoing reads from ghosts. Restriction reads the first or second
outgoing value at the target subvolume in its physical direction.

Each phase groups directions by the actual peer. The sender and receiver
use matching segments bounded by the MPI integer count limit. Only remote
populations pass through pinned host memory. Local links copy on the GPU.
All ranks advance the MPI tag sequence, including those with no links.
The phase waits for its requests and current CUDA stream before reusing
buffers. See the [M4 regression and timings](../../Benchmarks/Refinement/m4_20261213.md).

AMReX `MakeSimilarDM` assigns shell boxes using the parent boxes, their
actual distribution and a one-cell growth vector. The refined shell uses
the same owners. This choice does not bound work or memory per rank.

All eight initial sources of a restriction at T for direction q have the
same coarse index T-e_q. The layout check requires complete 2:1 coverage,
so one bit in the parent shell mask at T-e_q covers all eight initial
sources. The other bits select centered gradient axes. Refining the shell
with one parent ghost cell gives the same extent as adding two fine ghost
cells to its refinement. When the donor is uncovered, only a diagonal
can cross into a covered parent at half time. Read its two intermediate
parent masks once per direction. Each child crosses an axis on its low
side for positive velocity, or its high side for negative velocity.
This rule uses only child offsets and also applies to negative indices.
A static device list groups local coarse shell cells in FAB order.
Each group stores its local FAB id. All groups of a FAB share an AMReX
BoxIndexer and the first group number used to recover their cell offsets.
Each warp handles one direction for up to 32 consecutive entries in
FAB traversal order. For each axis choose child offset 1 if the velocity
component is positive and 0 otherwise. Its half-time source remains in
the uncovered target T. Thus an uncovered initial donor is always needed.
Reconstruct it once before visiting the children. Keep the FP64 child order
even when some subvolumes read a first or second fine outgoing population.
An unshifted AA destination uses one AMReX ParallelCopy of the 19-component
shell. For shifted AA storage, intersect the shell with parent boxes translated
by e_q. Send each result to the owner of T-e_q and write its opposite slot
directly. Refresh the parent halo after all writes.

For an odd completed parent step, an inlet or outlet can own an extrapolated
population in the ghost of the receiving FAB. The valid source slot across a
tangential block boundary still contains the streamed value. Preserve the
off-box physical boundary links that this second forward exchange can reach,
then restore them after it finishes. Reconstructing the boundary again would
use a potentially restricted donor. Checkpoints use the same off-box link
traversal. This local operation sends no additional messages.

For a shell box B, keep the entire donor box spanning B and B+e_s for
snapshot storage component s. For physical direction q, interpolation
and restriction use coarse indices offset by either zero or -e_q per axis.
When s=q the read shifts by e_q. When s=opposite[q] it stays at the donor.
Both cases lie in the same component-specific box including mixed diagonal
offsets and uncovered donors outside the shell.

Only a centered difference can read farther. Both neighbors must belong
to the global shell. Let H bound the shell cells within two cells of B,
including remote boxes and internal holes. An axial sample is stored in
H or H+e_s, depending on AA parity. Intersecting their bounding box with
the donor box grown by one gives the bounding box of G and G+e_s, where
G is H intersected with B grown by one. Because G contains B, all center
reads survive this cut. Both endpoints compute it from the same global
`BoxArray`. The rest direction uses B alone. A parent hit outside
the donor box is clipped to the adjacent face, excluding edge and corner
extensions. Hits overlapping the donors keep one bounding rectangle to
avoid fragmenting the device plan. The shell retains
two allocated ghost cells, but positions outside these bounds are never
read. The AMReX box intersections use only valid parent cells. Coarse and
fine phases share one set of device and pinned host buffers.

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
