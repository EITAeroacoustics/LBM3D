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
rejects V9 packages. The next work is an interface-only mass/momentum flux
register, physical-interface and full-fine reference tests, then the production
Driver path and memory/performance checks. A periodic uniform field is only a
basic indexing/parity check; it does not validate interface conservation.

The [AMReX fixed hierarchy tutorial](https://amrex-codes.github.io/amrex/tutorials_html/AMR.html)
provides mesh, distributed data, and time-step structure. The conservative
cell-centred transfer principles and the need to account for directional
interface fluxes are discussed by
[Rohde et al.](https://sites.ualberta.ca/~jos/pbl/ijnmf51p439.pdf). Neither a
generic scalar `FillPatchTwoLevels` nor scalar reflux alone defines the D3Q19
AA interface algorithm.
