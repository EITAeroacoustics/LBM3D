# 短程核对记录

```text
Runtime SHA-256
acff38678996f7a7f39ea758dc1a2ea5ded99fc4c2fc6c482e5e91e48413752e  exaflow
6a4f53261c850e0bd31e27400dd82d3863c9434c2d1b9a5e83611c9615ccba06  exaflow_preprocess
66acff601e143d91f93d9f762ab033eb6f77642dd3be794d356fd3df605cf2d4  lbm3d_layout

A5
Source/LBM3D/Smagorinsky.H: OK
Source/LBM3D/RelaxationPolicy.H: OK
Source/LBM3D/PhysicsParameters.H: OK
Source/LBM3D/Collision.H: OK
Source/LBM3D/Moments.H: OK

W2.2 C expected.json
{
  "h48/spalding": "a6f1700f5f39f3fabba6b4b9034cb4e72d6186fbb9c89532806e787816a2a074",
  "h35/spalding": "6b83eab71945fe818c9be4e436312e44042ad46cab6ced8e6aea7651bd4f7d77",
  "h35/odd": "2b1fc884f69f01778e81ab23679190a509ab6ffd34f0d293259bdf0370385d25",
  "reverse/spalding": "4e50e8c89dc0a576c5eeb43fcb81059e0c399383ae85dfb9dd06ecafa0b68304",
  "192/laminar": "bc7f9804f4931b64eedad056369012e495bd018ae4df5909d7eb5b164932040b",
  "192/smagorinsky": "e9902a19edf4f833f1ccca81c34e7f85bdcae59b0a7bea1238be0654115f2da1",
  "256/laminar": "468fd4ddb4689c1b6c0c97a23484b2032b276ecbabc9d9995b421e25df6ba1e9",
  "256/smagorinsky": "c4964db9e5a9a067c10510e0d2bdbdefb1abfa9f55a89577ff30f204b4b7f39a"
}

Cross-check
h48/spalding a6f1700f5f39f3fabba6b4b9034cb4e72d6186fbb9c89532806e787816a2a074
h35/spalding 6b83eab71945fe818c9be4e436312e44042ad46cab6ced8e6aea7651bd4f7d77
Peer/1 -> LES/2 -> Peer/1 OK
Excluded wall inputs rejected
reverse/spalding 4e50e8c89dc0a576c5eeb43fcb81059e0c399383ae85dfb9dd06ecafa0b68304
192/laminar bc7f9804f4931b64eedad056369012e495bd018ae4df5909d7eb5b164932040b
192/smagorinsky e9902a19edf4f833f1ccca81c34e7f85bdcae59b0a7bea1238be0654115f2da1
256/laminar 468fd4ddb4689c1b6c0c97a23484b2032b276ecbabc9d9995b421e25df6ba1e9
256/smagorinsky c4964db9e5a9a067c10510e0d2bdbdefb1abfa9f55a89577ff30f204b4b7f39a
All eight AA digests match W2.2 C

style passed: 102 C++ and 20 Python files
Source ownership, imports, production links and installed header closure: passed
Ran 169 tests in 19.939s
OK

SMAGORINSKY samples=14 passed
A5 model input checks passed
PASS-models
valid: passed
valid_composite_r2: passed
invalid_composite_r2: passed
partial_metrics: passed
partial_metrics_r2: passed
nonfinite: passed
negative: passed
negative_with_metrics: passed
nonfinite_with_summary: passed
nonfinite_r2: passed
PASS-T17

t73
{"steps": 20, "polygons": 3714, "max_abs_static_pressure_error": 6.208822900255484e-10, "max_abs_static_load": 5.551115123125783e-17, "max_abs_mirrored_pressure_difference": 7.771561172376096e-16, "max_abs_xy": 2.6095391039010485e-17, "max_abs_z": 1.6653345369377348e-16, "first_force_z": 0.024337334187030935, "final_force_z": 0.005962704372858507}

t75
refined=False Smagorinsky restart exact, model mismatch rejected
MPI-IO and HDF5 V1 checkpoints rejected
refined=False step=1 2->1 weighted_sfc exact
refined=False step=2 2->1 weighted_knapsack exact
refined=False step=3 2->2 automatic exact
refined=True Smagorinsky restart exact, model mismatch rejected
refined=True step=1 2->1 weighted_sfc exact
refined=True step=2 2->1 weighted_knapsack exact
refined=True step=3 2->2 automatic exact

t77
mpio 2 -> 1 blocks 8 sha256 b5df30aa3a7255a334a8df2cd4f820a05ef0c5662474b2d158ed0b42cccdae3f

t84
T84 PASS level=0 steps=0..6 ranks=(1, 2) restart=2->1
T84 PASS level=1 steps=0..6 ranks=(1, 2) restart=2->1

planar-final
PASS default vs zero Cs, distinct identity and same_cell restart
PASS planar LES: identical AA, FW-H restart 1->2, XDMF, model and extension checks

p3
PASS 1->2->1 steps 3 and 6, ignored altered tail, two boxes
PASS zero prefix, history-only continuation, default cadence and file protection
PASS inferred type, alignment, zero window, byte budgets, duplicate warning and type conflicts
PASS xyz cylinder alignment, closure, panel geometry and 2->1 restart
PASS reversed surface declarations and support before history
PASS rejected changed cadence, geometry, disabled, obsolete spacing, collision, duplicate, damage, missing parent

p4
PASS mixed authorized prefix, alias protection and 2->1 restart

p5
PASS off
PASS box 1->2 restart at 3 through 6
PASS two fixed walls 2->1 restart, duplicate/missing rejected
PASS parent
PASS raw
PASS absolute
PASS restart
PASS panels 2626 max velocity error 1.734723475976807e-18
PASS rejected wrong_changed
PASS rejected wrong_absolute
PASS rejected damaged_prefix
PASS rejected unknown
PASS rejected mismatch
```
