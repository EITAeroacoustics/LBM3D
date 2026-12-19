# M3 短程复核摘录

数据来自同一集成候选的工作站运行。各输出的测试范围见 [M3 记录](M3.md)。

## 冻结归档与运行程序

```text
[identity]
PASS exaflow-les-baseline-20261219 .
PASS exaflow-les-baseline-20261219 dist
PASS exaflow-les-baseline-20261219 runtime
PASS exaflow-les-baseline-20261219 logs
PASS exaflow-les-baseline-20261218 dist
PASS exaflow-les-baseline-20261218 runtime
844bb093035e981995b0c0bc05bcea924fa5a1de
8b6b3e706ac8cd337e91e5405713249a412998fb
PASS frozen collision, planar and single-level sources
PASS main output, sampling and FW-H sources
[replay]
Source/LBM3D/Smagorinsky.H: OK
Source/LBM3D/RelaxationPolicy.H: OK
Source/LBM3D/PhysicsParameters.H: OK
Source/LBM3D/Collision.H: OK
Source/LBM3D/Moments.H: OK
C archive verified, 45838 time steps, 24 spectra
h48 low [4.9429, 0.0889, -0.1798]
h48 high [4.9106, 0.0634, -0.1803]
('high_u', 3.797153252676275)
long low [0.8642, 0.4506, -0.1978]
long high [0.8799, 0.4707, -0.1975]
{'rho': 0.07187696268253556, 'u': 0.0012557597238905362, 'w': 5.611895845004263e-05}
('high_u', 3.3219110120576185)
reverse low [0.8454, 0.4318, -0.1998]
reverse high [0.8881, 0.4848, -0.2005]
{'rho': 0.06881371789924344, 'u': 0.0012923615907682786, 'w': 5.715078815277907e-05}
('low_u', 3.232345509399566)
W2.2 profile and margin replay passed
```

## 分块统计与动量收支

```text
[windows3]
h48 {"bulk_error": 0.002513975116374967, "cf_error": -0.006166164991691425, "balance": -6.527625107111135e-10, "balance_z": -2.9180329539751246e-10, "low_cf": -0.004776357717791613, "low_u": 0.0073707056135336926, "low_shear": 0.011625135685501211, "high_cf": -0.007555972265591238, "high_u": 0.008985750157273596, "high_shear": 0.008175804914444248, "blocks": 30, "jackknife": 7, "cv_closure": 1.1217486162173884e-08}
long {"bulk_error": -0.004466564171427323, "cf_error": 0.009713897825968765, "balance": -1.0552241302974608e-09, "balance_z": -7.544562636322429e-10, "low_cf": 0.00886640841132813, "low_u": 0.015397065686573503, "low_shear": 0.0017908450524837193, "high_cf": 0.010561387240609399, "high_u": 0.014939610254154197, "high_shear": 0.0030007433212824574, "blocks": 50, "jackknife": 5, "cv_closure": 1.9756284608263286e-08}
reverse {"bulk_error": -0.004326102590376357, "cf_error": 0.00922242032609466, "balance": 1.260919590961862e-09, "balance_z": -3.5326002214812163e-10, "low_cf": 0.006918066269207213, "low_u": 0.015459896987013092, "low_shear": 0.0008060539375382538, "high_cf": 0.011526774382982108, "high_u": 0.014333009283823766, "high_shear": 0.005126022675553696, "blocks": 50, "jackknife": 5, "cv_closure": 2.3928885484192364e-08}
```

## 成熟断点续算对照

```text
[matb]
h48 {"AA": "4cdb18a74c49c5df5768147acea2d6e973f662c7e5fa7d9000e7d1857a320ea1", "rows": 492, "max_ma": 0.1664629930713133, "max_balance": 1.0761852542451322e-06, "endpoint": 1.3877787807814457e-17, "reference": {"PLANAR_PROFILE": 3.1086244689504383e-15, "PLANAR_WALL_TARGET": 0.0, "PLANAR_WALL_ACTUAL": 0.0, "PLANAR_WALL_UNITS": 0.0}, "repeat": {"PLANAR_PROFILE": 2.9976021664879227e-15, "PLANAR_WALL_TARGET": 0.0, "PLANAR_WALL_ACTUAL": 0.0, "PLANAR_WALL_UNITS": 0.0}}
long {"AA": "7a9eee4d21fa41da0b400fc4452041ef517177891df86e3fa658e5d2e54227bc", "rows": 362, "max_ma": 0.20871870834602843, "max_balance": 1.212209678469467e-06, "endpoint": 1.3877787807814457e-17, "reference": {"PLANAR_PROFILE": 1.3322676295501878e-15, "PLANAR_WALL_TARGET": 0.0, "PLANAR_WALL_ACTUAL": 0.0, "PLANAR_WALL_UNITS": 0.0}}
reverse {"AA": "53a4213f2bd6b6688aea9b4d353dd1b4effe8d919824ea3323a22a6c06666c19", "rows": 362, "max_ma": 0.2081400854482527, "max_balance": 1.2377063650648168e-06, "endpoint": 8.131516293641283e-20, "reference": {"PLANAR_PROFILE": 1.3322676295501878e-15, "PLANAR_WALL_TARGET": 0.0, "PLANAR_WALL_ACTUAL": 0.0, "PLANAR_WALL_UNITS": 0.0}}
```

## 固定 STL 与旧包

```text
[cross-final]
rho: 3584 nodes -> 3586 facets
PASS runtime 2->1 four levels, metrics, mass, loads, plane, surface geometry
rho: 3584 nodes -> 3586 facets
PASS install 1->2 four levels, metrics, mass, loads, plane, surface geometry
[rejectcpu]
V23 EB2 block: unsupported EB block schema, regenerate the fixed STL package without curved wall sampling or guards
V23 EB2 block: unsupported EB block schema, regenerate the fixed STL package without curved wall sampling or guards
[rejectgpu]
V23 EB2 block: unsupported EB block schema, regenerate the fixed STL package without curved wall sampling or guards
V23 EB2 block: unsupported EB block schema, regenerate the fixed STL package without curved wall sampling or guards
[t70]
sphere 1->4 0.996s V23 n=2 sources=1711 boundaries=764 multiple=0 area=125.6001639 max_repeat=0 volume=132.2443324
sphere 2->1 0.855s V23 n=2 sources=1711 boundaries=764 multiple=0 area=125.6001639 max_repeat=0 volume=132.2443324
sphere 4->2 0.794s V23 n=2 sources=1711 boundaries=764 multiple=0 area=125.6001639 max_repeat=0 volume=132.2443324
sphere 2->4 1.797s V23 n=4 sources=1711 boundaries=764 multiple=0 area=125.7752792 max_repeat=0 volume=132.5520187
sphere 4->2 5.724s V23 n=8 sources=1711 boundaries=764 multiple=8 area=125.832875 max_repeat=1.067154549e-16 volume=132.6252606
corner 1->2 1.179s V23 n=4 sources=626 boundaries=226 multiple=30 area=54.89127416 max_repeat=0.3225241666 volume=23.92463253
corner 4->1 0.804s V23 n=4 sources=626 boundaries=226 multiple=30 area=54.89127416 max_repeat=0.3225241666 volume=23.92463253
corner 2->4 3.427s V23 n=8 sources=626 boundaries=226 multiple=60 area=55.37269969 max_repeat=0.2693425298 volume=23.98127385
u 3->4 0.826s V23 n=4 sources=614 boundaries=226 multiple=90 area=54.60922832 max_repeat=0.4032258809 volume=20.00723032
u 2->4 3.397s V23 n=8 sources=614 boundaries=226 multiple=170 area=55.29207588 max_repeat=0.3645831832 volume=20.06070966
aligned 2->4 0.904s V23 n=4 sources=306 boundaries=222 multiple=16 area=55.86917839 max_repeat=0.1935483871 volume=24.015625
aligned 2->4 3.130s V23 n=8 sources=306 boundaries=222 multiple=32 area=55.93068295 max_repeat=0.1732283465 volume=24.00390625
open 2->4 0.935s V23 n=4 sources=626 boundaries=226 multiple=30 area=54.89127416 max_repeat=0.3225241666 volume=23.92463253
V23 empty owners passed
V23 rejection checks passed
[t67]
SURFEL_CENTROID_DENSITY_PASS steps=0 ranks=(1, 2)
SURFEL_CENTROID_DENSITY_PASS steps=2 ranks=(1, 2)
```

## 科学场与探针

```text
[pv78]
ParaView (5, 10)
s0-r1 center_y.xdmf 3248 3428 0.9999999997889975 0.9999999997889975 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) 7eff98b3cafc4c0e3a960fa1dbb3f370bd1cb8f911849a7d3ecf02ad53f9796f
s0-r1 center_z.xdmf 3248 3428 0.9999999997889975 0.9999999997889975 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 6bd6245fe2db16b9a69b6fb2cb1362b7e68064ffe73ddbe504dccfa71bd01075
s0-r1 surface.xdmf 10544 10542 0.9999999997889958 0.9999999997889991 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) c1557327196dd710aaade48b16305b73d4a582bf95c2274ecfac6f7bdd71ff95
s0-r2 center_y.xdmf 3248 3428 0.9999999997889975 0.9999999997889975 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) 7eff98b3cafc4c0e3a960fa1dbb3f370bd1cb8f911849a7d3ecf02ad53f9796f
s0-r2 center_z.xdmf 3248 3428 0.9999999997889975 0.9999999997889975 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 6bd6245fe2db16b9a69b6fb2cb1362b7e68064ffe73ddbe504dccfa71bd01075
s0-r2 surface.xdmf 10544 10542 0.9999999997889958 0.9999999997889991 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) c1557327196dd710aaade48b16305b73d4a582bf95c2274ecfac6f7bdd71ff95
s1-r1 center_y.xdmf 3248 3428 0.978005632729037 1.022810267400928 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) 03315f4b3bd125d93891286a89c1dd676ae33d9bf0f8a99e8ad2019acfdb4f88
s1-r1 center_z.xdmf 3248 3428 0.978005632729037 1.022810267400928 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 762b24d6ad84350a62c1ccd03fa93e1ccc146ccec9c105ba51a52be2617a5e62
s1-r1 surface.xdmf 10544 10542 0.978803568449895 1.0220246201075194 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) 7f608b53e9d4452d3ab7f44a6758a9a4ff4056ec50304f0311f5dbcc29d77e2c
s1-r2 center_y.xdmf 3248 3428 0.978005632729037 1.022810267400928 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) 03315f4b3bd125d93891286a89c1dd676ae33d9bf0f8a99e8ad2019acfdb4f88
s1-r2 center_z.xdmf 3248 3428 0.978005632729037 1.022810267400928 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 762b24d6ad84350a62c1ccd03fa93e1ccc146ccec9c105ba51a52be2617a5e62
s1-r2 surface.xdmf 10544 10542 0.978803568449895 1.0220246201075194 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) 7f608b53e9d4452d3ab7f44a6758a9a4ff4056ec50304f0311f5dbcc29d77e2c
s2-r1 center_y.xdmf 3248 3428 0.9885032707206849 1.012465641666495 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) a3751a9ac8302729be3a85ec8699f1f7c7fa351505817d0e3d4ff93c104a5642
s2-r1 center_z.xdmf 3248 3428 0.9885032707206849 1.012465641666495 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 0c63bc53e4d942e6a2765c78e8bf20e75018ff7e93a3d31476c58bc72265cb1f
s2-r1 surface.xdmf 10544 10542 0.9894966870851308 1.0113983435069351 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) 97c43dad21c7ba22d78ddda72efb865eb325bc53efaec53476b42cc69951e102
s2-r2 center_y.xdmf 3248 3428 0.9885032707206849 1.012465641666495 (0.0, 32.0, 16.0625, 16.0625, 0.0, 32.0) a3751a9ac8302729be3a85ec8699f1f7c7fa351505817d0e3d4ff93c104a5642
s2-r2 center_z.xdmf 3248 3428 0.9885032707206849 1.012465641666495 (0.0, 32.0, 0.0, 32.0, 16.0625, 16.0625) 0c63bc53e4d942e6a2765c78e8bf20e75018ff7e93a3d31476c58bc72265cb1f
s2-r2 surface.xdmf 10544 10542 0.9894966870851308 1.0113983435069351 (15.25, 16.75, 15.25, 16.75, 15.25, 16.75) 97c43dad21c7ba22d78ddda72efb865eb325bc53efaec53476b42cc69951e102
PASS {'s0': 0.0, 's1': 1.0, 's2': 2.0}
s0-r1 time [0.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.39065091232 19aa0e90e7360c502c8833052c7500a8420820edb84d45a2f8577d110b71d3ce
s0-r2 time [0.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.39065091232 19aa0e90e7360c502c8833052c7500a8420820edb84d45a2f8577d110b71d3ce
s1-r1 time [1.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.390641666505 6f034cb3bbb9d6821cd45986ee6cbee2de70b8c7fb7c36d041c6be1f2b60b8e2
s1-r2 time [1.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.390641666505 6f034cb3bbb9d6821cd45986ee6cbee2de70b8c7fb7c36d041c6be1f2b60b8e2
s2-r1 time [2.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.39063792321 d320b33faff7092eb546d186f21d02cc2534d87dd178f4b221defa2991989bf2
s2-r2 time [2.] regions 4 kinds [ 12288    528    656 117600] valid 118256 plane counts [3248, 3248] volume 32766.390657826116 mass 32766.39063792321 d320b33faff7092eb546d186f21d02cc2534d87dd178f4b221defa2991989bf2
PASS
[t80]
PASS r2
PASS restart
PASS r1
PASS r2_even
PASS zero
PASS snapshot0
PASS snapshot1
PASS snapshot2
PASS snapshot3
PASS snapshot4
PASS snapshot5
[pv80]
ParaView (5, 10)
Independent centroid fits 109 1.7319479184152442e-14
Independent centroid fits 109 1.709743457922741e-14
Independent centroid fits 109 1.7430501486614958e-14
PASS
[t82c]
T82_SELECTED_PASS control
[t82b]
T82_SELECTED_PASS probes restart
```

## 声学

```text
[p6]
0 6 64 2 0.00659631 0.00904529 0.00632027 0.349304 0.00514865
0 6 64 4 0.00659631 0.00330979 0.00632027 0.365611 0.00568073
0 12 32 2 0.00163881 0.0368266 0.0359376 0.079092 0.0174296
0 12 32 4 0.00163881 0.0145244 0.0136368 0.101675 0.00632081
0 12 64 2 0.00163881 0.0088353 0.00795156 0.079092 0.00365257
0 12 64 4 0.00163881 0.00303336 0.00214859 0.0860984 0.00138302
0.2 6 64 2 0.00735995 0.00912718 0.00655202 0.366299 0.00516012
0.2 6 64 4 0.00735995 0.00323703 0.0062997 0.375157 0.00579782
0.2 12 32 2 0.00182384 0.0365198 0.0355558 0.240394 0.0173023
0.2 12 32 4 0.00182384 0.0145075 0.013454 0.311538 0.00636989
0.2 12 64 2 0.00182384 0.00908664 0.00838961 0.0898956 0.00383447
0.2 12 64 4 0.00182384 0.0032664 0.00240835 0.0940288 0.00141057
PASS P6 fixed box
[kit]
archive 9bc1edf80334e0fe8c309167cae8a6156f64c4291337943b9d7b13c1135a185b
PASS fixed 236 b1350599c0059913fb0415bead8cd58115c9c841a9afd5d87635b16e64a0a9ee
PASS rotor 1098 d9ef9c89a67a90de23c6da94518a9902aee7c937e899f1b8ee39b3294dc16bdf
PASS isolated install, rejection, uninstall and retained user file
[p46]
body 2624 3.132624132871523e-15 6.10255749690102e-17 0.0025862794014288593
PASS installed recovery f88733cf36b0dddc310a2dde7256b6d77d808a453e9b2beddb1200fb47af324a 26240
PASS stationary wall integration
```

## 提交前检查

```text
[quality-final]
style passed: 0 C++ and 9 Python files
Source ownership, imports, production links and installed header closure: passed
Ran 169 tests in 21.137s
OK
```
