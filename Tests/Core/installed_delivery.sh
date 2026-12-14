#!/usr/bin/env bash
# Linux/Open MPI workstation. Run from a fresh directory with an unpacked bundle.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ $# == 2 && $2 != --short ]]; then
    echo "Usage: $0 BUNDLE [--short]" >&2
    exit 2
fi
cases=(UniformFlow WallComparison ChannelWMLES TGV3D SquareDuct FixedSTL NonconvexSTL RefinedTGV RefinedSphere3D)
reuse_steps=(2 3)
if [[ ${2:-} == --short ]]; then
    reuse_steps=(1 2)
else
    cases+=(SquareDuctScaling)
fi
bundle=$(realpath "${1:?path to installed bundle}")
mkdir work
box=(bwrap --die-with-parent --clearenv --setenv HOME /tmp
    --setenv PATH /opt/lbm3d/bin:/usr/bin --setenv OMP_NUM_THREADS 2
    --setenv CUDA_VISIBLE_DEVICES 0 --setenv LANG C --proc /proc --dev /dev
    --tmpfs /tmp --ro-bind /sys /sys --ro-bind /etc /etc
    --ro-bind /usr/lib64 /usr/lib64 --symlink usr/lib64 /lib64
    --symlink usr/lib /lib --symlink usr/bin /bin
    --ro-bind /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu
    --ro-bind /usr/local/cuda/targets/x86_64-linux/lib /usr/local/cuda/targets/x86_64-linux/lib
    --ro-bind /usr/bin/dash /usr/bin/sh --ro-bind /usr/bin/orterun /usr/bin/mpirun
    --ro-bind /usr/bin/orted /usr/bin/orted --ro-bind /usr/share/openmpi /usr/share/openmpi
    --ro-bind "$bundle" /opt/lbm3d)
for device in nvidia0 nvidiactl nvidia-uvm nvidia-uvm-tools; do
    box+=(--dev-bind "/dev/$device" "/dev/$device")
done
isolated() {
    "${box[@]}" --bind "$path" /work --chdir /work "$@" </dev/null
}
launch() {
    isolated mpirun --mca plm isolated --bind-to none -np "$@"
}
for name in "${cases[@]}"; do
    path="$PWD/work/$name"
    prefix=$bundle
    solver=lbm3d
    if [[ $name == SquareDuctScaling ]]; then
        prefix=$bundle/verification
        solver=/opt/lbm3d/verification/bin/lbm3d
    fi
    cp -R "$prefix/share/lbm3d/$name" "$path"
    if [[ ${2:-} == --short ]]; then
        sed -i -E -e 's/^run\.max_steps = .*/run.max_steps = 2/' \
            -e 's/^(probe\.centerline\.|log\.(metrics|progress)_)interval_steps = .*/\1interval_steps = 1/' \
            "$path/run.inputs"
        grep -qx 'run\.max_steps = 2' "$path/run.inputs"
    fi
    isolated sh -ec 'for p in python3 cmake c++ nvcc; do if command -v "$p"; then exit 1; fi; done; test ! -e /home/hanbo'
    before=$(ls -A "$path")
    launch 2 lbm3d_preprocess --check-config preprocess.inputs >"$name-precheck.log" 2>&1
    grep -q 'CONFIG_OK preprocess' "$name-precheck.log"
    test "$before" = "$(ls -A "$path")"
    launch 2 lbm3d_preprocess --config preprocess.inputs >"$name-pre.log" 2>&1
    grep -q 'CASE PACKAGE written=' "$name-pre.log"
    package=$(awk '$1=="package.directory"{print $3}' "$path/preprocess.inputs")
    test -s "$path/$package/Complete"
    if [[ $name == SquareDuctScaling ]]; then
        if launch 1 lbm3d --check-config run.inputs >production-timing.log 2>&1; then exit 1; fi
        grep -q 'LBM_ENABLE_TEST_HOOKS' production-timing.log
        for key in checkpoint.prefix plane.output_file volume.output_file run.progress_interval; do
            cp "$path/run.inputs" "$path/bad.inputs"
            echo "$key = forbidden" >>"$path/bad.inputs"
            if launch 1 "$solver" --check-config bad.inputs >"$key.log" 2>&1; then exit 1; fi
            grep -q 'unknown or inactive key' "$key.log"
        done
        rm "$path/bad.inputs"
    fi
    before=$(ls -A "$path")
    launch 1 "$solver" --check-config run.inputs >"$name-check.log" 2>&1
    grep -q 'CONFIG_OK solve' "$name-check.log"
    test "$before" = "$(ls -A "$path")"
    launch 1 "$solver" --config run.inputs >"$name-run.log" 2>&1
    step=$(awk '$1=="run.max_steps"{print $3}' "$path/run.inputs")
    grep -q "CASE PACKAGE completed step=$step " "$name-run.log"
    case $name in
        TGV3D|RefinedTGV)
            grep -q 'x=periodic/periodic y=periodic/periodic z=periodic/periodic' "$name-run.log" ;;
        SquareDuct|SquareDuctScaling)
            grep -q 'x=no_slip_wall/no_slip_wall y=periodic/periodic z=no_slip_wall/no_slip_wall' "$name-run.log"
            grep -q 'sponge_mode=none' "$name-run.log" ;;
        RefinedSphere3D)
            grep -q 'x=velocity_inlet/density_outlet y=symmetry/symmetry z=far_field/far_field' "$name-run.log"
            grep -q 'sponge_mode=precomputed sparse_cells=10816 ' "$name-run.log" ;;
    esac
    case $name in
        ChannelWMLES)
            grep -q 'x=periodic/periodic y=no_slip_wall/no_slip_wall z=periodic/periodic' "$name-run.log"
            grep -q '^SPALDING ' "$name-run.log" ;;
        WallComparison) test -s "$path/slip.csv" ;;
        UniformFlow) test -s "$path/centerline.csv" ;;
        SquareDuct) test -s "$path/sample_plane.h5" ;;
        SquareDuctScaling)
            grep -q '^LBM_SINGLE_LEVEL_TIMING steps=50 ' "$name-run.log"
            test "$before" = "$(ls -A "$path")" ;;
        TGV3D) grep -q 'LBM_METRICS' "$name-run.log" ;;
        *)
            test -s "$path/center.h5"
            test -s "$path/center.xdmf"
            if [[ $name != RefinedTGV ]]; then
                grep -q '^LBM_IBM_LOAD ' "$name-run.log"
                test -s "$path/surface.h5"
                test -s "$path/surface.xdmf"
            fi ;;
    esac
    echo "$name PASS step=$step"
done

# Change grid in a new package, then change viscosity and stop without rebuilding it.
path="$PWD/work/RefinedTGV"
sed -e 's/= package$/= finer/' -e 's/32 32 32/64 64 64/' \
    -e 's/upper_corner = 64 64 64/upper_corner = 32 32 32/' \
    "$path/preprocess.inputs" >"$path/finer.inputs"
launch 2 lbm3d_preprocess --check-config finer.inputs >finer-check.log 2>&1
test ! -e "$path/finer"
launch 2 lbm3d_preprocess --config finer.inputs >finer-write.log 2>&1
test -s "$path/finer/Complete"
(cd "$path/finer" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >finer.sha256
for step in "${reuse_steps[@]}"; do
    sed -e 's/= package$/= finer/' -e "s/= 0.02$/= 0.0$step/" \
        -e "s/steps = 2$/steps = $step/" -e "s/center.xdmf/finer-$step.xdmf/" \
        "$path/run.inputs" >"$path/reuse-$step.inputs"
    launch 1 lbm3d --check-config "reuse-$step.inputs" >"reuse-$step-check.log" 2>&1
    launch 1 lbm3d --config "reuse-$step.inputs" >"reuse-$step.log" 2>&1
    grep -q "CASE PACKAGE completed step=$step " "reuse-$step.log"
    test -s "$path/finer-$step.h5"
    (cd "$path/finer" && sha256sum --quiet -c ../../../finer.sha256)
done
echo 'RefinedTGV 64^3 PASS grid change and package reuse'
