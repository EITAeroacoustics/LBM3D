#!/usr/bin/env bash
# Linux/Open MPI workstation. Run from a fresh directory with an unpacked bundle.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ $# == 2 && $2 != --short && $2 != --verification && $2 != --core-only ]]; then
    echo "Usage: $0 BUNDLE [--short|--verification|--core-only]" >&2
    exit 2
fi
cases=(UniformFlow Assembly WallComparison ChannelWMLES TGV3D SquareDuct FixedSTL NonconvexSTL RefinedTGV RefinedSphere3D)
reuse_steps=(2 3)
if [[ ${2:-} == --short ]]; then
    reuse_steps=(1 2)
else
    cases+=(FixedSTL-external SquareDuctScaling)
fi
bundle=$(realpath "${1:?path to installed bundle}")
# Inspect the unpacked tree, including dangling links that test -e misses.
for retired in {bin,verification/bin}/lbm3d_{solver,preprocess}_contract \
               bin/lbm3d bin/lbm3d_preprocess verification/bin/lbm3d \
               verification/bin/lbm3d_verify.py share/lbm3d verification/share/lbm3d; do
    if [[ -e "$bundle/$retired" || -L "$bundle/$retired" ]]; then
        echo "Unexpected retired entry: $retired" >&2
        exit 1
    fi
done
mkdir work
# Mount only the selected runtime, never the build or AMReX source trees.
mpi=$(dirname "$(dirname "$(realpath "$(command -v mpirun)")")")
ucx=$(dirname "$(dirname "$(realpath "$(command -v ucx_info)")")")
test -x "$mpi/bin/prterun"
test -f "$ucx/lib/libucp.so"
box=(bwrap --die-with-parent --clearenv --setenv HOME /tmp
    --setenv PATH "/opt/exaflow/bin:$mpi/bin:/usr/bin" --setenv OMP_NUM_THREADS 2
    --setenv LANG C --proc /proc --dev /dev
    --tmpfs /tmp --ro-bind /sys /sys --ro-bind /etc /etc
    --ro-bind /usr/lib64 /usr/lib64 --symlink usr/lib64 /lib64
    --symlink usr/lib /lib --symlink usr/bin /bin
    --ro-bind /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu
    --ro-bind /usr/local/cuda/targets/x86_64-linux/lib /usr/local/cuda/targets/x86_64-linux/lib
    --ro-bind /usr/bin/dash /usr/bin/sh
    --ro-bind "$mpi/bin" "$mpi/bin" --ro-bind "$mpi/lib" "$mpi/lib"
    --ro-bind "$mpi/share" "$mpi/share" --ro-bind "$mpi/etc" "$mpi/etc"
    --ro-bind "$ucx/lib" "$ucx/lib"
    # PRRTE probes for a launch agent even for a single host. Forbid remote jobs.
    --ro-bind /usr/bin/false /usr/bin/false --setenv PRTE_MCA_plm_ssh_agent /usr/bin/false
    --ro-bind "$bundle" /opt/exaflow)
devices=(nvidia0 nvidiactl nvidia-uvm nvidia-uvm-tools)
if [[ ${2:-} == --verification ]]; then
    devices+=(nvidia1 nvidia2 nvidia3)
    stdlib=$(python3 -S -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')
    box+=(--setenv PYTHONNOUSERSITE 1
        --ro-bind "$(realpath "$(command -v python3)")" /usr/bin/python3
        --ro-bind "$stdlib" "$stdlib")
    # Expose only the two T14 dependencies and their wheel libraries.
    # The verification launcher clears PYTHONPATH for its child processes.
    for module in numpy h5py; do
        package=$(python3 -c "import $module; print($module.__path__[0])")
        for directory in "$package" "$package.libs"; do
            if [[ -d "$directory" ]]; then
                box+=(--ro-bind "$directory" "/usr/lib/python3/dist-packages/${directory##*/}")
            fi
        done
    done
else
    box+=(--setenv CUDA_VISIBLE_DEVICES 0)
fi
for device in "${devices[@]}"; do
    box+=(--dev-bind "/dev/$device" "/dev/$device")
done
isolated() {
    "${box[@]}" --bind "$path" /work --chdir /work "$@" </dev/null
}
# A runtime prefix under /home creates empty ancestors in the sandbox.
# Check the actual mounts, including their permissions, in both delivery modes.
path=$PWD/work
isolated sh -ec '
    while read -r id parent device root mount options rest; do
        case "$mount" in
            "$1/bin"|"$1/lib"|"$1/share"|"$1/etc"|"$2/lib")
                case "$options" in ro|ro,*) ;; *) exit 1 ;; esac ;;
            /home|/home/*)
                echo "Unexpected home mount: $mount" >&2
                exit 1 ;;
        esac
    done < /proc/self/mountinfo
' sh "$mpi" "$ucx"
if [[ ${2:-} == --verification ]]; then
    tool=/opt/exaflow/verification/bin/exaflow_verify.py
    isolated python3 -S "$tool" standard
    isolated python3 -S "$tool" scaling --case scaling --grid 128 --repeats 1 \
        --launch-config /opt/exaflow/verification/share/exaflow/benchmarks/SquareDuctScaling/workstation.json
    test -s work/standard/summary.json
    test -s work/scaling/summary.json
    exit 0
fi
launch() {
    isolated mpirun --bind-to none -np "$@"
}
# Exercise all shipped entry points, including the timing executable.
mkdir work/cli
path=$PWD/work/cli
for binary in bin/{exaflow_preprocess,exaflow,exaflow_fwh_pack,lbm3d_layout} \
              verification/bin/{exaflow,lbm3d_compare_state}; do
    # Reject a mismatched launcher before MPI initialization, even for bad CLI input.
    if isolated sh -c 'OMPI_VERSION=4.1.8 exec "$1"' sh "/opt/exaflow/$binary" >rejected.log 2>&1; then
        exit 1
    fi
    grep -Fq 'ExaFlow requires the Open MPI 5.0.11 launcher' rejected.log
    test -z "$(ls -A "$path")"
done
printf 'amrex.verbose = 0\n' >"$path/fixture.inputs"
for binary in exaflow_preprocess exaflow /opt/exaflow/verification/bin/exaflow; do
    for form in override positional mixed missing; do
        case $form in
            override) args=(amrex.verbose=0) ;;
            positional) args=(fixture.inputs) ;;
            mixed) args=(--config fixture.inputs amrex.verbose=0) ;;
            missing) args=(--check-config) ;;
        esac
        if launch 1 "$binary" "${args[@]}" >rejected.log 2>&1; then exit 1; fi
        grep -q 'expected --config FILE or --check-config FILE' rejected.log
        test "$(ls -A "$path")" = fixture.inputs
    done
    echo "$binary config-only PASS"
done
write_package() {
    local name=$1 preprocess=$2 ranks=$3 before package
    before=$(ls -A "$path")
    launch "$ranks" exaflow_preprocess --check-config "$preprocess" >"$name-precheck.log" 2>&1
    grep -q 'CONFIG_OK preprocess' "$name-precheck.log"
    test "$before" = "$(ls -A "$path")"
    launch "$ranks" exaflow_preprocess --config "$preprocess" >"$name-pre.log" 2>&1
    grep -q 'CASE PACKAGE written=' "$name-pre.log"
    package=$(awk '$1=="package.directory"{print $3}' "$path/$preprocess")
    test -s "$path/$package/Complete"
}
solve_inputs() {
    local label=$1 input=$2 expected_step=$3 before
    before=$(ls -A "$path")
    launch 1 "$solver" --check-config "$input" >"$label-check.log" 2>&1
    grep -q 'CONFIG_OK solve' "$label-check.log"
    test "$before" = "$(ls -A "$path")"
    launch 1 "$solver" --config "$input" >"$label-run.log" 2>&1
    grep -q "^CASE PACKAGE completed step=$expected_step " "$label-run.log"
    if [[ $label == UniformFlow ]]; then
        for stage in preprocess solve; do
            records=("$path"/exaflow-"$stage"-*.inputs)
            test "${#records[@]}" -eq 1
            grep -q "^# exaflow .* stage=$stage " "${records[0]}"
            grep -qx '# numerical_core=LBM3D' "${records[0]}"
        done
        if compgen -G "$path/lbm3d-*.inputs" >/dev/null; then exit 1; fi
    fi
    if [[ $label == SquareDuctScaling ]]; then
        test "$before" = "$(ls -A "$path")"
    fi
}
check_continuation() {
    # Keep the unmodified template run as a reference and reuse its case package.
    sed 's/= centerline\.csv$/= centerline-first.csv/' "$path/run.inputs" >"$path/first.inputs"
    printf '\ncheckpoint.prefix = state\n' >>"$path/first.inputs"
    solve_inputs UniformFlow-first first.inputs 100
    test -s "$path/state_100/Complete"
    cmp "$path/centerline.csv" "$path/centerline-first.csv"
    solve_inputs UniformFlow-restart restart.inputs 150
    grep -q '^LBM_RESTART path=state_100 step=100 ' UniformFlow-restart-run.log
    test -s "$path/continuation_150/Complete"
    test -s "$path/centerline-resumed.csv"
    # The three points must appear in order at each tenth step, including
    # exactly one set at the checkpoint and the next set at step 110.
    awk -F, '
        FNR == 1 {
            if ($1 != "coarse_step" || $3 != "point" || (NR > 1 && samples != 30)) exit 1
            next
        }
        {
            step = 10 * (int(samples / 3) + 1)
            if ($1 != step || $2 != step || $3 != samples % 3 || $8 != step) exit 1
            ++samples
        }
        END { if (samples != 45) exit 1 }
    ' "$path/centerline-first.csv" "$path/centerline-resumed.csv"
    rm -rf -- "$path/state_100" "$path/continuation_150"
    echo 'UniformFlow restart.inputs PASS 100 -> 150'
}
for name in "${cases[@]}"; do
    if [[ ${2:-} == --core-only && $name == ChannelWMLES ]]; then
        continue
    fi
    path="$PWD/work/$name"
    prefix=$bundle
    solver=exaflow
    template=$name
    preprocess=preprocess.inputs
    if [[ $name == SquareDuctScaling ]]; then
        prefix=$bundle/verification
        solver=/opt/exaflow/verification/bin/exaflow
    elif [[ $name == FixedSTL-external ]]; then
        template=FixedSTL
        preprocess=external.inputs
    fi
    cp -R "$prefix/share/exaflow/$template" "$path"
    if [[ ${2:-} == --short ]]; then
        sed -i -E -e 's/^run\.max_steps = .*/run.max_steps = 2/' \
            -e 's/^(probe\.centerline\.|log\.(metrics|progress)_)interval_steps = .*/\1interval_steps = 1/' \
            "$path/run.inputs"
        grep -qx 'run\.max_steps = 2' "$path/run.inputs"
    fi
    isolated sh -ec 'for p in python3 cmake c++ nvcc; do if command -v "$p"; then exit 1; fi; done'
    write_package "$name" "$preprocess" 2
    if [[ $name == SquareDuctScaling ]]; then
        if launch 1 exaflow --check-config run.inputs >production-timing.log 2>&1; then exit 1; fi
        grep -q 'LBM_ENABLE_TEST_HOOKS' production-timing.log
        for key in checkpoint.prefix plane.output volume.output run.progress_interval; do
            cp "$path/run.inputs" "$path/bad.inputs"
            echo "$key = forbidden" >>"$path/bad.inputs"
            if launch 1 "$solver" --check-config bad.inputs >"$key.log" 2>&1; then exit 1; fi
            grep -q 'unknown or inactive key' "$key.log"
        done
        rm "$path/bad.inputs"
    fi
    step=$(awk '$1=="run.max_steps"{print $3}' "$path/run.inputs")
    solve_inputs "$name" run.inputs "$step"
    case $name in
        TGV3D|RefinedTGV|FixedSTL)
            grep -q 'x=periodic/periodic y=periodic/periodic z=periodic/periodic' "$name-run.log" ;;
        FixedSTL-external)
            grep -q 'x=velocity_inlet/density_outlet y=far_field/far_field z=far_field/far_field' "$name-run.log" ;;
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
        UniformFlow)
            test -s "$path/centerline.csv"
            if [[ ${2:-} != --short ]]; then check_continuation; fi ;;
        SquareDuct)
            test -s "$path/sample_plane.h5"
            test -s "$path/sample_plane.xdmf" ;;
        SquareDuctScaling)
            grep -q '^LBM_SINGLE_LEVEL_TIMING steps=20 ' "$name-run.log" ;;
        Assembly)
            for body in lower upper; do
                test "$(grep -c "^LBM_IBM_BODY_LOAD step=.* body=$body " "$name-run.log")" = "$step"
            done ;;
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
    if [[ $name == FixedSTL-external ]]; then
        rm -rf -- "$path/package"
    fi
    echo "$name PASS step=$step"
done

# Check absolute steps so a resumed series must begin at the checkpoint.
check_channel_windows() {
    local name=$1
    awk -v planes="$2" -v start="$3" -v interval="$4" -v count="$5" '
        /^PLANAR_PROFILE / {
            step = start + int(rows / planes) * interval
            if ($2 != "step=" step || $3 != "j=" (rows % planes)) exit 1
            ++rows
        }
        /^PLANAR_WALL_(TARGET|ACTUAL|UNITS) / {
            first = start + windows[$1] * interval
            if ($2 != "begin=" first || $3 != "end=" (first + interval)) exit 1
            ++windows[$1]
        }
        END {
            if (rows != (count + 1) * planes || windows["PLANAR_WALL_TARGET"] != count ||
                windows["PLANAR_WALL_ACTUAL"] != count || windows["PLANAR_WALL_UNITS"] != count) exit 1
        }
    ' "$name-run.log"
}

# Replay the installed W2.2 inputs unchanged. The two H35 initial states
# share the solver input but must not share a generated case package.
if [[ $# == 1 ]]; then
    solver=exaflow
    for initial in h48 h35 reverse; do
        name="W22-$initial"
        path="$PWD/work/$name"
        cp -R "$bundle/share/exaflow/ChannelWMLES/W22" "$path"
        run=h35-run.inputs
        layer=4
        planes=70
        if [[ $initial == h48 ]]; then
            run=h48-run.inputs
            layer=7
            planes=96
        fi
        write_package "$name" "$initial.inputs" 1
        streak=0.009
        if [[ $initial == reverse ]]; then streak=-0.009; fi
        grep -Fxq "initial.streak_amplitude = $streak" "$name-pre.log"
        solve_inputs "$name" "$run" 4
        grep -q "^SPALDING .* sample_layer=$layer reflection=shifted_centered$" "$name-run.log"
        check_channel_windows "$name" "$planes" 0 1 4
        echo "$name PASS step=4 sample_layer=$layer"
    done

    path="$PWD/work/ChannelStatistics"
    cp -R "$bundle/share/exaflow/ChannelWMLES" "$path"
    write_package ChannelStatistics perturbed.inputs 1
    solve_inputs ChannelStatistics statistics.inputs 200
    test -s "$path/state_200/Complete"
    check_channel_windows ChannelStatistics 64 0 20 10
    solve_inputs ChannelRestart restart.inputs 400
    grep -q '^LBM_RESTART path=state_200 step=200 ' ChannelRestart-run.log
    test -s "$path/continuation_400/Complete"
    check_channel_windows ChannelRestart 64 200 20 10
    echo 'ChannelWMLES statistics and restart PASS 200 -> 400'
fi

# Change grid in a new package, then change viscosity and stop without rebuilding it.
path="$PWD/work/RefinedTGV"
sed -e 's/= package$/= finer/' -e 's/32 32 32/64 64 64/' \
    -e 's/upper_corner = 64 64 64/upper_corner = 32 32 32/' \
    "$path/preprocess.inputs" >"$path/finer.inputs"
launch 2 exaflow_preprocess --check-config finer.inputs >finer-check.log 2>&1
test ! -e "$path/finer"
launch 2 exaflow_preprocess --config finer.inputs >finer-write.log 2>&1
test -s "$path/finer/Complete"
(cd "$path/finer" && find . -type f -print0 | sort -z | xargs -0 sha256sum) >finer.sha256
for step in "${reuse_steps[@]}"; do
    sed -e 's/= package$/= finer/' -e "s/= 0.02$/= 0.0$step/" \
        -e "s/steps = 2$/steps = $step/" -e "s/^plane\\.output = center$/plane.output = finer-$step/" \
        "$path/run.inputs" >"$path/reuse-$step.inputs"
    launch 1 exaflow --check-config "reuse-$step.inputs" >"reuse-$step-check.log" 2>&1
    launch 1 exaflow --config "reuse-$step.inputs" >"reuse-$step.log" 2>&1
    grep -q "CASE PACKAGE completed step=$step " "reuse-$step.log"
    test -s "$path/finer-$step.h5"
    test -s "$path/finer-$step.xdmf"
    (cd "$path/finer" && sha256sum --quiet -c ../../../finer.sha256)
done
echo 'RefinedTGV 64^3 PASS grid change and package reuse'
