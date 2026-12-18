set -eu
python3 verify_pair.py 280 >initial280.txt
(
    cd reverse
    export CUDA_VISIBLE_DEVICES=2
    sed -e 's/state_2362500/state_2450000/' -e 's/max_steps = 2450000/max_steps = 2537500/' -e 's/280.h5/290.h5/g' t280.inputs >t290.inputs
    python3 ../watch.py "$PWD/../../w21c/install/bin/exaflow" t290
)
python3 assess.py reverse/t290 35 280
python3 tabulate_runs.py reverse/t290
python3 follow35.py
