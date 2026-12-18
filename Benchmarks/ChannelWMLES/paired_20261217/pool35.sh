set -eu
end=$1
for name in long reverse;do
    set --
    for i in $(seq 190 10 "$end");do set -- "$@" "$name/t$i";done
    dest="$name/through$end"
    python3 assess.py "$dest" 35 180 "$@" >"$dest.txt"
    for script in confidence jackknife independent;do
        python3 "$script.py" "$dest" 35 "$@" >>"$dest.txt"
    done
    python3 tabulate_runs.py "$dest"
done
