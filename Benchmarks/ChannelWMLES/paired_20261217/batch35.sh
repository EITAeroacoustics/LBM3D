set -eu
end=$1
start=$((end-10))
python3 verify_pair.py "$start" >"initial$start.txt"
bash pair.sh "$start" >"pair$end.txt"
python3 modes.py "$end"
python3 compare35.py "$end"
python3 join35.py "$end" >"seam$end.json"
bash pool35.sh "$end"
