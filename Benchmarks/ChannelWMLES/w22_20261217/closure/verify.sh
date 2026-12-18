set -eu
cd "$root/w22v"
original=../w21c/src/Benchmarks/TGV3D
export PYTHONPATH=$PWD/audit/TGV3D:$root/w21c/src/Benchmarks/TGV3D:$PYTHONPATH
sha256sum -c --quiet binaries.sha256
mkdir -p audit/TGV3D
ln -sfn "$root/w21c/src/Benchmarks/ChannelWMLES" audit/ChannelWMLES
patch -s -o - "$original/tgv_release.py" < identity.patch > audit/TGV3D/tgv_release.py
python3 -m tgv_release_spectrum . .. . ../../../deps/lbm3d-spectral-Re1600-512.gdiag "$@"
