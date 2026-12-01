#!/usr/bin/env bash
# The build job of launch_pr_checks.sh, on an execute node: LAL and LALSimulation at TAG with
# xphm_multiphase.patch, configured as build_lal.sh configures them, in the conda environment the job
# is sent (packed by conda-pack, unpacked into env/), then the patch's LALSimulation test,
# check_multiphase.py and pack_lal.py's tarball of the build. Everything comes back in out/: The
# tarball, BUILT.txt, the test and check reports. Execute nodes have no /home, so the job is sent
# everything it uses.
#
#     build_lal_job.sh TAG SYNC_COMMIT ENV_TARBALL LALSUITE_TARBALL SAMPLES
#
# LALSUITE_TARBALL holds lalsuite/, a clone at TAG with its .git (LALSuite's version information
# comes from git). Settings, from the environment: BUILD_JOBS (parallel make jobs, default 8).
set -euo pipefail

TAG="$1"
SYNC_COMMIT="$2"
ENV_TARBALL="$3"
LALSUITE_TARBALL="$4"
SAMPLES="$5"
BUILD_JOBS="${BUILD_JOBS:-8}"
HERE="$PWD"
OUT="$HERE/out"
mkdir -p "$OUT" "$HERE/env"
step() { printf '\n== %s\n' "$*"; }

step "Environment"
tar -xzf "$ENV_TARBALL" -C "$HERE/env"
set +u  # the activation scripts read unset variables
source "$HERE/env/bin/activate"
set -u
conda-unpack
# Activated once (deactivating and activating again lost env/bin from PATH, 1 December), and
# env/bin first whatever the activation did: The node's own tools must not stand in.
export PATH="$HERE/env/bin:$PATH"
export PKG_CONFIG_PATH="$HERE/env/lib/pkgconfig:$HERE/env/share/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
for tool in python swig git make autoreconf automake libtoolize pkg-config; do
    [[ "$(command -v "$tool" || true)" == "$HERE/env/bin/"* ]] || { echo "ERROR: $tool is not the environment's: $(command -v "$tool" || echo missing)" >&2; exit 1; }
done
echo "Host: $(hostname), Python: $(command -v python), compiler: ${CC:-cc}, $(swig -version | grep -i 'SWIG Version')"

step "LALSuite $TAG with the patch"
tar -xzf "$LALSUITE_TARBALL" -C "$HERE"
cd "$HERE/lalsuite"
[[ "$(git describe --tags --exact-match HEAD)" == "$TAG" ]] || { echo "ERROR: lalsuite/ is not at $TAG" >&2; exit 1; }
# The clone's LFS files differ from git's view here (no git-lfs), so show the patch, not git diff.
git apply --stat "$HERE/xphm_multiphase.patch"
git apply --check "$HERE/xphm_multiphase.patch"
git apply "$HERE/xphm_multiphase.patch"

step "Configure (LAL and LALSimulation only, Python bindings)"
./00boot
# As build_lal.sh: No HDF5, C17, LALSuite 8.0's own -O2 -g -ffp-contract=off first.
DEFAULT_CFLAGS="-g -O2"
CONFIGURE_ARGS=(
    --prefix="$HERE/env"
    --disable-all-lal
    --enable-lalsimulation
    --enable-swig-python
    --disable-doxygen
    --disable-gcc-flags
    --with-hdf5=no
    PYTHON="$HERE/env/bin/python"
    "CFLAGS=${CFLAGS:-$DEFAULT_CFLAGS} -std=gnu17"
)
./configure "${CONFIGURE_ARGS[@]}"

step "Build and install into the environment ($BUILD_JOBS jobs)"
make -j"$BUILD_JOBS"
make install

step "Check"
python -I - <<'EOF'
import lal
import lalsimulation as ls

print("lal", lal.__version__, lal.__file__)
print("lalsimulation", ls.__version__, ls.__file__)
for name in ("SimIMRPhenomXPHMMultiPhase", "SimInspiralFDMultiPhase"):
    assert hasattr(ls, name), f"the patched function {name} is missing"
    print(f"{name}: present")
EOF
{
    echo "tag $TAG"
    echo "commit $(git rev-parse HEAD)"
    echo "patch_sha256 $(sha256sum "$HERE/xphm_multiphase.patch" | cut -d' ' -f1)"
    echo "sync_commit $SYNC_COMMIT"
    echo "configure ${CONFIGURE_ARGS[*]}"
    echo "compiler $(${CC:-cc} --version | head -n 1)"
    echo "host $(hostname)"
    echo "built_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/BUILT.txt"
cat "$OUT/BUILT.txt"

step "The patch's LALSimulation test"
cd "$HERE/lalsuite/lalsimulation/test/python"
PYTHONDONTWRITEBYTECODE=1 python -I -m pytest -v -p no:cacheprovider --junit-xml="$OUT/lal_test.xml" test_phenomxphm_multiphase.py 2>&1 | tee "$OUT/lal_test.txt"

step "check_multiphase.py, one thread"
cd "$HERE"
OMP_NUM_THREADS=1 python -I check_multiphase.py --samples "$SAMPLES" --random 200 --built "$OUT/BUILT.txt" --output "$OUT/check_multiphase.json" 2>&1 | tee "$OUT/check_multiphase.txt"

step "Pack the build for the jobs"
python -I pack_lal.py --env "$HERE/env" --built "$OUT/BUILT.txt" --output-dir "$OUT" | tee "$OUT/lal_pack.json"
rm -rf "$HERE/lalsuite" "$HERE/env"  # not sent back; out/ is

step "Done"
