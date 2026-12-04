#!/usr/bin/env bash
# The checks before the DINGO pull request and the LALSuite merge request of the multi-phase XPHM
# route, as one Condor DAG (make_pr_dag.py), so that nothing heavy runs on this access point:
#
#   1. build (8 cores): LAL and LALSimulation at LAL_TAG with the patch, its LALSimulation test,
#      check_multiphase.py, and the LAL tarball for the other jobs.
#   2. preflights: The jobs' pre-flights, small, in the image.
#   3. stress (16 cores) and DINGO's suite at upstream main (release LAL) and on the PR branch
#      (release and patched LAL), 8 cores each.
#   4. collect: collect_xphm_tests.py, whatever happened before it, as the final node's POST script
#      (DAGMan runs it on this access point).
#
# Here it only sets up: The build's conda environment, packed with conda-pack (made once, about 10
# minutes, then kept in $LALBUILD), a clone of LALSuite at LAL_TAG, DINGO's commits, the run folder,
# then condor_submit_dag. It exits once the DAG is submitted. Fetch first:
#
#     cd ~/dingo-lensing-sync && git pull --rebase && git -C ~/dingo-effeciency fetch origin
#     nohup bash ~/dingo-lensing-sync/dingo_speedups/lal/launch_pr_checks.sh > ~/dingo-speedups-pr-checks.log 2>&1 &
#
# Settings, from the environment: PR_BRANCH (default origin/kailib-xphm-multiphase-v2), UPSTREAM
# (default e98924df, upstream main under the PR branch), LAL_TAG (default lalsuite-v8.0.2),
# SAMPLES (default ~/dingo-speedups-runs/xphm_args/xphm_args.npz), PRIORITY (default 200), RUNS
# (default ~/dingo-speedups-runs/xphm), XPHM_JOBS (default the four above; e.g. XPHM_JOBS=
# suite_patched tries the DAG out on one short job); LALBUILD and the rest in ../common.sh.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common.sh"
HERE="$SPEEDUPS/lal"
PR_BRANCH="${PR_BRANCH:-origin/kailib-xphm-multiphase-v2}"
UPSTREAM="${UPSTREAM:-e98924df14af65b926c6f4eed151232b418d9d49}"
LAL_TAG="${LAL_TAG:-lalsuite-v8.0.2}"
SAMPLES="${SAMPLES:-$HOME/dingo-speedups-runs/xphm_args/xphm_args.npz}"
PRIORITY="${PRIORITY:-200}"
RUNS="${RUNS:-$HOME/dingo-speedups-runs/xphm}"
XPHM_JOBS="${XPHM_JOBS:-stress,suite_upstream,suite_release,suite_patched}"
EX3="$HOME/dingo_lensing_tutorial/materials/ex3_dingo_lensing_application"
# Not used by these jobs, but part of every run's inputs (make_xphm_jobs.py checks they exist).
MODEL="${MODEL:-$EX3/models/model_nonlensed.pt}"
EVENT_DATA="${EVENT_DATA:-$EX3/dingo_EXP2_nonlensed/data/label_data0_1384782888-63_generation_event_data.hdf5}"
PROPOSAL="${PROPOSAL:-$HOME/dingo-speedups-runs/baseline/20261027T070059Z/out/network_samples.hdf5}"
ENV="$LALBUILD/build_env"
PACKED_ENV="$LALBUILD/build_env.tar.gz"
SRC="$LALBUILD/lalsuite"
SRC_TARBALL="$LALBUILD/lalsuite-$LAL_TAG.tar.gz"
# As build_lal.sh's environment, with git (LALSuite's version information) and conda-pack.
PACKAGES=(python=3.13 numpy=2.2 swig=4.3 gsl fftw zlib autoconf automake libtool pkg-config make c-compiler help2man pytest git conda-pack)

step "Checks"
command -v condor_submit_dag > /dev/null || fail "condor_submit_dag not found: Run this on a CIT access point"
PR_COMMIT="$(git -C "$DINGO_REPO" rev-parse "$PR_BRANCH^{commit}")" || fail "$DINGO_REPO has no $PR_BRANCH: Run git -C $DINGO_REPO fetch origin"
UPSTREAM="$(git -C "$DINGO_REPO" rev-parse "$UPSTREAM^{commit}")" || fail "$DINGO_REPO has no $UPSTREAM"
git -C "$DINGO_REPO" merge-base --is-ancestor "$UPSTREAM" "$PR_COMMIT" || fail "$UPSTREAM is not under $PR_BRANCH"
for file in "$SAMPLES" "$MODEL" "$EVENT_DATA" "$PROPOSAL"; do
    [[ -f "$file" ]] || fail "Not found: $file"
done
SAMPLES="$(realpath "$SAMPLES")"
IMAGE="${IMAGE:-$(newest_image)}"
[[ -f "$IMAGE.url" ]] || fail "$IMAGE has no .url file, so it did not pass every build check"
URL="$(cat "$IMAGE.url")"
[[ "$URL" == osdf:///* ]] || fail "Expected an osdf:/// URL in $IMAGE.url, got $URL"
echo "PR branch: $PR_BRANCH ($PR_COMMIT), on upstream $UPSTREAM"
echo "LALSuite:  $LAL_TAG, patch $(sha256sum "$HERE/xphm_multiphase.patch" | cut -c1-10)"
echo "Image:     $IMAGE"
mkdir -p "$LALBUILD"

step "The build's conda environment, packed: $PACKED_ENV"
if [[ ! -x "$ENV/bin/conda-pack" ]]; then
    CONDA="${CONDA_EXE:-$(command -v conda || true)}"
    [[ -n "$CONDA" ]] || fail "conda not found: Run this from a shell with conda (e.g. the igwn environment)"
    rm -rf "$ENV" "$PACKED_ENV"
    "$CONDA" create -y -p "$ENV" -c conda-forge --override-channels "${PACKAGES[@]}"
fi
if [[ ! -f "$PACKED_ENV" || "$ENV/conda-meta/history" -nt "$PACKED_ENV" ]]; then
    "$ENV/bin/conda-pack" -p "$ENV" -o "$LALBUILD/build_env.partial.tar.gz" --format tar.gz --n-threads 4 --force
    mv "$LALBUILD/build_env.partial.tar.gz" "$PACKED_ENV"
fi
ls -lh "$PACKED_ENV"

step "LALSuite $LAL_TAG: $SRC_TARBALL"
if [[ ! -d "$SRC/.git" ]]; then
    git clone --depth 1 --branch "$LAL_TAG" https://git.ligo.org/lscsoft/lalsuite.git "$SRC"
fi
[[ "$(git -C "$SRC" describe --tags --exact-match HEAD)" == "$LAL_TAG" ]] || fail "$SRC is not at $LAL_TAG: Remove it to clone again"
[[ -z "$(git -C "$SRC" status --porcelain)" ]] || fail "$SRC has changes: Remove it to clone again"
if [[ ! -f "$SRC_TARBALL" ]]; then
    tar -C "$LALBUILD" -czf "$LALBUILD/lalsuite.partial.tar.gz" lalsuite
    mv "$LALBUILD/lalsuite.partial.tar.gz" "$SRC_TARBALL"
fi
ls -lh "$SRC_TARBALL"

RUN_DIR="$RUNS/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN_DIR/scripts"
echo "Run folder: $RUN_DIR"

step "Pack DINGO"
pack_commit() {
    pack_and_unpack "$1" "$RUN_DIR"
    rm -rf "$TREE"  # the jobs unpack their own copies; only the tarball is sent
    rm -f "$RUN_DIR/pack.json"
    PACKED="$TREE.tar.gz"
}
pack_commit "$UPSTREAM"
UPSTREAM_TARBALL="$PACKED"
pack_commit "$PR_COMMIT"
PR_TARBALL="$PACKED"
cp "$HERE/xphm_job.py" "$HERE/stress_multiphase.py" "$HERE/check_multiphase.py" "$HERE/check_dingo_multiphase.py" \
    "$HERE/run_suite.py" "$SPEEDUPS/baseline/baseline_run.py" "$SPEEDUPS/baseline/compare_results.py" \
    "$SPEEDUPS/guard.py" "$HERE/build_lal_job.sh" "$HERE/pack_lal.py" "$HERE/run_preflights.py" \
    "$HERE/xphm_multiphase.patch" "$HERE/review_multiphase.py" "$RUN_DIR/scripts/"
PATCH10="$(sha256sum "$RUN_DIR/scripts/xphm_multiphase.patch" | cut -c1-10)"
LAL_TARBALL="$RUN_DIR/build/out/lal_$PATCH10.tar.gz"

step "Jobs and the DAG"
# The PR branch is both the branch and the merged branch here, and PR #454 is not part of this.
"$PYTHON" -I "$HERE/make_xphm_jobs.py" --run-dir "$RUN_DIR" --image-url "$URL" \
    --upstream-tarball "$UPSTREAM_TARBALL" --upstream-commit "$UPSTREAM" \
    --pr454-tarball "$UPSTREAM_TARBALL" --pr454-commit "$UPSTREAM" \
    --branch-tarball "$PR_TARBALL" --branch-commit "$PR_COMMIT" \
    --combined-tarball "$PR_TARBALL" --combined-commit "$PR_COMMIT" \
    --lal-tarball "$LAL_TARBALL" --proposal "$PROPOSAL" --model "$MODEL" --event-data "$EVENT_DATA" \
    --priority "$PRIORITY" --jobs "$XPHM_JOBS"
cat > "$RUN_DIR/launch.json" <<EOF
{
  "jobs": "$(tr '\n' ' ' < "$RUN_DIR/jobs.txt" | sed 's/ $//')",
  "dag": "pr_checks.dag",
  "upstream": "$UPSTREAM",
  "pr454": "$UPSTREAM",
  "branch": "$PR_COMMIT",
  "combined": "$PR_COMMIT",
  "lal_tag": "$LAL_TAG",
  "lal_tarball": "$LAL_TARBALL",
  "build_env": "$PACKED_ENV",
  "lalsuite": "$SRC_TARBALL",
  "samples": "$SAMPLES",
  "image": "$IMAGE",
  "image_url": "$URL",
  "sync_commit": "$(git -C "$SYNC" rev-parse HEAD)",
  "proposal": "$PROPOSAL",
  "model": "$MODEL",
  "event_data": "$EVENT_DATA",
  "priority": $PRIORITY,
  "launched_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
"$PYTHON" -I "$HERE/make_pr_dag.py" --run-dir "$RUN_DIR" --tag "$LAL_TAG" --sync-commit "$(git -C "$SYNC" rev-parse HEAD)" \
    --build-env "$PACKED_ENV" --lalsuite "$SRC_TARBALL" --samples "$SAMPLES" --python "$PYTHON"

step "Submit the DAG (priority $PRIORITY)"
(cd "$RUN_DIR" && condor_submit_dag pr_checks.dag) | tee "$RUN_DIR/submit.txt"

step "Submitted; this script is done, Condor runs the rest"
echo "Follow it:        condor_q -dag -nobatch; tail -n 20 $RUN_DIR/pr_checks.dag.dagman.out"
echo "When it is done:  cat $RESULTS/xphm_end_to_end/$(basename "$RUN_DIR")/summary.txt"
echo "Push it back:     git -C $SYNC add dingo_speedups/results && git -C $SYNC commit -m 'dingo_speedups: Checks before the PRs of the multi-phase XPHM route (not for review/merge)' && git -C $SYNC pull --rebase && git -C $SYNC push"
