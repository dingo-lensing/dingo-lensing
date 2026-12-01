#!/usr/bin/env bash
# The checks before the DINGO pull request and the LALSuite merge request of the multi-phase XPHM
# route, from one command, to leave running. About an hour on this access point, then the Condor
# jobs (a few hours once they have slots), then the collection:
#
#   1. build_lal.sh: LAL and LALSimulation 8.0.2 with the patch, and the patch's LALSimulation test.
#   2. run_multiphase_check.sh: The patched functions against one call per phase, and their time.
#   3. run_check_dingo_multiphase.sh: DINGO's one-call route on the PR branch against nine calls,
#      and the branch's test_wfg_m.py, in the image with the new build.
#   4. launch_xphm_tests.sh with the jobs stress, suite_upstream, suite_release and suite_patched:
#      The stress test on the new build, and DINGO's suite at upstream main (release LAL) and on
#      the PR branch (release and patched LAL); it waits for them and collects the results.
#
# Each step must pass before the next starts. Fetch first, since this runs without a terminal:
#     cd ~/dingo-lensing-sync && git pull --rebase && git -C ~/dingo-effeciency fetch origin
#     nohup bash ~/dingo-lensing-sync/dingo_speedups/lal/run_pr_checks.sh > ~/dingo-speedups-pr-checks.log 2>&1 &
#
# Settings, from the environment: PR_BRANCH (default origin/kailib-xphm-multiphase-v2), UPSTREAM
# (default e98924df, upstream main under the PR branch), PRIORITY (default 200); the rest as in
# the scripts above.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common.sh"
HERE="$SPEEDUPS/lal"
PR_BRANCH="${PR_BRANCH:-origin/kailib-xphm-multiphase-v2}"
UPSTREAM="${UPSTREAM:-e98924df14af65b926c6f4eed151232b418d9d49}"
PR_COMMIT="$(git -C "$DINGO_REPO" rev-parse "$PR_BRANCH^{commit}")" || fail "$DINGO_REPO has no $PR_BRANCH: Run git -C $DINGO_REPO fetch origin"
git -C "$DINGO_REPO" merge-base --is-ancestor "$UPSTREAM" "$PR_COMMIT" || fail "$UPSTREAM is not under $PR_BRANCH"
echo "PR branch: $PR_BRANCH ($PR_COMMIT), on upstream $UPSTREAM"

step "1/4 Build LAL with the patch, and its LALSimulation test"
bash "$HERE/build_lal.sh"

step "2/4 The patched functions against one call per phase"
bash "$HERE/run_multiphase_check.sh"

step "3/4 DINGO's one-call route on the PR branch"
bash "$HERE/run_check_dingo_multiphase.sh" "$PR_COMMIT"

step "4/4 Stress test and DINGO's suites, on Condor"
XPHM_JOBS=stress,suite_upstream,suite_release,suite_patched UPSTREAM="$UPSTREAM" BRANCH="$PR_COMMIT" COMBINED="$PR_COMMIT" \
    PRIORITY="${PRIORITY:-200}" bash "$HERE/launch_xphm_tests.sh"
