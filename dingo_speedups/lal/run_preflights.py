"""The pre-flight job of launch_pr_checks.sh: Each pre-flight manifest through xphm_job.py, one after
the other in this folder, as launch_xphm_tests.sh runs them on the access point, but on an execute
node. Each one's out/ comes back as results/JOB/, with results/summary.json.

    python -I run_preflights.py JOB.json [JOB.json ...]

Exit code 0 if every pre-flight passed or only disagreed (xphm_job.py's 3, which the launcher also
lets through, for the full numbers), 1 otherwise. Standard library only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RESULTS = Path("results")


def main(argv=None) -> int:
    manifests = sys.argv[1:] if argv is None else argv
    RESULTS.mkdir(exist_ok=True)
    exit_codes = {}
    for manifest in manifests:
        job = Path(manifest).stem
        for folder in ("out", "work"):
            shutil.rmtree(folder, ignore_errors=True)
        print(f"--- {job}", flush=True)
        environment = {**os.environ, "OMP_NUM_THREADS": "1"}
        exit_codes[job] = subprocess.run([sys.executable, "-I", "xphm_job.py", manifest], env=environment).returncode
        if Path("out").is_dir():
            shutil.rmtree(RESULTS / job, ignore_errors=True)
            shutil.move("out", str(RESULTS / job))
        print(f"{job}: exit {exit_codes[job]}", flush=True)
    shutil.rmtree("work", ignore_errors=True)
    failed = sorted(job for job, code in exit_codes.items() if code not in (0, 3))
    summary = {"exit_codes": exit_codes, "failed": failed}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
