"""Write the DAG of launch_pr_checks.sh, so that nothing heavy runs on the access point:

* build: build_lal_job.sh, on an execute node: LAL with the patch, its LALSimulation test,
  check_multiphase.py, and the LAL tarball the other jobs use (build/out/lal_<patch10>.tar.gz).
* preflights: run_preflights.py, in the image: make_xphm_jobs.py's pre-flights, small, one after
  the other. The jobs run only if every one passes.
* The jobs make_xphm_jobs.py wrote (jobs.txt).
* collect: The final node, run whatever happened before it. It submits no job; its POST script
  runs collect_xphm_tests.py on the access point, which writes the summary into results/.

    python -I make_pr_dag.py --run-dir DIR --tag TAG --sync-commit SHA --build-env TARBALL \
        --lalsuite TARBALL --samples NPZ --python PYTHON

The run folder must already hold make_xphm_jobs.py's jobs, launch.json (the inputs and the
priority, as launch_xphm_tests.sh writes it), and scripts/ with the job scripts, build_lal_job.sh,
pack_lal.py, run_preflights.py and xphm_multiphase.patch. Writes build/job.sub,
preflights/job.sub, collect/job.sub and pr_checks.dag. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_xphm_jobs as jobs  # noqa: E402

BUILD = jobs.Resources(8, 16, 30)
PREFLIGHTS = jobs.Resources(4, 16, 20)
BUILD_SCRIPTS = ("build_lal_job.sh", "check_multiphase.py", "pack_lal.py", "xphm_multiphase.patch")
DAG_NAME = "pr_checks.dag"


def common_lines(resources: jobs.Resources, priority: int) -> List[str]:
    return [
        "MY.flock_local = True",
        'MY.DESIRED_Sites = "nogrid"',
        "should_transfer_files = YES",
        "when_to_transfer_output = ON_EXIT",
        f"request_cpus = {resources.cpus}",
        f"request_memory = {resources.memory_gb}GB",
        f"request_disk = {resources.disk_gb}GB",
        f"priority = {priority}",
        f"accounting_group = {jobs.ACCOUNTING_GROUP}",
        "log = job.log",
        "output = job.out",
        "error = job.err"
    ]


def build_submit(run_dir: PurePosixPath, tag: str, sync_commit: str, build_env: str, lalsuite: str, samples: str, priority: int) -> str:
    """The build runs on the execute node's own system, from the conda environment it is sent."""
    scripts = run_dir / "scripts"
    files = [build_env, lalsuite, samples] + [str(scripts / script) for script in BUILD_SCRIPTS[1:]]
    arguments = " ".join([tag, sync_commit, jobs.name(build_env), jobs.name(lalsuite), jobs.name(samples)])
    lines = [
        "universe = vanilla",
        f"executable = {scripts / BUILD_SCRIPTS[0]}",
        f'arguments = "{arguments}"',
        f"transfer_input_files = {', '.join(files)}",
        "transfer_output_files = out",
        f'environment = "OMP_NUM_THREADS=1 BUILD_JOBS={BUILD.cpus}"'
    ]
    return "\n".join(lines + common_lines(BUILD, priority) + ["queue"]) + "\n"


def preflight_submit(run_dir: Path, inputs: jobs.Inputs, preflight_jobs: List[str]) -> str:
    """One job in the image for every pre-flight. Those of the importance-sampling jobs keep their
    data at absolute paths on the access point, so they cannot run here."""
    files = [inputs.image_url] + [str(PurePosixPath(inputs.run_dir) / "scripts" / script) for script in (*jobs.SCRIPTS, "run_preflights.py")]
    needed = set()
    for job in preflight_jobs:
        path = run_dir / "preflight" / f"{job}.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if any(task["kind"] == "importance_sampling" for task in manifest["tasks"]):
            raise ValueError(f"The {job} pre-flight reads data at absolute paths on the access point; launch it with launch_xphm_tests.sh")
        files.append(str(PurePosixPath(inputs.run_dir) / "preflight" / f"{job}.json"))
        needed.update(jobs.needed_inputs(manifest, inputs))
    files += sorted(needed)
    arguments = " ".join(["-I", "run_preflights.py"] + [f"{job}.json" for job in preflight_jobs])
    lines = [
        "universe = vanilla",
        "executable = /opt/dingo_env/bin/python",
        f'arguments = "{arguments}"',
        "transfer_executable = False",
        f'MY.SingularityImage = "./{jobs.name(inputs.image_url)}"',
        "requirements = (HAS_SINGULARITY=?=True)",
        f"transfer_input_files = {', '.join(files)}",
        "transfer_output_files = results",
        "use_oauth_services = scitokens",
        f'environment = "OMP_NUM_THREADS={PREFLIGHTS.threads}"'
    ]
    return "\n".join(lines + common_lines(PREFLIGHTS, inputs.priority) + ["queue"]) + "\n"


def noop_submit() -> str:
    """The final node submits no job (NOOP); its POST script collects."""
    return "\n".join(["universe = vanilla", "executable = /bin/true", "queue"]) + "\n"


def collect_script(run_dir: PurePosixPath, python: str) -> str:
    """DAGMan runs it on the access point, which has /home and the sync repository, whatever
    happened before. collect_xphm_tests.py writes its summary into results/."""
    return f"SCRIPT POST collect {python} -I {HERE.as_posix()}/collect_xphm_tests.py {run_dir}"


def dag_text(analysis_jobs: List[str], preflight_jobs: List[str], collect_line: str) -> str:
    lines = ["# launch_pr_checks.sh: The build, the pre-flights, the jobs, then the collection, whatever happened.", "JOB build job.sub DIR build"]
    if preflight_jobs:
        lines.append("JOB preflights job.sub DIR preflights")
    lines += [f"JOB {job} job.sub DIR {job}" for job in analysis_jobs]
    if preflight_jobs:
        lines.append("PARENT build CHILD preflights")
        lines.append("PARENT preflights CHILD " + " ".join(analysis_jobs))
    else:
        lines.append("PARENT build CHILD " + " ".join(analysis_jobs))
    lines.append("FINAL collect job.sub DIR collect NOOP")
    lines.append(collect_line)
    return "\n".join(lines) + "\n"


def write_dag(run_dir: Path, tag: str, sync_commit: str, build_env: str, lalsuite: str, samples: str, python: str) -> Dict[str, List[str]]:
    inputs = jobs.inputs_from_run(run_dir)
    inputs.check()
    lal_tarball = PurePosixPath(inputs.lal_tarball)
    if lal_tarball.parent != PurePosixPath(run_dir.as_posix()) / "build" / "out":
        raise ValueError(f"The LAL tarball must be the build job's, in build/out/, not {lal_tarball}")
    for path in (build_env, lalsuite, samples, python):
        if not PurePosixPath(path).is_absolute() or "," in path or " " in path:
            raise ValueError(f"Expected an absolute path without commas or spaces, got {path!r}")
    analysis_jobs = (run_dir / "jobs.txt").read_text(encoding="utf-8").split()
    preflight_jobs = (run_dir / "preflight_jobs.txt").read_text(encoding="utf-8").split()
    posix_run_dir = PurePosixPath(run_dir.as_posix())
    jobs.write_text(run_dir / "build" / "job.sub", build_submit(posix_run_dir, tag, sync_commit, build_env, lalsuite, samples, inputs.priority))
    if preflight_jobs:
        jobs.write_text(run_dir / "preflights" / "job.sub", preflight_submit(run_dir, inputs, preflight_jobs))
    jobs.write_text(run_dir / "collect" / "job.sub", noop_submit())
    jobs.write_text(run_dir / DAG_NAME, dag_text(analysis_jobs, preflight_jobs, collect_script(posix_run_dir, python)))
    return {"jobs": analysis_jobs, "preflights": preflight_jobs}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for option in ("run-dir", "tag", "sync-commit", "build-env", "lalsuite", "samples", "python"):
        parser.add_argument(f"--{option}", required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    written = write_dag(Path(args.run_dir), args.tag, args.sync_commit, args.build_env, args.lalsuite, args.samples, args.python)
    print(json.dumps(written, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
