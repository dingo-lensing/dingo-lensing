"""Unit tests for launch_pr_checks.sh's DAG (lal/make_pr_dag.py), its pre-flight job
(lal/run_preflights.py), the collection of its build and pre-flight jobs (lal/collect_xphm_tests.py),
and what its scripts must share with build_lal.sh. Standard library only.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import SPEEDUPS, load_module, write  # noqa: E402

LAL = SPEEDUPS / "lal"
dag = load_module("make_pr_dag_under_test", LAL / "make_pr_dag.py")
jobs = dag.jobs
collect = load_module("collect_xphm_tests_for_pr_checks", LAL / "collect_xphm_tests.py")
UPSTREAM, PR = "a" * 40, "b" * 40
SELECTION = ("stress", "suite_upstream", "suite_release", "suite_patched")
ARGS = {
    "tag": "lalsuite-v8.0.2",
    "sync_commit": "c" * 40,
    "build_env": "/home/me/lal/build_env.tar.gz",
    "lalsuite": "/home/me/lal/lalsuite-lalsuite-v8.0.2.tar.gz",
    "samples": "/home/me/runs/xphm_args.npz",
    "python": "/home/me/env/bin/python"
}


class TempCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)


def make_run(base: Path, selection=SELECTION) -> Path:
    """A run folder as launch_pr_checks.sh leaves it before make_pr_dag.py."""
    run_dir = base / "run"
    posix = run_dir.as_posix()
    launch = {
        "upstream": UPSTREAM,
        "pr454": UPSTREAM,
        "branch": PR,
        "combined": PR,
        "lal_tarball": f"{posix}/build/out/lal_c788465ba5.tar.gz",
        "image_url": "osdf:///igwn/cit/staging/me/containers/image.sif",
        "proposal": "/data/runs/network_samples.hdf5",
        "model": "/data/models/model_nonlensed.pt",
        "event_data": "/data/event/event_data.hdf5",
        "priority": 200
    }
    write(run_dir / "launch.json", json.dumps(launch))
    with mock.patch.object(jobs.Inputs, "check"):
        jobs.write_jobs(jobs.inputs_from_run(run_dir), selection)
    return run_dir


def write_dag(run_dir: Path, **changes) -> dict:
    with mock.patch.object(jobs.Inputs, "check"):
        return dag.write_dag(run_dir, **{**ARGS, **changes})


def submit_files(text: str) -> list:
    return next(line for line in text.splitlines() if line.startswith("transfer_input_files")).split(" = ", 1)[1].split(", ")


class TestPrDag(TempCase):
    def test_the_build_comes_first_then_the_preflights_then_the_jobs_and_the_collection_last(self):
        run_dir = make_run(self.base)
        written = write_dag(run_dir)
        text = (run_dir / "pr_checks.dag").read_text(encoding="utf-8")
        self.assertIn("JOB build job.sub DIR build\n", text)
        self.assertIn("PARENT build CHILD preflights\n", text)
        self.assertIn("PARENT preflights CHILD stress suite_release suite_patched suite_upstream\n", text)
        self.assertIn("FINAL collect job.sub DIR collect NOOP\n", text)
        self.assertEqual(written, {"jobs": ["stress", "suite_release", "suite_patched", "suite_upstream"], "preflights": ["stress", "suite_release", "suite_patched"]})
        for node in ("build", "preflights", "collect", "stress", "suite_upstream"):
            self.assertTrue((run_dir / node / "job.sub").is_file(), node)

    def test_without_preflights_the_jobs_follow_the_build(self):
        run_dir = make_run(self.base, ("suite_upstream",))
        write_dag(run_dir)
        text = (run_dir / "pr_checks.dag").read_text(encoding="utf-8")
        self.assertIn("PARENT build CHILD suite_upstream\n", text)
        self.assertNotIn("preflights", text)
        self.assertFalse((run_dir / "preflights").exists())

    def test_the_build_job_is_sent_what_it_builds_with_and_runs_without_a_container(self):
        run_dir = make_run(self.base)
        write_dag(run_dir)
        text = (run_dir / "build" / "job.sub").read_text(encoding="utf-8")
        scripts = f"{run_dir.as_posix()}/scripts"
        self.assertIn(f"executable = {scripts}/build_lal_job.sh\n", text)
        self.assertIn(f'arguments = "lalsuite-v8.0.2 {"c" * 40} build_env.tar.gz lalsuite-lalsuite-v8.0.2.tar.gz xphm_args.npz"\n', text)
        expected = [ARGS["build_env"], ARGS["lalsuite"], ARGS["samples"], f"{scripts}/check_multiphase.py", f"{scripts}/pack_lal.py", f"{scripts}/xphm_multiphase.patch"]
        self.assertEqual(sorted(submit_files(text)), sorted(expected))
        for line in ("transfer_output_files = out", "request_cpus = 8", 'environment = "OMP_NUM_THREADS=1 BUILD_JOBS=8"', "priority = 200"):
            self.assertIn(line + "\n", text)
        self.assertNotIn("SingularityImage", text)

    def test_the_preflights_run_in_the_image_with_the_build_s_lal(self):
        run_dir = make_run(self.base)
        write_dag(run_dir)
        text = (run_dir / "preflights" / "job.sub").read_text(encoding="utf-8")
        posix = run_dir.as_posix()
        self.assertIn('arguments = "-I run_preflights.py stress.json suite_release.json suite_patched.json"\n', text)
        self.assertIn('MY.SingularityImage = "./image.sif"\n', text)
        self.assertIn("transfer_output_files = results\n", text)
        files = submit_files(text)
        for expected in (
            "osdf:///igwn/cit/staging/me/containers/image.sif",
            f"{posix}/build/out/lal_c788465ba5.tar.gz",
            f"{posix}/dingo_bbbbbbbbbb.tar.gz",
            f"{posix}/preflight/stress.json",
            f"{posix}/scripts/run_preflights.py",
            f"{posix}/scripts/xphm_job.py"
        ):
            self.assertIn(expected, files)
        self.assertNotIn(f"{posix}/dingo_aaaaaaaaaa.tar.gz", files)  # only the upstream suite, which has no pre-flight, uses it

    def test_the_jobs_take_the_lal_tarball_from_the_build_job(self):
        run_dir = make_run(self.base)
        write_dag(run_dir)
        self.assertIn(f"{run_dir.as_posix()}/build/out/lal_c788465ba5.tar.gz", submit_files((run_dir / "suite_patched" / "job.sub").read_text(encoding="utf-8")))

    def test_the_collection_is_a_post_script_of_the_final_node_on_the_access_point(self):
        run_dir = make_run(self.base)
        write_dag(run_dir)
        text = (run_dir / "pr_checks.dag").read_text(encoding="utf-8")
        script = text.rstrip().splitlines()[-1]
        self.assertTrue(script.startswith(f"SCRIPT POST collect {ARGS['python']} -I "), script)
        self.assertTrue(script.endswith(f"/collect_xphm_tests.py {run_dir.as_posix()}"), script)
        self.assertIn("executable = /bin/true\n", (run_dir / "collect" / "job.sub").read_text(encoding="utf-8"))

    def test_refuses_a_lal_tarball_the_build_job_does_not_make(self):
        run_dir = make_run(self.base)
        launch = json.loads((run_dir / "launch.json").read_text(encoding="utf-8"))
        launch["lal_tarball"] = "/home/me/lal_c788465ba5.tar.gz"
        write(run_dir / "launch.json", json.dumps(launch))
        with self.assertRaisesRegex(ValueError, "build/out"):
            write_dag(run_dir)

    def test_refuses_preflights_that_read_data_on_the_access_point(self):
        run_dir = make_run(self.base, ("ladder_forward", "stress"))
        with self.assertRaisesRegex(ValueError, "ladder_forward"):
            write_dag(run_dir)

    def test_refuses_relative_inputs(self):
        run_dir = make_run(self.base)
        with self.assertRaisesRegex(ValueError, "absolute"):
            write_dag(run_dir, build_env="build_env.tar.gz")


FAKE_XPHM_JOB = """\
import json, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
Path("out").mkdir()
Path("out/job.json").write_text(json.dumps({"job": manifest["job"]}))
Path("work").mkdir(exist_ok=True)
sys.exit(manifest["exit"])
"""


class TestRunPreflights(TempCase):
    def run_preflights(self, exit_codes):
        shutil.copy2(LAL / "run_preflights.py", self.base)
        write(self.base / "xphm_job.py", FAKE_XPHM_JOB)
        for job, code in exit_codes.items():
            write(self.base / f"{job}.json", json.dumps({"job": job, "exit": code}))
        command = [sys.executable, "-I", "run_preflights.py", *[f"{job}.json" for job in exit_codes]]
        return subprocess.run(command, cwd=self.base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)

    def summary(self):
        return json.loads((self.base / "results" / "summary.json").read_text(encoding="utf-8"))

    def test_passes_and_keeps_each_report_when_none_fails(self):
        finished = self.run_preflights({"stress": 0, "suite_patched": 3})
        self.assertEqual(finished.returncode, 0, finished.stdout)
        self.assertEqual(json.loads((self.base / "results" / "stress" / "job.json").read_text(encoding="utf-8")), {"job": "stress"})
        self.assertTrue((self.base / "results" / "suite_patched" / "job.json").is_file())
        self.assertEqual(self.summary(), {"exit_codes": {"stress": 0, "suite_patched": 3}, "failed": []})
        self.assertFalse((self.base / "out").exists())
        self.assertFalse((self.base / "work").exists())

    def test_a_failed_preflight_fails_the_job_after_running_the_rest(self):
        finished = self.run_preflights({"stress": 1, "suite_patched": 0})
        self.assertEqual(finished.returncode, 1, finished.stdout)
        self.assertEqual(self.summary()["failed"], ["stress"])
        self.assertTrue((self.base / "results" / "suite_patched" / "job.json").is_file())


LAL_TEST_XML = """<testsuites><testsuite>
<testcase classname="test_phenomxphm_multiphase" name="test_shared[default]"/>
<testcase classname="test_phenomxphm_multiphase" name="test_fallback[NonGRAmp21]">{failure}</testcase>
</testsuite></testsuites>"""


class TestCollectBuild(TempCase):
    def make_build(self, failure="", check_ok=True, packed=True):
        run_dir = self.base / "run"
        out = run_dir / "build" / "out"
        write(out / "BUILT.txt", "tag lalsuite-v8.0.2\npatch_sha256 c788465ba5aaaa\nhost node1\n")
        write(out / "lal_test.xml", LAL_TEST_XML.format(failure=failure))
        write(out / "check_multiphase.json", json.dumps({"ok": check_ok, "fd_level": {"speedup_nine_phases": {"n": 100, "median": 7.3}}}))
        if packed:
            write(out / "lal_pack.json", json.dumps({"path": "/x/lal_c788465ba5.tar.gz"}))
        write(run_dir / "build" / "job.out", "== Done\n")
        return run_dir

    def summarise(self, run_dir):
        return collect.summarise(run_dir, self.base / "results", [])

    def problems(self, summary, prefix):
        return "\n".join(problem for problem in summary["problems"] if problem.startswith(prefix))

    def test_a_good_build_has_no_problems_and_its_reports_come_back(self):
        summary = self.summarise(self.make_build())
        self.assertEqual(self.problems(summary, "build"), "")
        build = summary["build"]
        self.assertEqual((build["tag"], build["patch"], build["host"]), ("lalsuite-v8.0.2", "c788465ba5", "node1"))
        self.assertEqual(build["lal_test"], {"passed": 2})
        self.assertTrue((self.base / "results" / "build" / "BUILT.txt").is_file())
        self.assertTrue((self.base / "results" / "build" / "job.out_tail.txt").is_file())
        text = collect.render(summary)
        self.assertIn("build on node1: lalsuite-v8.0.2 with patch c788465ba5", text)
        self.assertIn("7.3x (median)", text)

    def test_a_failing_lal_test_or_check_or_no_tarball_is_a_problem(self):
        summary = self.summarise(self.make_build(failure='<failure message="x"/>', check_ok=False, packed=False))
        problems = self.problems(summary, "build")
        self.assertIn("test_phenomxphm_multiphase.test_fallback[NonGRAmp21]", problems)
        self.assertIn("check_multiphase.py found cases that disagree", problems)
        self.assertIn("No LAL tarball", problems)

    def test_a_build_that_never_ran_is_a_problem(self):
        (self.base / "run" / "build").mkdir(parents=True)
        problems = self.problems(self.summarise(self.base / "run"), "build")
        for expected in ("No LAL tarball", "No report of the patch's LALSimulation test", "check_multiphase.py did not run"):
            self.assertIn(expected, problems)

    def test_failed_or_unfinished_preflights_are_a_problem(self):
        run_dir = self.make_build()
        (run_dir / "preflights").mkdir()
        self.assertIn("preflights: Not finished", self.summarise(run_dir)["problems"])
        write(run_dir / "preflights" / "results" / "summary.json", json.dumps({"exit_codes": {"stress": 1}, "failed": ["stress"]}))
        write(run_dir / "preflights" / "results" / "stress" / "job.json", "{}")
        summary = self.summarise(run_dir)
        self.assertIn("preflights: Failed: ['stress']", summary["problems"])
        self.assertTrue((self.base / "results" / "preflights" / "stress" / "job.json").is_file())
        self.assertIn("pre-flights: exit codes {'stress': 1}", collect.render(summary))

    def test_a_run_without_these_jobs_has_no_entries_for_them(self):
        run_dir = self.base / "run"
        run_dir.mkdir()
        summary = self.summarise(run_dir)
        self.assertNotIn("build", summary)
        self.assertNotIn("preflights", summary)


def configure_args(text: str, env: str) -> list:
    body = text.split("CONFIGURE_ARGS=(", 1)[1].split("\n)", 1)[0]
    return [line.strip().replace(env, "ENV") for line in body.splitlines() if line.strip()]


class TestBuildScripts(unittest.TestCase):
    def test_the_job_configures_as_build_lal_sh(self):
        login = configure_args((LAL / "build_lal.sh").read_text(encoding="utf-8"), "$ENV")
        job = configure_args((LAL / "build_lal_job.sh").read_text(encoding="utf-8"), "$HERE/env")
        self.assertEqual(job, login)

    def test_the_job_s_environment_has_build_lal_sh_s_packages_and_git(self):
        login = (LAL / "build_lal.sh").read_text(encoding="utf-8")
        pins = {name: login.split(f"{name}_PIN=", 1)[1].split()[0] for name in ("SWIG", "NUMPY")}
        create = login.split('--override-channels \\', 1)[1].split("\nfi", 1)[0]
        expected = {word.strip('"').replace("$NUMPY_PIN", pins["NUMPY"]).replace("$SWIG_PIN", pins["SWIG"]) for word in create.split() if word != "\\"}
        launcher = (LAL / "launch_pr_checks.sh").read_text(encoding="utf-8")
        packages = set(launcher.split("PACKAGES=(", 1)[1].split(")", 1)[0].split())
        self.assertEqual(packages - expected, {"git", "conda-pack"})
        self.assertEqual(expected - packages, set())

    def test_the_launcher_copies_every_script_the_dag_sends(self):
        text = (LAL / "launch_pr_checks.sh").read_text(encoding="utf-8")
        for script in (*jobs.SCRIPTS, *dag.BUILD_SCRIPTS, "run_preflights.py"):
            self.assertIn(f"/{script}", text, script)


if __name__ == "__main__":
    unittest.main()
