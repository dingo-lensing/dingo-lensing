"""Unit tests for lal/review_multiphase.py: The summary, page and plots from stress_multiphase.py's
records, and its run command on a stand-in LAL. Needs numpy and matplotlib, as the script does.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from helpers import SPEEDUPS, load_module, write  # noqa: E402

LAL = SPEEDUPS / "lal"
HAVE_PLOTTING = all(importlib.util.find_spec(name) is not None for name in ("numpy", "matplotlib"))
review = load_module("review_multiphase_under_test", LAL / "review_multiphase.py") if HAVE_PLOTTING else None


def record(kind, outcome, difference=0.0, mismatch=None, dictionary=None, single=0.02, multi=0.004, **draw):
    base = {"m1": 30.0, "m2": 10.0, "a_1": 0.5, "a_2": 0.3, "tilt_1": 1.0, "tilt_2": 2.0, "phi_12": 0.1, "phi_jl": 0.2, "theta_jn": 1.1, "phase": 0.3, "f_min": 20.0, "f_max": 448.0, "delta_f": 0.125, "f_ref": 20.0, "long_asc_nodes": 0.0, "num_phases": 9}
    return {"kind": kind, "chunk": 0, "position": 0, **base, **draw, "dictionary": dictionary or {}, "outcome": outcome, "difference": difference, "mismatch": mismatch, "single_seconds": single, "multi_seconds": multi, "single_error": None, "multi_error": None}


RECORDS = [
    record("dingo", "within_rtol", 1e-14, 1e-28),
    record("dingo", "within_rtol", 2e-14, 3e-28),
    record("dingo", "within_rtol", 4e-14, 2e-27),
    record("dingo", "exact", 0.0, 0.0),
    record("wide", "within_rtol", 3e-13, 1e-25, m1=400.0, m2=40.0),
    record("wide", "within_rtol", 1e-13, 5e-26, dictionary={"modes": [[2, 2], [3, 3]]}),
    record("wide", "both_raise", single=0.0, multi=0.0),
    record("wide", "exact", 0.0, 0.0, dictionary={"prec_version": 102})
]
STRESS = {"host": "node1", "lal": {"lal": "8.0.2", "lalsimulation": "7.0.1"}, "inputs": {"rtol": "1e-10", "seed": "2", "dingo_draws": "4", "wide_draws": "4", "num_processes": "16"}, "seconds": 9.0, "chunks_missing": [], "ok": True}


class TempCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def write_inputs(self, records=RECORDS):
        write(self.base / "stress.json", json.dumps(STRESS))
        with gzip.open(self.base / "records.jsonl.gz", "wt", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(line) + "\n" for line in records))
        return self.base / "stress.json", self.base / "records.jsonl.gz"


@unittest.skipUnless(HAVE_PLOTTING, "needs numpy and matplotlib")
class TestPieces(unittest.TestCase):
    def test_settings_in_a_few_words(self):
        cases = [
            ({}, "default"),
            ({"modes": [[2, 2], [3, 3]]}, "mode array (2,2) (3,3)"),
            ({"prec_version": 102}, "PrecVersion 102"),
            ({"convention": 6}, "convention 6"),
            ({"prec_threshold": 0.0}, "angle multibanding threshold 0")
        ]
        for dictionary, expected in cases:
            self.assertEqual(review.setting({"dictionary": dictionary}), expected)

    def test_total_mass_mass_ratio_and_chi_p(self):
        values = review.derived(record("dingo", "exact", a_1=0.5, tilt_1=math.pi / 2, a_2=0.0))
        self.assertEqual(values["total_mass"], 40.0)
        self.assertAlmostEqual(values["q"], 1 / 3)
        self.assertAlmostEqual(values["chi_p"], 0.5)

    def test_quantiles_skip_what_is_missing(self):
        self.assertEqual(review.quantiles([None, float("nan")]), {})
        result = review.quantiles([1.0, 2.0, 3.0, None])
        self.assertEqual((result["max"], result["n"], result["q50"]), (3.0, 3, 2.0))


@unittest.skipUnless(HAVE_PLOTTING, "needs numpy and matplotlib")
class TestRender(TempCase):
    def test_the_page_plots_and_summary(self):
        stress, records = self.write_inputs()
        summary = review.render(stress, records, self.base / "page")
        for name in ("differences.png", "mismatches.png", "parameters.png", "speedups.png", "review.md", "summary.json"):
            self.assertTrue((self.base / "page" / name).is_file(), name)
        dingo, wide = summary["kinds"]["dingo"], summary["kinds"]["wide"]
        self.assertEqual((dingo["draws"], dingo["outcomes"]), (4, {"within_rtol": 3, "exact": 1}))
        self.assertEqual(dingo["difference"]["max"], 4e-14)
        self.assertEqual(dingo["mismatch"]["max"], 2e-27)
        self.assertAlmostEqual(dingo["speedup"]["q50"], 5.0)
        self.assertEqual(wide["outcomes"], {"within_rtol": 2, "both_raise": 1, "exact": 1})
        self.assertEqual(wide["settings"]["PrecVersion 102"], {"exact": 1})
        page = (self.base / "page" / "review.md").read_text(encoding="utf-8")
        self.assertIn("| DINGO-like | 4 | 3 | 1 | 0 | 0 | 0 | 0 |", page)
        self.assertIn("| PrecVersion 102 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |", page)
        self.assertIn("| mode array (2,2) (3,3) | 1 | 1 | 0 | 0 | 0 | 0 | 0 |", page)
        self.assertIn("LAL 8.0.2, LALSimulation 7.0.1, on node1; seed 2", page)
        self.assertNotIn("—", page)  # no em dashes

    def test_without_records_the_page_still_says_what_ran(self):
        stress, _ = self.write_inputs()
        summary = review.render(stress, self.base / "missing.jsonl.gz", self.base / "page")
        self.assertEqual(summary["kinds"]["dingo"]["draws"], 0)
        self.assertTrue((self.base / "page" / "review.md").is_file())


@unittest.skipUnless(HAVE_PLOTTING, "needs numpy and matplotlib")
class TestRun(TempCase):
    def test_runs_the_stress_test_with_records_then_renders(self):
        from test_xphm_tests import FAKE_LAL, FAKE_LALSIMULATION, SerialPool

        site = self.base / "site"
        write(site / "lal" / "__init__.py", FAKE_LAL)
        write(site / "lalsimulation" / "__init__.py", FAKE_LALSIMULATION)
        path, environment = list(sys.path), dict(os.environ)

        def restore():
            sys.path[:] = path
            os.environ.clear()
            os.environ.update(environment)
            sys.modules.pop("lal", None)
            sys.modules.pop("lalsimulation", None)

        self.addCleanup(restore)
        SerialPool.lose_first = False
        output = self.base / "out"
        arguments = ["run", "--lal-site", str(site), "--dingo-draws", "200", "--wide-draws", "50", "--num-processes", "1", "--seed", "2", "--output-dir", str(output)]
        with mock.patch.object(review.stress_multiphase.multiprocessing, "Pool", SerialPool):
            self.assertEqual(review.main(arguments), 0)
        self.assertTrue(json.loads((output / "stress.json").read_text(encoding="utf-8"))["ok"])
        with gzip.open(output / "records.jsonl.gz", "rt", encoding="utf-8") as handle:
            self.assertEqual(sum(1 for _ in handle), 250)
        summary = json.loads((output / "page" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["kinds"]["dingo"]["draws"], summary["kinds"]["wide"]["draws"]), (200, 50))
        self.assertTrue((output / "page" / "parameters.png").is_file())


if __name__ == "__main__":
    unittest.main()
