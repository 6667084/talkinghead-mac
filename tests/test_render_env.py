"""Run in the render environment:  talkinghead-env/.venv/bin/python -m unittest tests.test_render_env"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

_tmp = tempfile.mkdtemp()
os.environ["TH_CACHE_DIR"] = _tmp  # never touch the real per-machine cache
from thmac import lipcheck, units  # noqa: E402


class Pauses(unittest.TestCase):
    def test_finds_long_silences_only(self):
        env = np.ones(100)
        env[10:30] = 0.0   # 0.8 s: found, trimmed by 2 frames on each side
        env[50:54] = 0.0   # 0.16 s: too short
        self.assertEqual(lipcheck.pauses(env), [(12 / 25, 28 / 25)])

    def test_score_separates_closing_from_open_mouth(self):
        env = np.ones(100)
        env[40:60] = 0.0
        env[:40] = 2.0
        closing = np.full((100, 4), 0.06)
        closing[40:60, 0] = 0.01
        stuck = np.full((100, 4), 0.06)
        spans = lipcheck.pauses(env)
        self.assertLess(lipcheck.score(closing, env, spans)["ratio"], 0.3)
        self.assertAlmostEqual(lipcheck.score(stuck, env, spans)["ratio"], 1.0)

    def test_frames_without_a_face_are_counted_not_fatal(self):
        env = np.ones(50)
        env[20:35] = 0.0
        rows = np.full((50, 4), 0.05)
        rows[3] = np.nan
        self.assertEqual(lipcheck.score(rows, env, lipcheck.pauses(env))["no_face_frames"], 1)


class _Clock:
    now = 0.0


class _Fake:
    """Stands in for a Core ML model: per-unit latency and output offset."""
    speed = {"ALL": 0.02, "CPU_AND_GPU": 0.001}
    offset = {"ALL": 0.0, "CPU_AND_GPU": 0.0001}

    def __init__(self, path, u):
        if u not in self.speed:
            raise RuntimeError("unit unavailable")
        self.u = u

    def predict(self, feeds):
        _Clock.now += self.speed[self.u]  # a fake clock: real sleeps made the comparison flaky under load
        return [{"out": np.zeros(4, np.float32) + self.offset[self.u]} for _ in feeds]


class Units(unittest.TestCase):
    def setUp(self):
        # replace the cache path explicitly: the module may have been imported before TH_CACHE_DIR was set
        self._key, self._cache = units._key, units.CACHE
        units.CACHE = Path(tempfile.mkdtemp()) / "warp_units.json"
        units._key = lambda path: "test-machine"
        self._clock = units.time.perf_counter
        units.time.perf_counter = lambda: _Clock.now
        os.environ.pop("TH_WARP_UNITS", None)

    def tearDown(self):
        units.time.perf_counter = self._clock
        units._key, units.CACHE = self._key, self._cache
        os.environ.pop("TH_WARP_UNITS", None)

    def test_picks_the_faster_unit_and_caches_it(self):
        u, info = units.choose("warp.mlpackage", loader=_Fake)
        self.assertEqual((u, info["source"]), ("CPU_AND_GPU", "measured"))
        self.assertEqual(json.loads(units.CACHE.read_text())["units"], "CPU_AND_GPU")
        self.assertEqual(units.choose("warp.mlpackage", loader=None)[1]["source"], "cache")

    def test_keeps_upstream_default_when_output_differs(self):
        class Wrong(_Fake):
            offset = {"ALL": 0.0, "CPU_AND_GPU": 0.05}
        self.assertEqual(units.choose("warp.mlpackage", loader=Wrong)[0], "ALL")

    def test_keeps_upstream_default_when_not_clearly_faster(self):
        class Even(_Fake):
            speed = {"ALL": 0.004, "CPU_AND_GPU": 0.004}
        self.assertEqual(units.choose("warp.mlpackage", loader=Even)[0], "ALL")

    def test_a_unit_that_fails_to_load_is_skipped(self):
        class NoGpu(_Fake):
            speed = {"ALL": 0.001}
        self.assertEqual(units.choose("warp.mlpackage", loader=NoGpu)[0], "ALL")

    def test_environment_override(self):
        os.environ["TH_WARP_UNITS"] = "CPU_ONLY"
        self.assertEqual(units.choose("warp.mlpackage", loader=_Fake)[0], "CPU_ONLY")
        os.environ["TH_WARP_UNITS"] = "CPU_AND_NE"  # measured wrong on M1 Ultra: cannot be forced
        with self.assertRaises(ValueError):
            units.choose("warp.mlpackage", loader=_Fake)

    def test_no_reference_means_no_switch_and_no_cache(self):
        class NoAll(_Fake):
            speed = {"CPU_AND_GPU": 0.001}
        u, info = units.choose("warp.mlpackage", loader=NoAll)
        self.assertEqual((u, info["source"]), ("ALL", "unverified"))
        self.assertFalse(units.CACHE.exists())

    def test_metrics_that_cannot_be_computed_are_null(self):
        env = np.ones(50)  # no pause at all
        res = lipcheck.score(np.full((50, 4), 0.05), env, lipcheck.pauses(env))
        self.assertIsNone(res["pause"])
        json.dumps(res, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
