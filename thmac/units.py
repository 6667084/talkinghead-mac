"""Pick the Core ML compute units for the warp network per machine.

Upstream loads coreml/warp.mlpackage on ComputeUnit.ALL everywhere. On an M1 Ultra (macOS 15) that costs about
513 ms per frame, against 27 ms on CPU_AND_GPU with numerically equal output (max abs diff 0.00024). Other chips
(M4 Pro, M3 Pro) are fast on ALL, so the choice is measured once per machine and cached.

    python -I -m thmac.units            # print the measured table and the cached choice
    TH_WARP_UNITS=ALL|CPU_AND_GPU|auto  # override (auto is the default)

CPU_AND_NE is measured for the table but never chosen: on the M1 Ultra its output differs by 0.069.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time  # tests replace time.perf_counter on this module
from pathlib import Path

CANDIDATES = ("ALL", "CPU_AND_GPU")  # eligible choices, upstream default first
MAX_DIFF = 0.005  # a faster unit must reproduce the output of ALL this closely (values are O(1))
BATCH = 4  # frames per render call upstream
ALLOWED = ("ALL", "CPU_AND_GPU", "CPU_ONLY")  # values TH_WARP_UNITS may force
CACHE = Path(os.environ.get("TH_CACHE_DIR", "~/.cache/talkinghead-mac")).expanduser() / "warp_units.json"


def _machine() -> str:
    def sysctl(key):
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        return r.stdout.strip()
    return f"{sysctl('machdep.cpu.brand_string')}|{sysctl('hw.model')}|macOS {platform.mac_ver()[0]}"


def _key(path) -> str:
    import coremltools
    weights = Path(path) / "Data/com.apple.CoreML/weights/weight.bin"
    size = weights.stat().st_size if weights.exists() else 0
    return f"{_machine()}|coremltools {coremltools.__version__}|warp {size}"


def _feeds():
    import numpy as np
    rng = np.random.default_rng(0)
    kp_s = rng.uniform(-0.6, 0.6, (1, 21, 3)).astype(np.float32)
    return {"f_s": rng.standard_normal((1, 32, 16, 64, 64)).astype(np.float32), "kp_s": kp_s,
            "kp_d": (kp_s + rng.normal(0, 0.03, kp_s.shape)).astype(np.float32)}


def measure(path, units=("ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"), runs=5, loader=None) -> list[dict]:
    """Time one warp prediction per compute unit. Returns rows of {units, ms, max_diff (against ALL), error}."""
    import numpy as np
    if loader is None:
        from ampixa_talkinghead.renderers import _CoreMLModel as loader
    feeds, rows, outs = [_feeds()] * BATCH, [], {}  # batched like the real render loop
    for u in units:
        try:
            model = loader(path, u)
            model.predict(feeds)  # warm-up (includes compilation for the unit)
            t0 = time.perf_counter()
            for _ in range(runs):
                out = model.predict(feeds)
            ms = 1000 * (time.perf_counter() - t0) / (runs * BATCH)
            outs[u] = np.asarray(next(iter(out[0].values())), dtype=np.float32)
            rows.append({"units": u, "ms": round(ms, 1)})
            del model
        except Exception as exc:  # a unit that cannot load is reported, not fatal
            rows.append({"units": u, "ms": None, "error": f"{type(exc).__name__}: {exc}"[:200]})
    ref = outs.get("ALL")  # upstream's choice is the reference: a replacement must reproduce its output
    for r in rows:
        if ref is not None and r["units"] in outs:  # no reference, no claim about accuracy
            r["max_diff"] = round(float(np.max(np.abs(outs[r["units"]] - ref))), 5)
    return rows


def forced_units():
    """The value of TH_WARP_UNITS, None for auto. Raises on a value that is not allowed. render() calls this
    before any model loads: upstream treats an error inside a renderer as "try the next backend"."""
    forced = os.environ.get("TH_WARP_UNITS", "auto")
    if forced == "auto":
        return None
    if forced not in ALLOWED:
        raise ValueError(f"TH_WARP_UNITS must be auto or one of {', '.join(ALLOWED)} (CPU_AND_NE changes the output)")
    return forced


def choose(path, loader=None) -> tuple[str, dict]:
    """Return (units, info). Reads TH_WARP_UNITS, then the per-machine cache, else measures and caches."""
    forced = forced_units()
    if forced:
        return forced, {"source": "TH_WARP_UNITS"}
    key = _key(path)
    try:
        cached = json.loads(CACHE.read_text())
        if cached.get("key") == key and cached.get("units") in CANDIDATES:
            return cached["units"], {"source": "cache", "table": cached.get("table")}
    except (OSError, ValueError):
        pass
    table = measure(path, units=CANDIDATES, runs=3, loader=loader)
    ok = [r for r in table if r["units"] in CANDIDATES and r.get("ms") and r.get("max_diff", 1) <= MAX_DIFF]
    # keep upstream's ALL unless another unit is clearly (>20%) faster
    best = min(ok, key=lambda r: r["ms"] * (1.0 if r["units"] == "ALL" else 1.2), default=None)
    units = best["units"] if best else "ALL"
    if not any(r["units"] == "ALL" and r.get("ms") for r in table):
        return "ALL", {"source": "unverified", "table": table}  # no reference: keep upstream's behaviour, cache nothing
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"key": key, "units": units, "table": table}, indent=1))
    os.replace(tmp, CACHE)
    return units, {"source": "measured", "table": table}


def install() -> dict:
    """Patch ampixa_talkinghead so the warp network loads on the chosen units. Call before creating an Avatar."""
    from ampixa_talkinghead import renderers
    state = {}
    original = renderers._CoreMLModel.__init__
    if getattr(original, "_thmac", False):
        return state

    def init(self, path, compute_units):
        if compute_units == "ALL" and "warp" in Path(str(path)).name:
            if "units" not in state:
                def plain(p, u):  # an unpatched loader for the measurement
                    m = renderers._CoreMLModel.__new__(renderers._CoreMLModel)
                    original(m, p, u)
                    return m
                state["units"], state["info"] = choose(path, loader=plain)
            compute_units = state["units"]
        original(self, path, compute_units)

    init._thmac = True
    renderers._CoreMLModel.__init__ = init
    return state


def main():
    from ampixa_talkinghead import weights
    path = weights.path("coreml/warp.mlpackage")
    print(_machine())
    print(f"{'compute units':<14}{'ms/frame':>10}{'diff vs ALL':>13}")
    for r in measure(path):
        print(f"{r['units']:<14}{r['ms'] if r['ms'] is not None else 'failed':>10}{r.get('max_diff', r.get('error', '-')):>13}")
    CACHE.unlink(missing_ok=True)
    units, _ = choose(path)
    print(f"chosen for this machine: {units} (cached in {CACHE})")


if __name__ == "__main__":
    sys.exit(main())
