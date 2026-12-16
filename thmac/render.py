"""Render a talking-head video: photo or short clip + speech -> mp4.

    python -I -m thmac.render SOURCE AUDIO OUTPUT [--quality fast|full] [--emotion happy] [--head-motion 1.2]
                                                 [--gestures] [--seed 1] [--json]

What this adds over calling ampixa_talkinghead directly:
- the warp network runs on the compute units measured fastest for this machine (see thmac/units.py);
- a video source at another frame rate is resampled to 25 fps first (upstream would change its speed);
- renders are serialised with a file lock, written to a temporary file and published only after the frame count
  and the audio track are checked, so a failed run never leaves a broken mp4 under the final name;
- upstream warnings (open mouth in the photo, no face found) are returned instead of being lost in the log.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FPS = 25
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt")
CACHE = Path(os.environ.get("TH_CACHE_DIR", "~/.cache/talkinghead-mac")).expanduser()


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.items = []

    def emit(self, record):
        msg = record.getMessage()
        if record.name.startswith("ampixa_talkinghead") and msg not in self.items:
            self.items.append(msg)


def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _video_info(path) -> tuple[float, int]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_FPS) or 0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def _has_audio(path) -> bool:
    r = subprocess.run([_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    return "Audio:" in r.stderr


def _to_25fps(src: Path, work: Path) -> Path:
    out = work / "source25.mp4"
    subprocess.run([_ffmpeg(), "-nostdin", "-y", "-v", "error", "-i", str(src), "-an", "-vf", f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)], check=True, capture_output=True)
    return out


def _sha(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render(source, audio, output, quality="fast", emotion=None, head_motion=None, gestures=False, seed=1,
           renderer=None, expect=None) -> dict:
    """expect: (sha1 of source, sha1 of audio) the caller keyed its cache on. The inputs are copied once the
    render lock is held and the copies are checked, so a file replaced while the job was queued fails the job
    instead of being rendered under the wrong cache key."""
    source, audio, output = Path(source).expanduser().resolve(), Path(audio).expanduser().resolve(), Path(output).expanduser().resolve()
    for f in (source, audio):
        if not f.is_file():
            raise FileNotFoundError(f"no such file: {f}")
    if output in (source, audio):
        raise ValueError("output must not be one of the inputs")
    if quality not in ("fast", "full"):
        raise ValueError("quality must be fast or full")
    if emotion is not None and str(emotion) not in EMOTIONS:
        raise ValueError(f"emotion must be one of {', '.join(EMOTIONS)}")
    from . import units
    units.forced_units()  # reject a bad TH_WARP_UNITS now
    t_wall = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    collect = _Collect()
    logging.getLogger().addHandler(collect)
    is_video = source.suffix.lower() not in IMAGE_EXT
    notes = []
    with tempfile.TemporaryDirectory(prefix=".th-", dir=output.parent) as tmp, open(CACHE / "render.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one render at a time: two would share the GPU and both slow down
        waited = time.perf_counter() - t_wall
        work = Path(tmp)
        src = source
        if expect:
            src, aud = work / f"source{source.suffix}", work / f"audio{audio.suffix}"
            shutil.copyfile(source, src)
            shutil.copyfile(audio, aud)
            if (_sha(src), _sha(aud)) != tuple(expect):
                raise RuntimeError("an input file changed after the job was submitted; submit it again")
            audio = aud
        if is_video:
            fps, _ = _video_info(src)
            if fps and abs(fps - FPS) > 0.5:
                src = _to_25fps(src, work)
                notes.append(f"source resampled from {fps:.2f} to {FPS} fps")
        state = units.install()
        from ampixa_talkinghead import Avatar
        avatar = Avatar(str(src), renderer=renderer or ("full" if quality == "full" else "auto"))
        tmp_out = work / "out.mp4"
        avatar.speak(str(audio), str(tmp_out), emotion=emotion, head_motion=head_motion,
                     gestures="auto" if gestures else None, seed=seed)
        stats = dict(avatar.last_stats or {})
        fps, frames = _video_info(tmp_out)
        expected = int(stats.get("frames") or 0)
        if frames <= 0 or (expected and abs(frames - expected) > 2):
            raise RuntimeError(f"output check failed: {frames} frames written, {expected} expected")
        if not _has_audio(tmp_out):
            raise RuntimeError("output check failed: no audio track")
        os.replace(tmp_out, output)
    logging.getLogger().removeHandler(collect)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"ok": True, "output": str(output), "mode": "video" if is_video else "photo", "quality": quality,
            "frames": frames, "duration_s": round(frames / FPS, 2), "wall_s": round(time.perf_counter() - t_wall, 1),
            "queued_s": round(waited, 1), "render_s": stats.get("render_s"), "ms_per_frame": stats.get("ms_per_frame"),
            "backend": stats.get("backend"), "warp_units": state.get("units"),
            "peak_rss_mb": round(rss / 2**20),
            # a decoder unit failing upstream's own accuracy check is expected on some chips: a note, not a warning
            "warnings": [w for w in collect.items if "decoder rejected" not in w],
            "notes": notes + [w for w in collect.items if "decoder rejected" in w]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="talkinghead-mac", description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="front-facing, closed-mouth photo; or a short video (keeps its own body and head motion)")
    p.add_argument("audio", help="speech audio, any format ffmpeg/librosa reads")
    p.add_argument("output", help="mp4 to write")
    p.add_argument("--quality", choices=("fast", "full"), default="fast",
                   help="fast: Core ML real-time renderer; full: PyTorch MPS, sharper teeth, about 2x slower")
    p.add_argument("--emotion", choices=EMOTIONS)
    p.add_argument("--head-motion", type=float, help="0 = still, 1 = default for photos, 1.5 = livelier; video default 0")
    p.add_argument("--gestures", action="store_true", help="add nods and tilts from speech prosody")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--renderer", help="pass an upstream renderer name (auto/realtime/full/onnx-cpu) instead of --quality")
    p.add_argument("--json", action="store_true", help="print the result as one JSON line (last line of stdout)")
    p.add_argument("--expect", nargs=2, metavar=("SOURCE_SHA1", "AUDIO_SHA1"), help=argparse.SUPPRESS)
    p.add_argument("--result-file", help=argparse.SUPPRESS)  # the MCP server reads the outcome from here
    a = p.parse_args(argv)

    def report(res):
        if a.result_file:
            tmp = f"{a.result_file}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(res, f, ensure_ascii=False)
            os.replace(tmp, a.result_file)

    try:
        res = render(a.source, a.audio, a.output, a.quality, a.emotion, a.head_motion, a.gestures, a.seed, a.renderer,
                     a.expect)
    except BaseException as exc:  # also Ctrl-C: the outcome is always recorded for the caller
        err = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report(err)
        if not isinstance(exc, Exception):
            raise
        if a.json:
            print(json.dumps(err, ensure_ascii=False))
        else:
            print(f"error: {err['error']}", file=sys.stderr)
        return 1
    report(res)
    if a.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"{res['output']}\n{res['duration_s']} s of video in {res['wall_s']} s "
              f"({res['ms_per_frame']} ms/frame, {res['backend']}, warp on {res['warp_units']}, peak {res['peak_rss_mb']} MB)")
        for w in res["warnings"] + res["notes"]:
            print(f"note: {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
