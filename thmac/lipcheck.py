"""Lip-sync sanity numbers without a SyncNet model: mouth opening per frame against the speech track.

    python -I -m thmac.lipcheck AUDIO VIDEO [VIDEO ...] [--closures 5.60,6.32] [--labels a,b] [--plot out.png] [--json]

For every video (25 fps, the same speech as AUDIO) it reports
  speak    mean mouth opening on the loudest 40 % of frames
  pause    mean mouth opening inside silences of 0.3 s or longer (found from the audio)
  ratio    pause / speak: below about 0.8 the mouth visibly closes between phrases, near or above 1 it does not
  closure  mean of the smallest opening around each --closures time (seconds where a b/p/m sound starts)
  eye      mean eye opening (height / width); a real talking person measured 0.32 on our reference clip
  head     head travel, px (std of the nose tip in x plus y)
Opening = distance between the inner lips (MediaPipe landmarks 13, 14) / face height (10, 152).

These are checks, not a benchmark score: they catch a mouth that stays open in silence or never closes on
bilabials, which is what the two rejected models failed on. They do not measure phoneme accuracy.
The raw correlation between loudness and opening is printed for completeness and is too noisy to rank models with
(a clip dubbed with unrelated speech scored 0.15).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

FPS = 25


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def envelope(audio, n=None):
    raw = subprocess.run([_ffmpeg(), "-nostdin", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    hop = 16000 // FPS
    n = n or len(a) // hop
    return np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) if (i + 1) * hop <= len(a) else 0.0 for i in range(n)])


def pauses(env, min_s=0.3, rel=0.08, trim=2):
    """Silences as (start_s, end_s): frames below rel x the 95th-percentile loudness for at least min_s,
    with `trim` frames cut from each side (the mouth is still moving at the edges)."""
    quiet = env < rel * np.percentile(env, 95)
    out, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) / FPS >= min_s and j - i > 2 * trim:
                out.append(((i + trim) / FPS, (j - trim) / FPS))
            i = j
        else:
            i += 1
    return out


def track(video, landmarker):
    """Per frame: mouth opening, eye opening, nose x, nose y (NaN where no face is found)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(landmarker)), running_mode=vision.RunningMode.IMAGE, num_faces=1))
    cap = cv2.VideoCapture(str(video))
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if not res.face_landmarks:
            rows.append([np.nan] * 4)
            continue
        p = np.array([[l.x * w, l.y * h] for l in res.face_landmarks[0]])
        d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
        eye = (d(159, 145) / d(33, 133) + d(386, 374) / d(362, 263)) / 2
        rows.append([d(13, 14) / d(10, 152), eye, p[1][0], p[1][1]])
    cap.release()
    return np.array(rows)


def score(rows, env, pause_spans, closures=()):
    n = min(len(rows), len(env))
    m, env = rows[:n, 0], env[:n]
    ok = ~np.isnan(m)
    t = np.arange(n) / FPS
    in_pause = np.zeros(n, bool)
    for a, b in pause_spans:
        in_pause |= (t >= a) & (t < b)
    speak = env > np.percentile(env, 60)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = float(np.nanmean(m[speak])) if speak.any() else float("nan")
        pa = float(np.nanmean(m[in_pause])) if in_pause.any() else float("nan")
    cl = [float(np.nanmin(m[max(0, int(x * FPS) - 1):int(x * FPS) + 2])) for x in closures if int(x * FPS) < n]
    def num(x, digits):  # None where a metric cannot be computed (no pause, no face): NaN is not valid JSON
        x = float(x)
        return round(x, digits) if np.isfinite(x) else None

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corr = np.corrcoef(env[ok], m[ok])[0, 1] if ok.sum() > 2 else np.nan
        return {"frames": n, "speak": num(sp, 4), "pause": num(pa, 4), "ratio": num(pa / sp if sp else np.nan, 2),
                "closure": num(np.mean(cl), 4) if cl else None,
                "eye": num(np.nanmean(rows[:n, 1]), 3),
                "head_px": num(np.nanstd(rows[:n, 2]) + np.nanstd(rows[:n, 3]), 1),
                "corr": num(corr, 2), "no_face_frames": int((~ok).sum())}


def plot(path, env, pause_spans, curves, closures=()):
    """Small multiples on one time axis: loudness on top, one mouth-opening panel per video. Silences are shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, blue, band = "#191919", "#666666", "#e6e6e6", "#257de0", "#f1f1f1"
    k = len(curves) + 1
    fig, axes = plt.subplots(k, 1, figsize=(10, 1.5 + 1.45 * k), sharex=True, dpi=160)
    t = np.arange(len(env)) / FPS
    top = max(float(np.nanmax(c[:len(env)])) for _, c in curves) * 1.1
    for i, ax in enumerate(axes):
        for a, b in pause_spans:
            ax.axvspan(a, b, color=band, lw=0)
        if i == 0:
            ax.fill_between(t, env, color=muted, lw=0)
            ax.set_ylim(0, float(env.max()) * 1.1)
            ax.set_title("speech loudness (RMS); shaded = silence of 0.3 s or longer", loc="left", fontsize=9, color=ink)
        else:
            label, c = curves[i - 1]
            ax.plot(t[:len(c)], c[:len(t)], color=blue, lw=1.6)
            for x in closures:
                ax.plot([x], [top * 0.04], marker="|", color=ink, ms=6, mew=1)
            ax.set_ylim(0, top)
            ax.set_title(f"mouth opening / face height: {label}", loc="left", fontsize=9, color=ink)
        ax.grid(axis="y", color=grid, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].set_xlabel("seconds" + ("   (ticks at the bottom: b/p/m onsets, where the lips should meet)" if len(closures) else ""),
                        fontsize=8, color=muted)
    axes[-1].set_xlim(0, t[-1])
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lipcheck", description=__doc__.split("\n\n")[0])
    p.add_argument("audio")
    p.add_argument("videos", nargs="+")
    p.add_argument("--closures", default="", help="comma-separated seconds where a bilabial (b/p/m) starts")
    p.add_argument("--labels", default="", help="comma-separated names for the videos (table and plot)")
    p.add_argument("--landmarker", help="face_landmarker.task; default: the one in the talkinghead weights")
    p.add_argument("--plot", help="write a PNG of the curves")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    lm = a.landmarker
    if not lm:
        from ampixa_talkinghead import weights
        lm = weights.path("common/face_landmarker.task")
    closures = [float(x) for x in a.closures.split(",") if x.strip()]
    labels = [x for x in a.labels.split(",") if x] or [Path(v).stem for v in a.videos]
    env = envelope(a.audio)
    spans = pauses(env)
    out, curves = [], []
    for label, v in zip(labels, a.videos):
        rows = track(v, lm)
        out.append({"video": label, **score(rows, env, spans, closures)})
        curves.append((label, rows[:, 0]))
    if a.plot:
        plot(a.plot, env, spans, curves, closures)
    if a.json:
        print(json.dumps({"pauses": [[round(x, 2), round(y, 2)] for x, y in spans], "results": out}, ensure_ascii=False,
                         allow_nan=False))
    else:
        print(f"{len(spans)} silences: " + " ".join(f"{x:.2f}-{y:.2f}" for x, y in spans))
        print(f"{'video':<26}{'speak':>8}{'pause':>8}{'ratio':>7}{'closure':>9}{'eye':>7}{'head':>7}{'corr':>6}")
        for r in out:
            cell = lambda k, w, d: f"{r[k]:>{w}.{d}f}" if r[k] is not None else f"{'-':>{w}}"
            print(f"{r['video']:<26}" + cell("speak", 8, 4) + cell("pause", 8, 4) + cell("ratio", 7, 2) + cell("closure", 9, 4)
                  + cell("eye", 7, 3) + cell("head_px", 7, 1) + cell("corr", 6, 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
