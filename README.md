# talkinghead-mac

**Local talking-head avatars on Apple silicon, free and offline.** One photo (or a clip of a few seconds) plus a speech
recording in, a lip-synced mp4 out. A 1-minute video renders in about 73 seconds on an M1 Ultra.

[简体中文](README.zh-CN.md) · [Benchmarks and scores](docs/benchmarks.md) · [For agents and maintainers](AGENTS.md)

This is a thin layer over [Ampixa talkinghead](https://github.com/Ampixa/talkinghead) (Apache-2.0, a distilled
[Ditto](https://github.com/antgroup/ditto-talkinghead)). The model is theirs. This repository adds what we needed to
put it into daily production on a Mac Studio:

| What | Why |
| --- | --- |
| **Per-machine Core ML tuning** (`thmac/units.py`) | Upstream runs the warp network on `ComputeUnit.ALL`. On an M1 Ultra that takes 460 ms per frame; on `CPU_AND_GPU` it takes 24 ms with the same output (max difference 0.00024). The right unit is measured once per machine and cached, so chips where `ALL` is already fast keep it. |
| **A render wrapper** (`thmac/render.py`, `bin/talkinghead.sh`) | Video sources at any frame rate, a render lock, output verified before it gets its final name, upstream warnings returned as data. |
| **An MCP server** (`thmac/mcp_server.py`) | `avatar_video`, `avatar_status`, `doctor` for Claude Code, Codex and other agents. Background jobs, server-side waiting, result cache. |
| **A lip-sync check** (`thmac/lipcheck.py`) | Mouth opening per frame against the speech track, with a plot. It is how we rejected two other models. |
| **Measured numbers** ([docs/benchmarks.md](docs/benchmarks.md)) | Speed, memory and lip checks for Mandarin speech, including the candidates that failed. |

## Measured on an M1 Ultra (64 GB, macOS 15.8)

| Input | Video length | Render time | Peak memory |
| --- | --- | --- | --- |
| Photo, `--quality fast` | 12.4 s | 21 s | 1.7 GB |
| Photo, `--quality fast` | 61.7 s | 73 s | 2.5 GB |
| Photo, `--quality full` | 61.7 s | 239 s | 3.8 GB |
| 3-second clip, `--quality fast` | 12.4 s | 33 s | 2.6 GB |
| Same photo with upstream's default compute units | 12.4 s | 162 s | 2.5 GB |

Times are whole-process wall time, model loading included. Output is 25 fps at the size of the input.

## Install

Apple silicon, macOS 14 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/) and git.

```sh
git clone https://github.com/6667084/talkinghead-mac.git
cd talkinghead-mac
./install.sh            # add --full for the sharper PyTorch renderer (about 400 MB more)
```

Everything lands inside the folder: the pinned upstream source, a Python 3.11 environment, and about 590 MB of
model files from Hugging Face, checked file by file against upstream's SHA-256 manifest, whose own digest is pinned in `install.sh`. Nothing is installed system-wide.
After that, rendering needs no network.

The installer takes the source and weights from Ampixa. If either is unreachable it falls back to our copies:
a [fork](https://github.com/6667084/talkinghead) that keeps the pinned commit, and an unmodified
[weights mirror](https://huggingface.co/YCF-AI/talkinghead-mac) on Hugging Face. `./install.sh --mirror` uses
only the copies. Both are checked against the same commit hash and the same pinned digests (manifest, every weight file,
`LICENSE`, `NOTICE`), and files those digests do not cover are deleted, so a copy cannot install different content.

## Use

```sh
bin/talkinghead.sh photo.jpg speech.wav out.mp4
bin/talkinghead.sh clip.mp4  speech.mp3 out.mp4 --quality full
bin/talkinghead.sh photo.jpg speech.wav out.mp4 --head-motion 1.4 --gestures --emotion happy
bin/talkinghead.sh --bench                               # compute-unit table for your machine
bin/talkinghead.sh --lipcheck speech.wav out.mp4 --plot curve.png
```

**Photo mode.** Use a front-facing photo with the **mouth closed** and even light. The face talks, blinks and
turns slightly; the body does not move. An open-mouth photo keeps the mouth from ever closing (measured in the
benchmarks), and the tool returns a warning when it sees one.

**Video mode.** Give it a clip instead of a photo, a few seconds is enough. The clip plays forward and back to
cover the audio, so the upper body, hands and head motion of the original stay; only the mouth and expression are
redone. Lip sync is weaker than in photo mode, and it is best when the person in the clip is not talking.
Upstream marks this mode experimental.

**What it does not do.** It does not generate new gestures or body motion from speech. If you need that, you need
a full video diffusion model, which we measured at roughly 7 hours per minute of video on the same machine.

## MCP server

```sh
uv --directory /path/to/talkinghead-mac run python -m thmac.mcp_server
```

Claude Code: `claude mcp add media-avatar -- uv --directory /path/to/talkinghead-mac run python -m thmac.mcp_server`

| Tool | Does |
| --- | --- |
| `avatar_video(source, audio, job, name, quality, emotion, head_motion, gestures, seed, wait_s)` | Renders to `<job>/avatar/<name>.<fingerprint>.mp4`. Waits up to `wait_s` seconds, then returns `completed` or a `job_id`. Same inputs and options return the cached file. |
| `avatar_status(job_id, wait_s)` | Waits on the server side for a running job. |
| `doctor()` | Checks the environment, weights, compute-unit choice and disk space. No rendering, no network. |

`job` must be an absolute folder outside temporary and cache directories, so results do not vanish.
Tool descriptions are written in Chinese; the parameters are the ones in the table.

## How good is the lip sync?

![Mouth opening against speech loudness for three renders](docs/lipcheck.png)

The same 12-second Mandarin sentence, three ways. Shaded bands are silences; ticks mark b/p/m sounds, where the
lips should meet. Photo mode from a closed-mouth photo closes on every bilabial and in the later silences, but
leaves a gap in the first three. Video mode follows the speech less closely. An open-mouth photo never closes.

These are sanity checks, not a SyncNet score, and upstream evaluated English and Nepali only. Watch a render with
your own speaker before you rely on it. Details, the numbers behind the plot and the models we rejected are in
[docs/benchmarks.md](docs/benchmarks.md).

## Known limits

- Faces come out slightly softer than the source photo. `--quality full` is sharper around teeth and edges.
- Tested with one male speaker, one face, Mandarin. Female voices, glasses, profiles and other languages are untested here.
- `--emotion happy` holds a smile, so the mouth stays open in pauses.
- Video mode loads every source frame: a 16-second 60 fps clip peaked at 5.1 GB. Trim long clips first.
- One render runs at a time; others queue on a file lock.

## License and credits

Code in this repository: Apache-2.0. It ships no weights and no upstream code; see [NOTICE](NOTICE) for what
`install.sh` downloads and under which terms. All credit for the model goes to
[Ampixa](https://github.com/Ampixa/talkinghead) and to the Ditto, LivePortrait and MediaPipe authors.

Only animate a face or use a voice that is yours or that you have permission to use, and label synthetic video
as such where your platform or law requires it.
