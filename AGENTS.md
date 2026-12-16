# For agents and maintainers

Read this before changing anything here. Chinese-speaking agents on the maintainers' machines also have a local
routing note outside this repository; this file is the source of truth for the code.

## What this project is

A wrapper around [Ampixa talkinghead](https://github.com/Ampixa/talkinghead). We do not train, modify or vendor
the model. `install.sh` fetches upstream source and weights at pinned revisions into git-ignored folders; our code
lives in `thmac/`, about 750 lines.

Three public places hold everything needed to rebuild an installation:

| What | Where |
| --- | --- |
| Our code and docs | `github.com/6667084/talkinghead-mac` (this repository) |
| Upstream source at the pinned commit | `github.com/Ampixa/talkinghead`; copy: `github.com/6667084/talkinghead`, tag `talkinghead-mac-pin` |
| Model weights at the pinned revision | `huggingface.co/ampixa/talkinghead`; copy: `huggingface.co/YCF-AI/talkinghead-mac` |

The copies are unmodified and exist only so the pinned versions survive upstream changes. Never edit them:
change this repository instead.

```
install.sh                pinned source + Python 3.11 env + weights with checksum verification; falls back to our copies
bin/talkinghead.sh        the only entry point for rendering: render (default), --bench, --lipcheck
thmac/units.py            measures Core ML compute units for the warp network, caches the choice, patches the loader in memory
thmac/render.py           source/audio -> mp4: 25 fps resample, render lock, verify, atomic publish, JSON result
thmac/mcp_server.py       MCP server "media-avatar": avatar_video, avatar_status, doctor (stdlib + mcp only)
thmac/lipcheck.py         mouth-opening metrics and plot
tests/test_render_env.py  runs in talkinghead-env (needs numpy)
tests/test_mcp.py         runs in the root uv env (needs mcp); uses a stub renderer, loads no model
docs/benchmarks*.md       every published number and how it was measured
```

Git-ignored and machine-local: `talkinghead/` (upstream clone), `talkinghead-env/`, `weights/`, `.venv/`, `评测/`
(test media and renders; third-party footage, never commit it).

Two Python environments on purpose. Rendering needs Python 3.11 with coremltools, onnxruntime and mediapipe.
The MCP server needs only `mcp` and starts renders as subprocesses, so a server import never loads a model and
agents can keep it running cheaply.

State outside the repository: `~/.cache/talkinghead-mac/` (`warp_units.json`, `render.lock`, `jobs/`). Override
with `TH_CACHE_DIR`. Safe to delete when no render is running.

## Check your change

```sh
uv run python -m unittest tests.test_mcp                                  # about 15 s
talkinghead-env/.venv/bin/python -m unittest tests.test_render_env        # under 1 s
bin/talkinghead.sh photo.jpg speech.wav out.mp4 --json                    # a real render; read warnings and ms_per_frame
bin/talkinghead.sh --lipcheck speech.wav out.mp4                          # compare with docs/benchmarks.md
```

A change to rendering is not done until a real render has been watched with sound. The lip check catches a mouth
that stays open; it cannot tell you the speech looks right.

## Rules

1. **No upstream code or weights in this repository.** Patch in memory (as `units.install` does) or contribute
   upstream. Never add code from non-commercial or AGPL projects. InsightFace models are non-commercial: do not
   add a dependency on them.
2. **Every number in the README and docs is a measurement.** When you change one, re-measure it on the stated
   machine and update both languages. Mark extrapolations as estimates. Do not round a failure into a success.
3. **`CPU_AND_NE` is not a candidate for the warp network.** It is the fastest on M1 Ultra and its output is
   wrong by 0.049. If a future macOS fixes that, show the difference numbers before enabling it.
4. **Bump `VERSION` in `thmac/mcp_server.py`** when a change alters rendered output, so cached videos are not
   served for the new behaviour. The cache key already covers input contents and every option.
5. **Outputs are published atomically.** Render to a temporary file, verify, then `os.replace`. State JSON is
   written the same way. Keep it so: agents call these tools concurrently.
6. **Tool parameters stay plain** (`str`, `int`, `float`, `bool`, no `Optional`, no `Literal`). Some MCP clients
   reject `$ref` and `anyOf`; a test enforces this.
7. **Do not kill processes by name.** A render that must be stopped is stopped by the pid in
   `~/.cache/talkinghead-mac/jobs/<job_id>.json`, after checking it with `ps -p <pid>`.
8. **README.md and README.zh-CN.md, and the two benchmark files, change together.**

## Rebuilding on a new or repaired machine

Needs Apple silicon macOS, `git` and [`uv`](https://docs.astral.sh/uv/). Nothing from the old machine is required.

```sh
git clone https://github.com/6667084/talkinghead-mac.git && cd talkinghead-mac
./install.sh --full            # add --mirror if Ampixa's repositories are gone; it also happens automatically
bin/talkinghead.sh --bench     # measures this machine and caches the compute-unit choice
uv run python -m unittest tests.test_mcp
```

Then register the MCP server with each agent, replacing `<dir>` with the absolute path of the clone:

```sh
claude mcp add media-avatar -- uv --directory <dir> run python -m thmac.mcp_server      # Claude Code
codex mcp add media-avatar -- uv --directory <dir> run python -m thmac.mcp_server       # Codex
```

Other clients take the same command in their MCP settings. Call the `doctor` tool to confirm; every check
should be `ok`. Not restored, and not needed: `~/.cache/talkinghead-mac/` (rebuilt on first use) and old renders.

## Updating upstream

1. Read upstream's changelog. Look for changes to `renderers.py` (`_CoreMLModel`, `CoreMLRenderer`): that is the
   one place we patch. If upstream starts choosing warp units itself, delete our patch rather than stacking on it.
2. Change `COMMIT` and, if the weights moved, `HF_REVISION`, `MANIFEST_SHA256`, `LICENSE_SHA256` and `NOTICE_SHA256` (`shasum -a 256`, taken
   from huggingface.co itself, not a mirror) in `install.sh`. Upstream pins its weights revision in
   `ampixa_talkinghead/weights.py`; the two must match.
3. Refresh our copies, then pin them: sync the fork and move its tag (`git push --force <fork> <new commit>:refs/tags/talkinghead-mac-pin`),
   upload the new weight folders, `MANIFEST.json`, `LICENSE` and `NOTICE` to the Hugging Face mirror unchanged
   (keep the original model card as `README.upstream.md`), and set `MIRROR_HF_REVISION` to the new mirror commit.
4. Run `./install.sh` and `./install.sh --mirror` in fresh clones, then the checks above, then section 1–3 of the benchmarks.
5. Update the versions in `docs/benchmarks*.md` and on the mirror's model card, and bump `VERSION` in the MCP server.

## Known problems worth working on

- Photo mode leaves the mouth slightly open in some pauses (first three of seven in our test sentence).
- Video mode lip sync is weak when the source person is talking. Untested with a silent source clip.
- No objective lip-sync score (SyncNet LSE-C/D) for Mandarin. One speaker, one face tested.
- Video sources are registered frame by frame and held in memory: 5.1 GB for 16 s at 60 fps. A cap or a
  trim-to-N-seconds option would help.
- The compute-unit finding has not been reported upstream. M1 Max and M2 Ultra are unmeasured.
- Faces are softer than the source. An optional face-restoration pass was not evaluated.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Using SOCKS proxy, but the 'socksio' package is not installed` | `ALL_PROXY=socks5h://…` in the shell. `install.sh` and `bin/talkinghead.sh` unset it; do the same if you call Python directly. |
| First render much slower than the table | Core ML compilation and the one-time unit measurement. The second run is the real speed. |
| About 500 ms/frame every run | The unit cache holds `ALL`. Run `bin/talkinghead.sh --bench` and read the table; check `TH_WARP_UNITS` is unset. |
| `The mouth may not fully close` in `warnings` | The photo's mouth is open. Use another photo; no option fixes it. |
| `Core ML decoder rejected CPU_AND_NE` in `notes` | Expected on M1 Ultra: upstream's accuracy check falls back to the GPU. |
| `quality=full` fails to import torch | Run `./install.sh --full`. |
| MCP job stays `running` | `doctor()` lists running jobs; the log is `~/.cache/talkinghead-mac/jobs/<job_id>.err`. The `pid` in `<job_id>.json` is the render process itself. |
