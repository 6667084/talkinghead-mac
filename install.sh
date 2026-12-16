#!/bin/sh
# install.sh [--full] [--no-weights]
# Sets up everything next to this script, nothing system-wide:
#   talkinghead/        upstream source, pinned commit
#   talkinghead-env/    Python 3.11 environment for rendering
#   weights/talkinghead pinned model files from Hugging Face (about 590 MB), verified against a manifest digest pinned here
# --full also installs PyTorch (about 400 MB) for --quality full.  Re-running is safe: finished steps are skipped.
set -eu
UPSTREAM=https://github.com/Ampixa/talkinghead.git
COMMIT=973b8d41c6bdc8f464608cd76da53d8da4c2dbbe
HF_REPO=ampixa/talkinghead
HF_REVISION=4b65dd2b5df7c69264302a086d09dd999f26a185
# sha256 of MANIFEST.json at that revision; it lists the digest of every weight file
MANIFEST_SHA256=69037b7b107f7a36934e28e9b7d13ed7ba39c22396434fca232d488bc8776c60

FULL=0; WEIGHTS=1
for a in "$@"; do case "$a" in --full) FULL=1 ;; --no-weights) WEIGHTS=0 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P); cd "$ROOT"
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "Apple silicon macOS only (found $(uname -s) $(uname -m))" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
# huggingface_hub/httpx cannot use a SOCKS proxy without the socksio package; HTTP(S)_PROXY still applies.
unset ALL_PROXY all_proxy

if [ ! -d talkinghead/.git ]; then
  git clone --quiet "$UPSTREAM" talkinghead
fi
git -C talkinghead fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C talkinghead checkout --quiet "$COMMIT"
echo "upstream source at $(git -C talkinghead rev-parse --short HEAD)"

PY=talkinghead-env/.venv/bin/python
[ -x "$PY" ] || uv venv --quiet --python 3.11 talkinghead-env/.venv
uv pip install --quiet --python "$PY" ./talkinghead matplotlib
[ "$FULL" = 1 ] && uv pip install --quiet --python "$PY" "torch>=2.1"
echo "render environment ready"

if [ "$WEIGHTS" = 1 ]; then
  "$PY" -I - "$HF_REPO" "$HF_REVISION" "$ROOT/weights" "$MANIFEST_SHA256" <<'PYEOF'
import hashlib, json, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, rev, base, manifest_sha = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
TIERS = ("common", "coreml", "web", "onnx", "realtime", "full")
final, stage = base / "talkinghead", base / "talkinghead.partial"


def sha(path):
    """A file: sha256 of its bytes. A folder (.mlpackage): upstream's rule, sorted relative paths + contents."""
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for p in files:
        if path.is_dir():
            h.update(str(p.relative_to(path)).encode())
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def verify(root):
    """Problems found in root, [] when it is complete and matches the manifest pinned in install.sh."""
    manifest = root / "MANIFEST.json"
    if not manifest.is_file():
        return ["MANIFEST.json missing"]
    if sha(manifest) != manifest_sha:  # the pin lives in this repository, not on the download server
        return ["MANIFEST.json does not match the pinned digest"]
    bad = []
    for f in json.loads(manifest.read_text())["files"]:
        if f["file"].split("/")[0] not in TIERS:
            continue
        p = root / f["file"]
        if not p.exists():
            bad.append(f"{f['file']} missing")
        elif sha(p) != f["sha256"]:
            bad.append(f"{f['file']} checksum mismatch")
    return bad


if not verify(final):
    print("weights already installed and verified")
    sys.exit(0)
# Download beside the live folder and switch only after verification, so a failed run never leaves
# unverified files where the renderer loads them. token=False: the model is public; never send a login
# token to the endpoint (HF_ENDPOINT may point at a third-party mirror).
snapshot_download(repo, revision=rev, local_dir=stage, token=False,
                  allow_patterns=["MANIFEST.json", "LICENSE", "NOTICE", "README.md", *[f"{t}/**" for t in TIERS]])
bad = verify(stage)
if bad:
    sys.exit("weights failed verification, nothing was installed (re-run to resume): " + "; ".join(bad))
shutil.rmtree(stage / ".cache", ignore_errors=True)
old = base / "talkinghead.old"
shutil.rmtree(old, ignore_errors=True)
if final.exists():
    final.rename(old)
stage.rename(final)
shutil.rmtree(old, ignore_errors=True)
print("weights verified against the pinned manifest and installed")
PYEOF
fi

uv sync --quiet   # the small environment the MCP server runs in
echo
echo "Done. Try:"
echo "  $ROOT/bin/talkinghead.sh photo.jpg speech.wav out.mp4"
echo "  $ROOT/bin/talkinghead.sh --bench        # compute-unit table for this machine"
