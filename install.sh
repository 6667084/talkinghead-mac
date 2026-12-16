#!/bin/sh
# install.sh [--full] [--no-weights] [--mirror]
# Sets up everything next to this script, nothing system-wide:
#   talkinghead/        upstream source, pinned commit
#   talkinghead-env/    Python 3.11 environment for rendering
#   weights/talkinghead pinned model files from Hugging Face (about 590 MB), verified against a manifest digest pinned here
# --full also installs PyTorch (about 400 MB) for --quality full.  Re-running is safe: finished steps are skipped.
# Source and weights come from Ampixa first and from our copies when that fails; --mirror uses only our copies.
set -eu
UPSTREAM=https://github.com/Ampixa/talkinghead.git
COMMIT=973b8d41c6bdc8f464608cd76da53d8da4c2dbbe
HF_REPO=ampixa/talkinghead
HF_REVISION=4b65dd2b5df7c69264302a086d09dd999f26a185
# sha256 of MANIFEST.json at that revision; it lists the digest of every weight file
MANIFEST_SHA256=69037b7b107f7a36934e28e9b7d13ed7ba39c22396434fca232d488bc8776c60
# sha256 of the LICENSE and NOTICE shipped with the weights (the manifest does not list them)
LICENSE_SHA256=43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1
NOTICE_SHA256=8517ae4e4966e27236a2d42e41736a68dc9563f0b10e11cbd50d8b0d66d9f777
# Our copies, in case upstream moves: a fork holding COMMIT under a tag, and the same weight files on Hugging Face.
# Both are checked against the same COMMIT and digests above, so they cannot substitute different content.
MIRROR_GIT=https://github.com/6667084/talkinghead.git
MIRROR_TAG=talkinghead-mac-pin
MIRROR_HF_REPO=YCF-AI/talkinghead-mac
MIRROR_HF_REVISION=816af438c5da62ce6b7829173c302db6552b86a5

FULL=0; WEIGHTS=1; MIRROR=0
for a in "$@"; do case "$a" in --full) FULL=1 ;; --no-weights) WEIGHTS=0 ;; --mirror) MIRROR=1 ;; *) echo "unknown option $a" >&2; exit 2 ;; esac; done
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P); cd "$ROOT"
[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "Apple silicon macOS only (found $(uname -s) $(uname -m))" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
# huggingface_hub/httpx cannot use a SOCKS proxy without the socksio package; HTTP(S)_PROXY still applies.
unset ALL_PROXY all_proxy
# These are public repositories: if one has gone private or missing, fail instead of asking for a password.
export GIT_TERMINAL_PROMPT=0

have_commit() { git -C talkinghead cat-file -e "$COMMIT^{commit}" 2>/dev/null; }
if [ ! -d talkinghead/.git ]; then
  # Only ever build from a clean checkout: leftover files (a stray setup.py) would run during pip install.
  [ ! -e talkinghead ] || rmdir talkinghead 2>/dev/null || { echo "talkinghead/ exists and is not a git checkout; move it away and re-run" >&2; exit 1; }
  git init --quiet talkinghead
fi
if ! have_commit && [ "$MIRROR" = 0 ]; then
  git -C talkinghead fetch --quiet "$UPSTREAM" "$COMMIT" 2>/dev/null || echo "upstream source unavailable, trying the mirror"
fi
have_commit || git -C talkinghead fetch --quiet "$MIRROR_GIT" "refs/tags/$MIRROR_TAG"
have_commit || { echo "commit $COMMIT is in neither $UPSTREAM nor $MIRROR_GIT" >&2; exit 1; }
git -C talkinghead checkout --quiet "$COMMIT"
echo "upstream source at $(git -C talkinghead rev-parse --short HEAD)"

PY=talkinghead-env/.venv/bin/python
[ -x "$PY" ] || uv venv --quiet --python 3.11 talkinghead-env/.venv
uv pip install --quiet --python "$PY" ./talkinghead matplotlib
[ "$FULL" = 1 ] && uv pip install --quiet --python "$PY" "torch>=2.1"
echo "render environment ready"

if [ "$WEIGHTS" = 1 ]; then
  SOURCES="$HF_REPO@$HF_REVISION,$MIRROR_HF_REPO@$MIRROR_HF_REVISION"
  [ "$MIRROR" = 1 ] && SOURCES="$MIRROR_HF_REPO@$MIRROR_HF_REVISION"
  "$PY" -I - "$SOURCES" "$ROOT/weights" "$MANIFEST_SHA256" "$LICENSE_SHA256" "$NOTICE_SHA256" "$HF_REPO" <<'PYEOF'
import fcntl, hashlib, json, os, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
sources, base, manifest_sha = [s.split("@") for s in sys.argv[1].split(",")], Path(sys.argv[2]), sys.argv[3]
pinned = {"LICENSE": sys.argv[4], "NOTICE": sys.argv[5]}
upstream_repo = sys.argv[6]
TIERS = ("common", "coreml", "web", "onnx", "realtime", "full")
final = base / "talkinghead"


def stage_of(repo):
    """One partial-download folder per source, so an interrupted download resumes and sources never mix."""
    return base / ("talkinghead.partial" if repo == upstream_repo else "talkinghead.partial.mirror")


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
    bad = [f"{name} missing or changed" for name, digest in pinned.items()
           if not (root / name).is_file() or sha(root / name) != digest]
    for f in json.loads(manifest.read_text())["files"]:
        if f["file"].split("/")[0] not in TIERS:
            continue
        p = root / f["file"]
        if not p.exists():
            bad.append(f"{f['file']} missing")
        elif sha(p) != f["sha256"]:
            bad.append(f"{f['file']} checksum mismatch")
    return bad


def prune(root):
    """Delete everything the pinned digests do not cover, so nothing unverified is installed."""
    manifest = root / "MANIFEST.json"
    if not manifest.is_file() or sha(manifest) != manifest_sha:
        return
    keep = {"MANIFEST.json", *pinned, *(f["file"] for f in json.loads(manifest.read_text())["files"])}
    for p in sorted(root.rglob("*"), reverse=True):
        rel = p.relative_to(root).as_posix()
        if any(rel == k or rel.startswith(k + "/") or k.startswith(rel + "/") for k in keep):
            continue
        shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


base.mkdir(parents=True, exist_ok=True)
lock = os.open(base / "install.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
fcntl.flock(lock, fcntl.LOCK_EX)  # one installer at a time downloads, verifies and publishes
if not verify(final):
    print("weights already installed and verified")
    sys.exit(0)
# Download beside the live folder and switch only after verification, so a failed run never leaves
# unverified files where the renderer loads them. token=False: the model is public; never send a login
# token to the endpoint (HF_ENDPOINT may point at a third-party mirror).
for i, (repo, rev) in enumerate(sources):
    stage = stage_of(repo)
    try:
        snapshot_download(repo, revision=rev, local_dir=stage, token=False,
                          allow_patterns=["MANIFEST.json", "LICENSE", "NOTICE", *[f"{t}/**" for t in TIERS]])
        bad = verify(stage)
    except Exception as e:  # network errors, a repository that moved or was deleted
        bad = [f"{type(e).__name__}: {e}".splitlines()[0][:200]]
    if not bad:
        prune(stage)  # also drops the downloader's .cache folder
        bad = verify(stage)
    if not bad:
        print(f"weights downloaded from {repo}")
        break
    print(f"{repo}: " + "; ".join(bad), file=sys.stderr)
    if i + 1 < len(sources):
        print("trying the mirror", file=sys.stderr)
else:
    sys.exit("weights failed verification, nothing was installed (re-run to resume)")
old = base / "talkinghead.old"
shutil.rmtree(old, ignore_errors=True)
if final.exists():
    final.rename(old)
stage.rename(final)
shutil.rmtree(old, ignore_errors=True)
for leftover in ("talkinghead.partial", "talkinghead.partial.mirror"):
    shutil.rmtree(base / leftover, ignore_errors=True)
print("weights verified against the pinned manifest and installed")
PYEOF
fi

uv sync --quiet   # the small environment the MCP server runs in
echo
echo "Done. Try:"
echo "  $ROOT/bin/talkinghead.sh photo.jpg speech.wav out.mp4"
echo "  $ROOT/bin/talkinghead.sh --bench        # compute-unit table for this machine"
