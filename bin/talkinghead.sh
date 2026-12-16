#!/bin/sh
# talkinghead.sh <photo-or-video> <audio> <output.mp4> [--quality fast|full] [--emotion X] [--head-motion N] [--gestures] [--json]
# Runs thmac.render in the project's own environment, offline, with the SOCKS proxy variables removed
# (huggingface_hub/httpx fail on ALL_PROXY=socks5h://… without the socksio package).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
PY="$ROOT/talkinghead-env/.venv/bin/python"
[ -x "$PY" ] || { echo "not installed: run $ROOT/install.sh first" >&2; exit 2; }
case "${1:-}" in
  --bench) shift; MOD=thmac.units ;;
  --lipcheck) shift; MOD=thmac.lipcheck ;;
  *) MOD=thmac.render ;;
esac
# Weights installed by install.sh win; otherwise a folder the caller names in AMPIXA_TH_WEIGHTS. Never download here:
# that would skip the installer's verification.
if [ -d "$ROOT/weights/talkinghead" ]; then
  export AMPIXA_TH_WEIGHTS="$ROOT/weights/talkinghead"
elif [ ! -d "${AMPIXA_TH_WEIGHTS:-}" ]; then
  echo "no model weights: run $ROOT/install.sh" >&2; exit 2
fi
export HF_HUB_OFFLINE=1
unset ALL_PROXY all_proxy
# -I keeps the current directory and user site off sys.path; the project root is added explicitly.
exec "$PY" -I -c 'import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); m = sys.argv.pop(1); sys.argv[0] = m; runpy.run_module(m, run_name="__main__")' "$ROOT" "$MOD" "$@"
