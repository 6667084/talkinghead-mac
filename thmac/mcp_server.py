"""media-avatar MCP server: free, offline talking-head video on this Mac.

Start:  uv --directory <this repo> run python -m thmac.mcp_server
Tools:  avatar_video, avatar_status, doctor.  Rendering runs in a background process (bin/talkinghead.sh);
this process only validates, starts, waits and reports, so a long render never blocks past the MCP timeout.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import time
import wave
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "bin" / "talkinghead.sh"
STATE = Path(os.environ.get("TH_CACHE_DIR", "~/.cache/talkinghead-mac")).expanduser()
JOBS = STATE / "jobs"
VERSION = 1  # part of the cache key: bump when a change alters the rendered video
EMOTIONS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_WAIT = 100  # below the common 120 s MCP call timeout
_SCRATCH = [Path.home() / x for x in ("Library", ".cache", ".Trash")] + [
    Path(x) for x in ("/tmp", "/private/tmp", "/var/folders", "/private/var/folders")]

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

mcp = MCPServer(
    "media-avatar",
    instructions=(
        "本机数字人口播（免费、离线，Ampixa TalkingHead）：一张正脸闭嘴照片或一段几秒的短片 + 一段语音 → 对口型的 mp4。"
        "默认的数字人出镜方式；HeyGen 等付费服务只在用户点名时使用。"
        "照片模式：脸会说话、眨眼、轻微转头，身体不动，口型最准。"
        "短片模式：保留原片的上半身和手势并来回循环，只重做嘴和表情，口型弱于照片模式；原片里人物最好没在说话。"
        "它不会按语音生成新的手势或身体动作。语音先用 media-speech 的 tts 生成，或用用户提供的录音。"
        "使用真人肖像或声音前须确认是本人或已获授权。"
        "流程：avatar_video → 返回 completed 即可用；返回 running 就调用 avatar_status(job_id) 等待。"
        "成片与输入同尺寸、25 帧/秒，交给 media-edit 加字幕和合成。"
    ),
)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(2)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file(value: str, what: str) -> Path:
    if not value or not value.startswith(("/", "~")):
        raise ToolError(f"{what} 须为绝对路径：{value!r}")
    p = Path(value).expanduser().resolve()
    if not p.is_file():
        raise ToolError(f"{what} 不存在：{p}")
    return p


def _job_dir(job: str) -> Path:
    if not job or not job.startswith(("/", "~")):
        raise ToolError("job 须为项目文件夹下 产出/ 的绝对路径；不确定项目文件夹时先问用户，不要自己挑目录")
    p = Path(job).expanduser().resolve()
    if not os.environ.get("TH_ALLOW_SCRATCH") and any(p == s or s in p.parents for s in _SCRATCH):
        raise ToolError(f"job 不能放在临时或缓存目录（{p}）：请问用户要一个持久的项目文件夹")
    return p


def _audio_seconds(path: Path) -> float | None:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError, OSError):
        return None


_PROCS: dict[int, subprocess.Popen] = {}  # renders started by this server process, kept so they are reaped


def _alive(pid) -> bool:
    if not pid:
        return False
    proc = _PROCS.get(pid)
    if proc is not None:  # our own child: poll() reaps it; a bare kill(pid, 0) would also succeed on a zombie
        if proc.poll() is None:
            return True
        _PROCS.pop(pid, None)
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class _Locked:
    """Exclusive lock on <folder>/.avatar.lock. Opened without truncation and without following a symlink."""

    def __init__(self, folder: Path):
        self.path = folder / ".avatar.lock"

    def __enter__(self):
        try:
            self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except OSError as e:
            raise ToolError(f"无法使用锁文件 {self.path}（不能是符号链接）：{e}") from e
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        os.close(self.fd)


def _clear_marker(info: dict) -> None:
    """Remove the 'this request is rendering' marker, only if it still belongs to this job."""
    marker = Path(info["marker"])
    with _Locked(marker.parent):
        try:
            if marker.read_text().strip() == info["id"]:
                marker.unlink()
        except OSError:
            pass


def _info(job_id: str) -> dict:
    meta_p = JOBS / f"{job_id}.json"
    if not job_id or "/" in job_id or not meta_p.is_file():
        raise ToolError(f"任务 {job_id!r} 不存在（任务记录保留 14 天）")
    return json.loads(meta_p.read_text())


def _status(job_id: str, wait_s: int = 0) -> dict:
    info = _info(job_id)
    result_p, out = Path(info["result_file"]), Path(info["output"])

    def running():  # a job registered a moment ago may not have its pid written yet
        return _alive(info.get("pid")) or (not info.get("pid") and time.time() - info["started"] < 15)

    deadline = time.time() + max(0, min(int(wait_s), MAX_WAIT))
    while not result_p.exists() and running() and time.time() < deadline:
        time.sleep(2)
        info = _info(job_id)
    elapsed = round(time.time() - info["started"])
    if not result_p.exists() and running():
        return {"job_id": job_id, "status": "running", "elapsed_s": elapsed, "eta_hint": info.get("eta_hint"),
                "next": f"再调用 avatar_status('{job_id}', wait_s=90) 等待；不要重复提交 avatar_video"}
    try:
        res = json.loads(result_p.read_text())
    except (OSError, ValueError):
        res = {}
    if res.get("ok") and out.exists():
        sidecar = out.with_suffix(".json")
        if not sidecar.exists():
            _write_json(sidecar, {k: res.get(k) for k in ("mode", "quality", "frames", "duration_s", "wall_s", "ms_per_frame",
                                                          "backend", "warp_units", "peak_rss_mb", "warnings", "notes")})
        return _done(out, cached=False, job_id=job_id)
    err = res.get("error")
    if not err:
        tail = Path(info["err"]).read_text(errors="ignore").splitlines()[-8:] if Path(info["err"]).exists() else []
        err = "渲染进程已退出但没有留下结果（可能被终止）。" + ("\n".join(tail))
    return {"job_id": job_id, "status": "failed", "elapsed_s": elapsed, "error": err,
            "next": "修正后用同样参数重新调用 avatar_video 即可重跑"}


def _done(out: Path, cached: bool, job_id: str = "") -> dict:
    d = json.loads(out.with_suffix(".json").read_text())
    res = {"status": "completed", "cached": cached, "video": str(out), **d}
    if job_id:
        res["job_id"] = job_id
    if d.get("warnings"):
        res["advice"] = "warnings 非空：若提示嘴无法闭合，请换一张正脸闭嘴的照片重做"
    return res


def _prune(days: int = 14) -> None:
    cutoff = time.time() - days * 86400
    for f in JOBS.glob("*"):
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def _start(cmd: list[str], out: Path, marker: Path, eta: str | None) -> str:
    """Register the job, then start it. The pid recorded is the render process itself (the launcher execs it)."""
    while True:
        job_id = f"avatar_{time.strftime('%m%d%H%M%S')}_{secrets.token_hex(8)}"
        try:
            fd = os.open(JOBS / f"{job_id}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # the id is ours alone
        except FileExistsError:
            continue
        os.close(fd)
        break
    log, err, result = (JOBS / f"{job_id}.{x}" for x in ("log", "err", "result"))
    info = {"id": job_id, "pid": None, "started": time.time(), "output": str(out), "marker": str(marker),
            "log": str(log), "err": str(err), "result_file": str(result), "eta_hint": eta}
    _write_json(JOBS / f"{job_id}.json", info)
    with open(log, "wb") as lf, open(err, "wb") as ef:
        proc = subprocess.Popen([*cmd, "--result-file", str(result)], start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=lf, stderr=ef)
    _PROCS[proc.pid] = proc
    try:
        _write_json(JOBS / f"{job_id}.json", {**info, "pid": proc.pid})
        marker.write_text(job_id)
    except BaseException:
        proc.terminate()  # never leave a render running that nobody can find
        raise
    return job_id


@mcp.tool(annotations=WRITE)
def avatar_video(source: str, audio: str, job: str, name: str = "avatar", quality: str = "fast", emotion: str = "",
                 head_motion: float = -1.0, gestures: bool = False, seed: int = 1, wait_s: int = 90) -> dict:
    """本机免费生成数字人口播视频：source（照片或短片）+ audio（语音）→ 对口型 mp4。

    source：绝对路径。照片须正脸、闭嘴、光线均匀（张嘴的照片会让嘴一直合不上）；
      或一段短片（几秒即可，任意帧率，自动转 25 帧并来回循环）：保留原片的身体、手势和头部动作，只重做嘴和表情，
      口型弱于照片模式，原片人物最好没在说话。
    audio：语音文件绝对路径（wav / mp3 / m4a 均可）。可先用 media-speech 的 tts 生成。成片时长 = 语音时长。
    job：项目文件夹下 产出/ 的绝对路径；成片写到 <job>/avatar/<name>.<参数指纹>.mp4。不确定项目文件夹先问用户。
    quality：fast（默认，约 1.2 倍语音时长出片）或 full（牙齿和边缘更清晰，约 4 倍时长）。先用 fast 给用户看，满意再决定是否重出 full。
    emotion：空（默认，自然表情）或 angry / disgust / fear / happy / neutral / sad / surprise / contempt。
      注意 happy 会全程带笑、停顿时嘴不闭，正式口播建议留空。
    head_motion：头部活动幅度，-1 = 默认（照片 1.0，短片 0）；0 不动，1.5 更活跃。gestures：按语音韵律加点头、歪头。
    seed：同样输入和 seed 结果相同。wait_s：本次调用最多等待多少秒（上限 100）。
    返回 status=completed 时含 video、duration_s、wall_s、warnings；status=running 时含 job_id，用 avatar_status 等待。
    同样的输入和参数只渲染一次，再次调用直接返回已有成片（cached=true）。提交后不要改动或覆盖输入文件，否则任务会失败。"""
    src, aud, folder = _file(source, "source"), _file(audio, "audio"), _job_dir(job) / "avatar"
    if quality not in ("fast", "full"):
        raise ToolError("quality 只能是 fast 或 full")
    if emotion and emotion not in EMOTIONS:
        raise ToolError(f"emotion 只能留空或取 {' / '.join(EMOTIONS)}")
    if head_motion != -1 and not 0 <= head_motion <= 2:
        raise ToolError("head_motion 须在 0–2，或 -1 表示默认")
    if not RUN.exists() or not (ROOT / "talkinghead-env/.venv/bin/python").exists():
        raise ToolError(f"渲染环境未安装：先运行 {ROOT}/install.sh（或调用 doctor 查看缺什么）")
    if folder.is_symlink():
        raise ToolError(f"{folder} 是符号链接，请换一个 job 目录")
    hm = round(float(head_motion), 2)  # the same value goes into the cache key and to the renderer
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "avatar"
    sha_s, sha_a = _sha(src), _sha(aud)
    key = hashlib.sha1(json.dumps([VERSION, sha_s, sha_a, quality, emotion, hm, bool(gestures), int(seed)]).encode()).hexdigest()[:8]
    folder.mkdir(parents=True, exist_ok=True)
    JOBS.mkdir(parents=True, exist_ok=True)
    out, marker = folder / f"{stem}.{key}.mp4", folder / f".{stem}.{key}.job"
    cmd = [str(RUN), str(src), str(aud), str(out), "--quality", quality, "--seed", str(int(seed)), "--json",
           "--expect", sha_s, sha_a]  # the renderer re-checks the inputs once it holds the render lock
    if emotion:
        cmd += ["--emotion", emotion]
    if hm != -1:
        cmd += ["--head-motion", str(hm)]
    if gestures:
        cmd.append("--gestures")
    try:  # everything that can fail is done before a process is started
        secs = _audio_seconds(aud)
        eta = f"约 {int(12 + secs * (1.2 if quality == 'fast' else 4.0))} 秒" if secs else None
    except Exception:  # noqa: BLE001 - a malformed header only costs the estimate
        eta = None
    with _Locked(folder):  # check -> register -> start in one critical section
        if out.exists() and out.with_suffix(".json").exists():
            return _done(out, cached=True)
        job_id = marker.read_text().strip() if marker.is_file() and not marker.is_symlink() else ""
        prior = _status(job_id) if job_id and (JOBS / f"{job_id}.json").is_file() else None
        if prior and prior["status"] == "completed":
            marker.unlink(missing_ok=True)
            return prior  # finished since the last call; do not render it again
        if not prior or prior["status"] != "running":
            _prune()
            job_id = _start(cmd, out, marker, eta)
    res = _status(job_id, wait_s)
    if res["status"] != "running":
        _clear_marker(_info(job_id))
    return res


@mcp.tool(annotations=READ)
def avatar_status(job_id: str, wait_s: int = 90) -> dict:
    """等待并查询 avatar_video 的后台任务：在服务端最多等 wait_s 秒（上限 100），不要自己 sleep 后高频轮询。
    返回 status：running（再调一次）/ completed（含 video 路径与用时）/ failed（含 error；修正后用同样参数重新调用 avatar_video）。"""
    res = _status(job_id, wait_s)
    if res["status"] != "running":
        _clear_marker(_info(job_id))
    return res


@mcp.tool(annotations=READ)
def doctor() -> dict:
    """自检本机数字人环境：渲染环境、模型权重、Core ML 计算单元选择、磁盘空间。返回 healthy 与每项的 fix 提示。不渲染、不联网。"""
    checks = []

    def add(name, ok, detail="", fix=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail, **({"fix": fix} if fix and not ok else {})})

    py = ROOT / "talkinghead-env/.venv/bin/python"
    add("渲染环境", py.exists(), str(py), f"运行 {ROOT}/install.sh")
    local = ROOT / "weights/talkinghead"  # same choice as bin/talkinghead.sh: the installed folder wins
    w = local if local.is_dir() else Path(os.environ.get("AMPIXA_TH_WEIGHTS") or local)
    need = ["common/defaults.json", "common/defaults.npz", "common/face_landmarker.task", "coreml/warp.mlpackage",
            "coreml/decoder.mlpackage", "coreml/decoder_ref.npz",
            *[f"web/{n}.onnx" for n in ("appearance", "motion_extractor", "hubert_body", "hubert_out", "lmdm", "stitch")]]
    missing = [n for n in need if not (w / n).exists()]
    add("模型权重", not missing, str(w) if not missing else f"缺少 {', '.join(missing)}", f"运行 {ROOT}/install.sh 补下权重")
    torch_ok = any((ROOT / "talkinghead-env/.venv/lib").glob("python*/site-packages/torch/__init__.py"))
    add("完整画质档（quality=full）", (w / "full").is_dir() and torch_ok, "full/ 权重与 torch " + ("已就绪" if torch_ok else "未安装（可选）"),
        f"运行 {ROOT}/install.sh --full")
    units = STATE / "warp_units.json"
    try:
        u = json.loads(units.read_text())
        add("Core ML 计算单元", True, f"warp 网络用 {u['units']}（" + "，".join(
            f"{r['units']} {r['ms']} ms/帧" for r in u.get("table", []) if r.get("ms")) + "）")
    except (OSError, ValueError, KeyError):
        add("Core ML 计算单元", True, "尚未测量，首次渲染时自动测一次（约 10 秒）")
    free = shutil.disk_usage(Path.home()).free / 2**30
    add("磁盘空间", free > 5, f"剩余 {free:.0f} GB", "清理磁盘，至少留 5 GB")
    running = []
    for f in JOBS.glob("*.json") if JOBS.exists() else []:
        try:
            info = json.loads(f.read_text())
            if not Path(info["result_file"]).exists() and _alive(info.get("pid")):
                running.append(info["id"])
        except (OSError, ValueError, KeyError):
            pass
    return {"healthy": all(c["ok"] for c in checks if c["name"] != "完整画质档（quality=full）"), "checks": checks,
            "running_jobs": running, "root": str(ROOT)}


if __name__ == "__main__":
    mcp.run()
