"""Run in the MCP environment:  uv run python -m unittest tests.test_mcp
Covers validation, the cache and job bookkeeping with a stub renderer; it never loads a model."""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

_state = tempfile.mkdtemp()
os.environ["TH_CACHE_DIR"] = _state
os.environ["TH_ALLOW_SCRATCH"] = "1"  # tests write under the system temp folder
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from thmac import mcp_server as s  # noqa: E402

_RESULT = 'while [ $# -gt 1 ]; do [ "$1" = "--result-file" ] && R=$2; shift; done'
STUB_OK = f"""#!/bin/sh
OUT=$3
{_RESULT}
sleep "${{STUB_SLEEP:-0}}"
printf video > "$OUT"
echo '{{"ok": true, "mode": "photo", "quality": "fast", "frames": 25, "duration_s": 1.0, "wall_s": 0.1, "warnings": []}}' > "$R"
"""
STUB_FAIL = f"""#!/bin/sh
{_RESULT}
echo '{{"ok": false, "error": "ValueError: no face found"}}' > "$R"
exit 1
"""
STUB_CRASH = """#!/bin/sh
echo "Killed" >&2
exit 137
"""


class Server(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.src, self.aud = self.dir / "face.png", self.dir / "voice.wav"
        self.src.write_bytes(b"img")
        self.aud.write_bytes(b"aud")
        self._run, self._root = s.RUN, s.ROOT
        s.ROOT = self.dir
        (self.dir / "talkinghead-env/.venv/bin").mkdir(parents=True)
        (self.dir / "talkinghead-env/.venv/bin/python").write_text("")
        self.stub(STUB_OK)
        self.kw = dict(source=str(self.src), audio=str(self.aud), job=str(self.dir / "out"))

    def tearDown(self):
        s.RUN, s.ROOT = self._run, self._root
        os.environ.pop("STUB_SLEEP", None)

    def stub(self, text):
        s.RUN = self.dir / "render.sh"
        s.RUN.write_text(text)
        s.RUN.chmod(s.RUN.stat().st_mode | stat.S_IXUSR)

    def test_renders_then_serves_the_cache(self):
        a = s.avatar_video(**self.kw)
        self.assertEqual((a["status"], a["cached"]), ("completed", False))
        self.assertTrue(Path(a["video"]).is_file())
        self.stub(STUB_FAIL)  # a second call must not render again
        b = s.avatar_video(**self.kw)
        self.assertEqual((b["cached"], b["video"]), (True, a["video"]))

    def test_changed_option_or_input_is_a_different_video(self):
        a = s.avatar_video(**self.kw)["video"]
        self.assertNotEqual(a, s.avatar_video(**self.kw, quality="full")["video"])
        self.aud.write_bytes(b"other speech")
        self.assertNotEqual(a, s.avatar_video(**self.kw)["video"])

    def test_same_request_while_running_joins_the_job(self):
        os.environ["STUB_SLEEP"] = "3"
        a = s.avatar_video(**self.kw, wait_s=0)
        b = s.avatar_video(**self.kw, wait_s=0)
        self.assertEqual((a["status"], b["job_id"]), ("running", a["job_id"]))
        self.assertEqual(s.avatar_status(a["job_id"], 20)["status"], "completed")

    def test_failure_reports_the_error_and_can_be_retried(self):
        self.stub(STUB_FAIL)
        a = s.avatar_video(**self.kw)
        self.assertEqual(a["status"], "failed")
        self.assertIn("no face found", a["error"])
        self.stub(STUB_OK)
        self.assertEqual(s.avatar_video(**self.kw)["status"], "completed")

    def test_finished_job_that_was_never_polled_is_not_rendered_twice(self):
        os.environ["STUB_SLEEP"] = "1"
        a = s.avatar_video(**self.kw, wait_s=0)
        self.assertEqual(a["status"], "running")
        import time
        time.sleep(3)
        self.stub(STUB_FAIL)  # a second render would fail
        b = s.avatar_video(**self.kw, wait_s=0)
        self.assertEqual((b["status"], b["job_id"]), ("completed", a["job_id"]))

    def test_crash_without_a_result_is_failed_not_running_forever(self):
        self.stub(STUB_CRASH)
        a = s.avatar_video(**self.kw, wait_s=20)
        self.assertEqual(a["status"], "failed")
        self.assertIn("Killed", a["error"])

    def test_status_of_an_old_job_leaves_the_retry_marker_alone(self):
        self.stub(STUB_FAIL)
        a = s.avatar_video(**self.kw)
        self.stub(STUB_OK)
        os.environ["STUB_SLEEP"] = "3"
        b = s.avatar_video(**self.kw, wait_s=0)
        s.avatar_status(a["job_id"], 0)  # the failed job must not clear the retry's marker
        c = s.avatar_video(**self.kw, wait_s=0)
        self.assertEqual(c["job_id"], b["job_id"])
        s.avatar_status(b["job_id"], 20)

    def test_lock_file_symlink_is_refused_and_its_target_untouched(self):
        victim = self.dir / "precious.txt"
        victim.write_text("keep me")
        (self.dir / "out/avatar").mkdir(parents=True)
        (self.dir / "out/avatar/.avatar.lock").symlink_to(victim)
        with self.assertRaises(ToolError):
            s.avatar_video(**self.kw)
        self.assertEqual(victim.read_text(), "keep me")

    def test_head_motion_key_matches_what_is_rendered(self):
        a = s.avatar_video(**self.kw, head_motion=1.0)["video"]
        self.assertEqual(a, s.avatar_video(**self.kw, head_motion=1.0004)["video"])  # both render as 1.0
        self.assertNotEqual(a, s.avatar_video(**self.kw, head_motion=1.1)["video"])

    def test_rejects_bad_arguments(self):
        os.environ.pop("TH_ALLOW_SCRATCH")
        try:
            for bad in ({"job": "/tmp/x"}, {"job": "project"}, {"source": "face.png"}, {"audio": str(self.dir / "none.wav")}):
                with self.assertRaises(ToolError, msg=str(bad)):
                    s.avatar_video(**{**self.kw, "job": str(Path.home() / "Desktop/th-test-never-created"), **bad})
        finally:
            os.environ["TH_ALLOW_SCRATCH"] = "1"
        for bad in ({"quality": "hd"}, {"emotion": "bored"}, {"head_motion": 9.0}):
            with self.assertRaises(ToolError, msg=str(bad)):
                s.avatar_video(**self.kw, **bad)
        with self.assertRaises(ToolError):
            s.avatar_status("../etc/passwd")

    def test_tool_schemas_use_plain_types(self):
        for t in s.mcp._tool_manager.list_tools():  # some clients reject $ref / anyOf
            text = json.dumps(t.parameters)
            self.assertNotIn("$ref", text)
            self.assertNotIn("anyOf", text)


if __name__ == "__main__":
    unittest.main()
