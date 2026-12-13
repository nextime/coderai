"""ACE-Music V1 Flash: upstream's own service, driven over its HTTP API.

CPU only. Nothing here installs a venv, downloads the program or the weights,
or starts a service: subprocess, the HF hub and HTTP are all faked. What is
pinned is what would fail quietly:

* a request routed to ACE-Step (or MusicGen) instead of ACE-Music,
* MusicGen's shared defaults (10 s, cfg 3.0) leaking into a song,
* the service started from the server's interpreter, or with the user's
  ~/.config, or without the precision the download was made for,
* an upstream error turned into a bare "500" with no reason,
* a downloaded program run without its checksum checked.
"""
import io
import json
import os
import tarfile
import types
from pathlib import Path

import pytest

from codai.api import acemusic_worker as am
from codai.api.audio_gen import _detect_audio_gen_type, _generate_audio
from codai.pydantic.audiogenrequest import AudioGenerationRequest

_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", [
    "ACE-Music/ACE-Music-V1-Flash",
    "ace-music-v1-flash",
    "/AI/models/acemusic",
])
def test_an_ace_music_model_routes_to_its_own_branch(name):
    assert _detect_audio_gen_type(name) == "ace_music"


def test_a_backend_pin_routes_a_name_that_says_nothing():
    cfg = {"_raw_cfg": {"backend": "acemusic"}}
    assert _detect_audio_gen_type("/models/my-song-model", cfg) == "ace_music"
    assert _detect_audio_gen_type("/models/my-song-model", {"backend": "AceMusic"}) == "ace_music"


def test_ace_step_and_the_others_are_untouched():
    assert _detect_audio_gen_type("ACE-Step/ACE-Step-v1-3.5B") == "ace_step"
    assert _detect_audio_gen_type("ACE-Step/ACE-Step-v1-3.5B",
                                  {"_raw_cfg": {"backend": "acestep"}}) == "ace_step"
    assert _detect_audio_gen_type("facebook/musicgen-small") == "musicgen"
    assert _detect_audio_gen_type("stabilityai/stable-audio-open-1.0") == "stable_audio"


def test_a_pipeline_config_that_is_not_a_dict_does_not_break_detection():
    assert _detect_audio_gen_type("facebook/musicgen-small", object()) == "musicgen"


def test_the_loader_builds_the_ace_music_handle(monkeypatch):
    from codai.api import audio_gen
    built = []
    monkeypatch.setattr(am, "AceMusic", lambda name, cfg: built.append((name, cfg)) or "handle")
    monkeypatch.setattr(audio_gen, "_load_audioldm",
                        lambda *a: pytest.fail("ACE-Music loaded as AudioLDM"))
    cfg = {"_raw_cfg": {"backend": "acemusic"}}
    assert audio_gen._load_audio_gen_model("/models/songs", cfg) == "handle"
    assert built == [("/models/songs", cfg)]


# --------------------------------------------------------------------------- #
# configuration -> command line
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("cfg,expect", [
    ({}, None),
    ({"load_in_4bit": True}, "int4"),
    ({"load_in_8bit": True}, "int8"),
    ({"_raw_cfg": {"precision": "fp8"}}, "fp8"),
    ({"_raw_cfg": {"precision": "BF16"}}, "bf16"),
    # a dtype meant for other models leaves the choice to upstream
    ({"_raw_cfg": {"precision": "f16"}}, None),
    ({"_raw_cfg": {"precision": "auto"}}, None),
])
def test_language_model_precision(cfg, expect):
    assert am.lm_precision(cfg) == expect


def test_only_the_language_model_that_will_load_is_downloaded():
    pats = am.allow_patterns("int8")
    assert "lm-int8/*" in pats and "dit/*" in pats and "decoder/*" in pats
    assert not any(p.startswith(("lm/", "lm-int4", "drafter", "lm-mlx")) for p in pats)
    # unknown precision: the three an NVIDIA card falls back through
    unknown = am.allow_patterns(None)
    assert {"lm/*", "lm-int8/*", "lm-int4/*"} <= set(unknown)


def test_serve_command():
    cmd = am.serve_command(Path("/v/bin/acemusic"), "/m", Path("/s/songs"), 4321,
                           precision="int8", staged=True,
                           extra=["--gpu-memory-utilization", 0.5])
    assert cmd[:2] == ["/v/bin/acemusic", "serve"]
    assert cmd[cmd.index("--port") + 1] == "4321"
    assert cmd[cmd.index("--models") + 1] == "/m"
    assert cmd[cmd.index("--out") + 1] == "/s/songs"
    assert cmd[cmd.index("--precision") + 1] == "int8"
    assert "--staged" in cmd
    assert cmd[-2:] == ["--gpu-memory-utilization", "0.5"]
    bare = am.serve_command(Path("/b"), "/m", Path("/o"), 1)
    assert "--precision" not in bare and "--staged" not in bare


def test_service_env_points_at_the_venv_and_keeps_out_of_the_users_config(tmp_path):
    base = {"PATH": "/usr/bin", "PYTHONHOME": "/opt/coderai/python",
            "VIRTUAL_ENV": "/srv/venv"}
    env = am.service_env(Path("/v/bin/python"), tmp_path,
                         {"_raw_cfg": {"gpu_device": 1}}, base=base)
    assert env["ACEMUSIC_PYTHON"] == "/v/bin/python"
    assert env["XDG_CONFIG_HOME"] == str(tmp_path / "config")
    assert env["XDG_DATA_HOME"] == str(tmp_path / "data")
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    # the server's interpreter must not leak into the 3.13 venv's python
    assert "PYTHONHOME" not in env and "VIRTUAL_ENV" not in env


def test_settings_turn_the_update_check_off_and_keep_the_rest(tmp_path):
    path = tmp_path / "config" / "acemusic" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"models": "/x"}))
    am.write_settings(tmp_path)
    assert json.loads(path.read_text()) == {"models": "/x", "check_updates": False}


def test_venv_location(monkeypatch, tmp_path):
    monkeypatch.setenv("CODERAI_ACEMUSIC_VENV", "/somewhere")
    assert am.resolve_venv_dir() == Path("/somewhere")
    monkeypatch.delenv("CODERAI_ACEMUSIC_VENV")
    monkeypatch.setattr(am, "_BAKED_VENVS", (tmp_path / "none",))
    assert am.resolve_venv_dir() == Path(os.path.expanduser("~/.coderai/acemusic_venv"))
    baked = tmp_path / "baked"
    (baked / "bin").mkdir(parents=True)
    monkeypatch.setattr(am, "_BAKED_VENVS", (tmp_path / "none", baked))
    assert am.resolve_venv_dir() == baked


# --------------------------------------------------------------------------- #
# the venv install
# --------------------------------------------------------------------------- #

def _requirement_lines():
    out = []
    for line in (_ROOT / "requirements-acemusic.txt").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def test_inline_pins_mirror_the_requirements_file():
    assert tuple(_requirement_lines()) == am._PINS


def test_the_package_commit_is_the_release_the_binary_comes_from():
    """The binary and the package speak one engine protocol."""
    pkg = next(p for p in am._PINS if p.startswith("acemusic"))
    assert "bcd16f844619e1e64dbceabc0e8018a17cb61d8d" in pkg   # tag v0.1.1
    assert am.RELEASE == "v0.1.1" and am.RELEASE in am._BINARY_URL


def test_install_command_with_and_without_uv():
    py = Path("/v/bin/python")
    uv = am.install_command(py, "/usr/bin/uv")
    assert uv[:5] == ["/usr/bin/uv", "pip", "install", "--python", str(py)]
    assert "--index-strategy" in uv and "unsafe-best-match" in uv
    assert uv[-2:] == ["-r", str(am._REQUIREMENTS)]
    pip = am.install_command(py, None)
    assert pip[:4] == [str(py), "-m", "pip", "install"]


def test_install_command_falls_back_to_the_inline_pins(monkeypatch, tmp_path):
    monkeypatch.setattr(am, "_REQUIREMENTS", tmp_path / "missing.txt")
    cmd = am.install_command(Path("/v/bin/python"), None)
    assert cmd[4:] == list(am._PINS)


def test_the_executor_probe_runs_the_venvs_python_with_a_clean_env(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw.get("env")
        return types.SimpleNamespace(returncode=1, stderr=b"No module named vllm", stdout=b"")

    monkeypatch.setenv("PYTHONHOME", "/opt/coderai/python")
    monkeypatch.setattr(am.subprocess, "run", fake_run)
    assert am._pip_ok(Path("/v/bin/python")) is False
    assert seen["cmd"][0] == "/v/bin/python"
    assert "acemusic.engine" in seen["cmd"][-1] and "vllm" in seen["cmd"][-1]
    assert "PYTHONHOME" not in seen["env"]


# --------------------------------------------------------------------------- #
# the binary
# --------------------------------------------------------------------------- #

def _archive(content=b"#!/bin/sh\necho acemusic\n", name="acemusic"):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_the_program_is_installed_only_with_the_pinned_checksum(tmp_path):
    import hashlib
    data = _archive()
    dest = tmp_path / "bin" / "acemusic"

    def fetch(url, path):
        Path(path).write_bytes(data)

    out = am.install_binary(dest, url="https://x/a.tgz",
                            sha256=hashlib.sha256(data).hexdigest(), fetch=fetch)
    assert out == dest and dest.read_bytes().startswith(b"#!/bin/sh")
    assert os.access(dest, os.X_OK)


def test_a_replaced_archive_is_refused(tmp_path):
    dest = tmp_path / "bin" / "acemusic"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        am.install_binary(dest, url="https://x/a.tgz", sha256="0" * 64,
                          fetch=lambda u, p: Path(p).write_bytes(_archive()))
    assert not dest.exists()


def test_an_archive_without_the_program_is_refused(tmp_path):
    import hashlib
    data = _archive(name="README")
    with pytest.raises(RuntimeError, match="no 'acemusic' program"):
        am.install_binary(tmp_path / "acemusic", url="u",
                          sha256=hashlib.sha256(data).hexdigest(),
                          fetch=lambda u, p: Path(p).write_bytes(data))


def test_recommended_precision_is_read_from_the_program(monkeypatch):
    out = json.dumps({"hardware": {}, "recommended": {"precision": "int8"}})
    monkeypatch.setattr(am.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(
        returncode=0, stdout=out, stderr=""))
    assert am.recommended_precision(Path("/b"), {}) == "int8"
    monkeypatch.setattr(am.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(
        returncode=1, stdout="not json", stderr=""))
    assert am.recommended_precision(Path("/b"), {}) is None


# --------------------------------------------------------------------------- #
# the weights
# --------------------------------------------------------------------------- #

def test_a_local_models_directory_is_used_as_it_is(tmp_path):
    assert am.models_dir("x", {"path": str(tmp_path)}, "bf16") == str(tmp_path)


def _fake_hub(monkeypatch, have_local):
    calls = []

    def snapshot_download(repo, allow_patterns=None, local_files_only=False):
        calls.append((repo, tuple(allow_patterns or ()), local_files_only))
        if local_files_only and not have_local:
            raise FileNotFoundError("not cached")
        return "/hf/snapshot"

    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    return calls


def test_the_repo_is_downloaded_through_the_hf_cache(monkeypatch):
    calls = _fake_hub(monkeypatch, have_local=False)
    cfg = {"path": "ACE-Music/ACE-Music-V1-Flash"}
    assert am.models_dir("ACE-Music", cfg, "int4") == "/hf/snapshot"
    repo, pats, local = calls[-1]
    assert repo == "ACE-Music/ACE-Music-V1-Flash" and local is False
    assert "lm-int4/*" in pats


def test_a_cached_snapshot_is_used_without_the_network(monkeypatch, tmp_path):
    for f in ("dit/weights.safetensors", "decoder/weights.safetensors",
              "lm/model.safetensors"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x")
    calls = []

    def snapshot_download(repo, allow_patterns=None, local_files_only=False):
        calls.append(local_files_only)
        return str(tmp_path)

    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=snapshot_download))
    assert am.models_dir("ACE-Music/ACE-Music-V1-Flash", {}, "bf16") == str(tmp_path)
    assert calls == [True]


# --------------------------------------------------------------------------- #
# starting the service
# --------------------------------------------------------------------------- #

class _FakeProc:
    def __init__(self, returncode=None, lines=()):
        self.returncode = returncode
        self.stdout = iter(lines)
        self.pid = 999999
        self.signals = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.returncode = -sig


@pytest.fixture
def started(monkeypatch, tmp_path):
    """ensure_service with everything below it faked; returns what it spawned."""
    spawned = {}
    monkeypatch.setattr(am, "_services", {})
    monkeypatch.setattr(am, "_bootstrap_venv", lambda: Path("/v/bin/python"))
    monkeypatch.setattr(am, "_ensure_binary", lambda venv: Path("/v/bin/acemusic"))
    monkeypatch.setattr(am, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(am, "recommended_precision", lambda b, e: "bf16")
    monkeypatch.setattr(am, "models_dir", lambda n, c, p: f"/hf/{p}")
    monkeypatch.setattr(am, "_free_port", lambda: 5555)
    monkeypatch.setattr(am.time, "sleep", lambda s: None)

    def popen(cmd, **kw):
        spawned["cmd"], spawned["kw"] = cmd, kw
        spawned.setdefault("all", []).append(cmd)
        procs = spawned.get("procs")
        if procs:
            return procs.pop(0)
        return spawned.get("proc") or _FakeProc()

    monkeypatch.setattr(am.subprocess, "Popen", popen)
    return spawned


def test_the_service_is_spawned_from_the_venv_and_waited_for(monkeypatch, started):
    states = iter([None, "warming", "ready"])
    monkeypatch.setattr(am, "_readiness", lambda url: next(states))
    url = am.ensure_service("ACE-Music/ACE-Music-V1-Flash",
                            {"load_in_8bit": True, "offload_strategy": "sequential",
                             "_raw_cfg": {"args": ["--loop-depth", "1"]}})
    assert url == "http://127.0.0.1:5555"
    cmd, kw = started["cmd"], started["kw"]
    assert cmd[:2] == ["/v/bin/acemusic", "serve"]
    assert cmd[cmd.index("--precision") + 1] == "int8"       # the switch, not the plan
    assert cmd[cmd.index("--models") + 1] == "/hf/int8"      # downloaded for that one
    assert "--staged" in cmd and cmd[-2:] == ["--loop-depth", "1"]
    assert kw["env"]["ACEMUSIC_PYTHON"] == "/v/bin/python"
    # In the ENGINE's process group: the front's group signal must reach it.
    assert not kw.get("start_new_session") and "process_group" not in kw
    assert "preexec_fn" not in kw


def test_a_service_that_fails_to_load_says_why(monkeypatch, started):
    started["proc"] = _FakeProc(lines=["Model warmup failed: CUDA out of memory"])
    monkeypatch.setattr(am, "_readiness", lambda url: "failed")
    monkeypatch.setattr(am, "stop_service", lambda name: None)
    with pytest.raises(RuntimeError, match="failed to load its models"):
        am.ensure_service("ACE-Music/ACE-Music-V1-Flash", {})


def test_a_service_that_exits_reports_its_output(monkeypatch, started):
    started["proc"] = _FakeProc(returncode=2, lines=["error: port in use"])
    monkeypatch.setattr(am, "_readiness", lambda url: None)
    with pytest.raises(RuntimeError, match=r"exited \(code 2\)"):
        am.ensure_service("ACE-Music/ACE-Music-V1-Flash", {})


def test_a_remote_service_url_spawns_nothing(monkeypatch):
    monkeypatch.setattr(am, "_is_acemusic", lambda url: True)
    monkeypatch.setattr(am, "_bootstrap_venv", lambda: pytest.fail("built a venv"))
    assert am.ensure_service("x", {"_raw_cfg": {"service_url": "http://h:1/"}}) == "http://h:1"
    monkeypatch.setattr(am, "_is_acemusic", lambda url: False)
    with pytest.raises(RuntimeError, match="not an acemusic service"):
        am.ensure_service("x", {"_raw_cfg": {"service_url": "http://h:1"}})


# --------------------------------------------------------------------------- #
# a song: request mapping, progress, errors
# --------------------------------------------------------------------------- #

class _Resp:
    def __init__(self, status=200, data=None, content=b""):
        self.status_code = status
        self._data = data
        self.content = content
        self.text = json.dumps(data) if data is not None else ""
        self.ok = status < 400

    def json(self):
        return self._data


class _FakeHttp:
    """The service as its API documents it: one song, events, a wav."""

    def __init__(self, start=None, pages=None, wav=_Resp(200, content=b"RIFFwav")):
        self.start = start or _Resp(200, {"id": "a" * 32, "status": "running"})
        self.pages = list(pages or [_Resp(200, {"events": [], "status": "complete"})])
        self.wav = wav
        self.posts, self.gets = [], []

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return self.start if url.endswith("/api/sessions") else _Resp(200, {})

    def get(self, url, timeout=None):
        self.gets.append(url)
        if url.endswith("/wav"):
            return self.wav
        return self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]


def _handle(monkeypatch, http):
    monkeypatch.setattr(am, "ensure_service", lambda name, cfg=None: "http://svc")
    monkeypatch.setattr(am.time, "sleep", lambda s: None)
    return am.AceMusic("ACE-Music/ACE-Music-V1-Flash", {}, http=http)


def test_session_body_forwards_only_what_was_given():
    assert am.session_body(prompt=" piano ") == {
        "caption": "piano", "lyrics": "", "streaming": False}
    body = am.session_body(prompt="pop", lyrics="[Verse]\nla", duration=30, seed=7,
                           steps=15, cfg_scale=2, abc=False, score="X:1\nK:C\nCDEF|",
                           bpm=118, keyscale="A major", timesignature=4)
    assert body == {"caption": "pop", "lyrics": "[Verse]\nla", "streaming": False,
                    "duration": 30.0, "seed": 7, "steps": 15, "cfg_scale": 2.0,
                    "score": "X:1\nK:C\nCDEF|", "abc": False, "bpm": 118.0,
                    "keyscale": "A major", "timesignature": 4}


def test_an_empty_prompt_is_refused_before_the_service_is_asked():
    with pytest.raises(ValueError, match="needs a prompt"):
        am.session_body(prompt="  ")


def test_a_song_is_made_fetched_and_removed_from_the_services_library(monkeypatch):
    pages = [
        _Resp(200, {"events": [
            {"seq": 3, "event": "metadata", "metadata": {"duration": 30}},
            {"seq": 4, "event": "audio", "start": 0, "end": 480000, "sample_rate": 48000},
        ], "status": "running"}),
        _Resp(200, {"events": [], "status": "complete"}),
    ]
    http = _FakeHttp(pages=pages)
    progress = []
    wav = _handle(monkeypatch, http).generate(
        prompt="warm jazz piano", duration=30, seed=7,
        on_progress=lambda d, t: progress.append((d, t)))
    assert wav == b"RIFFwav"
    sid = "a" * 32
    assert http.posts[0] == ("http://svc/api/sessions", {
        "caption": "warm jazz piano", "lyrics": "", "streaming": False,
        "duration": 30.0, "seed": 7})
    assert http.gets[0].endswith(f"/api/sessions/{sid}/events?since=0")
    assert http.gets[1].endswith("events?since=4")            # follows seq
    assert http.gets[-1] == f"http://svc/api/sessions/{sid}/wav"
    assert (10.0, 30.0) in progress
    assert ("http://svc/api/library", {"action": "delete_song", "id": sid}) in http.posts


def test_a_rejected_request_surfaces_upstreams_reason(monkeypatch):
    http = _FakeHttp(start=_Resp(400, {"error": "DiT steps must be an integer from 1 to 100"}))
    with pytest.raises(RuntimeError, match=r"rejected the request \(400\): DiT steps"):
        _handle(monkeypatch, http).generate(prompt="x", steps=500)


def test_a_failed_song_surfaces_the_error_event(monkeypatch):
    http = _FakeHttp(pages=[_Resp(200, {"events": [
        {"seq": 9, "event": "error", "message": "CUDA out of memory in the DiT"}],
        "status": "failed"})])
    with pytest.raises(RuntimeError, match="song failed: CUDA out of memory in the DiT"):
        _handle(monkeypatch, http).generate(prompt="x")
    # still cleaned out of the service's library
    assert any(u.endswith("/api/library") for u, _ in http.posts)


def test_models_still_loading_is_reported_not_swallowed(monkeypatch):
    http = _FakeHttp(start=_Resp(503, {"error": "models are loading"}))
    with pytest.raises(RuntimeError, match=r"\(503\): models are loading"):
        _handle(monkeypatch, http).generate(prompt="x")


def test_a_cancelled_request_stops_the_song(monkeypatch):
    http = _FakeHttp(pages=[_Resp(200, {"events": [], "status": "running"})])

    class Cancelled(Exception):
        pass

    def check():
        raise Cancelled()

    with pytest.raises(Cancelled):
        _handle(monkeypatch, http).generate(prompt="x", check_cancelled=check)
    assert any(u.endswith(f"/api/sessions/{'a' * 32}/stop") for u, _ in http.posts)


def test_cleanup_stops_the_service(monkeypatch):
    stopped = []
    monkeypatch.setattr(am, "stop_service", stopped.append)
    _handle(monkeypatch, _FakeHttp()).cleanup()
    assert stopped == ["ACE-Music/ACE-Music-V1-Flash"]


# --------------------------------------------------------------------------- #
# the audio-gen branch
# --------------------------------------------------------------------------- #

class _FakePipe:
    config = {"_raw_cfg": {"backend": "acemusic"}}

    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        return b"RIFF....fake wav"


def _run(**fields):
    pipe = _FakePipe()
    req = AudioGenerationRequest(model="ACE-Music", prompt="synth pop", **fields)
    out, ext = _generate_audio(pipe, "ACE-Music/ACE-Music-V1-Flash", req)
    return pipe.calls[0], out, ext


def test_musicgens_defaults_do_not_reach_ace_music():
    kw, out, ext = _run()
    assert (out, ext) == (b"RIFF....fake wav", "wav")
    assert kw["duration"] is None          # the model plans the length
    assert kw["cfg_scale"] is None         # upstream's evaluated recipe
    assert kw["lyrics"] == ""              # instrumental, upstream's own rule
    assert kw["abc"] is None and kw["score"] is None


def test_what_the_client_sent_reaches_ace_music():
    kw, _o, _e = _run(duration=10.0, cfg_coef=3.0, seed=42, steps=20,
                      lyrics="[Chorus]\nstay", abc=True, score="X:1\nK:C\nCDEF|",
                      bpm=118, keyscale="A major", timesignature="3")
    assert kw["duration"] == 10.0 and kw["cfg_scale"] == 3.0
    assert kw["seed"] == 42 and kw["steps"] == 20
    assert kw["lyrics"].startswith("[Chorus]")
    assert kw["abc"] is True and kw["score"].startswith("X:1")
    assert (kw["bpm"], kw["keyscale"], kw["timesignature"]) == (118, "A major", "3")
    assert callable(kw["on_progress"]) and callable(kw["check_cancelled"])


def test_a_local_path_pinned_to_acemusic_takes_the_ace_music_branch():
    pipe = _FakePipe()
    req = AudioGenerationRequest(model="songs", prompt="folk")
    out, ext = _generate_audio(pipe, "/AI/models/songs", req)
    assert ext == "wav" and pipe.calls


# --------------------------------------------------------------------------- #
# review fixes: lifetime, idle-stop, concurrency, installs, ports, errors
# --------------------------------------------------------------------------- #

def test_stop_signals_the_service_only_never_the_shared_group(monkeypatch):
    """The service shares the engine's process group: a group signal from
    here would hit the engine itself."""
    proc = _FakeProc()
    monkeypatch.setattr(am, "_services", {"m": {"proc": proc, "url": "http://x:1"}})
    monkeypatch.setattr(am.os, "killpg", lambda *a: pytest.fail("signalled the group"))
    monkeypatch.setitem(__import__("sys").modules, "requests", types.SimpleNamespace(
        post=lambda *a, **k: (_ for _ in ()).throw(OSError("down"))))
    am.stop_service("m")
    assert proc.signals == [am.signal.SIGTERM]
    assert am._services == {}


def test_stop_all_fits_inside_the_fronts_idle_stop_grace():
    # the front waits 30 s after SIGTERM before SIGKILLing the engine's group
    assert sum(am._STOP_ALL_WAITS) < 30


def test_stop_all_stops_services_in_parallel(monkeypatch):
    seen = []
    monkeypatch.setattr(am, "_services", {"a": {}, "b": {}})
    monkeypatch.setattr(am, "stop_service", lambda name, waits=None: seen.append((name, waits)))
    am.stop_all()
    assert sorted(seen) == [("a", am._STOP_ALL_WAITS), ("b", am._STOP_ALL_WAITS)]


def test_engine_state_counts_the_music_services(monkeypatch):
    """The front never idle-stops an engine whose `services` is above 0."""
    import asyncio
    import sys
    from codai.api import app
    monkeypatch.setitem(sys.modules, "codai.api.acemusic_worker",
                        types.SimpleNamespace(_services={"a": 1}))
    monkeypatch.setitem(sys.modules, "codai.api.acestep_worker",
                        types.SimpleNamespace(_services={"b": 1, "c": 1}))
    for name in ("codai.api.llamasrv_worker", "codai.api.vllm_worker",
                 "codai.api.managed_engine_worker"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert asyncio.run(app.internal_engine_state())["services"] == 3


def test_a_gone_service_fails_instead_of_restarting_behind_an_eviction(monkeypatch):
    import requests

    class Down(_FakeHttp):
        def post(self, url, json=None, timeout=None):
            raise requests.ConnectionError("refused")

    h = _handle(monkeypatch, Down())
    monkeypatch.setattr(am, "ensure_service",
                        lambda *a, **k: pytest.fail("restarted the service"))
    with pytest.raises(RuntimeError, match="not running"):
        h.generate(prompt="x")


def test_a_handle_knows_when_its_service_is_gone(monkeypatch):
    h = _handle(monkeypatch, _FakeHttp())
    h.url = "http://127.0.0.1:5555"
    proc = _FakeProc()
    monkeypatch.setattr(am, "_services", {h.model_name: {"proc": proc, "url": h.url}})
    assert h.alive()
    proc.returncode = 0
    assert not h.alive()
    monkeypatch.setattr(am, "_services", {})
    assert not h.alive()
    h.url = "http://tunnel:9000"                   # a remote service_url
    assert h.alive()


def test_a_warming_service_is_waited_for_not_killed(monkeypatch, started):
    """Two first requests at once: the second must wait for the first's load."""
    proc = _FakeProc()
    am._services["m"] = {"proc": proc, "url": "http://127.0.0.1:7777",
                         "tail": [], "launch": None, "port": 7777}
    states = iter(["warming", "warming", "ready"])
    monkeypatch.setattr(am, "_readiness", lambda url: next(states))
    monkeypatch.setattr(am, "stop_service", lambda *a, **k: pytest.fail("killed it"))
    assert am.ensure_service("m", {}) == "http://127.0.0.1:7777"
    assert "cmd" not in started                    # nothing new spawned
    assert proc.signals == []


def test_a_port_lost_before_bind_is_retried_on_a_new_port(monkeypatch, started):
    ports = iter([6001, 6002])
    monkeypatch.setattr(am, "_free_port", lambda: next(ports))
    started["procs"] = [
        _FakeProc(returncode=1, lines=["Error: Address already in use (os error 98)"]),
        _FakeProc(),
    ]
    monkeypatch.setattr(am, "_readiness",
                        lambda url: "ready" if url.endswith(":6002") else None)
    assert am.ensure_service("m", {}) == "http://127.0.0.1:6002"
    assert [c[c.index("--port") + 1] for c in started["all"]] == ["6001", "6002"]


def test_other_early_exits_are_not_retried(monkeypatch, started):
    started["procs"] = [_FakeProc(returncode=1, lines=["error: models not found"])]
    monkeypatch.setattr(am, "_readiness", lambda url: None)
    with pytest.raises(RuntimeError, match="models not found"):
        am.ensure_service("m", {})
    assert len(started["all"]) == 1


def test_a_failed_events_read_stops_the_song(monkeypatch):
    http = _FakeHttp(pages=[_Resp(500, {"error": "engine exited"})])
    with pytest.raises(RuntimeError, match=r"events failed \(500\): engine exited"):
        _handle(monkeypatch, http).generate(prompt="x")
    assert any(u.endswith(f"/api/sessions/{'a' * 32}/stop") for u, _ in http.posts)


# ---- installs: lock, temp files, stamps ----------------------------------- #

def test_the_install_lock_excludes_another_holder(tmp_path):
    import threading
    venv = tmp_path / "venv"
    order = []
    held = threading.Event()

    def other():
        with am.install_lock(venv):
            order.append("other")

    with am.install_lock(venv):
        t = threading.Thread(target=other)
        t.start()
        t.join(timeout=0.5)
        assert t.is_alive()             # blocked on our lock
        order.append("first")
    t.join(timeout=5)
    assert order == ["first", "other"]
    assert (tmp_path / ".venv.lock").exists()


def test_a_binary_install_leaves_no_temp_file_behind(tmp_path):
    import hashlib
    data = _archive()
    dest = tmp_path / "bin" / "acemusic"
    am.install_binary(dest, url="u", sha256=hashlib.sha256(data).hexdigest(),
                      fetch=lambda u, p: Path(p).write_bytes(data))
    assert sorted(p.name for p in dest.parent.iterdir()) == ["acemusic"]


def _fake_installed_binary(venv, content=b"#!/bin/sh\n"):
    path = venv / "bin" / "acemusic"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o755)
    return path


def test_the_binary_is_current_only_for_this_release_and_its_bytes(tmp_path):
    venv = tmp_path / "v"
    path = _fake_installed_binary(venv)
    am.write_stamp(venv, binary_release=am.RELEASE, archive_sha256=am._BINARY_SHA256,
                   binary_sha256=am.file_sha256(path))
    assert am.binary_is_current(venv, path)
    path.write_bytes(b"tampered")
    assert not am.binary_is_current(venv, path)
    am.write_stamp(venv, binary_release="v0.0.9", binary_sha256=am.file_sha256(path))
    assert not am.binary_is_current(venv, path)


def test_an_old_release_binary_is_reinstalled_and_stamped(monkeypatch, tmp_path):
    venv = tmp_path / "v"
    path = _fake_installed_binary(venv)
    am.write_stamp(venv, binary_release="v0.1.0", archive_sha256="old",
                   binary_sha256=am.file_sha256(path))
    monkeypatch.delenv("CODERAI_ACEMUSIC_BIN", raising=False)
    installed = []

    def fake_install(dest):
        installed.append(dest)
        Path(dest).write_bytes(b"new program")
        return dest

    monkeypatch.setattr(am, "install_binary", fake_install)
    assert am._ensure_binary(venv) == path
    assert installed == [path]
    stamp = am.read_stamp(venv)
    assert stamp["binary_release"] == am.RELEASE
    assert stamp["binary_sha256"] == am.file_sha256(path)
    # and now it is current: no second install
    am._ensure_binary(venv)
    assert len(installed) == 1


def test_a_venv_built_from_other_pins_is_reinstalled(monkeypatch, tmp_path):
    venv = tmp_path / "v"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    am.write_stamp(venv, pins="digest-of-old-pins", release="v0.1.0")
    monkeypatch.setattr(am, "resolve_venv_dir", lambda: venv)
    monkeypatch.setattr(am, "_bootstrapped", True)     # even a warm process re-checks
    monkeypatch.setattr(am, "_pip_ok", lambda py: True)  # old deps import fine
    installs = []
    monkeypatch.setattr(am, "_install", installs.append)
    am._bootstrap_venv()
    assert installs == [venv / "bin" / "python"]
    assert am.read_stamp(venv)["pins"] == am.pins_digest()
    am._bootstrap_venv()
    assert len(installs) == 1


def test_a_current_venv_is_left_alone(monkeypatch, tmp_path):
    venv = tmp_path / "v"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    am.write_stamp(venv, pins=am.pins_digest())
    monkeypatch.setattr(am, "resolve_venv_dir", lambda: venv)
    monkeypatch.setattr(am, "_bootstrapped", False)
    monkeypatch.setattr(am, "_pip_ok", lambda py: True)
    monkeypatch.setattr(am, "_install", lambda py: pytest.fail("reinstalled"))
    am._bootstrap_venv()


def test_changing_the_pins_changes_the_digest(monkeypatch):
    before = am.pins_digest()
    monkeypatch.setattr(am, "_PINS", am._PINS + ("extra==1",))
    assert am.pins_digest() != before


# ---- admin load and VRAM bookkeeping -------------------------------------- #

def test_admin_load_uses_the_routing_loader():
    import inspect
    from codai.admin import routes
    src = inspect.getsource(routes)
    block = src[src.index('elif model_type == "audio_gen":'):]
    block = block[:block.index('elif model_type == "tts":')]
    assert "_load_audio_gen_model" in block
    assert "_load_audioldm" not in block and "_load_musicgen" not in block


def test_the_ace_step_entry_is_routed_by_the_shared_loader(monkeypatch):
    import sys
    from codai.api import audio_gen
    fake = types.SimpleNamespace(AceStep=lambda name, cfg: ("acestep", name))
    monkeypatch.setitem(sys.modules, "codai.api.acestep_worker", fake)
    monkeypatch.setattr(audio_gen, "_load_audioldm",
                        lambda *a: pytest.fail("ACE-Step loaded as AudioLDM"))
    assert audio_gen._load_audio_gen_model("ACE-Step/ACE-Step-v1-3.5B", {}) == (
        "acestep", "ACE-Step/ACE-Step-v1-3.5B")


def test_a_loaded_audio_model_has_its_vram_recorded(monkeypatch):
    from codai.api import audio_gen
    rec = []
    mgr = types.SimpleNamespace(models={}, models_in_vram=set(), current_model_key=None,
                                active_in_vram=None,
                                record_vram_delta=lambda key, snap: rec.append((key, snap)))
    monkeypatch.setattr(audio_gen, "multi_model_manager", mgr)
    audio_gen._register_loaded("audio_gen:ACE-Music", "handle", 21.5)
    assert mgr.models["audio_gen:ACE-Music"] == "handle"
    assert "audio_gen:ACE-Music" in mgr.models_in_vram
    assert rec == [("audio_gen:ACE-Music", 21.5)]
