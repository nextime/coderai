"""llama-server's optional flags are read in the environment it is launched in.

On a pod the fork's CUDA libs are scoped to the server (CODERAI_LLAMAMPERE_LD_PATH),
so `llama-server --help` run without them failed to load libcudart and printed
nothing: every optional flag was dropped and a model with ram_tier=auto ran with
no RAM tier ("this llama-server build has no --moe-ram-mib"), streaming its
experts from disk -- 180 tok/s prefill on an A40 where the same build on zeiss
pages them from RAM.
"""
import stat

import codai.api.llamasrv_worker as worker


def _binary(tmp_path, name="llama-server"):
    # Starts only when the scoped lib dir is on LD_LIBRARY_PATH, like the real one.
    b = tmp_path / name
    b.write_text("#!/bin/sh\n"
                 "case \":$LD_LIBRARY_PATH:\" in *:/opt/lamp/cuda:*) ;; "
                 "*) echo 'error while loading shared libraries: libcudart.so.12' >&2; exit 127;; esac\n"
                 "echo '  --moe-ram-mib N|auto   RAM tier'\n"
                 "echo '  --moe-ram-headroom-mib N'\n")
    b.chmod(b.stat().st_mode | stat.S_IEXEC)
    return str(b)


def test_the_probe_gets_the_scoped_lib_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CODERAI_LLAMAMPERE_LD_PATH", "/opt/lamp/cuda")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    worker._help_flags.clear()
    assert worker.server_flags(_binary(tmp_path)) == {"--moe-ram-mib", "--moe-ram-headroom-mib"}


def test_a_binary_that_does_not_start_is_unknown_not_flagless(tmp_path, monkeypatch):
    monkeypatch.delenv("CODERAI_LLAMAMPERE_LD_PATH", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    worker._help_flags.clear()
    b = _binary(tmp_path, "broken-server")
    assert worker.server_flags(b) is None
    # Not cached: once the libs are there the next launch finds the flags.
    monkeypatch.setenv("CODERAI_LLAMAMPERE_LD_PATH", "/opt/lamp/cuda")
    assert worker.server_flags(b) == {"--moe-ram-mib", "--moe-ram-headroom-mib"}


def test_the_launch_and_the_probe_share_one_environment(monkeypatch):
    monkeypatch.setenv("CODERAI_LLAMAMPERE_LD_PATH", "/opt/lamp/cuda")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/x")
    assert worker.server_env()["LD_LIBRARY_PATH"] == "/opt/lamp/cuda:/usr/lib/x"
    src = open(worker.__file__).read()
    assert "env = server_env()" in src


def test_threads_follow_the_cpu_quota(tmp_path, monkeypatch):
    from codai.config import LlamAmpereConfig
    (tmp_path / "cpu.max").write_text("900000 100000\n")
    assert worker.usable_cpus(str(tmp_path)) <= 9
    monkeypatch.setattr(worker, "usable_cpus", lambda *a, **k: 9)
    monkeypatch.setattr(worker.os, "cpu_count", lambda: 48)
    cmd = worker.build_argv(LlamAmpereConfig(), "/bin/llama-server", "/m.gguf", 8080, "127.0.0.1", "")
    assert cmd[cmd.index("-t") + 1] == "9" and cmd[cmd.index("-tb") + 1] == "9"
    cmd = worker.build_argv(LlamAmpereConfig(extra_args="-t 8 -tb 8"), "/bin/llama-server",
                            "/m.gguf", 8080, "127.0.0.1", "")
    assert cmd.count("-t") == 1 and cmd[cmd.index("-t") + 1] == "8"


def test_no_quota_adds_nothing(tmp_path, monkeypatch):
    from codai.config import LlamAmpereConfig
    monkeypatch.setattr(worker, "usable_cpus", lambda *a, **k: 48)
    monkeypatch.setattr(worker.os, "cpu_count", lambda: 48)
    cmd = worker.build_argv(LlamAmpereConfig(), "/bin/llama-server", "/m.gguf", 8080, "127.0.0.1", "")
    assert "-t" not in cmd
