import importlib.util
from pathlib import Path
from unittest.mock import MagicMock


DEPLOY_PATH = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "bonsai-2.5-27b-l4"
    / "deploy.py"
)


def _load_deploy():
    spec = importlib.util.spec_from_file_location("bonsai_deploy", DEPLOY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_kv_cache_auto():
    deploy = _load_deploy()
    assert deploy.resolve_kv_cache(262144, "auto") == "q8_0"
    assert deploy.resolve_kv_cache(131072, "auto") == "f16"
    assert deploy.resolve_kv_cache(65536, "auto") == "f16"
    assert deploy.resolve_kv_cache(65536, "auto", "T4") == "q8_0"
    assert deploy.resolve_kv_cache(262144, "q4_0") == "q4_0"


def test_build_remote_env_t4_defaults():
    deploy = _load_deploy()
    args = deploy.build_parser().parse_args(["--gpu", "T4"])
    env = deploy.build_remote_env(args, api_key="")
    assert env["CTX_SIZE"] == "65536"
    assert env["KV_CACHE_TYPE"] == "q8_0"


def test_build_remote_env_defaults():
    deploy = _load_deploy()
    args = deploy.build_parser().parse_args([])
    env = deploy.build_remote_env(args, api_key="")
    assert env["CTX_SIZE"] == "262144"
    assert env["KV_CACHE_TYPE"] == "q8_0"
    assert env["ENABLE_VISION"] == "1"
    assert env["ENABLE_MTP"] == "1"
    assert env["ENABLE_PUBLIC"] == "0"
    assert env["PORT"] == "8000"


def test_build_remote_env_overrides():
    deploy = _load_deploy()
    args = deploy.build_parser().parse_args(
        ["--ctx", "65536", "--no-vision", "--no-mtp", "--public", "--port", "9090"]
    )
    env = deploy.build_remote_env(args, api_key="secret123")
    assert env["CTX_SIZE"] == "65536"
    assert env["KV_CACHE_TYPE"] == "f16"
    assert env["ENABLE_VISION"] == "0"
    assert env["ENABLE_MTP"] == "0"
    assert env["ENABLE_PUBLIC"] == "1"
    assert env["PORT"] == "9090"
    assert env["API_KEY"] == "secret123"


def test_build_ssh_tunnel_cmd():
    deploy = _load_deploy()
    cmd = deploy.build_ssh_tunnel_cmd(["colab"], "bonsai", 8080)
    assert cmd[:4] == ["ssh", "-N", "-L", "8080:127.0.0.1:8080"]
    assert any(
        "ProxyCommand=colab ssh --force --proxy-mode -s bonsai" == c for c in cmd
    )
    assert cmd[-1] == "root@colab-runtime"


def test_session_exists_matches_bracketed_name(monkeypatch):
    deploy = _load_deploy()
    fake = MagicMock(
        returncode=0,
        stdout="[bonsai] gpu-l4-s-abc | Hardware: L4 | Shape: Standard | Variant: GPU\n",
    )
    monkeypatch.setattr(deploy.subprocess, "run", lambda *a, **kw: fake)
    assert deploy.session_exists(["colab"], "bonsai") is True
    assert deploy.session_exists(["colab"], "other") is False


def test_main_stop_invokes_colab_stop(monkeypatch):
    deploy = _load_deploy()
    calls = []

    def fake_run(cmd, check=False, **kwargs):
        calls.append(cmd)
        return MagicMock(returncode=0)

    monkeypatch.setattr(deploy.subprocess, "run", fake_run)
    rc = deploy.main(["--colab-bin", "colab", "-s", "mybonsai", "--stop"])
    assert rc == 0
    assert calls == [["colab", "stop", "-s", "mybonsai"]]


def test_main_no_tunnel_flow(monkeypatch):
    deploy = _load_deploy()
    ran = []

    monkeypatch.setattr(deploy, "session_exists", lambda *_: False)
    monkeypatch.setattr(deploy, "try_adopt_untracked_session", lambda *_: False)
    monkeypatch.setattr(deploy, "run_step", lambda cmd, desc: ran.append(cmd))
    monkeypatch.setattr(deploy, "run_remote_serve", lambda *_: None)

    rc = deploy.main(["--colab-bin", "colab", "-s", "bonsai", "--no-tunnel"])
    assert rc == 0
    assert ran[0] == ["colab", "new", "--gpu", "L4", "-s", "bonsai"]
    assert ran[1] == ["colab", "drivemount", "-s", "bonsai"]
    assert ran[2][:4] == ["colab", "upload", "-s", "bonsai"]


def test_supervised_tunnel_reconnects_until_session_ends(monkeypatch):
    deploy = _load_deploy()
    popen_calls = []
    alive_checks = iter([True, False])

    class FakeProc:
        def wait(self, timeout=None):
            return 255

    def fake_popen(cmd):
        popen_calls.append(cmd)
        return FakeProc()

    monkeypatch.setattr(deploy.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(deploy, "session_exists", lambda *_: next(alive_checks))
    monkeypatch.setattr(deploy.time, "sleep", lambda *_: None)

    deploy.run_supervised_tunnel(["colab"], "bonsai", 8000, keep_alive_sec=0)
    assert len(popen_calls) == 2
