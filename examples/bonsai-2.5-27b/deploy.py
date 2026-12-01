#!/usr/bin/env python3
"""One-click deployment for Ternary-Bonsai-2.5-27B on Google Colab GPUs with Google Drive caching."""

from __future__ import annotations

import argparse
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

DEFAULT_SESSION = "bonsai"
DEFAULT_GPU = "L4"
DEFAULT_CTX_BY_GPU = {
    "T4": 65536,
    "L4": 262144,
    "G4": 262144,
    "A100": 262144,
    "H100": 262144,
}
DEFAULT_CTX = 262144
DEFAULT_PORT = 8000
DEFAULT_GDRIVE_DIR = "/content/drive/MyDrive/colab-bonsai-2.5"
DEFAULT_KEEP_ALIVE_SEC = 120
REMOTE_SCRIPT_NAME = "bonsai_remote_serve.sh"


def resolve_ctx_size(gpu: str, ctx_size: int | None) -> int:
    if ctx_size is not None:
        return ctx_size
    return DEFAULT_CTX_BY_GPU.get(gpu.upper(), DEFAULT_CTX)


def resolve_kv_cache(ctx_size: int, kv_cache: str, gpu: str = DEFAULT_GPU) -> str:
    """Pick Q8_0 KV cache automatically for T4 or >128K contexts to fit VRAM comfortably."""
    if kv_cache != "auto":
        return kv_cache
    if gpu.upper() == "T4" or ctx_size > 131072:
        return "q8_0"
    return "f16"


def resolve_colab_cmd(explicit: str | None = None) -> list[str]:
    if explicit:
        return [explicit]
    found = shutil.which("colab")
    if found:
        return [found]
    return [sys.executable, "-m", "colab_cli.cli"]


def build_remote_env(args: argparse.Namespace, api_key: str) -> dict[str, str]:
    ctx_size = resolve_ctx_size(args.gpu, args.ctx)
    return {
        "GDRIVE_DIR": args.gdrive_dir,
        "CTX_SIZE": str(ctx_size),
        "KV_CACHE_TYPE": resolve_kv_cache(ctx_size, args.kv_cache, args.gpu),
        "ENABLE_VISION": "0" if args.no_vision else "1",
        "ENABLE_MTP": "0" if args.no_mtp else "1",
        "PORT": str(args.port),
        "ENABLE_PUBLIC": "1" if args.public else "0",
        "API_KEY": api_key,
    }


def build_remote_command(env: dict[str, str], remote_script: str) -> str:
    assignments = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return f"{assignments} bash {shlex.quote(remote_script)}"


def build_ssh_tunnel_cmd(
    colab_cmd: list[str], session: str, port: int
) -> list[str]:
    proxy_parts = [*colab_cmd, "ssh", "--force", "--proxy-mode", "-s", session]
    proxy_cmd = " ".join(shlex.quote(p) for p in proxy_parts)
    null_known_hosts = "NUL" if sys.platform == "win32" else "/dev/null"
    return [
        "ssh",
        "-N",
        "-L",
        f"{port}:127.0.0.1:{port}",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_known_hosts}",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        f"ProxyCommand={proxy_cmd}",
        "root@colab-runtime",
    ]


def session_exists(colab_cmd: list[str], session: str) -> bool:
    result = subprocess.run(
        [*colab_cmd, "sessions"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return False
    prefix = f"[{session}] "
    for line in result.stdout.splitlines():
        if line.strip().startswith(prefix):
            return True
    return False


def try_adopt_untracked_session(session: str, gpu: str) -> bool:
    """Adopt a matching untracked [?] Colab session (e.g. created in Web UI) if available."""
    try:
        from colab_cli.common import _apply_proxy_info, state
        from colab_cli.state import SessionState
    except ImportError:
        return False

    target_hw = gpu.upper()
    tracked_endpoints = {s.endpoint for s in state.store.list()}
    for a in state.client.list_assignments():
        if a.endpoint in tracked_endpoints:
            continue
        if (a.accelerator or "").upper() != target_hw:
            continue
        info = a.runtime_proxy_info
        s = SessionState(
            name=session,
            endpoint=a.endpoint,
            url=info.url if info else "",
            token=info.token if info else "",
            accelerator=a.accelerator,
            variant=a.variant,
            machine_shape=a.machine_shape,
        )
        if info:
            _apply_proxy_info(s, info)
        state.store.add(s)
        print(
            f"[deploy] Adopted existing web {target_hw} session '{a.endpoint}' as '{session}'.",
            flush=True,
        )
        return True
    return False


def run_step(cmd: list[str], description: str) -> None:
    print(f"[deploy] {description}", flush=True)
    subprocess.run(cmd, check=True)


def run_remote_serve(
    colab_cmd: list[str], session: str, remote_cmd: str
) -> str | None:
    print("[deploy] Starting Bonsai 2.5 27B server on Colab...", flush=True)
    proc = subprocess.Popen(
        [*colab_cmd, "ssh", "--force", "-s", session, "--", "bash", "-lc", remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    public_url: str | None = None
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.startswith("PUBLIC_URL="):
            public_url = line.split("=", 1)[1].strip()
    returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, proc.args)
    return public_url


def _keep_alive_worker(
    colab_cmd: list[str],
    session: str,
    port: int,
    interval_sec: int,
    stop_event: threading.Event,
) -> None:
    """Periodically probe local /health and `colab status` to keep runtime and token alive."""
    health_url = f"http://127.0.0.1:{port}/health"
    while not stop_event.wait(interval_sec):
        try:
            with urllib.request.urlopen(health_url, timeout=10) as resp:
                status = resp.status
        except Exception:
            status = None
        res = subprocess.run(
            [*colab_cmd, "status", "-s", session],
            capture_output=True,
            text=True,
            check=False,
        )
        ts = time.strftime("%H:%M:%S")
        print(
            f"[keep-alive {ts}] health={status or 'down'} status_rc={res.returncode}",
            flush=True,
        )


def run_supervised_tunnel(
    colab_cmd: list[str],
    session: str,
    port: int,
    keep_alive_sec: int,
) -> None:
    """Maintain the SSH port-forward with periodic keep-alive and automatic reconnect."""
    tunnel_cmd = build_ssh_tunnel_cmd(colab_cmd, session, port)
    stop_event = threading.Event()
    ka_thread: threading.Thread | None = None
    if keep_alive_sec > 0:
        ka_thread = threading.Thread(
            target=_keep_alive_worker,
            args=(colab_cmd, session, port, keep_alive_sec, stop_event),
            daemon=True,
        )
        ka_thread.start()

    print(
        f"[deploy] Forwarding http://127.0.0.1:{port} -> Colab:{port} "
        f"(keep-alive={keep_alive_sec}s, auto-reconnect ON; press Ctrl+C to disconnect)...",
        flush=True,
    )
    try:
        while not stop_event.is_set():
            proc = subprocess.Popen(tunnel_cmd)
            try:
                rc = proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise
            if stop_event.is_set():
                break
            if not session_exists(colab_cmd, session):
                print(
                    f"[deploy] Session '{session}' is no longer active on Colab. Exiting.",
                    flush=True,
                )
                break
            print(
                f"[deploy] SSH tunnel exited (code {rc}); reconnecting in 3s...",
                flush=True,
            )
            time.sleep(3)
    finally:
        stop_event.set()
        if ka_thread is not None:
            ka_thread.join(timeout=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click Ternary-Bonsai-2.5-27B deployment on Colab GPUs with Google Drive cache."
    )
    parser.add_argument(
        "-s", "--session", default=DEFAULT_SESSION, help="Colab session name (default: bonsai)"
    )
    parser.add_argument(
        "--gpu", default=DEFAULT_GPU, help="Colab GPU accelerator (default: L4)"
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=None,
        help="Context length in tokens (default: auto -> 262144 on L4+, 65536 on T4)",
    )
    parser.add_argument(
        "--kv-cache",
        default="auto",
        choices=("auto", "f16", "q8_0", "q4_0"),
        help="KV cache quantization (default: auto -> q8_0 for >128K, f16 otherwise)",
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="Skip downloading and loading the mmproj vision encoder (saves 0.63 GB)",
    )
    parser.add_argument(
        "--no-mtp",
        action="store_true",
        help="Disable MTP speculative decoding draft head",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="Local and remote server port (default: 8000)"
    )
    parser.add_argument(
        "--gdrive-dir",
        default=DEFAULT_GDRIVE_DIR,
        help="Cache directory inside Google Drive",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Expose a public HTTPS URL via Cloudflare Quick Tunnel with auto API key",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="Optional API key for llama-server (auto-generated when --public is set)",
    )
    parser.add_argument(
        "--keep-alive",
        type=int,
        default=DEFAULT_KEEP_ALIVE_SEC,
        help="Keep-alive probe interval in seconds during tunnel mode (0 to disable, default: 120)",
    )
    parser.add_argument(
        "--no-tunnel",
        action="store_true",
        help="Exit after starting the remote server without opening the local SSH tunnel",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop the Colab session and release the GPU",
    )
    parser.add_argument(
        "--colab-bin",
        default=None,
        help="Path to the colab executable (auto-detected by default)",
    )
    return parser


def print_summary(port: int, public_url: str | None, api_key: str) -> None:
    print("\n" + "=" * 64)
    print("Ternary-Bonsai-2.5-27B is LIVE!")
    print("=" * 64)
    print(f"Local OpenAI API : http://127.0.0.1:{port}/v1")
    print(f"Local Chat WebUI : http://127.0.0.1:{port}")
    print("Model ID         : bonsai-2.5-27b")
    if public_url:
        print(f"Public HTTPS API : {public_url}/v1")
    if api_key:
        print(f"API Key          : {api_key}")
    auth_header = f' -H "Authorization: Bearer {api_key}"' if api_key else ""
    print("\nQuick test:")
    print(
        f'  curl http://127.0.0.1:{port}/v1/chat/completions \\\n'
        f'    -H "Content-Type: application/json"{auth_header} \\\n'
        f'    -d \'{{"model":"bonsai-2.5-27b","messages":[{{"role":"user","content":"Hello!"}}]}}\''
    )
    print("=" * 64 + "\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    colab_cmd = resolve_colab_cmd(args.colab_bin)

    if args.stop:
        run_step([*colab_cmd, "stop", "-s", args.session], f"Stopping session '{args.session}'...")
        return 0

    api_key = args.api_key or (secrets.token_urlsafe(24) if args.public else "")
    script_path = Path(__file__).resolve().parent / "remote_serve.sh"
    if not script_path.is_file():
        print(f"[deploy] ERROR: missing {script_path}", file=sys.stderr)
        return 1

    if session_exists(colab_cmd, args.session):
        print(f"[deploy] Reusing existing session '{args.session}'.", flush=True)
    elif not try_adopt_untracked_session(args.session, args.gpu):
        run_step(
            [*colab_cmd, "new", "--gpu", args.gpu, "-s", args.session],
            f"Creating {args.gpu} session '{args.session}'...",
        )

    run_step(
        [*colab_cmd, "drivemount", "-s", args.session],
        "Mounting Google Drive...",
    )

    remote_script = f"/content/{REMOTE_SCRIPT_NAME}"
    run_step(
        [*colab_cmd, "upload", "-s", args.session, str(script_path), remote_script],
        "Uploading remote_serve.sh...",
    )

    env = build_remote_env(args, api_key)
    remote_cmd = build_remote_command(env, remote_script)
    public_url = run_remote_serve(colab_cmd, args.session, remote_cmd)

    print_summary(args.port, public_url, api_key)

    if args.no_tunnel:
        return 0

    try:
        run_supervised_tunnel(colab_cmd, args.session, args.port, args.keep_alive)
    except KeyboardInterrupt:
        print("\n[deploy] Tunnel closed. Session is still running on Colab.")
        print(f"[deploy] Run `python {__file__} -s {args.session} --stop` when done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
