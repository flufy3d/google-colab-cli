#!/usr/bin/env python3
"""One-click deployment for Ternary-Bonsai-2.5-27B on Google Colab L4 with Google Drive caching."""

from __future__ import annotations

import argparse
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys

DEFAULT_SESSION = "bonsai"
DEFAULT_GPU = "L4"
DEFAULT_CTX = 262144
DEFAULT_PORT = 8000
DEFAULT_GDRIVE_DIR = "/content/drive/MyDrive/colab-bonsai-2.5"
REMOTE_SCRIPT_NAME = "bonsai_remote_serve.sh"


def resolve_kv_cache(ctx_size: int, kv_cache: str) -> str:
    """Pick Q8_0 KV cache automatically for >128K contexts to fit comfortably in 24GB VRAM."""
    if kv_cache != "auto":
        return kv_cache
    return "q8_0" if ctx_size > 131072 else "f16"


def resolve_colab_cmd(explicit: str | None = None) -> list[str]:
    if explicit:
        return [explicit]
    found = shutil.which("colab")
    if found:
        return [found]
    return [sys.executable, "-m", "colab_cli.cli"]


def build_remote_env(args: argparse.Namespace, api_key: str) -> dict[str, str]:
    return {
        "GDRIVE_DIR": args.gdrive_dir,
        "CTX_SIZE": str(args.ctx),
        "KV_CACHE_TYPE": resolve_kv_cache(args.ctx, args.kv_cache),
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click Ternary-Bonsai-2.5-27B deployment on Colab L4 with Google Drive cache."
    )
    parser.add_argument(
        "-s", "--session", default=DEFAULT_SESSION, help="Colab session name (default: bonsai)"
    )
    parser.add_argument(
        "--gpu", default=DEFAULT_GPU, help="Colab GPU accelerator (default: L4)"
    )
    parser.add_argument(
        "--ctx", type=int, default=DEFAULT_CTX, help="Context length in tokens (default: 262144)"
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

    if not session_exists(colab_cmd, args.session):
        run_step(
            [*colab_cmd, "new", "--gpu", args.gpu, "-s", args.session],
            f"Creating {args.gpu} session '{args.session}'...",
        )
    else:
        print(f"[deploy] Reusing existing session '{args.session}'.", flush=True)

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

    tunnel_cmd = build_ssh_tunnel_cmd(colab_cmd, args.session, args.port)
    print(
        f"[deploy] Forwarding http://127.0.0.1:{args.port} -> Colab:{args.port} "
        "(press Ctrl+C to disconnect; run with --stop to release the GPU)...",
        flush=True,
    )
    try:
        subprocess.run(tunnel_cmd, check=True)
    except KeyboardInterrupt:
        print("\n[deploy] Tunnel closed. Session is still running on Colab.")
        print(f"[deploy] Run `python {__file__} -s {args.session} --stop` when done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
