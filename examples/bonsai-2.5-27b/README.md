# Ternary-Bonsai-2.5-27B on Colab GPU (One-Click Deploy)

One-click deployment of [`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) on Google Colab GPUs (**L4**, **T4**, **G4**, **A100**, **H100**) with persistent **Google Drive** caching for fast restarts.

## Highlights

- **Smallest & fastest CUDA packing**: Uses `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (6.23 GB) + PrismML's prebuilt Linux CUDA `llama-server` (zero compilation) with MTP speculative decoding (**1.5–1.8× faster decode**).
- **256K full context on L4**: Defaults to `-c 262144` with `q8_0` KV cache (~17 GB / 24 GB VRAM thanks to Qwen3.8's hybrid attention).
- **Multimodal vision enabled by default**: Includes `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` (0.63 GB, total 6.86 GB). Pass `--no-vision` for text-only.
- **Google Drive cache**: Binaries and GGUF weights are cached under `MyDrive/colab-bonsai-2.5/`. First launch downloads once; subsequent launches skip downloads and boot in ~30–45 seconds.
- **OpenAI-compatible API + built-in WebUI**: Native tool calling (`--jinja`), exposed locally at `http://127.0.0.1:8000/v1` over an encrypted SSH tunnel (or optionally via `--public` Cloudflare Quick Tunnel with auto-generated API key).

## Prerequisites

1. Install `google-colab-cli` and authenticate with your own Google account:
   ```bash
   colab sessions
   ```
2. (Recommended) Configure non-interactive Google Drive mounting once via rclone:
   ```bash
   colab drivemount --setup
   ```
   Without `--setup`, `deploy.py` still works and falls back to Colab's interactive browser Drive mount.
3. Ensure you have an OpenSSH client (`ssh`) and an ed25519/ecdsa key in `~/.ssh/` (for `colab ssh`):
   ```bash
   ssh-keygen -t ed25519
   ```

## Quick Start

```bash
# Start L4, mount Drive, cache model/binary, launch server, and forward port 8000 locally
python examples/bonsai-2.5-27b/deploy.py
```

Once ready, open `http://127.0.0.1:8000` in your browser for the built-in Chat WebUI, or call the OpenAI-compatible API:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bonsai-2.5-27b",
    "messages": [{"role": "user", "content": "Explain ternary quantization in 3 bullets."}]
  }'
```

### Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="bonsai-2.5-27b",
    messages=[{"role": "user", "content": "Write a Python binary search."}],
)
print(resp.choices[0].message.content)
```

### Common Options

```bash
# Run on a T4 GPU (15 GB VRAM) — automatically picks 64K context + q8_0 KV cache
python examples/bonsai-2.5-27b/deploy.py --gpu T4

# 128K context with lossless FP16 KV cache on L4
python examples/bonsai-2.5-27b/deploy.py --ctx 131072

# Text-only (skip 0.63 GB vision encoder)
python examples/bonsai-2.5-27b/deploy.py --no-vision

# Also expose a temporary public HTTPS endpoint (auto-generates Bearer API key)
python examples/bonsai-2.5-27b/deploy.py --public

# Stop the Colab session and release the L4 GPU
python examples/bonsai-2.5-27b/deploy.py --stop
```

## Google Drive Cache Layout

```text
MyDrive/colab-bonsai-2.5/
├── bin/
│   ├── llama-prism-b12232-f702476-bin-linux-cuda-12.4-x64.tar.gz
│   └── cloudflared                         # only when --public is used
└── models/
    ├── Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf   (6.23 GB)
    └── Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf  (0.63 GB)
```
