#!/usr/bin/env bash
set -euo pipefail

GDRIVE_DIR="${GDRIVE_DIR:-/content/drive/MyDrive/colab-bonsai-2.5}"
HF_REPO="${HF_REPO:-prism-ml/Ternary-Bonsai-2.5-27B-GGUF}"
LLAMA_TAG="${LLAMA_TAG:-prism-b12232-f702476}"
LLAMA_ASSET="${LLAMA_ASSET:-llama-prism-b12232-f702476-bin-linux-cuda-12.4-x64.tar.gz}"
MODEL_FILE="${MODEL_FILE:-Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}"
MODEL_SIZE="${MODEL_SIZE:-6232818944}"
MMPROJ_FILE="${MMPROJ_FILE:-Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf}"
MMPROJ_SIZE="${MMPROJ_SIZE:-629246976}"
ENABLE_VISION="${ENABLE_VISION:-1}"
ENABLE_MTP="${ENABLE_MTP:-1}"
CTX_SIZE="${CTX_SIZE:-262144}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
PORT="${PORT:-8000}"
API_KEY="${API_KEY:-}"
ENABLE_PUBLIC="${ENABLE_PUBLIC:-0}"

BIN_DIR="$GDRIVE_DIR/bin"
MODEL_DIR="$GDRIVE_DIR/models"
LOCAL_BIN_DIR="/tmp/llama-bin"
SERVER_LOG="/tmp/llama-server.log"
TUNNEL_LOG="/tmp/cloudflared.log"

log() {
  printf '[bonsai] %s\n' "$*"
}

file_size() {
  stat -c%s "$1" 2>/dev/null || echo 0
}

ensure_cached_file() {
  local url="$1"
  local dest="$2"
  local expected_size="${3:-0}"
  local tmp_file="/tmp/$(basename "$dest").part"

  if [ -f "$dest" ]; then
    local actual_size
    actual_size="$(file_size "$dest")"
    if [ "$expected_size" -eq 0 ] && [ "$actual_size" -gt 1048576 ]; then
      log "Cache hit: $dest ($actual_size bytes)"
      return 0
    fi
    if [ "$expected_size" -gt 0 ] && [ "$actual_size" -eq "$expected_size" ]; then
      log "Cache hit: $dest ($actual_size bytes)"
      return 0
    fi
    log "Cached file incomplete ($actual_size != $expected_size), re-downloading: $dest"
  fi

  log "Downloading $(basename "$dest")..."
  curl -fL --retry 5 --retry-delay 3 -C - --progress-bar -o "$tmp_file" "$url"

  if [ "$expected_size" -gt 0 ]; then
    local dl_size
    dl_size="$(file_size "$tmp_file")"
    if [ "$dl_size" -ne "$expected_size" ]; then
      log "ERROR: Downloaded size mismatch for $(basename "$dest"): got $dl_size, expected $expected_size"
      exit 1
    fi
  fi

  log "Saving $(basename "$dest") to Google Drive cache..."
  mkdir -p "$(dirname "$dest")"
  cp -f "$tmp_file" "$dest"
  rm -f "$tmp_file"
}

if ! command -v nvidia-smi >/dev/null 2>&1; then
  log "ERROR: nvidia-smi not found. Make sure you created a GPU runtime (e.g. --gpu L4)."
  exit 1
fi

log "GPU detected:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -d "/content/drive/MyDrive" ]; then
  log "ERROR: Google Drive is not mounted at /content/drive/MyDrive."
  exit 1
fi

mkdir -p "$BIN_DIR" "$MODEL_DIR" "$LOCAL_BIN_DIR"

LLAMA_URL="https://github.com/PrismML-Eng/llama.cpp/releases/download/${LLAMA_TAG}/${LLAMA_ASSET}"
LLAMA_TARBALL="$BIN_DIR/$LLAMA_ASSET"
ensure_cached_file "$LLAMA_URL" "$LLAMA_TARBALL" 0

if [ ! -x "$LOCAL_BIN_DIR/llama-server" ]; then
  log "Extracting PrismML llama.cpp binaries to $LOCAL_BIN_DIR..."
  rm -rf "$LOCAL_BIN_DIR"
  mkdir -p "$LOCAL_BIN_DIR"
  tar -xzf "$LLAMA_TARBALL" -C "$LOCAL_BIN_DIR" --strip-components=1
  if [ ! -x "$LOCAL_BIN_DIR/llama-server" ]; then
    SERVER_FOUND="$(find "$LOCAL_BIN_DIR" -maxdepth 3 -name llama-server -type f | head -n 1)"
    if [ -n "$SERVER_FOUND" ]; then
      LOCAL_BIN_DIR="$(dirname "$SERVER_FOUND")"
    fi
  fi
  chmod +x "$LOCAL_BIN_DIR/llama-server"
fi

HF_BASE="https://huggingface.co/${HF_REPO}/resolve/main"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
ensure_cached_file "${HF_BASE}/${MODEL_FILE}" "$MODEL_PATH" "$MODEL_SIZE"

MMPROJ_PATH=""
if [ "$ENABLE_VISION" = "1" ]; then
  MMPROJ_PATH="$MODEL_DIR/$MMPROJ_FILE"
  ensure_cached_file "${HF_BASE}/${MMPROJ_FILE}" "$MMPROJ_PATH" "$MMPROJ_SIZE"
fi

pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
pkill -f "cloudflared.*127.0.0.1:${PORT}" 2>/dev/null || true
sleep 1

CMD=(
  "$LOCAL_BIN_DIR/llama-server"
  -m "$MODEL_PATH"
  -ngl 99
  -fa on
  -np 1
  -c "$CTX_SIZE"
  --jinja
  --temp 1.0
  --top-p 0.95
  --top-k 20
  --min-p 0
  --alias "bonsai-2.5-27b"
  --host 127.0.0.1
  --port "$PORT"
)

if [ -n "$MMPROJ_PATH" ]; then
  CMD+=(--mmproj "$MMPROJ_PATH")
fi

if [ "$KV_CACHE_TYPE" != "f16" ]; then
  CMD+=(--cache-type-k "$KV_CACHE_TYPE" --cache-type-v "$KV_CACHE_TYPE")
fi

if [ "$ENABLE_MTP" = "1" ]; then
  CMD+=(
    --spec-type draft-mtp
    --spec-draft-n-min 0
    --spec-draft-n-max 3
    --spec-draft-p-min 0.1
  )
fi

if [ -n "$API_KEY" ]; then
  CMD+=(--api-key "$API_KEY")
fi

EXTRA_LIBS="${LOCAL_BIN_DIR}:/usr/local/cuda/lib64"
for d in /usr/local/lib/python*/dist-packages/nvidia/*/lib; do
  if [ -d "$d" ]; then
    EXTRA_LIBS="${EXTRA_LIBS}:$d"
  fi
done

log "Starting llama-server (ctx=${CTX_SIZE}, kv=${KV_CACHE_TYPE}, vision=${ENABLE_VISION}, mtp=${ENABLE_MTP})..."
rm -f "$SERVER_LOG"
LD_LIBRARY_PATH="${EXTRA_LIBS}:${LD_LIBRARY_PATH:-}" \
  nohup "${CMD[@]}" > "$SERVER_LOG" 2>&1 < /dev/null &
SERVER_PID=$!

log "Waiting for llama-server (PID $SERVER_PID) to load model into VRAM..."
READY=0
for i in $(seq 1 360); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    log "ERROR: llama-server exited unexpectedly. Last 40 log lines:"
    tail -n 40 "$SERVER_LOG" || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if [ $((i % 10)) -eq 0 ]; then
    log "Still loading... (${i}s)"
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  log "ERROR: Timed out waiting for llama-server healthcheck. Last 40 log lines:"
  tail -n 40 "$SERVER_LOG" || true
  exit 1
fi

log "llama-server is ready! GPU VRAM usage:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

if [ "$ENABLE_PUBLIC" = "1" ]; then
  CF_BIN_CACHE="$BIN_DIR/cloudflared"
  ensure_cached_file \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
    "$CF_BIN_CACHE" \
    0
  cp -f "$CF_BIN_CACHE" /tmp/cloudflared
  chmod +x /tmp/cloudflared
  rm -f "$TUNNEL_LOG"
  nohup /tmp/cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" > "$TUNNEL_LOG" 2>&1 < /dev/null &
  PUBLIC_URL=""
  for _ in $(seq 1 30); do
    PUBLIC_URL="$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" 2>/dev/null | head -n 1 || true)"
    if [ -n "$PUBLIC_URL" ]; then
      break
    fi
    sleep 1
  done
  if [ -n "$PUBLIC_URL" ]; then
    printf 'PUBLIC_URL=%s\n' "$PUBLIC_URL"
  else
    log "WARNING: Could not obtain Cloudflare tunnel URL. Check $TUNNEL_LOG."
  fi
fi

log "Deployment complete."
