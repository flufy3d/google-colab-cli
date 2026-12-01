# Guide: Driving the CLI from Automated Agents on Windows

This is an operator guide, not a design doc: it captures the exact invocation patterns,
path pitfalls, and cleanup rules an automated agent (or a script) must follow to run
workloads — typically training jobs — through `colab` on Windows.

Everything below was verified live on 2026-11-27 against a Pro-tier account from
Git Bash on Windows (`win32`), using the working-tree build (`0.1.dev116+g6f9d49b79`).

> Windows is supported alongside Linux and macOS (see the platform note in `README.md`); this
> guide documents the Windows-specific workflows that verifiably work today, and the
> flags/paths that differ from the POSIX shells.

## 1. One-time setup

```bash
uv sync                                   # dev workspace
uv tool install --from . google-colab-cli # puts `colab` on PATH (~/.local/bin/colab)
```

Login is interactive by design (Google's copy-paste OAuth flow). Run it **once**:

```bash
colab --auth=oauth2 sessions
```

The authorization token is persisted in the OS keyring (`service_name="google-colab-cli"`,
`username="oauth_token"`, i.e. Windows Credential Manager) and includes a refresh token,
so every later process refreshes it transparently. **Agents never need to log in.**

Silence the update-check banner, which is printed to **stdout** and corrupts machine-parsed
output:

```json
// ~/.config/colab-cli/settings.json
{ "enable_update_check": false }
```

## 2. Two supported patterns

### Pattern A — one-shot job (default recommendation)

`colab run` allocates a fresh VM, executes a local `.py` file with `sys.argv[1:]` forwarded
verbatim, and unassigns the VM in a `finally` block. The script's exit status becomes the
CLI's exit status.

```bash
colab run --gpu T4 --timeout 0 -s train-001 /abs/path/train.py --epochs 10 --lr=0.01
```

| Flag | Note |
| --- | --- |
| `--gpu {T4,L4,G4,H100,A100}` / `--tpu {v5e1,v6e1}` / `--high-mem` | Accelerator request; GPU quota varies by tier |
| `--timeout 0` | **Required for training.** The default `30` is an *idle* (no-output) limit; a silent step longer than 30 s fails the run and tears down the VM. `0` disables the limit |
| `-s NAME` | Stable session name; needed with `--keep` so you can attach later |
| `--keep` | Skip teardown to allow `download` / `exec` / `stop` afterwards |
| `--env KEY=VALUE` | Repeatable; injected into the remote kernel |

### Pattern B — session workflow (dependencies, artifacts, iteration)

```bash
colab new -s t1 --gpu A100
colab install -s t1 -r requirements.txt      # or: colab install -s t1 torch transformers
colab exec -s t1 --timeout 0 --env STEPS=100 -f /abs/path/train.py
colab download -s t1 /content/out/model.bin C:/Users/<you>/Downloads/model.bin
colab stop -s t1
```

Artifacts from a one-shot job: `colab run --keep -s t1 ...` → `download` → `stop`.

Remote shell work goes through `exec`, not `ssh`:

```bash
echo '!nvidia-smi' | colab exec -s t1          # each `!` line is its own shell
```

## 3. Windows pitfalls (all encountered in live testing)

1. **Git Bash rewrites remote absolute paths.** `colab ls -s t1 /content` reaches the CLI as
   `C:/Program Files/Git/content`. Export `MSYS_NO_PATHCONV=1` in every agent shell, or pass
   `//content`. This affects `ls`, `rm`, `upload`, `download`, `edit`, and any path argument.
2. **Local paths for `upload` / `download` must be Windows-style** (`C:/Users/...`). `/c/Users/...`
   is an MSYS-only spelling and fails with `No such file or directory`.
3. **`colab exec` does not forward script arguments** — anything flag-shaped is parsed by Click
   (`No such option: --epochs`). Bake arguments into the file, pass `--env`, or use `colab run`.
4. **Remote working directory is `/content`** for both `exec` and `run`; use absolute remote paths
   (`/content/ckpt.txt`) rather than bare filenames when talking to the Contents API.
5. **Avoid `colab ssh` on Windows.** It needs a local `ssh` client plus key material and a minimal
   remote `PATH`; `colab exec` with `!`-prefixed lines (or `%%bash` for multi-line) covers the same
   ground without that dependency.

## 4. Concurrency and cleanup contract

The backend rejected a second allocation while one VM was active
(`Allocation refused (precondition failed)`), so **agents must serialize**: one live VM at a time.

Every agent run must end with:

```bash
colab sessions          # expect: "No active sessions found on server."
```

For an orphan (`[?]` entry whose local metadata is gone), release it directly:

```bash
uv run python -c "from colab_cli.common import state; state.client.unassign('<endpoint>')"
```

Additional rules:

* Failed `colab run` jobs still release their VM (verified: exit 7 propagated, session unassigned).
* On A100/H100 quota or capacity refusal, retry down-tier (`L4`, `T4`) instead of aborting.
* Never run two VM-touching commands concurrently on the same session; `sessions.json` is not
  multi-writer safe.

## 5. Verified behaviour matrix (2026-11-27)

| Scenario | Command | Result |
| --- | --- | --- |
| Token refresh without prompt | `colab sessions` | `No active sessions found on server.` |
| GPU allocation + torch probe | `colab new -s e2e-t4 --gpu T4` + `colab exec -f t.py` | `Tesla T4`, `cuda: True` |
| Artifact retrieval | `colab download -s e2e-t4 /content/ckpt.txt C:/.../ckpt.txt` | file downloaded |
| Argument forwarding | `colab run --gpu T4 t2.py --epochs 3 --lr=0.01` | `argv: ['t2.py', '--epochs', '3', '--lr=0.01']` |
| Exit code propagation | `colab run ... t2.py --fail` (`sys.exit(7)`) | CLI exit `7`, session torn down |
| Concurrent allocation | second `colab new` while one VM active | `Allocation refused (precondition failed)` |
| Cleanup | `colab sessions` after each case | no active sessions |

## 6. Copy-paste prompt for other agents

```text
Run training jobs through the `colab` CLI (already authenticated; tokens auto-refresh).
In Git Bash, always `export MSYS_NO_PATHCONV=1`; use C:/ style local paths.
One-shot:  colab run --gpu T4 --timeout 0 -s <unique-name> <abs-script-path> [script args...]
With deps/artifacts:
  colab new -s <name> --gpu <T4|L4|G4|H100|A100>
  colab install -s <name> -r requirements.txt
  colab exec -s <name> --timeout 0 -f <abs-script-path>
  colab download -s <name> <remote-file> C:/...
  colab stop -s <name>
Rules: serialize (one live VM at a time); always pass --timeout 0 for training;
`colab exec` takes no script args; end with `colab sessions` and expect
"No active sessions found on server."  A non-zero exit code means the job failed.
```
