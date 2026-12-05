# Operations, Host Tuning & Multi-Node Mesh (`docs/OPERATIONS_AND_TUNING.md`)

This guide covers host OS/GPU tuning on Linux (Zen 4 + RDNA4), calibrating the 48-layer `AREX` expert rank table, configuring `config/nodes.toml`, using the Google Colab AI Ultra Tailscale burst bridge, and profiling GPU/CPU hot paths.

---

## 1. Host OS & RDNA4 Hardware Tuning (`sys/`)

On Ubuntu 24.04 with AMD Ryzen 7 7700 + AMD Radeon AI PRO R9700 (`gfx1201`), default desktop power/VM settings cause `710–3,437 ms` GPU stalls (runtime D3 suspend, `powersave` governor wakeup jitter, `vm.swappiness=60` swapping pinned TTM/KFD memory, and GPU IRQs preempting AVX-512 worker cores).

### 1.1 Audit Without Root
```bash
./sys/rig-tune.sh --check
./sys/rig-tune.sh --dry-run
```
`sys/rig-tune.sh` checks all **9 domains**:
1. **TTM `pages_limit`**: Target `>= 13,000,000` pages (`~50 GiB`; `install-root.sh` sets `14,155,776` = **`54 GiB`** in GRUB via `ttm.pages_limit=14155776 ttm.page_pool_size=14155776`).
2. **CPU `amd-pstate-epp` & Boost**: `scaling_governor = performance`, `energy_performance_preference = performance`, `cpufreq/boost = 1`.
3. **Discrete AMD GPU Compute Profile**: Discovers all non-iGPU (`!= 0x164e`) AMD cards (`0x1002`), sets `power/control = on`, `power_dpm_force_performance_level = manual`, and selects `pp_power_profile_mode = 5` (`COMPUTE`) with highest SCLK/MCLK/FCLK DPM state (automatically falling back to `DPM = high` if SMU rejects manual clock writes). Optional `AIRIG_GPU_PPT_UW` sets `power1_cap`.
4. **Telemetry Tool**: Verifies `amd-smi` is available.
5. **Discrete GPU IRQ Isolation**: Pins `amdgpu` PCI interrupts to `CPU 8` (`AIRIG_GPU_IRQ_CPU`, SMT sibling of Core 0) so physical cores `1..=7` stay completely dedicated to Zen 4 AVX-512 MoE workers.
6. **Hugepages & THP**: `vm.nr_hugepages = 0` (avoids starving host RAM needed for Shard 1's ~40 GiB complement), `transparent_hugepage/enabled = madvise`, `defrag = defer`.
7. **VM & Scheduler Sysctls** (`sys/99-ai-rig.sysctl.conf`): `vm.swappiness=1`, `vm.compaction_proactiveness=0`, `kernel.sched_autogroup_enabled=0`, `vm.dirty_ratio=10`, `vm.dirty_background_ratio=5`, `vm.vfs_cache_pressure=50`, `vm.min_free_kbytes=65536`.
8. **Resource Limits** (`sys/99-ai-rig.limits.conf`): `memlock unlimited`, `rtprio 90`, `nice -20` for `@render` and `@video` GPU group members.
9. **NVMe I/O Scheduler**: Sets `/sys/block/nvme*/queue/scheduler = none`.

### 1.2 Persistent Installation
```bash
sudo ./sys/install-root.sh
```
This backs up `/etc/default/grub` once to `/etc/default/grub.ai-rig.bak`, configures the 54 GiB TTM kernel parameters, runs `update-grub`, installs `/etc/sysctl.d/99-ai-rig.sysctl.conf`, `/etc/security/limits.d/99-ai-rig.limits.conf`, `/usr/local/sbin/ai-rig-tune`, and enables `ai-rig-tune.service` (`systemd` oneshot at boot), flushes active swap if possible, and runs a final `--check`. Reboot once for the new `ttm.pages_limit` to take effect.

---

## 2. Calibrating the 48-Layer Hot-Expert Rank Table (`AREX`)

AI-Rig fills `~24 GiB` of R9700 VRAM with `12,385 / 24,576` routed experts across all 48 layers using the binary rank file `config/expert_rank_qwen4exp.bin`. Each expert is scored by:

$$\text{score}(l, e) = \frac{\text{activations}(l, e) + 0.25 \cdot \sum \text{router\_weight}(l, e)}{\text{expert\_bytes}(l)}$$

Dividing by `expert_bytes(l)` prioritizes smaller `IQ2_S`/`Q2_0`/`IQ3_XXS` experts that pack higher hit-rate density per MiB of VRAM.

To recalibrate after changing the target shard or corpus (`CALIBRATION_CORPUS` in `bins/airig-serve/src/main.rs`):
```bash
LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}" \
  ./target/release/airig-serve --calibrate-experts config/expert_rank_qwen4exp.bin
```
Calibration disables MTP temporarily to maximize memory headroom, runs all 15 engineering/coding/systems prompts, writes all `24,576` sorted `AREX` entries, and exits cleanly.

---

## 3. Pluggable Compute Mesh (`config/nodes.toml`)

`config/nodes.toml` defines the local gateway and optional remote or secondary nodes parsed by `SwarmConfig`:

```toml
[gateway]
listen = "127.0.0.1:8091"
max_concurrent_prefill = 1
default_model = "qwen3.8-flash-next"

[[nodes]]
id = "local-r9700-0"
enabled = true
kind = "hip_gfx1201"
device_id = 0
endpoint = "local://hip/0"
model = "qwen3.8-flash-next"
vram_gb = 32
route_roles = ["leader", "architect", "worker"]
```

Pre-configured optional nodes (all `enabled = false` by default):
- `local-r9700-1` (`hip_gfx1201`, `device_id = 1`, 32 GB) — secondary local R9700 card.
- `lan-worker-0` (`openai_http`, `:8084`, 8 GB) — LAN/Tailscale scout/worker node.
- `lan-worker-1` (`openai_http`, `:8085`, 8 GB) — LAN batch-eval/scout node.
- `google-colab-ultra` (`colab_tailscale_openai`, `http://colab-worker.example.ts.net:8000/v1`, 80 GB, `idle_shutdown_min = 15`, `max_units_per_day = 80.0`, `estimated_units_per_hour = 6.5`, roles `["leader_64k_overflow", "verifier_burst"]`).

### 3.1 Google Colab AI Ultra Private Tailscale Burst (`colab/`)
`colab/bootstrap_colab_tailscale.py` exposes an OpenAI-compatible backend running on `127.0.0.1:8001` inside a Google Colab GPU runtime strictly over your private Tailscale interface (`--ssh=false`), never over a public tunnel:

1. Store your reusable ephemeral Tailscale auth key in Colab Secrets as `TS_AUTHKEY`.
2. Start your backend inside Colab on `127.0.0.1:8001` (`COLAB_BACKEND_PORT`).
3. Run `python3 colab/bootstrap_colab_tailscale.py` (optional env vars: `COLAB_TS_HOSTNAME=colab-a100`, `COLAB_PORT=8000`, `IDLE_SHUTDOWN_MIN=15`).
4. Enable `google-colab-ultra` in `config/nodes.toml` (`enabled = true`).
5. **Dual Cost Protection**:
   - On the Colab side, a watchdog thread calls `google.colab.runtime.unassign()` automatically after `IDLE_SHUTDOWN_MIN` minutes of HTTP inactivity.
   - On the local router side, `ColabCircuitBreaker` tracks estimated daily compute units (`(duration_sec / 3600) * estimated_units_per_hour`) and blocks forwarding once `max_units_per_day` (`80.0`) would be exceeded, resetting every 24 hours.

Quick local syntax check:
```bash
uv run python colab/bootstrap_colab_tailscale.py --dry-check
```

---

## 4. Monitoring, Profiling & Troubleshooting

### Live GPU & Server Inspection
```bash
# GPU memory & utilization (always use amd-smi, never rocm-smi)
amd-smi metric -g 0 -m

# Non-blocking server health & Prometheus metrics (safe during active batches)
./target/release/airig-ctl status
curl -fsS http://127.0.0.1:8091/metrics
```

### Clean Shutdown
```bash
pkill -KILL -x airig-serve
sleep 1
amd-smi metric -g 0 -m   # Confirm USED_VRAM < 200 MB
```
*(Note: after `SIGKILL`, the Linux AMDGPU KFD/TTM driver releases ~32 GiB of pinned VRAM asynchronously over `~0.5–1.5 s`.)*

### Profiling HIP Kernels with `rocprofv3`
When optimizing `crates/airig-hip/kernels/gfx1201_ops.hip` or `ColdMoeGpu` overlap:
```bash
rocprofv3 --hip-trace --kernel-trace --output-directory /tmp/prof_run -- \
  ./target/release/deps/model_smoke-* --nocapture
```
Always clean up `/tmp/prof_run` and `.rocprofv3/` artifacts after profiling.

### Common Issues
- **`libamdhip64.so` not found at runtime**: Export `LD_LIBRARY_PATH="${ROCM_PATH:-/opt/rocm}/lib:${LD_LIBRARY_PATH:-}"`.
- **`hipcc --genco` GCC header/linker failure during `cargo build`**: Ensure `${ROCM_PATH:-/opt/rocm}/bin` is in `PATH` and GCC C++ standard library runtime headers/libs (`libstdc++-13-dev` on Ubuntu 24.04) are installed.
- **Cold first-request prefill slower than `1,400 tok/s`**: Immediately after starting `airig-serve`, the first pass over `mmap`ped Shard 1 (`55 GB`) and Shard 2 (`28.8 GB`) incurs Linux minor PTE faults (`~80–100 ms`). `airig-ctl bench` runs a warm-up decode + prefill pass in Phase 0 before timing Phase 1a.
- **Out of KV pages or recurrent slots under heavy concurrency**: Either pass `"ephemeral": true` on stateless calls, call `./target/release/airig-ctl release --all`, or adjust `--kv-pages` / `--recr-slots` (note each recurrent slot uses `~108 MiB` VRAM). Non-ephemeral sessions evicted under `--recr-slots 5` pressure automatically spill to NVMe and restore transparently on their next turn.

### Persistent NVMe Session & `__syscache__` Cache (`~/.cache/ai-rig/sessions/`)
`airig-router` persists binary `.airs` snapshots (`tokens` + active FP8 KV/MTP pages + `RecurrentSlot` GPU buffers) under `${AIRIG_CACHE_DIR:-$HOME/.cache/ai-rig}/sessions/g_<geom>/`:
- **Environment knobs**:
  - `AIRIG_CACHE_DIR`: Override base cache directory (defaults to `$XDG_CACHE_HOME/ai-rig` or `~/.cache/ai-rig`).
  - `AIRIG_DISK_CACHE_MB`: Maximum disk budget in MiB before oldest `.airs` snapshots are LRU-pruned (default: `16384` = `16 GiB`; set `AIRIG_DISK_CACHE_MB=0` to disable disk snapshots completely). User session snapshots are pruned ahead of `__syscache_*.airs` prefixes.
- **Lifecycle**:
  - `POST /v1/swarm/release` with `{"session_id": "<id>"}` deletes both the VRAM session and `<id>.airs`.
  - `POST /v1/swarm/release` with `{"all": true}` clears all inactive VRAM sessions and non-syscache `.airs` files while retaining `__syscache_*.airs` on NVMe so subsequent sessions and daemon restarts skip cold system-prompt prefill (`~398 ms` TTFT on a `6.7K` tool schema vs `~5.1 s` cold).
