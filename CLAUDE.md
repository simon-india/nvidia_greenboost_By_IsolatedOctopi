# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Language rules

English or Spanish only — no other languages. Apply to all scripts, docs, comments, and code strings.

## Build

```bash
# Build kernel module + CUDA shim
make clean && make

# Build targets individually
make module           # greenboost.ko only
make shim             # libgreenboost_cuda.so only
```

## Load / Unload / Status

```bash
# Load with default params
sudo make load
# or
sudo ./greenboost_setup.sh load

# Unload
sudo rmmod greenboost

# Reload (unload + load)
sudo make reload

# Show pool stats + NVMe + recent dmesg
make status
# or
cat /sys/class/greenboost/greenboost/pool_info
```

## Install (system-wide, persistent)

```bash
# Full first-time install (builds, installs module + shim + configs)
sudo ./greenboost_setup.sh full-install
# Then reboot, then run diagnose:
sudo ./greenboost_setup.sh diagnose

# Install only sys configs (Ollama env, modprobe, LD_PRELOAD)
sudo ./greenboost_setup.sh install-sys-configs

# Deploy updated CUDA shim only (fast path, no module rebuild)
sudo ./deploy_fix.sh [--debug] [--no-restart]
```

## Diagnose / Health Check

Run after every reboot or install to verify GreenBoost and benchmark the target models:

```bash
sudo ./greenboost_setup.sh diagnose
# Structured log written to /var/log/greenboost/diagnose-latest.log
# Share with Claude Code: cat /var/log/greenboost/diagnose-latest.log
```

Checks: kernel module, NVIDIA/UVM, CUDA shim binary integrity (detects the `libcudart=NULL` UB bug), shim init, Ollama service env, system tuning, then runs a live benchmark of `glm-4.7-flash:q8_0` and `glm-4.7-flash:latest` measuring load time, TTFT, tok/s, GPU layer count, and response correctness.

## Monitoring

```bash
watch -n1 'cat /sys/class/greenboost/greenboost/pool_info'
watch -n1 'swapon --show'
dmesg | grep greenboost | tail -20
journalctl -u ollama -f | grep GreenBoost   # shim activity
```

## Architecture

GreenBoost exposes a **3-tier virtual GPU memory pool** to CUDA applications (primarily Ollama/LLMs) without requiring code changes, via two cooperating components:

### Kernel module (`greenboost.c` → `greenboost.ko`)

- Registers char device `/dev/greenboost` with IOCTL interface
- **Tier 2 (DDR4):** allocates pinned physical pages (optionally 2 MB hugepages) and exports them as DMA-BUF file descriptors so the GPU can import them via `cudaImportExternalMemory`
- **Tier 3 (NVMe):** allocates normal swappable 4K pages; kernel swap subsystem handles eviction to `/swap_nvme.img`
- Watchdog kthread monitors RAM safety (`safety_reserve_gb`) and NVMe swap pressure; signals userspace via eventfd (`GB_IOCTL_POLL_FD`)
- Watchdog pinned to P-cores (`pcores_only=1`) on i9-14900KF CPUs 0–15
- sysfs: `pool_info`, `hw_info`, `active_buffers` under `/sys/class/greenboost/greenboost/`
- IDR (integer ID allocator) tracks live `gb_buf` objects; mutex + spinlock protect the pool

### CUDA shim (`greenboost_cuda_shim.c` → `libgreenboost_cuda.so`)

- `LD_PRELOAD` library — intercepts `cudaMalloc`, `cudaMallocAsync`, `cuMemAllocAsync`, `cudaFree`, `cuMemFree`
- Small allocations (< threshold, default 512 MB) pass through to real CUDA
- Large allocations: opens `/dev/greenboost`, issues `GB_IOCTL_ALLOC`, imports the DMA-BUF via `cudaImportExternalMemory` → `cudaExternalMemoryGetMappedBuffer`; UVM fallback if DMA-BUF unavailable
- Open-addressed hash map (131 072 slots, 8 MB) maps `devPtr → gb_buf` for O(1) free lookup
- `libcudart.so` searched at runtime across multiple paths (Ollama bundles at `/usr/local/lib/ollama/cuda_v13/`); async APIs fall back to sync if unavailable

### Shared IOCTL header (`greenboost_ioctl.h`)

- Single header usable from both kernel (`#ifdef __KERNEL__`) and userspace
- Key IOCTLs: `GB_IOCTL_ALLOC`, `GB_IOCTL_GET_INFO`, `GB_IOCTL_MADVISE`, `GB_IOCTL_EVICT`, `GB_IOCTL_POLL_FD`
- Allocation flags: `GB_ALLOC_WEIGHTS`, `GB_ALLOC_KV_CACHE`, `GB_ALLOC_ACTIVATIONS`, `GB_ALLOC_FROZEN`, `GB_ALLOC_NO_HUGEPAGE`

### Memory tiers

| Tier | Device | Capacity | Bandwidth | Role |
|------|--------|----------|-----------|------|
| T1 | RTX 5070 VRAM | 12 GB | ~336 GB/s | Hot layers — native GPU |
| T2 | DDR4 pool | 51 GB | ~50 GB/s | Cold layers — pinned DMA-BUF |
| T3 | NVMe swap | 576 GB | ~1.8 GB/s | Frozen pages — kernel swap |

### Ollama integration

The shim is injected via `LD_PRELOAD` in the Ollama systemd service. Key env vars set by `install-sys-configs`:
- `LD_PRELOAD=/usr/local/lib/libgreenboost_cuda.so`
- `OLLAMA_FLASH_ATTENTION=1`
- `OLLAMA_KV_CACHE_TYPE=q8_0`
- `OLLAMA_NUM_CTX=131072`

### ExLlamaV3 integration (planned, not yet implemented)

`greenboost_enhanced/` does not exist yet. Planned: `CacheLayer_greenboost`, `greenboost_migrate.py`, io_uring stloader (`STLOADER_USE_URING`).

## Module parameters (defaults for this hardware)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `physical_vram_gb` | 12 | RTX 5070 VRAM |
| `virtual_vram_gb` | 51 | 80% of 64 GB DDR4 |
| `safety_reserve_gb` | 12 | Min free RAM always kept |
| `nvme_swap_gb` | 576 | Samsung 990 EVO Plus |
| `nvme_pool_gb` | 512 | GreenBoost T3 soft cap |
| `use_hugepages` | 1 | 2 MB compound pages (T2 only) |
| `debug_mode` | 0 | Set to 1 for verbose `dmesg` |

## Known kernel constraints

- `total_swap_pages` is NOT exported — use `nvme_swap_gb` module param instead
- `si_swapinfo()` is NOT exported in kernel 6.19 — use `nr_swap_pages` atomic
- `get_nr_swap_pages()` is an exported inline — safe to call from module
