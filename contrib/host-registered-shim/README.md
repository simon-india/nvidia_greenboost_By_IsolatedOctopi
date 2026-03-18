# GreenBoost Host-Registered Shim (Kernel-Free Fallback)

**Author:** Jerry Hewes Nguyen (@phubao)
**License:** GPL v2 (same as GreenBoost)

## What This Is

A standalone CUDA `LD_PRELOAD` shim that provides GreenBoost-style memory extension
**without requiring `greenboost.ko`**. It uses `cuMemHostRegister(DEVICEMAP)` to give
the GPU direct PCIe access to system RAM, matching GreenBoost's Tier 2 architecture.

This is a **fallback/complement** to Ferran's DMA-BUF shim — not a replacement.

## When To Use This

- **No kernel module available** — distro doesn't support `greenboost.ko` (wrong kernel version, no DKMS, containers)
- **Quick testing** — want to try GreenBoost's memory extension without kernel module setup
- **Portable deployments** — single `.so` file, no root required after build

## How It Works

```
Application calls cudaMalloc(92 GB)
    │
    ├─ Fits in VRAM (with headroom)?  → real cudaMalloc (pass-through)
    │
    └─ Exceeds VRAM headroom?
         ├─ mmap(MAP_ANONYMOUS) → allocate host RAM
         ├─ cuMemHostRegister(DEVICEMAP | PORTABLE) → pin + register with GPU
         └─ cuMemHostGetDevicePointer() → return device pointer
             GPU reads host RAM directly over PCIe
```

### Hooked Functions

| Function | Action |
|----------|--------|
| `cudaMalloc` / `cuMemAlloc` | Overflow large allocs to host-registered RAM |
| `cudaFree` / `cuMemFree` | Unregister + munmap host allocations |
| `cudaMemGetInfo` / `cuMemGetInfo` | Report VRAM + RAM as total available |

### Allocation Tracking

A lock-striped hash table (131K slots, 64 mutex stripes) tracks which device pointers
are host-registered vs real VRAM, enabling correct cleanup on `cudaFree`.

## Build

```bash
gcc -shared -fPIC -o libgreenboost_host_shim.so greenboost_host_shim.c \
    -ldl -lcuda -lcudart -L/opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64
```

## Usage

```bash
# Basic — overflow to host RAM when VRAM is full
LD_PRELOAD=./libgreenboost_host_shim.so llama-server --model big-model.gguf --n-gpu-layers 60

# With tuning
GREENBOOST_VRAM_HEADROOM_MB=3072 \
GREENBOOST_DEBUG=1 \
LD_PRELOAD=./libgreenboost_host_shim.so your_cuda_app
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GREENBOOST_VRAM_HEADROOM_MB` | 2048 | Keep this much VRAM free for KV cache / compute buffers |
| `GREENBOOST_DEBUG` | 0 | Verbose allocation logging to stderr |

## Tested With

- **GPU:** NVIDIA RTX 4070 SUPER (12 GB VRAM, compute capability 8.9)
- **RAM:** 96 GB DDR5
- **Model:** NVIDIA Nemotron-3-Super-120B-A12B Q5_K_M (~92 GB)
- **Inference:** llama.cpp (`llama-server`) with 60/89 GPU layers
- **Result:** Model loads and generates tokens at ~2 tok/s (PCIe bandwidth-bound)

## Differences from GreenBoost DMA-BUF Shim

| Feature | DMA-BUF (greenboost.ko) | Host-Registered (this) |
|---------|------------------------|----------------------|
| Kernel module required | Yes | No |
| Root required | Yes (insmod) | No (after build) |
| Memory source | Pinned compound pages via buddy allocator | mmap anonymous pages |
| GPU mapping | cudaImportExternalMemory (DMA-BUF FD) | cuMemHostGetDevicePointer |
| Tier 3 (NVMe) support | Yes (kernel swap) | Yes (kernel swap, automatic) |
| Allocation hints | Yes (WEIGHTS, KV_CACHE, FROZEN) | No |
| Watchdog / pressure monitoring | Yes (kthread + eventfd) | No |
| Hugepage support | Yes (2 MB compound) | No (4K pages) |

The DMA-BUF path is architecturally superior — compound pages reduce TLB pressure
and the watchdog prevents OOM. This shim trades those benefits for zero-dependency
portability.
