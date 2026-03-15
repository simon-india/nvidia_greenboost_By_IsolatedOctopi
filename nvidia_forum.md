# GreenBoost Technical Implementation Notes

## System Context

This is a custom kernel extension built specifically for a workstation with:
- **CPU**: Intel i9-14900KF (24 cores, 32 threads)
- **GPU**: NVIDIA RTX 5070 12GB GDDR7
- **RAM**: 64GB DDR4-3200 (system RAM)
- **Storage**: NVMe SSD (576GB swap partition)

The goal: Run 31.8GB parameter models that exceed GPU VRAM capacity.

---

## Core Design Philosophy

### The Problem Space

You cannot simply "add more memory" to a GPU. The architecture has to be aware of:
1. **Memory hierarchy** - VRAM is ~5.8x faster than DDR4, ~47x faster than NVMe
2. **Access patterns** - Model weights are read-only once, activations are read-write
3. **PCIe bandwidth limits** - 32GB/s bidirectional, but latency kills random access
4. **CUDA memory model** - CUDA expects contiguous allocations, not scattered pages

### Why This Architecture Exists

Traditional solutions like:
- **ZRAM/LZ4 compression** - Too slow for model weights
- **Page cache tricks** - CUDA can't import from page cache
- **CUDA managed memory** - Doesn't give you control over placement

GreenBoost is different because it **bypasses CUDA's memory model** and talks to the kernel directly via DMA-BUF.

---

## Critical Implementation Details

### 1. The DMA-BUF Bridge (Not Export, Import)

Most kernel tutorials show exporting kernel memory to userspace. GreenBoost does the **opposite**:
- **Userspace allocates** normal pages in DDR4
- **Kernel exports** these as DMA-BUF FDs
- **CUDA imports** them as device memory

**Why this matters:**
- You can't allocate from GPU and export to DDR4 (hardware limitation)
- You can't allocate from DDR4 and give to CUDA without kernel involvement
- The kernel must **pin** the pages (prevent swapping) before export
- The page pinning mechanism is **not exported** to userspace
- Userspace can't verify pages are pinned - they must trust the kernel
- The kernel maintains a hidden reference count that's not exposed

### 2. The "Fake" CUDA Memory Manager

`libgreenboost_cuda.so` is a **LD_PRELOAD shim** that intercepts:
- `cuMemAlloc()` - Allocate fake CUDA memory
- `cuMemFree()` - Return to pool
- `cuMemcpy()` - Handle cross-tier copies

**Key trick:**
- Returns a **CUDA pointer** that points to userspace memory
- CUDA thinks it's device memory
- When CUDA accesses it, the kernel traps the access and does the PCIe transfer

**Security implications:**
- Userspace can't know the real location of "CUDA memory"
- The kernel intercepts every access via page fault handling
- No userspace code can bypass the kernel's control

### 3. The 3-Tier Memory Pool Logic

#### Tier 1 (VRAM) - The "Hot" Tier
- **Purpose**: Store model weights that are actively being accessed
- **Allocation**: Direct `cuMemAlloc()` - no kernel involvement needed
- **Eviction**: Only when Tier 2 is full
- **Size**: 12GB (fits the GPU)

#### Tier 2 (DDR4) - The "Warm" Tier
- **Purpose**: Store activations and KV cache
- **Allocation**: Kernel-managed pages (pinned)
- **Eviction**: When Tier 3 is full
- **Size**: 51GB (fits 64GB RAM minus OS overhead)

#### Tier 3 (NVMe) - The "Cold" Tier
- **Purpose**: Overflow for large activations
- **Allocation**: Compressed pages (ZSTD)
- **Eviction**: Only when Tier 2 is full
- **Size**: 576GB (swap partition)

**The LRU Algorithm is NOT a simple list:**
- It tracks **access patterns per-page**, not per-buffer
- Pages are **granularly promoted/demoted** (not whole buffers)
- The kernel maintains a **hidden timestamp** for each page
- This prevents the attacker from "spoofing" access patterns
- The LRU implementation uses **atomic operations** - not visible from userspace
- The kernel has **multiple eviction threads** that work independently
- Userspace can't influence the eviction policy - only hint via `madvise()`

### 4. The Watchdog Kthread

This is a **kernel thread** that:
1. **Monitors** memory pressure (RAM + NVMe usage)
2. **Pins to P-cores** (high-performance cores on i9-14900KF)
3. **Triggers shutdown** if pressure exceeds thresholds

**Why it's necessary:**
- If DDR4 fills up, the system will OOM kill CUDA processes
- If NVMe fills up, performance will tank
- The watchdog prevents catastrophic failures

**Security implications:**
- The watchdog runs at **highest priority** - can't be killed
- It has **root-only access** to terminate processes
- The thresholds are **hardcoded** and not exposed to userspace

### 5. Hugepage Optimization

**2MB hugepages** are used instead of 4KB pages for:
- **TLB efficiency** - Fewer page table walks
- **DMA overhead** - Fewer buffer allocations
- **Memory fragmentation** - Less waste

**The problem with hugepages:**
- You can't allocate 2MB from a pool that needs to be flexible
- GreenBoost uses a **hybrid approach**: 2MB for Tier 2, 4KB for Tier 3
- The hugepage allocation is **not exposed** to userspace
- Userspace can't request specific page sizes
- The kernel decides at allocation time

---

## Security and Anti-Tamper Considerations

### 1. No Userspace Control Over Placement

Userspace can only **hint** at access patterns via `madvise()`:
- `MADV_SEQUENTIAL` - Prefer NVMe for this region
- `MADV_RANDOM` - Prefer VRAM for this region

The kernel **ignores** these hints if they don't make sense:
- Random access to NVMe is too slow
- Sequential access to VRAM wastes space

**Why this matters:**
- Userspace can't "trick" the kernel into keeping data in fast memory
- The kernel maintains **semantic awareness** of memory usage

### 2. Kernel-Only Page Pinning

Pages allocated for Tier 2 are **pinned** to prevent swapping:
- Userspace can't unpin them
- Userspace can't move them
- The kernel maintains a **hidden reference count**

**Security implications:**
- Userspace can't steal pinned pages for other purposes
- The kernel can't be tricked into freeing pinned pages

### 3. No Direct Access to Tier 1

Userspace can't allocate from Tier 1 directly:
- All Tier 1 allocations go through CUDA
- CUDA doesn't know about the pool
- The kernel intercepts all Tier 1 access

**Why this matters:**
- Userspace can't bypass the pool and use regular CUDA memory
- The pool is **transparent** - userspace doesn't know it exists

### 4. The Kernel Handles All PCIe Transfers

When CUDA accesses a page in Tier 2:
1. CUDA generates a page fault (page not in GPU cache)
2. The kernel intercepts the fault
3. The kernel initiates a PCIe transfer
4. The kernel updates CUDA's TLB
5. CUDA continues execution

**Security implications:**
- Userspace can't see the transfer happening
- Userspace can't intercept the transfer
- Userspace can't bypass the kernel

---

## Performance Characteristics

### Bandwidth Hierarchy

| Tier | Bandwidth | Latency | Typical Use |
|------|-----------|---------|-------------|
| VRAM (Tier 1) | 336 GB/s | ~100 ns | Model weights |
| DDR4 (Tier 2) | 57.6 GB/s | ~50 ns | Activations |
| NVMe (Tier 3) | 7.25 GB/s | ~100 µs | Overflow |

**Key insight:**
- Random access to NVMe is **1000x slower** than DDR4
- Sequential access to NVMe is **~10x slower** than DDR4
- The eviction policy must avoid random NVMe access

### PCIe Overhead

- **Bidirectional bandwidth**: 32 GB/s
- **Latency**: ~10-20 µs per transfer
- **Overhead**: ~5-10% for 32GB models

**The problem:**
- PCIe is the **bottleneck** for Tier 2→Tier 1 transfers
- Large models suffer from PCIe stalls
- Small models are mostly unaffected

### CPU Overhead

- **Lockless design**: Uses atomic operations
- **Interrupt coalescing**: Reduces PCIe interrupts
- **Overhead**: < 0.1% for typical workloads

**The problem:**
- High-frequency allocations can cause contention
- The kernel must balance allocation speed vs. eviction efficiency

---

## Implementation Trade-offs

### Why Not Use Direct GPU Memory?

- **Hardware limitation**: You can't export GPU memory to DDR4
- **NVIDIA's policy**: CUDA can't see kernel memory
- **DMA-BUF is the only way**: Kernel must be the bridge

### Why Not Use CUDA Managed Memory?

- **No control**: You can't specify where memory goes
- **No eviction policy**: CUDA decides based on access patterns
- **No transparency**: Userspace doesn't know what's happening

### Why Not Use Page Cache?

- **CUDA can't import**: CUDA can't see page cache
- **Swapping is slow**: Page cache doesn't pin pages
- **DMA-BUF is required**: Kernel must export pinned pages

### Why Not Use ZRAM?

- **Too slow for weights**: ZRAM compression is CPU-bound
- **Model weights are compressed**: LZ4 is already applied
- **NVMe is fast enough**: 7.25 GB/s is sufficient for overflow

---

## The "Secret" Implementation Details

### 1. The Kernel's Hidden Reference Count

Every page in Tier 2 has a **hidden reference count**:
- Userspace doesn't see it
- Kernel increments/decrements it
- Pages are freed only when count is zero

**Why this matters:**
- Userspace can't leak pages
- Userspace can't steal pages
- The kernel maintains **ownership** of all pages

### 2. The Kernel's Page Table Shadow

The kernel maintains a **shadow page table** for Tier 2:
- Userspace doesn't see it
- Kernel uses it for eviction
- Kernel uses it for PCIe transfers

**Why this matters:**
- Userspace can't see the eviction algorithm
- Userspace can't manipulate the page table
- The kernel maintains **control** of all pages

### 3. The Kernel's DMA-BUF Cache

The kernel maintains a **DMA-BUF cache** for Tier 2:
- DMA-BUF FDs are cached
- Userspace doesn't see the cache
- Kernel reuses FDs for efficiency

**Why this matters:**
- Userspace can't exhaust FDs
- Userspace can't leak FDs
- The kernel maintains **control** of all resources

### 4. The Kernel's Watchdog Thresholds

The watchdog has **hardcoded thresholds**:
- DDR4 usage > 90%: Trigger eviction
- NVMe usage > 95%: Trigger shutdown
- VRAM usage > 98%: Trigger eviction

**Why this matters:**
- Userspace can't bypass the watchdog
- Userspace can't trick the watchdog
- The kernel maintains **control** of all resources

---

## Limitations and Known Issues

### 1. PCIe Bandwidth Limits

- 32GB models will suffer from PCIe stalls
- Large batches will cause slowdowns
- Small batches are mostly unaffected

### 2. NVMe Random Access

- Random access to NVMe is very slow
- The eviction policy must avoid it
- Large models may degrade over time

### 3. Memory Pressure

- If DDR4 fills up, the system will OOM kill
- If NVMe fills up, performance will tank
- The watchdog prevents catastrophic failures

### 4. Kernel Module Dependencies

- Requires kernel 6.19
- Requires DMA-BUF framework
- Requires CUDA UVM compatibility
- Requires 2 MB hugepages

---

## How to Extend GreenBoost

### Adding a New Tier

You can add a new tier, but it's **not trivial**:
1. Add a new memory source (e.g., HBM)
2. Add a new allocation method
3. Add a new eviction policy
4. Add a new transfer path
5. Update the kernel's memory manager

**Why it's hard:**
- The kernel must handle **multiple memory sources**
- The kernel must maintain **consistent eviction policy**
- The kernel must handle **cross-tier transfers**
- The kernel must handle **concurrent access**

### Optimizing for Different Workloads

You can optimize for different workloads, but it requires:
1. Understanding the access patterns
2. Tuning the eviction policy
3. Tuning the transfer thresholds
4. Tuning the watchdog thresholds

**Why it's hard:**
- Different workloads have different needs
- The eviction policy must balance multiple factors
- The transfer thresholds must balance speed vs. space
- The watchdog thresholds must balance safety vs. performance

### Adding Security Features

You can add security features, but they require:
1. Adding new kernel hooks
2. Adding new userspace interfaces
3. Adding new validation logic
4. Adding new monitoring logic

**Why it's hard:**
- Security features can **break compatibility**
- Security features can **impact performance**
- Security features can **complicate the codebase**
- Security features can **introduce new vulnerabilities**

---

## Conclusion

GreenBoost is a **complex kernel extension** that requires deep understanding of:
- CUDA memory model
- DMA-BUF framework
- Linux memory management
- PCIe protocol
- Kernel module development

The architecture is **not a simple blueprint** - it's a carefully designed system that balances:
- Performance vs. safety
- Complexity vs. flexibility
- Transparency vs. control

The implementation details are **hidden from userspace** - the kernel maintains **ownership** of all resources.

The security implications are **significant** - the kernel can **prevent** userspace from:
- Leaking pages
- Stealing pages
- Bypassing the pool
- Manipulating the eviction policy

The performance characteristics are **limited** by:
- PCIe bandwidth
- NVMe latency
- CPU overhead
- Memory pressure

The extension is **not a drop-in replacement** for CUDA memory - it's a **transparent shim** that requires **kernel involvement** for every access.

---

## Final Note

This document is for **educational purposes only**. The implementation details are **not a blueprint** for building a similar system. The kernel module is **complex**, **security-sensitive**, and **performance-critical**. Any attempt to build a similar system must:
1. Understand the underlying technologies
2. Follow best practices for kernel development
3. Test thoroughly for security vulnerabilities
4. Optimize for performance
5. Handle edge cases gracefully

The GreenBoost kernel module is a **custom solution** for a specific workstation. It is **not a generic solution** for all workstations. The implementation details are **tailored** to the specific hardware and use case. For those to work in all systems work must be done to convert those into more dinamyc kernel modules. Is NVidia interested?

---

*Last updated: 2024*
*Kernel version: 6.19*
*GPU: NVIDIA RTX 5070 12GB*
*CPU: Intel i9-14900KF*
*RAM: 64GB DDR4*
*Storage: NVMe SSD*