#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/mman.h>
#include <stdint.h>

/*
 * GreenBoost Host-Mapped Memory Shim
 * ====================================
 * Matches GreenBoost's actual architecture:
 *   - Large allocs → mmap anonymous RAM → cuMemHostRegister(DEVICEMAP)
 *   - GPU gets a device pointer that reads host RAM directly via PCIe
 *   - No page faulting, no managed memory, no migration
 *   - Small allocs stay in real VRAM
 *
 * Build:
 *   gcc -shared -fPIC -o libgreenboost_managed.so greenboost_managed.c \
 *       -ldl -lcuda -lcudart -L/opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64
 */

/* ── CUDA types ── */
typedef int CUresult;
typedef int cudaError_t;
typedef unsigned long long CUdeviceptr;
typedef void* cudaStream_t;

#define CU_MEMHOSTREGISTER_DEVICEMAP  0x02
#define CU_MEMHOSTREGISTER_PORTABLE   0x01
#define CUDA_SUCCESS 0

/* ── Function pointer types ── */
typedef cudaError_t (*cudaMalloc_fn)(void**, size_t);
typedef cudaError_t (*cudaMemGetInfo_fn)(size_t*, size_t*);
typedef cudaError_t (*cudaFree_fn)(void*);
typedef cudaError_t (*cudaSetDevice_fn)(int);
typedef CUresult    (*cuInit_fn)(unsigned int);
typedef CUresult    (*cuMemGetInfo_fn)(size_t*, size_t*);
typedef CUresult    (*cuMemAlloc_fn)(CUdeviceptr*, size_t);
typedef CUresult    (*cuMemFree_fn)(CUdeviceptr);
typedef CUresult    (*cuMemHostRegister_fn)(void*, size_t, unsigned int);
typedef CUresult    (*cuMemHostUnregister_fn)(void*);
typedef CUresult    (*cuMemHostGetDevicePointer_fn)(CUdeviceptr*, void*, unsigned int);

/* ── Allocation tracking ── */
#define HT_BITS  17u
#define HT_SIZE  (1u << HT_BITS)
#define HT_MASK  (HT_SIZE - 1u)
#define HT_LOCKS 64u

typedef struct {
    CUdeviceptr dptr;       /* device pointer returned to caller */
    void       *host_ptr;   /* mmap'd host address */
    size_t      size;
    int         is_host;    /* 1 = host-registered, 0 = real VRAM */
} __attribute__((aligned(64))) ht_entry_t;

static ht_entry_t htable[HT_SIZE];
static pthread_mutex_t ht_locks[HT_LOCKS];

static inline uint32_t ht_hash(CUdeviceptr p) {
    return (uint32_t)((p * 0x9E3779B97F4A7C15ULL) >> (64 - HT_BITS));
}

static void ht_insert(CUdeviceptr dptr, void *host_ptr, size_t size) {
    uint32_t h = ht_hash(dptr);
    for (uint32_t i = 0; i < HT_SIZE; i++) {
        uint32_t idx = (h + i) & HT_MASK;
        pthread_mutex_t *lk = &ht_locks[idx & (HT_LOCKS - 1u)];
        pthread_mutex_lock(lk);
        if (htable[idx].dptr == 0) {
            htable[idx].dptr = dptr;
            htable[idx].host_ptr = host_ptr;
            htable[idx].size = size;
            htable[idx].is_host = 1;
            pthread_mutex_unlock(lk);
            return;
        }
        pthread_mutex_unlock(lk);
    }
}

static ht_entry_t *ht_find(CUdeviceptr dptr) {
    uint32_t h = ht_hash(dptr);
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t idx = (h + i) & HT_MASK;
        if (htable[idx].dptr == dptr) return &htable[idx];
        if (htable[idx].dptr == 0) return NULL;
    }
    return NULL;
}

/* ── Real function pointers ── */
static cudaMalloc_fn         real_cudaMalloc         = NULL;
static cudaMemGetInfo_fn     real_cudaMemGetInfo     = NULL;
static cudaFree_fn           real_cudaFree           = NULL;
static cuMemGetInfo_fn       real_cuMemGetInfo       = NULL;
static cuMemAlloc_fn         real_cuMemAlloc         = NULL;
static cuMemFree_fn          real_cuMemFree          = NULL;
static cuMemHostRegister_fn  real_cuMemHostRegister  = NULL;
static cuMemHostUnregister_fn real_cuMemHostUnregister = NULL;
static cuMemHostGetDevicePointer_fn real_cuMemHostGetDevicePointer = NULL;

static size_t  vram_physical   = 0;
static size_t  vram_headroom   = 2ULL * 1024 * 1024 * 1024;  /* keep 2 GB free for KV/compute */
static size_t  ram_available   = 0;
static size_t  host_total      = 0;   /* total host-registered bytes */
static int     debug           = 0;

/* ── Helpers ── */
static size_t get_system_ram_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t avail = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, " %zu", &avail);
            avail *= 1024;
            break;
        }
    }
    fclose(f);
    return avail;
}

static void resolve_symbols(void) {
    real_cudaMalloc        = (cudaMalloc_fn)dlsym(RTLD_NEXT, "cudaMalloc");
    real_cudaMemGetInfo    = (cudaMemGetInfo_fn)dlsym(RTLD_NEXT, "cudaMemGetInfo");
    real_cudaFree          = (cudaFree_fn)dlsym(RTLD_NEXT, "cudaFree");
    real_cuMemGetInfo      = (cuMemGetInfo_fn)dlsym(RTLD_NEXT, "cuMemGetInfo_v2");
    if (!real_cuMemGetInfo)
        real_cuMemGetInfo  = (cuMemGetInfo_fn)dlsym(RTLD_NEXT, "cuMemGetInfo");
    real_cuMemAlloc        = (cuMemAlloc_fn)dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    if (!real_cuMemAlloc)
        real_cuMemAlloc    = (cuMemAlloc_fn)dlsym(RTLD_NEXT, "cuMemAlloc");
    real_cuMemFree         = (cuMemFree_fn)dlsym(RTLD_NEXT, "cuMemFree_v2");
    if (!real_cuMemFree)
        real_cuMemFree     = (cuMemFree_fn)dlsym(RTLD_NEXT, "cuMemFree");
    real_cuMemHostRegister = (cuMemHostRegister_fn)dlsym(RTLD_NEXT, "cuMemHostRegister_v2");
    if (!real_cuMemHostRegister)
        real_cuMemHostRegister = (cuMemHostRegister_fn)dlsym(RTLD_NEXT, "cuMemHostRegister");
    real_cuMemHostUnregister = (cuMemHostUnregister_fn)dlsym(RTLD_NEXT, "cuMemHostUnregister");
    real_cuMemHostGetDevicePointer = (cuMemHostGetDevicePointer_fn)dlsym(RTLD_NEXT, "cuMemHostGetDevicePointer_v2");
    if (!real_cuMemHostGetDevicePointer)
        real_cuMemHostGetDevicePointer = (cuMemHostGetDevicePointer_fn)dlsym(RTLD_NEXT, "cuMemHostGetDevicePointer");
}

/* Check if allocation should overflow to host RAM */
static int needs_overflow(size_t size) {
    if (!real_cudaMemGetInfo) return 0;
    size_t free_vram = 0, total_vram = 0;
    if (real_cudaMemGetInfo(&free_vram, &total_vram) != 0) return 0;
    return (size + vram_headroom > free_vram);
}

/* Allocate in host RAM and register for GPU access */
static int alloc_host_registered(void **devPtr, size_t size) {
    /* mmap anonymous pages — NO MAP_POPULATE to avoid locking up the system */
    void *host_ptr = mmap(NULL, size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (host_ptr == MAP_FAILED) {
        fprintf(stderr, "[HostVRAM] mmap %zu MB FAILED\n", size / (1024*1024));
        return -1;
    }

    /* Pin pages and register with CUDA for GPU access */
    CUresult err = real_cuMemHostRegister(host_ptr, size,
        CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE);
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[HostVRAM] cuMemHostRegister %zu MB FAILED err=%d\n",
                size / (1024*1024), err);
        munmap(host_ptr, size);
        return -1;
    }

    /* Get device pointer for this host memory */
    CUdeviceptr dptr = 0;
    err = real_cuMemHostGetDevicePointer(&dptr, host_ptr, 0);
    if (err != CUDA_SUCCESS) {
        fprintf(stderr, "[HostVRAM] cuMemHostGetDevicePointer FAILED err=%d\n", err);
        real_cuMemHostUnregister(host_ptr);
        munmap(host_ptr, size);
        return -1;
    }

    *devPtr = (void*)(uintptr_t)dptr;
    ht_insert(dptr, host_ptr, size);
    host_total += size;

    fprintf(stderr, "[HostVRAM] %zu MB → HOST_REGISTERED (dptr=%p, host=%p, total=%zu MB)\n",
            size / (1024*1024), (void*)(uintptr_t)dptr, host_ptr,
            host_total / (1024*1024));

    return 0;
}

/* ── Constructor ── */
__attribute__((constructor(101)))
static void shim_init(void) {
    debug = (getenv("GREENBOOST_DEBUG") && atoi(getenv("GREENBOOST_DEBUG")));

    const char *headroom_env = getenv("GREENBOOST_VRAM_HEADROOM_MB");
    if (headroom_env)
        vram_headroom = (size_t)atol(headroom_env) * 1024 * 1024;

    resolve_symbols();

    /* Init hash table locks */
    for (unsigned i = 0; i < HT_LOCKS; i++)
        pthread_mutex_init(&ht_locks[i], NULL);
    memset(htable, 0, sizeof(htable));

    /* Force CUDA context */
    cuInit_fn cuInit = (cuInit_fn)dlsym(RTLD_NEXT, "cuInit");
    if (cuInit) cuInit(0);
    cudaSetDevice_fn setdev = (cudaSetDevice_fn)dlsym(RTLD_NEXT, "cudaSetDevice");
    if (setdev) setdev(0);
    if (real_cudaFree) real_cudaFree(NULL);

    /* Detect VRAM */
    if (real_cudaMemGetInfo) {
        size_t free_mem = 0, total_mem = 0;
        if (real_cudaMemGetInfo(&free_mem, &total_mem) == 0)
            vram_physical = total_mem;
    }

    ram_available = get_system_ram_bytes();
    /* Cap at available - 8 GB so the OS doesn't starve */
    size_t os_reserve = 8ULL * 1024 * 1024 * 1024;
    if (ram_available > os_reserve)
        ram_available -= os_reserve;
    else
        ram_available = 0;

    fprintf(stderr, "[HostVRAM] shim loaded (host-registered mode)\n");
    fprintf(stderr, "[HostVRAM] physical VRAM   : %zu MB\n", vram_physical / (1024*1024));
    fprintf(stderr, "[HostVRAM] VRAM headroom   : %zu MB\n", vram_headroom / (1024*1024));
    fprintf(stderr, "[HostVRAM] system RAM pool  : %zu MB\n", ram_available / (1024*1024));
    fprintf(stderr, "[HostVRAM] virtual total    : %zu MB\n",
            (vram_physical + ram_available) / (1024*1024));
    fprintf(stderr, "[HostVRAM] cuMemHostRegister: %s\n",
            real_cuMemHostRegister ? "available" : "NOT FOUND");
    fprintf(stderr, "[HostVRAM] cuMemHostGetDPtr : %s\n",
            real_cuMemHostGetDevicePointer ? "available" : "NOT FOUND");
}

/* ── cudaMalloc hook ── */
cudaError_t cudaMalloc(void **devPtr, size_t size) {
    if (!real_cudaMalloc) resolve_symbols();
    if (!real_cudaMalloc) return 2;

    /* Check if this would eat into our VRAM headroom */
    if (needs_overflow(size)) {
        fprintf(stderr, "[HostVRAM] cudaMalloc %zu MB → overflow to host RAM\n",
                size / (1024*1024));

        if (real_cuMemHostRegister && real_cuMemHostGetDevicePointer) {
            if (alloc_host_registered(devPtr, size) == 0)
                return 0;
        }

        /* If host-register failed, still try real cudaMalloc as last resort */
        fprintf(stderr, "[HostVRAM] host-register failed, trying real cudaMalloc anyway\n");
    }

    cudaError_t err = real_cudaMalloc(devPtr, size);
    if (err == 0) {
        if (debug)
            fprintf(stderr, "[HostVRAM] cudaMalloc %zu MB → VRAM OK\n",
                    size / (1024*1024));
        return 0;
    }

    /* OOM — try host-registered as fallback */
    if (real_cuMemHostRegister && real_cuMemHostGetDevicePointer) {
        fprintf(stderr, "[HostVRAM] cudaMalloc %zu MB OOM → trying host-register\n",
                size / (1024*1024));
        if (alloc_host_registered(devPtr, size) == 0)
            return 0;
    }

    fprintf(stderr, "[HostVRAM] cudaMalloc %zu MB FAILED completely\n",
            size / (1024*1024));
    return err;
}

/* ── cudaFree hook ── */
cudaError_t cudaFree(void *devPtr) {
    if (!real_cudaFree) resolve_symbols();

    if (devPtr) {
        CUdeviceptr dptr = (CUdeviceptr)(uintptr_t)devPtr;
        ht_entry_t *e = ht_find(dptr);
        if (e && e->is_host) {
            void *host_ptr = e->host_ptr;
            size_t size = e->size;

            if (real_cuMemHostUnregister)
                real_cuMemHostUnregister(host_ptr);
            munmap(host_ptr, size);

            host_total -= size;
            memset(e, 0, sizeof(*e));

            if (debug)
                fprintf(stderr, "[HostVRAM] cudaFree %zu MB → host unregistered\n",
                        size / (1024*1024));
            return 0;
        }
    }

    return real_cudaFree ? real_cudaFree(devPtr) : 0;
}

/* ── cudaMemGetInfo hook ── */
cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    if (!real_cudaMemGetInfo) resolve_symbols();
    if (!real_cudaMemGetInfo) return 2;

    cudaError_t err = real_cudaMemGetInfo(free, total);
    if (err != 0) return err;

    size_t real_free = free ? *free : 0;
    size_t remaining_ram = (ram_available > host_total) ?
                           (ram_available - host_total) : 0;

    if (free)  *free  = real_free + remaining_ram;
    if (total) *total = (total ? *total : 0) + ram_available;

    if (debug)
        fprintf(stderr, "[HostVRAM] cudaMemGetInfo: real_free=%zuMB → "
                "virtual_free=%zuMB (host_used=%zuMB)\n",
                real_free / (1024*1024),
                (real_free + remaining_ram) / (1024*1024),
                host_total / (1024*1024));

    return 0;
}

/* ── cuMemGetInfo hook (driver API) ── */
CUresult cuMemGetInfo_v2(size_t *free, size_t *total) {
    if (!real_cuMemGetInfo) resolve_symbols();
    if (!real_cuMemGetInfo) return 2;

    CUresult err = real_cuMemGetInfo(free, total);
    if (err != 0) return err;

    size_t real_free = free ? *free : 0;
    size_t remaining_ram = (ram_available > host_total) ?
                           (ram_available - host_total) : 0;

    if (free)  *free  = real_free + remaining_ram;
    if (total) *total = (total ? *total : 0) + ram_available;

    if (debug)
        fprintf(stderr, "[HostVRAM] cuMemGetInfo: real_free=%zuMB → "
                "virtual_free=%zuMB\n",
                real_free / (1024*1024),
                (real_free + remaining_ram) / (1024*1024));

    return 0;
}

CUresult cuMemGetInfo(size_t *free, size_t *total)
    __attribute__((alias("cuMemGetInfo_v2")));

/* ── cuMemAlloc hook (driver API) ── */
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t size) {
    if (!real_cuMemAlloc) resolve_symbols();
    if (!real_cuMemAlloc) return 2;

    if (needs_overflow(size)) {
        fprintf(stderr, "[HostVRAM] cuMemAlloc %zu MB → overflow to host RAM\n",
                size / (1024*1024));
        if (real_cuMemHostRegister && real_cuMemHostGetDevicePointer) {
            if (alloc_host_registered((void**)dptr, size) == 0)
                return 0;
        }
    }

    CUresult err = real_cuMemAlloc(dptr, size);
    if (err == 0) return 0;

    /* OOM fallback */
    if (real_cuMemHostRegister && real_cuMemHostGetDevicePointer) {
        fprintf(stderr, "[HostVRAM] cuMemAlloc %zu MB OOM → trying host-register\n",
                size / (1024*1024));
        if (alloc_host_registered((void**)dptr, size) == 0)
            return 0;
    }

    return err;
}

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t size)
    __attribute__((alias("cuMemAlloc_v2")));

/* ── cuMemFree hook ── */
CUresult cuMemFree_v2(CUdeviceptr dptr) {
    if (dptr) {
        ht_entry_t *e = ht_find(dptr);
        if (e && e->is_host) {
            void *host_ptr = e->host_ptr;
            size_t size = e->size;

            if (real_cuMemHostUnregister)
                real_cuMemHostUnregister(host_ptr);
            munmap(host_ptr, size);

            host_total -= size;
            memset(e, 0, sizeof(*e));
            return 0;
        }
    }
    return real_cuMemFree ? real_cuMemFree(dptr) : 0;
}

CUresult cuMemFree(CUdeviceptr dptr)
    __attribute__((alias("cuMemFree_v2")));

/* ── Destructor ── */
__attribute__((destructor))
static void shim_fini(void) {
    fprintf(stderr, "[HostVRAM] shim unloaded (peak host-registered: %zu MB)\n",
            host_total / (1024*1024));
}
