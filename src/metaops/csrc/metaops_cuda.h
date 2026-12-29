/* metaops_cuda.h: C-level LD_PRELOAD CUDA Driver/Runtime/cuBLAS/NCCL/cuFile interposer API */

#ifndef METAOPS_CUDA_H
#define METAOPS_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define METAOPS_KERNEL_HOOK_ABI_VERSION 1u

typedef struct MetaOpsKernelLaunchContext {
    uint32_t abi_version;
    const char *kernel_name;
    const void *func;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t block_x;
    uint32_t block_y;
    uint32_t block_z;
    size_t shared_mem_bytes;
    void **args;
    void *stream;
    int (*is_backed_ptr)(const void *ptr, size_t bytes);
} MetaOpsKernelLaunchContext;

typedef void (*metaops_kernel_launch_hook_fn)(const MetaOpsKernelLaunchContext *ctx);

typedef struct MetaOpsCudaStats {
    uint64_t kernel_launches;
    uint64_t cublas_gemms;
    uint64_t nccl_collectives;
    uint64_t cufile_reads;
    uint64_t cufile_writes;

    uint64_t virtual_alloc_calls;
    uint64_t virtual_alloc_bytes;
    uint64_t virtual_live_bytes;
    uint64_t virtual_peak_bytes;
    uint64_t small_backed_bytes;

    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t d2d_bytes;
    uint64_t cufile_read_bytes;
    uint64_t cufile_write_bytes;

    double sim_gemm_us;
    double sim_kernel_us;
    double sim_nccl_us;
    double sim_cufile_us;
    double sim_total_us;
} MetaOpsCudaStats;

void metaops_cuda_get_stats(MetaOpsCudaStats *out);
void metaops_cuda_reset_stats(void);
double metaops_cuda_get_sim_us(void);
void metaops_cuda_set_kernel_launch_hook(metaops_kernel_launch_hook_fn fn);

#ifdef __cplusplus
}
#endif

#endif /* METAOPS_CUDA_H */
