#include <stddef.h>
#include <stdint.h>

typedef struct {
	void *buf;
	size_t offset;
} metal_ref;

// All functions that return a char* return NULL, or an error that the caller has to free.

// Has to be called once, before the others.
char *metal_open(const char *source);
// Makes the memory accessible for the GPU, until metal_release.
void *metal_wrap(uintptr_t ptr, size_t size);
void metal_release(void *buf);

// A queue must not be used by several threads at the same time, but different queues can.
void *metal_queue_new(void);
void metal_queue_free(void *queue);
// Returns -1 if there is no such kernel. The constants are those with [[function_constant(i)]].
int metal_pipeline(void *queue, const char *name, const uint32_t *constants, int n);
// Runs a kernel for each point of the grid. If group is not 0, the grid is one of thread groups of that size instead.
void metal_dispatch(void *queue, int pipeline, const metal_ref *refs, int n, const void *params, size_t size, size_t x, size_t y, size_t z, size_t group);
// c = op(a)·op(b) + beta·c for batch independent matrices
void metal_gemm_batched(void *queue, size_t batch, int transA, int transB, size_t m, size_t n, size_t k, metal_ref a, metal_ref b, float beta, metal_ref c);
void metal_commit(void *queue);
char *metal_wait(void *queue);
// Releases cached MPS objects (e.g. matrix multiplication kernels) on the queue.
void metal_clear_cache(void *queue);
