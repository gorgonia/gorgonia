#include <stddef.h>
#include <stdint.h>

typedef struct {
	void *buf;
	size_t offset;
} metal_ref;

// All functions that return a char* return NULL, or an error that the caller has to free.
char *metal_open(const char *source);
// Returns -1 if there is no such kernel. The constants are those with [[function_constant(i)]].
int metal_pipeline(const char *name, const uint32_t *constants, int n);
void *metal_wrap(uintptr_t ptr, size_t size);
// Runs a kernel for each point of the grid. If group is not 0, the grid is one of thread groups of that size instead.
void metal_dispatch(int pipeline, const metal_ref *refs, int n, const void *params, size_t size, size_t x, size_t y, size_t z, size_t group);
// c = op(a)·op(b) + beta·c
void metal_gemm(int transA, int transB, size_t m, size_t n, size_t k, metal_ref a, metal_ref b, float beta, metal_ref c);
void metal_commit(void);
char *metal_wait(void);
