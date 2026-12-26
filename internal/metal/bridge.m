//go:build darwin && metal

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdlib.h>
#include <string.h>
#include "bridge.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> library;
static NSMutableArray<id<MTLComputePipelineState>> *pipelines;
static NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *products;

static id<MTLCommandBuffer> commands; // not committed yet
static id<MTLComputeCommandEncoder> encoder;
static NSMutableArray<id<MTLCommandBuffer>> *committed;

static char *describe(NSError *err, const char *fallback) {
	return strdup(err ? err.localizedDescription.UTF8String : fallback);
}

char *metal_open(const char *source) {
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		if (!device) return strdup("there is no Metal device");
		if (![device supportsFamily:MTLGPUFamilyApple7]) return strdup("an Apple GPU (M1 or later) is required");
		MTLCompileOptions *options = [MTLCompileOptions new];
		options.mathMode = MTLMathModeSafe; // keeps infinities and NaN
		NSError *err = nil;
		library = [device newLibraryWithSource:@(source) options:options error:&err];
		if (!library) return describe(err, "cannot compile the shaders");
		queue = [device newCommandQueue];
		pipelines = [NSMutableArray new];
		products = [NSMutableDictionary new];
		committed = [NSMutableArray new];
		return NULL;
	}
}

int metal_pipeline(const char *name, const uint32_t *constants, int n) {
	@autoreleasepool {
		MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
		for (int i = 0; i < n; i++) [values setConstantValue:&constants[i] type:MTLDataTypeUInt atIndex:i];
		id<MTLFunction> fn = [library newFunctionWithName:@(name) constantValues:values error:nil];
		if (!fn) return -1;
		id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:nil];
		if (!p) return -1;
		[pipelines addObject:p];
		return (int)pipelines.count - 1;
	}
}

void *metal_wrap(uintptr_t ptr, size_t size) {
	id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)ptr length:size options:MTLResourceStorageModeShared deallocator:nil];
	return (void *)CFBridgingRetain(b);
}

static id<MTLBuffer> buffer(metal_ref r) { return (__bridge id<MTLBuffer>)r.buf; }

static void begin(void) {
	if (!commands) commands = [queue commandBuffer];
}

static void endEncoder(void) {
	[encoder endEncoding];
	encoder = nil;
}

void metal_dispatch(int pipeline, const metal_ref *refs, int n, const void *params, size_t size, size_t x, size_t y, size_t z, size_t group) {
	@autoreleasepool {
		begin();
		if (!encoder) encoder = [commands computeCommandEncoder]; // dispatches in it are executed in order
		id<MTLComputePipelineState> p = pipelines[pipeline];
		[encoder setComputePipelineState:p];
		for (int i = 0; i < n; i++) [encoder setBuffer:buffer(refs[i]) offset:refs[i].offset atIndex:i];
		[encoder setBytes:params length:size atIndex:n];
		if (group) {
			[encoder dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
			return;
		}
		size_t w = p.threadExecutionWidth, h = p.maxTotalThreadsPerThreadgroup / w;
		if (h > 8) h = 8;
		[encoder dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
	}
}

static MPSMatrix *matrix(metal_ref r, size_t rows, size_t cols) {
	MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:cols * 4 dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buffer(r) offset:r.offset descriptor:d];
}

void metal_gemm(int transA, int transB, size_t m, size_t n, size_t k, metal_ref a, metal_ref b, float beta, metal_ref c) {
	@autoreleasepool {
		NSString *key = [NSString stringWithFormat:@"%d %d %zu %zu %zu %g", transA, transB, m, n, k, beta];
		MPSMatrixMultiplication *p = products[key];
		if (!p) {
			p = [[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:transA transposeRight:transB
				resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:beta];
			products[key] = p;
		}
		begin();
		endEncoder();
		[p encodeToCommandBuffer:commands
			leftMatrix:(transA ? matrix(a, k, m) : matrix(a, m, k))
			rightMatrix:(transB ? matrix(b, n, k) : matrix(b, k, n))
			resultMatrix:matrix(c, m, n)];
	}
}

void metal_commit(void) {
	@autoreleasepool {
		if (!commands) return;
		endEncoder();
		[commands commit];
		[committed addObject:commands];
		commands = nil;
	}
}

char *metal_wait(void) {
	@autoreleasepool {
		metal_commit();
		[committed.lastObject waitUntilCompleted];
		char *msg = NULL;
		for (id<MTLCommandBuffer> c in committed) {
			if (c.status == MTLCommandBufferStatusError && !msg) msg = describe(c.error, "a command buffer failed");
		}
		[committed removeAllObjects];
		return msg;
	}
}
