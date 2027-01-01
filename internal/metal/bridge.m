//go:build darwin && metal

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdlib.h>
#include <string.h>
#include "bridge.h"

static id<MTLDevice> device;
static id<MTLLibrary> library;

@interface GorgoniaQueue : NSObject {
@public
	id<MTLCommandQueue> queue;
	NSMutableArray<id<MTLComputePipelineState>> *pipelines;
	NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *products;

	id<MTLCommandBuffer> commands; // not committed yet
	id<MTLComputeCommandEncoder> encoder;
	NSMutableArray<id<MTLCommandBuffer>> *committed;
}
@end

@implementation GorgoniaQueue
@end

static char *describe(NSError *err, const char *fallback) {
	return strdup(err ? err.localizedDescription.UTF8String : fallback);
}

char *metal_open(const char *source) {
	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		if (!device) return strdup("there is no Metal device");
		if (![device supportsFamily:MTLGPUFamilyApple7]) return strdup("an Apple GPU (M1 or later) is required");
		MTLCompileOptions *options = [MTLCompileOptions new];
#if defined(__MAC_15_0)
		if (@available(macOS 15, *)) {
			options.mathMode = MTLMathModeSafe; // keeps infinities and NaN
		} else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
			options.fastMathEnabled = NO;
#pragma clang diagnostic pop
		}
#else
		options.fastMathEnabled = NO;
#endif
		NSError *err = nil;
		library = [device newLibraryWithSource:@(source) options:options error:&err];
		if (!library) return describe(err, "cannot compile the shaders");
		return NULL;
	}
}

void *metal_queue_new(void) {
	@autoreleasepool {
		GorgoniaQueue *q = [GorgoniaQueue new];
		q->queue = [device newCommandQueue];
		if (!q->queue) return NULL;
		q->pipelines = [NSMutableArray new];
		q->products = [NSMutableDictionary new];
		q->committed = [NSMutableArray new];
		return (void *)CFBridgingRetain(q);
	}
}

void metal_queue_free(void *queue) { CFRelease(queue); }

static GorgoniaQueue *of(void *queue) { return (__bridge GorgoniaQueue *)queue; }

int metal_pipeline(void *queue, const char *name, const uint32_t *constants, int n) {
	@autoreleasepool {
		MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
		for (int i = 0; i < n; i++) [values setConstantValue:&constants[i] type:MTLDataTypeUInt atIndex:i];
		id<MTLFunction> fn = [library newFunctionWithName:@(name) constantValues:values error:nil];
		if (!fn) return -1;
		id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:nil];
		if (!p) return -1;
		GorgoniaQueue *q = of(queue);
		[q->pipelines addObject:p];
		return (int)q->pipelines.count - 1;
	}
}

void *metal_wrap(uintptr_t ptr, size_t size) {
	id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)ptr length:size options:MTLResourceStorageModeShared deallocator:nil];
	return b ? (void *)CFBridgingRetain(b) : NULL;
}

void metal_release(void *buf) { CFRelease(buf); }

static id<MTLBuffer> buffer(metal_ref r) { return (__bridge id<MTLBuffer>)r.buf; }

static void begin(GorgoniaQueue *q) {
	if (!q->commands) q->commands = [q->queue commandBuffer];
}

static void endEncoder(GorgoniaQueue *q) {
	[q->encoder endEncoding];
	q->encoder = nil;
}

void metal_dispatch(void *queue, int pipeline, const metal_ref *refs, int n, const void *params, size_t size, size_t x, size_t y, size_t z, size_t group) {
	@autoreleasepool {
		GorgoniaQueue *q = of(queue);
		begin(q);
		if (!q->encoder) q->encoder = [q->commands computeCommandEncoder]; // dispatches in it are executed in order
		id<MTLComputeCommandEncoder> encoder = q->encoder;
		id<MTLComputePipelineState> p = q->pipelines[pipeline];
		[encoder setComputePipelineState:p];
		for (int i = 0; i < n; i++) [encoder setBuffer:buffer(refs[i]) offset:refs[i].offset atIndex:i];
		[encoder setBytes:params length:size atIndex:n];
		if (group) {
			[encoder dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
			return;
		}
		size_t w = p.threadExecutionWidth, h = p.maxTotalThreadsPerThreadgroup / w;
		if (h > 8) h = 8;
		if (h > y) h = y;
		[encoder dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
	}
}

static MPSMatrix *matrix(metal_ref r, size_t rows, size_t cols) {
	MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:cols * 4 dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buffer(r) offset:r.offset descriptor:d];
}

static MPSMatrix *matrixBatched(metal_ref r, size_t rows, size_t cols, size_t batch) {
	size_t rowBytes = cols * 4;
	size_t matBytes = rows * rowBytes;
	MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols matrices:batch
		rowBytes:rowBytes matrixBytes:matBytes dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buffer(r) offset:r.offset descriptor:d];
}

void metal_gemm_batched(void *queue, size_t batch, int transA, int transB, size_t m, size_t n, size_t k, metal_ref a, metal_ref b, float beta, metal_ref c) {
	@autoreleasepool {
		NSString *key = [NSString stringWithFormat:@"%d %d %zu %zu %zu %g", transA, transB, m, n, k, beta];
		GorgoniaQueue *q = of(queue);
		MPSMatrixMultiplication *p = q->products[key];
		if (!p) {
			if (q->products.count >= 256) {
				[q->products removeAllObjects];
			}
			p = [[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:transA transposeRight:transB
				resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:beta];
			q->products[key] = p;
		}
		p.batchStart = 0;
		p.batchSize = batch;
		begin(q);
		endEncoder(q);
		if (batch == 1) {
			[p encodeToCommandBuffer:q->commands
				leftMatrix:(transA ? matrix(a, k, m) : matrix(a, m, k))
				rightMatrix:(transB ? matrix(b, n, k) : matrix(b, k, n))
				resultMatrix:matrix(c, m, n)];
		} else {
			[p encodeToCommandBuffer:q->commands
				leftMatrix:(transA ? matrixBatched(a, k, m, batch) : matrixBatched(a, m, k, batch))
				rightMatrix:(transB ? matrixBatched(b, n, k, batch) : matrixBatched(b, k, n, batch))
				resultMatrix:matrixBatched(c, m, n, batch)];
		}
	}
}

void metal_commit(void *queue) {
	@autoreleasepool {
		GorgoniaQueue *q = of(queue);
		if (!q->commands) return;
		endEncoder(q);
		[q->commands commit];
		[q->committed addObject:q->commands];
		q->commands = nil;
	}
}

char *metal_wait(void *queue) {
	@autoreleasepool {
		metal_commit(queue);
		NSMutableArray<id<MTLCommandBuffer>> *committed = of(queue)->committed;
		[committed.lastObject waitUntilCompleted];
		char *msg = NULL;
		for (id<MTLCommandBuffer> c in committed) {
			if (c.status == MTLCommandBufferStatusError && !msg) msg = describe(c.error, "a command buffer failed");
		}
		[committed removeAllObjects];
		return msg;
	}
}

void metal_clear_cache(void *queue) {
	@autoreleasepool {
		[of(queue)->products removeAllObjects];
	}
}
