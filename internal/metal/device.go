//go:build darwin && metal

package metal

/*
#cgo CFLAGS: -fobjc-arc -O2
#cgo LDFLAGS: -framework Foundation -framework Metal -framework MetalPerformanceShaders
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math/bits"
	"reflect"
	"runtime"
	"sync"
	"time"
	"unsafe"
	"weak"
)

//go:embed kernels.metal
var source string

const (
	pageSize = 16 << 10
	// how many operations are sent to the GPU at once. It can start with them while the next ones are being prepared
	batchSize = 32
	// how many bytes have to be handed out before it's worth collecting garbage
	minGarbage = 128 << 20
	maxGarbage = 256 << 20
)

// Device is a queue of operations for the GPU, which are executed in order. Its methods must not be called by several goroutines at the
// same time. Different Devices are independent of each other: they can be used at the same time, and don't share memory.
//
// Buffers are ordinary memory of Go that the GPU has access to. Anything that points into them keeps them alive. When nothing does,
// a finalizer makes them available for the next Alloc. This relies on Go's garbage collector not moving memory.
type Device struct {
	q         *queue
	pipelines map[pipelineKey]C.int
	queued    int    // operations that were not sent to the GPU yet
	seq, done uint64 // number of the current batch, and of the last one that is known to be finished
	err       error  // the first one

	mu      sync.Mutex
	closed  bool
	free    map[int][]*buffer
	buffers map[uintptr]*buffer // by address of the first element. That is not a reference

	handedOut int // bytes since the last garbage collection

	Syncs, Allocated int // statistics
}

var (
	// ErrUnavailable is returned by Open when there is no compatible Apple GPU (M1 or later).
	ErrUnavailable = errors.New("metal: GPU unavailable")
	errClosed      = errors.New("metal: device is closed")
)

// Constants are values that a kernel is compiled for.
type Constants [6]uint32

type pipelineKey struct {
	kernel    string
	constants Constants
}

type buffer struct {
	start uintptr // page-aligned
	size  int
	mtl   unsafe.Pointer
	used  uint64         // the last batch that uses it
	mem   unsafe.Pointer // of the allocation. Only set while it's free, so that it's not garbage collected
}

// queue is the part of a Device that has to live until the GPU doesn't access its buffers anymore.
type queue struct {
	mu  sync.Mutex // only needed because of finalizers
	ptr unsafe.Pointer
}

// wait returns after everything that was queued is finished.
func (q *queue) wait() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.ptr == nil {
		return nil
	}
	return goError(C.metal_wait(q.ptr))
}

func (q *queue) clearCache() {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.ptr == nil {
		return
	}
	C.metal_clear_cache(q.ptr)
}

func (q *queue) close() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.ptr == nil {
		return nil
	}
	err := goError(C.metal_wait(q.ptr))
	C.metal_queue_free(q.ptr)
	q.ptr = nil
	runtime.SetFinalizer(q, nil)
	return err
}

var open = sync.OnceValue(func() error {
	src := C.CString(source)
	defer C.free(unsafe.Pointer(src))
	msg := C.metal_open(src)
	if msg == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(msg))
	s := C.GoString(msg)
	if s == "there is no Metal device" || s == "an Apple GPU (M1 or later) is required" {
		return fmt.Errorf("%w: %s", ErrUnavailable, s)
	}
	return errors.New("metal: " + s)
})

// Open returns a new Device.
func Open() (*Device, error) {
	if err := open(); err != nil {
		return nil, err
	}
	q := &queue{ptr: C.metal_queue_new()}
	if q.ptr == nil {
		return nil, errors.New("metal: cannot make a queue")
	}
	runtime.SetFinalizer(q, func(q *queue) {
		if q.ptr != nil {
			C.metal_queue_free(q.ptr)
		}
	})
	return &Device{
		q:         q,
		pipelines: make(map[pipelineKey]C.int), seq: 1,
		free: make(map[int][]*buffer), buffers: make(map[uintptr]*buffer),
	}, nil
}

func goError(msg *C.char) error {
	if msg == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(msg))
	return errors.New("metal: " + C.GoString(msg))
}

// sizeClass rounds up, so that buffers can be reused for slightly different sizes.
func sizeClass(size int) int {
	step := pageSize
	if s := 1 << bits.Len(uint(size)) / 16; s > step {
		step = s
	}
	return (size + step - 1) / step * step
}

// Alloc returns n elements with arbitrary values, for the GPU to write to. If cpu is true, the CPU can write to them right away.
func (d *Device) Alloc(n int, cpu bool) ([]float32, error) {
	d.mu.Lock()
	closed := d.closed
	d.mu.Unlock()
	if closed {
		return nil, errClosed
	}

	size := sizeClass(maxInt(4*n, 1))
	a := d.reuse(size, n, cpu)
	gcThreshold := minInt(maxInt(minGarbage, d.Allocated/4), maxGarbage)
	if a == nil && d.handedOut > gcThreshold {
		// Only the garbage collector knows which buffers aren't used anymore, and it doesn't know that they're worth looking for
		runtime.GC()
		d.handedOut = 0
		for i := 0; i < 40 && a == nil; i++ {
			runtime.Gosched()
			if i >= 8 {
				time.Sleep(50 * time.Microsecond) // let finalizers run concurrently
			}
			a = d.reuse(size, n, cpu)
		}
	}
	d.handedOut += size
	if a != nil {
		return a, nil
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return nil, errClosed
	}
	mem := reflect.New(reflect.ArrayOf(size+pageSize, reflect.TypeOf(byte(0)))).UnsafePointer()
	start := (uintptr(mem) + pageSize - 1) &^ (pageSize - 1)
	b := &buffer{start: start, size: size, mtl: C.metal_wrap(C.uintptr_t(start), C.size_t(size))}
	if b.mtl == nil {
		return nil, fmt.Errorf("metal: cannot make a buffer of %d bytes", size)
	}
	d.buffers[start] = b
	d.Allocated += size
	runtime.SetFinalizer((*byte)(mem), finalizer(weak.Make(d), d.q, start, b.mtl))
	return b.handOut(mem, n), nil
}

// finalizer returns what is called when nothing refers to the memory of a buffer anymore. It must not refer to the Device or the memory
// itself, because these would never be garbage collected then.
func finalizer(device weak.Pointer[Device], q *queue, start uintptr, mtl unsafe.Pointer) func(*byte) {
	var fn func(*byte)
	fn = func(mem *byte) {
		if d := device.Value(); d != nil {
			d.mu.Lock()
			if b := d.buffers[start]; b != nil && !d.closed {
				d.release(b, unsafe.Pointer(mem))
				runtime.SetFinalizer(mem, fn) // for the next time
				d.mu.Unlock()
				return
			}
			d.mu.Unlock()
		}
		q.wait() // the GPU may still be using the memory. Nobody is interested in errors anymore
		C.metal_release(mtl)
		runtime.KeepAlive(mem)
	}
	return fn
}

// reuse returns memory of a free buffer, or nil if there is none.
// It prefers an exact size-class match and otherwise picks the smallest
// available buffer up to 2x the requested size so multi-shape workloads share
// the same pool without re-allocating.
func (d *Device) reuse(size, n int, cpu bool) []float32 {
	d.mu.Lock()
	defer d.mu.Unlock()
	if free := d.free[size]; len(free) > 0 {
		for i := len(free) - 1; i >= 0; i-- {
			b := free[i]
			if cpu && b.used > d.done {
				continue // the GPU may still be reading it
			}
			d.free[size] = append(free[:i], free[i+1:]...)
			return b.handOut(b.mem, n)
		}
	}
	maxSize := size * 2
	bestSize := 0
	bestIdx := -1
	for sz, free := range d.free {
		if sz <= size || sz > maxSize || len(free) == 0 {
			continue
		}
		if bestSize != 0 && sz >= bestSize {
			continue
		}
		for i := len(free) - 1; i >= 0; i-- {
			if cpu && free[i].used > d.done {
				continue
			}
			bestSize = sz
			bestIdx = i
			break
		}
	}
	if bestIdx >= 0 {
		free := d.free[bestSize]
		b := free[bestIdx]
		d.free[bestSize] = append(free[:bestIdx], free[bestIdx+1:]...)
		return b.handOut(b.mem, n)
	}
	return nil
}

// handOut returns the first n elements. After that, only the finalizer knows when the memory is free again.
func (b *buffer) handOut(mem unsafe.Pointer, n int) []float32 {
	b.mem = nil
	return unsafe.Slice((*float32)(unsafe.Add(mem, b.start-uintptr(mem))), n)
}

func (d *Device) release(b *buffer, mem unsafe.Pointer) {
	b.mem = mem
	d.free[b.size] = append(d.free[b.size], b)
}

// Free makes a buffer from Alloc available again, without waiting for the garbage collector. Nothing may use it anymore,
// except for operations that are already queued.
func (d *Device) Free(a []float32) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return
	}
	p := unsafe.Pointer(unsafe.SliceData(a))
	if b := d.buffers[uintptr(p)]; b != nil && b.mem == nil {
		d.release(b, p) // a pointer to the inside is enough to keep it alive
	}
}

// Has returns whether a is in the memory of a buffer.
func (d *Device) Has(a []float32) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.find(a) != nil
}

func (d *Device) find(a []float32) *buffer {
	at := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	if b := d.buffers[at]; b != nil {
		return b
	}
	for start, b := range d.buffers {
		if at >= start && at < start+uintptr(b.size) {
			return b
		}
	}
	return nil
}

func (d *Device) ref(a []float32) C.metal_ref {
	b := d.find(a)
	if b == nil {
		panic("metal: the memory is not that of a buffer")
	}
	b.used = d.seq
	return C.metal_ref{buf: b.mtl, offset: C.size_t(uintptr(unsafe.Pointer(unsafe.SliceData(a))) - b.start)}
}

// Params are the numbers that are passed to a kernel.
type Params struct {
	U [20]uint32
	F [12]float32
}

// Run queues a kernel, which is executed for each point of the grid.
func (d *Device) Run(kernel string, p Params, x, y, z int, bufs ...[]float32) {
	d.run(pipelineKey{kernel: kernel}, p, x, y, z, 0, bufs)
}

// RunFor queues a kernel that is compiled for the constants, for each of n points.
func (d *Device) RunFor(kernel string, c Constants, p Params, n int, bufs ...[]float32) {
	d.run(pipelineKey{kernel, c}, p, n, 1, 1, 0, bufs)
}

// RunRows queues a kernel, which is executed by a SIMD group of 32 threads for each of the n rows.
func (d *Device) RunRows(kernel string, p Params, n int, bufs ...[]float32) {
	d.run(pipelineKey{kernel: kernel}, p, n, 1, 1, 32, bufs)
}

func (d *Device) run(kernel pipelineKey, p Params, x, y, z, group int, bufs [][]float32) {
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		if d.err == nil {
			d.err = errClosed
		}
		return
	}
	var refs [8]C.metal_ref
	if len(bufs) > len(refs) {
		d.mu.Unlock()
		if d.err == nil {
			d.err = fmt.Errorf("metal: kernel %s requires %d buffers (max %d)", kernel.kernel, len(bufs), len(refs))
		}
		return
	}
	for i, b := range bufs {
		refs[i] = d.ref(b)
	}
	d.mu.Unlock()

	d.q.mu.Lock()
	defer d.q.mu.Unlock()
	if d.q.ptr == nil {
		if d.err == nil {
			d.err = errClosed
		}
		return
	}
	id, ok := d.pipelines[kernel]
	if !ok {
		name := C.CString(kernel.kernel)
		id = C.metal_pipeline(d.q.ptr, name, (*C.uint32_t)(&kernel.constants[0]), C.int(len(kernel.constants)))
		C.free(unsafe.Pointer(name))
		if id < 0 {
			if d.err == nil {
				d.err = errors.New("metal: cannot make a pipeline for " + kernel.kernel)
			}
			return
		}
		d.pipelines[kernel] = id
	}
	C.metal_dispatch(d.q.ptr, id, &refs[0], C.int(len(bufs)), unsafe.Pointer(&p), C.size_t(unsafe.Sizeof(p)), C.size_t(x), C.size_t(y), C.size_t(z), C.size_t(group))
	d.countLocked()
}

// Gemm queues c = a·b + beta·c, where a is m×k and b is k×n after they have been transposed.
func (d *Device) Gemm(transA, transB bool, m, n, k int, a, b []float32, beta float32, c []float32) {
	d.GemmBatched(1, transA, transB, m, n, k, a, b, beta, c)
}

// GemmBatched queues batch independent matrix multiplications c[i] = a[i]·b[i] + beta·c[i]
// in a single MPSMatrixMultiplication dispatch.
func (d *Device) GemmBatched(batch int, transA, transB bool, m, n, k int, a, b []float32, beta float32, c []float32) {
	if batch <= 0 || m <= 0 || n <= 0 || k <= 0 ||
		len(a) < batch*m*k || len(b) < batch*k*n || len(c) < batch*m*n {
		if d.err == nil {
			d.err = fmt.Errorf("metal: GemmBatched invalid dimensions batch=%d m=%d n=%d k=%d (lens %d,%d,%d)", batch, m, n, k, len(a), len(b), len(c))
		}
		return
	}
	toInt := func(b bool) C.int {
		if b {
			return 1
		}
		return 0
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		if d.err == nil {
			d.err = errClosed
		}
		return
	}
	ra, rb, rc := d.ref(a), d.ref(b), d.ref(c)
	d.mu.Unlock()

	d.q.mu.Lock()
	defer d.q.mu.Unlock()
	if d.q.ptr == nil {
		if d.err == nil {
			d.err = errClosed
		}
		return
	}
	C.metal_gemm_batched(d.q.ptr, C.size_t(batch), toInt(transA), toInt(transB), C.size_t(m), C.size_t(n), C.size_t(k), ra, rb, C.float(beta), rc)
	d.countLocked()
}

func (d *Device) countLocked() {
	if d.queued++; d.queued%batchSize == 0 {
		C.metal_commit(d.q.ptr)
	}
}

// Err returns any error already recorded by the device without waiting for queued work.
func (d *Device) Err() error {
	if d.err != nil {
		return d.err
	}
	d.mu.Lock()
	closed := d.closed
	d.mu.Unlock()
	if closed {
		return errClosed
	}
	return nil
}

// Sync waits until everything that was queued is finished. After an error, the values are undefined, and it's returned by all later calls.
func (d *Device) Sync() error {
	if d.queued > 0 {
		err := d.q.wait()
		if d.err == nil {
			d.err = err
		}
		d.mu.Lock()
		d.done = d.seq
		d.seq++
		d.mu.Unlock()
		d.queued = 0
		d.Syncs++
	}
	return d.err
}

// Reset waits for queued work to finish, clears any latched device error, and releases pooled buffers and cached MPS kernels.
// Buffers still referenced by callers remain valid.
func (d *Device) Reset() error {
	err := d.Sync()
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return err
	}
	for size, list := range d.free {
		for _, b := range list {
			b.mem = nil
			delete(d.buffers, b.start)
			d.Allocated -= b.size
		}
		delete(d.free, size)
	}
	d.mu.Unlock()
	d.err = nil
	d.q.clearCache()
	return err
}

// Close waits for queued work to finish, frees the command queue, pipelines, and cached MPS kernels,
// and releases pooled buffers. Buffers still referenced by callers remain valid until garbage collected.
func (d *Device) Close() error {
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return d.err
	}
	d.closed = true
	for size, list := range d.free {
		for _, b := range list {
			b.mem = nil
		}
		delete(d.free, size)
	}
	clear(d.buffers)
	d.Allocated = 0
	d.mu.Unlock()

	if err := d.q.close(); d.err == nil {
		d.err = err
	}
	d.queued = 0
	clear(d.pipelines)
	return d.err
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
