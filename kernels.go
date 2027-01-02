package gorgonia

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/pkg/errors"
	"gonum.org/v1/gonum/blas"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
	"gorgonia.org/vecf32"
	"gorgonia.org/vecf64"
)

// This file has what the ops that are implemented as loops over slices (convolution, normalization, activations...) have in common.

// float is the constraint of the element types that these ops support.
type float interface{ float32 | float64 }

// ownsResult is implemented by ops of which UsePreallocDo writes all elements of the preallocated value, and of which the result never
// shares memory with an input. It allows EagerMachine and TapeMachine (WithMemoryReuse) to reuse memory.
type ownsResult interface {
	UsePreallocDoer
	ownsResult()
}

// serialFor executes fn sequentially over [0, n) on the caller's goroutine.
func serialFor(n, _ int, fn func(from, to int)) {
	if n > 0 {
		fn(0, n)
	}
}

// opPar selects either serialFor or parallelFor for an op.
func opPar(serial bool) func(n, grain int, fn func(from, to int)) {
	if serial {
		return serialFor
	}
	return parallelFor
}

// isSerialNode reports whether x belongs to an EagerMachine configured with WithSerialOps.
func isSerialNode(x *Node) bool {
	return x != nil && x.g != nil && x.g.eager != nil && x.g.eager.serialOps
}

// parallelFor calls fn with consecutive ranges that make up [0, n), possibly at the same time. Ranges have at least grain elements, except for the last one.
// n and grain should be chosen such that a range takes much longer than starting a goroutine does.
func parallelFor(n, grain int, fn func(from, to int)) {
	if n <= 0 {
		return
	}
	if grain < 1 {
		grain = 1
	}
	procs := runtime.GOMAXPROCS(0)
	if procs == 1 || n <= grain {
		fn(0, n)
		return
	}
	// More ranges than processors, as processors may be of different speeds
	size := (n + 4*procs - 1) / (4 * procs)
	if size < grain {
		size = grain
	}
	workers := (n + size - 1) / size
	if workers > procs {
		workers = procs
	}
	if getParPool().run(workers, n, size, fn) {
		return
	}

	var next int64
	work := func() {
		for {
			to := int(atomic.AddInt64(&next, int64(size)))
			from := to - size
			if from >= n {
				return
			}
			if to > n {
				to = n
			}
			fn(from, to)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for i := 1; i < workers; i++ {
		go func() {
			defer wg.Done()
			work()
		}()
	}
	work()
	wg.Wait()
}

// grainOf returns how many items make a range worth running in parallel, given the approximate number of simple operations per item.
func grainOf(opsPerItem int) int { return 1 + 16384/(opsPerItem+1) }

// rowMajor returns the value as a tensor of which the elements are contiguous and in row-major order. It's only copied if that's not already so.
func rowMajor(v Value) (*tensor.Dense, error) {
	t, ok := v.(*tensor.Dense)
	if !ok {
		return nil, errors.Errorf("Expected a *tensor.Dense. Got %T instead", v)
	}
	if o := t.DataOrder(); o.IsRowMajor() && o.IsContiguous() && !t.RequiresIterator() {
		return t, nil
	}
	retVal := tensor.New(tensor.Of(t.Dtype()), tensor.WithShape(t.Shape().Clone()...))
	if err := tensor.Copy(retVal, t); err != nil {
		return nil, errors.Wrap(err, "Failed to copy to row-major order")
	}
	return retVal, nil
}

func rowMajors(vs ...Value) ([]*tensor.Dense, error) {
	retVal := make([]*tensor.Dense, len(vs))
	for i, v := range vs {
		t, err := rowMajor(v)
		if err != nil {
			return nil, errors.Wrapf(err, "Input %d", i)
		}
		if i > 0 && t.Dtype() != retVal[0].Dtype() {
			return nil, errors.Errorf("Expected all inputs to be of type %v. Input %d is of type %v", retVal[0].Dtype(), i, t.Dtype())
		}
		retVal[i] = t
	}
	return retVal, nil
}

// elemsOf returns the elements of t, which has to be of the right type.
func elemsOf[T float](t *tensor.Dense) []T {
	var retVal any
	switch any(T(0)).(type) {
	case float32:
		retVal = t.Float32s()
	default:
		retVal = t.Float64s()
	}
	return retVal.([]T)
}

// doKernel implements UsePreallocDo: it checks the types and layouts, and calls the function for the type of the inputs.
func doKernel(op Op, prealloc Value, inputs []Value, f32 func(out []float32, in []*tensor.Dense), f64 func(out []float64, in []*tensor.Dense)) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	if _, ok := inputs[0].(Scalar); ok {
		return doScalars(op, inputs, f32, f64)
	}
	in, err := rowMajors(inputs...)
	if err != nil {
		return nil, errors.Wrapf(err, "Cannot perform %v", op)
	}
	ds := make([]DimSizer, len(in))
	for i := range in {
		ds[i] = in[i].Shape()
	}
	shape, err := op.InferShape(ds...)
	if err != nil {
		return nil, err
	}
	dt := in[0].Dtype()
	out, ok := prealloc.(*tensor.Dense)
	if !ok || out.Dtype() != dt || !out.Shape().Eq(shape) || out.RequiresIterator() || !out.DataOrder().IsRowMajor() {
		return nil, errors.Errorf("Cannot write the result of %v, which is a %v of shape %v, to the given value", op, dt, shape)
	}
	switch dt {
	case tensor.Float32:
		f32(out.Float32s(), in)
	case tensor.Float64:
		f64(out.Float64s(), in)
	default:
		return nil, errors.Errorf(nyiFail, op, dt)
	}
	return out, nil
}

// doScalars is doKernel for ops that work on each element, if the inputs are scalars.
func doScalars(op Op, inputs []Value, f32 func(out []float32, in []*tensor.Dense), f64 func(out []float64, in []*tensor.Dense)) (Value, error) {
	in, ds := make([]*tensor.Dense, len(inputs)), make([]DimSizer, len(inputs))
	for i, v := range inputs {
		ds[i] = tensor.ScalarShape()
		if _, ok := v.(Scalar); !ok || v.Dtype() != inputs[0].Dtype() {
			return nil, errors.Errorf("Cannot perform %v: Expected a %v scalar as input %d. Got %v of type %T", op, inputs[0].Dtype(), i, v, v)
		}
		in[i] = tensor.New(tensor.FromScalar(v.Data()))
	}
	if shape, err := op.InferShape(ds...); err != nil {
		return nil, err
	} else if !shape.IsScalar() {
		return nil, errors.Errorf("Cannot perform %v on scalars", op)
	}
	switch dt := inputs[0].Dtype(); dt {
	case tensor.Float32:
		var out [1]float32
		f32(out[:], in)
		return NewF32(out[0]), nil
	case tensor.Float64:
		var out [1]float64
		f64(out[:], in)
		return NewF64(out[0]), nil
	default:
		return nil, errors.Errorf(nyiFail, op, dt)
	}
}

// doAlloc implements Do in terms of UsePreallocDo.
func doAlloc(op interface {
	Op
	UsePreallocDoer
}, inputs []Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	ds := make([]DimSizer, len(inputs))
	for i, in := range inputs {
		ds[i] = in.Shape()
	}
	shape, err := op.InferShape(ds...)
	if err != nil {
		return nil, err
	}
	if _, ok := inputs[0].(Scalar); ok {
		return op.UsePreallocDo(nil, inputs...) // which returns one too
	}
	return op.UsePreallocDo(tensor.New(tensor.Of(inputs[0].Dtype()), tensor.WithShape(shape...)), inputs...)
}

// shapesOf checks and converts the inputs of InferShape.
func shapesOf(op Op, inputs []DimSizer) ([]tensor.Shape, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	return DimSizersToShapes(inputs)
}

// gemm computes c = αab + βc with the BLAS that is in use. The matrices are contiguous: a is m×k (after transposition), b is k×n and c is m×n.
func gemm[T float](transA, transB bool, m, n, k int, alpha T, a, b []T, beta T, c []T) {
	gemmStrided(transA, transB, m, n, k, alpha, a, b, beta, c, n)
}

// gemmStrided is like gemm, with explicit row stride ldc (>= n) for c.
func gemmStrided[T float](transA, transB bool, m, n, k int, alpha T, a, b []T, beta T, c []T, ldc int) {
	lda, ldb := k, n
	if transA {
		lda = m
	}
	if transB {
		ldb = k
	}
	gemmStridedAll(transA, transB, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

// gemmStridedAll computes c = alpha·op(a)·op(b) + beta·c with explicit row strides lda, ldb, ldc.
func gemmStridedAll[T float](transA, transB bool, m, n, k int, alpha T, a []T, lda int, b []T, ldb int, beta T, c []T, ldc int) {
	if m == 0 || n == 0 {
		return
	}
	tA, tB := blas.NoTrans, blas.NoTrans
	if transA {
		tA = blas.Trans
	}
	if transB {
		tB = blas.Trans
	}
	switch c := any(c).(type) {
	case []float32:
		whichblas.Sgemm(tA, tB, m, n, k, float32(alpha), any(a).([]float32), lda, any(b).([]float32), ldb, float32(beta), c, ldc)
	case []float64:
		whichblas.Dgemm(tA, tB, m, n, k, float64(alpha), any(a).([]float64), lda, any(b).([]float64), ldb, float64(beta), c, ldc)
	}
}

// addTo performs dst += src.
func addTo[T float](dst, src []T) {
	switch dst := any(dst).(type) {
	case []float32:
		vecf32.Add(dst, any(src).([]float32))
	case []float64:
		vecf64.Add(dst, any(src).([]float64))
	}
}

// axpy performs dst += a·x.
func axpy[T float](a T, x, dst []T) {
	switch dst := any(dst).(type) {
	case []float32:
		vecf32.IncrScale(any(x).([]float32), float32(a), dst)
	case []float64:
		vecf64.IncrScale(any(x).([]float64), float64(a), dst)
	}
}

// dot returns the inner product of a and b.
func dot[T float](a, b []T) T {
	b = b[:len(a)]
	if a, ok := any(a).([]float32); ok {
		return T(simd.Dot(a, any(b).([]float32)))
	}
	var s0, s1, s2, s3 T
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}

// sumOf returns the sum of the elements of a.
func sumOf[T float](a []T) T {
	if a, ok := any(a).([]float32); ok {
		return T(vecf32.Sum(a))
	}
	return T(vecf64.Sum(any(a).([]float64)))
}
