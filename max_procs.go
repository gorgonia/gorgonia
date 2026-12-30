package gorgonia

import (
	"reflect"
	"runtime"

	"gorgonia.org/tensor"
)

// ParallelOp is an Op that can use several processors at the same time.
type ParallelOp interface {
	Op

	// WithMaxProcs returns a copy of the op that uses up to n processors, or GOMAXPROCS if n is not positive. The copy shares the state of
	// the op, if it keeps any for its derivative.
	//
	// The copy has the same type as the op. A type that embeds an op of this package therefore needs a method of its own to be limited.
	WithMaxProcs(n int) Op
}

// WithMaxProcs limits the number of processors that each op of the machine uses at the same time. The default is 0, which means
// GOMAXPROCS. Machines with different limits can run at the same time.
//
// It is for ops that run on the CPU and implement ParallelOp, like all of this package that use several processors. An implementation of
// BLAS that is not in Go, such as OpenBLAS, has its own threads and has to be limited in its own way. The limit replaces the one of a
// tensor.StdEng, if the engine of a value has one.
func WithMaxProcs(n int) VMOpt {
	n = max(0, n)
	return func(m VM) {
		switch v := m.(type) {
		case *lispMachine:
			v.maxProcs = n
		case *tapeMachine:
			v.maxProcs = n
		case *EagerMachine:
			v.maxProcs = n
		default:
			panic(nyi("WithMaxProcs", v))
		}
	}
}

// limitOp returns the op to run instead of op, to use up to n processors.
func limitOp(op Op, n int) Op {
	if n == 0 {
		return op
	}
	if p, ok := op.(ParallelOp); ok {
		// If op only has the method of an op that it embeds, the result is the embedded one, without the methods that op replaces
		if limited := p.WithMaxProcs(n); reflect.TypeOf(limited) == reflect.TypeOf(op) {
			return limited
		}
	}
	return op
}

// maxProcs is the number of processors that may be used at the same time, or 0 for GOMAXPROCS. Ops embed it to implement ParallelOp.
type maxProcs int

func newMaxProcs(n int) maxProcs { return maxProcs(max(0, n)) }

func (p maxProcs) procs() int {
	if n := runtime.GOMAXPROCS(0); p == 0 || n < int(p) {
		return n
	}
	return int(p)
}

// loops returns the limit for the loops of an op, which is 1 if the op belongs to a machine with WithSerialOps. BLAS doesn't have that one.
func (p maxProcs) loops(serial bool) maxProcs {
	if serial {
		return 1
	}
	return p
}

// inEach returns the limit for each of the parts of a loop that run at the same time, if they have loops themselves.
func (p maxProcs) inEach(parts int) maxProcs {
	if p == 0 {
		return 0 // the scheduler takes care of GOMAXPROCS
	}
	return max(1, p/max(1, min(p, maxProcs(parts))))
}

// runInParallel calls fn for each i in [from, to), possibly at the same time.
func (p maxProcs) runInParallel(from, to int, fn func(i int)) {
	p.parallelFor(to-from, 1, func(a, b int) {
		for i := a; i < b; i++ {
			fn(from + i)
		}
	})
}

func (p maxProcs) blas() BLAS {
	if p == 0 {
		return whichblas
	}
	return tensor.LimitBLAS(whichblas, int(p))
}

// limit returns t with an engine that has the limit, for functions of the tensor package. It shares the memory with t, which stays as it
// is because it may be in use somewhere else. Other engines than the standard ones are left alone.
func (p maxProcs) limit(t tensor.Tensor) tensor.Tensor {
	d, ok := t.(*tensor.Dense)
	if !ok || p == 0 {
		return t
	}
	e := d.Engine()
	switch v := e.(type) {
	case StandardEngine:
		v.StdEng = v.StdEng.WithMaxProcs(int(p))
		e = v
	case *StandardEngine:
		e = StandardEngine{v.StdEng.WithMaxProcs(int(p))}
	case tensor.StdEng:
		e = v.WithMaxProcs(int(p))
	case tensor.Float32Engine:
		v.StdEng = v.StdEng.WithMaxProcs(int(p))
		e = v
	case tensor.Float64Engine:
		v.StdEng = v.StdEng.WithMaxProcs(int(p))
		e = v
	default:
		return t
	}
	d = d.ShallowClone()
	tensor.WithEngine(e)(d)
	return d
}

// unlimit gives a result of the tensor package the engine of the input that it was made from, instead of the one from limit.
func (p maxProcs) unlimit(result, input tensor.Tensor) {
	if d, ok := result.(*tensor.Dense); ok && d != nil && p != 0 {
		tensor.WithEngine(input.Engine())(d)
	}
}
