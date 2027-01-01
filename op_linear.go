package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// Linear multiplies the last axis of x, which can have any number of dimensions, with a matrix, and adds a bias: y = x·wᵀ + b.
//
// The shape of w is (outputs, inputs), like in PyTorch. bias is a vector with an element for each output, or nil. It runs on the CPU only.
func Linear(x, w, bias *Node) (*Node, error) {
	op := linearOp{d: x.Dims(), bias: bias != nil, serial: isSerialNode(x)}
	if bias == nil {
		return ApplyOp(op, x, w)
	}
	return ApplyOp(op, x, w, bias)
}

type linearOp struct {
	maxProcs

	d      int
	bias   bool
	serial bool
}

func (op linearOp) Arity() int {
	if op.bias {
		return 3
	}
	return 2
}

func (op linearOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, w := makeTensorType(op.d, a), makeTensorType(2, a)
	if op.bias {
		return hm.NewFnType(t, w, makeTensorType(1, a), t)
	}
	return hm.NewFnType(t, w, t)
}

func (op linearOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	x, w := s[0], s[1]
	if x.Dims() < 1 || w.Dims() != 2 || x[x.Dims()-1] != w[1] {
		return nil, errors.Errorf("Expected weights of shape (outputs, inputs), where inputs is the size of the last axis of x. Got shapes %v and %v", w, x)
	}
	if op.bias && (s[2].Dims() != 1 || s[2][0] != w[0]) {
		return nil, errors.Errorf("Expected a bias of shape (%d). Got %v", w[0], s[2])
	}
	retVal := x.Clone()
	retVal[x.Dims()-1] = w[0]
	return retVal, nil
}

func (op linearOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op linearOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op linearOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { linear(op, out, in) },
		func(out []float64, in []*tensor.Dense) { linear(op, out, in) })
}

func (op linearOp) ownsResult()           {}
func (op linearOp) ReturnsPtr() bool      { return false }
func (op linearOp) CallsExtern() bool     { return false }
func (op linearOp) OverwritesInput() int  { return -1 }
func (op linearOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op linearOp) Hashcode() uint32      { return simpleHash(op) }
func (op linearOp) String() string        { return fmt.Sprintf("Linear{dims=%d, bias=%t}", op.d, op.bias) }

func (op linearOp) DiffWRT(inputs int) []bool { return []bool{true, true, true}[:inputs] }

func (op linearOp) SymDiff(inputs Nodes, output, grad *Node) (retVal Nodes, err error) {
	if err = checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	retVal = make(Nodes, len(inputs))
	for i, children := range []Nodes{{grad, inputs[1]}, {grad, inputs[0]}, {grad}}[:len(inputs)] {
		if inputs[i].isEager() && !inputs[i].requiresGrad {
			continue
		}
		if retVal[i], err = ApplyOp(linearDiffOp{op, i}, children...); err != nil {
			return nil, err
		}
	}
	return retVal, nil
}

// linearDiffOp computes the gradient of one of the inputs: x (from grad and w), w (from grad and x) or the bias (from grad).
type linearDiffOp struct {
	linearOp
	wrt int
}

func (op linearDiffOp) Arity() int {
	if op.wrt == 2 {
		return 1
	}
	return 2
}

func (op linearDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, w := makeTensorType(op.d, a), makeTensorType(2, a)
	switch op.wrt {
	case 0:
		return hm.NewFnType(t, w, t)
	case 1:
		return hm.NewFnType(t, t, w)
	}
	return hm.NewFnType(t, makeTensorType(1, a))
}

func (op linearDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	last := op.d - 1
	switch op.wrt {
	case 0:
		retVal := s[0].Clone()
		retVal[last] = s[1][1]
		return retVal, nil
	case 1:
		return tensor.Shape{s[0][last], s[1][last]}, nil
	}
	return tensor.Shape{s[0][last]}, nil
}

func (op linearDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op linearDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op linearDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { linearDiff(op, out, in) },
		func(out []float64, in []*tensor.Dense) { linearDiff(op, out, in) })
}

func (op linearDiffOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op linearDiffOp) Hashcode() uint32          { return simpleHash(op) }
func (op linearDiffOp) String() string            { return fmt.Sprintf("%vDiff{wrt=%d}", op.linearOp, op.wrt) }
func (op linearDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }
func (op linearDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

func linear[T float](op linearOp, out []T, in []*tensor.Dense) {
	x, w := elemsOf[T](in[0]), elemsOf[T](in[1])
	no, ni := in[1].Shape()[0], in[1].Shape()[1]
	if no == 0 || len(out) == 0 {
		return
	}
	n := len(out) / no
	if ni == 0 {
		clear(out)
	}
	var beta T
	if len(in) == 3 {
		bias := elemsOf[T](in[2])
		beta = 1
		op.loops(op.serial).parallelFor(n, grainOf(no/4), func(from, to int) {
			for i := from; i < to; i++ {
				copy(chunk(out, i, no), bias)
			}
		})
	}
	if ni > 0 {
		gemm(op.maxProcs, false, true, n, no, ni, 1, x, w, beta, out)
	}
}

func linearDiff[T float](op linearDiffOp, out []T, in []*tensor.Dense) {
	grad := elemsOf[T](in[0])
	no := in[0].Shape()[op.d-1]
	if len(grad) == 0 || len(out) == 0 {
		clear(out)
		return
	}
	n := len(grad) / no
	switch op.wrt {
	case 0:
		gemm(op.maxProcs, false, false, n, len(out)/n, no, 1, grad, elemsOf[T](in[1]), 0, out)
	case 1:
		gemm(op.maxProcs, true, false, no, len(out)/no, n, 1, grad, elemsOf[T](in[1]), 0, out)
	default:
		sumRows(op.maxProcs, out, n, no, func(sum []T, i int) { addTo(sum, chunk(grad, i, no)) })
	}
}
