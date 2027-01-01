package gorgonia

import (
	"fmt"
	"hash"
	"math/rand"
	"sync/atomic"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// StochasticDepth zeroes each element of the first axis (the samples of a batch) with the given probability during training, and divides
// the others by the probability to keep them. It's used on the residual branches of a network. It does nothing in evaluation mode.
//
// This is PyTorch's stochastic_depth in "row" mode, also known as DropPath. It runs on the CPU only.
func StochasticDepth(x *Node, prob float64) (*Node, error) {
	if prob < 0 || prob >= 1 {
		return nil, errors.Errorf("Expected a probability in [0, 1). Got %v", prob)
	}
	if prob == 0 {
		return x, nil
	}
	return ApplyOp(&stochasticDepthOp{prob: prob, id: atomic.AddInt64(&stochasticDepthID, 1), training: true, random: rand.Float64, stochasticDepthState: new(stochasticDepthState)}, x)
}

var stochasticDepthID int64

type stochasticDepthOp struct {
	maxProcs

	prob     float64
	id       int64 // two of them don't yield the same result, so they must not be treated as a common subexpression
	training bool
	random   func() float64
	*stochasticDepthState
}

// stochasticDepthState is what an op leaves for its derivative. Copies of an op share it.
type stochasticDepthState struct {
	scales []float64 // what the samples were multiplied with
}

func (op *stochasticDepthOp) Arity() int { return 1 }

func (op *stochasticDepthOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (op *stochasticDepthOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() == 0 {
		return nil, errors.New("Expected samples. Got a scalar")
	}
	return s[0].Clone(), nil
}

// SetTraining implements TrainModeOp.
func (op *stochasticDepthOp) SetTraining(training bool) error { op.training = training; return nil }

func (op *stochasticDepthOp) WithMaxProcs(n int) Op {
	limited := *op
	limited.maxProcs = newMaxProcs(n)
	return &limited
}

func (op *stochasticDepthOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op *stochasticDepthOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	op.sample(inputs[0].Shape()[0])
	return scaleSamples(op.maxProcs, op, op.scales, prealloc, inputs)
}

// sample decides which of the n samples are skipped.
func (op *stochasticDepthOp) sample(n int) {
	op.scales = make([]float64, n)
	for i := range op.scales {
		switch {
		case !op.training:
			op.scales[i] = 1
		case op.random() >= op.prob:
			op.scales[i] = 1 / (1 - op.prob)
		}
	}
}

func (op *stochasticDepthOp) ownsResult()           {}
func (op *stochasticDepthOp) ReturnsPtr() bool      { return false }
func (op *stochasticDepthOp) CallsExtern() bool     { return false }
func (op *stochasticDepthOp) OverwritesInput() int  { return -1 }
func (op *stochasticDepthOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op *stochasticDepthOp) Hashcode() uint32      { return simpleHash(op) }
func (op *stochasticDepthOp) String() string {
	return fmt.Sprintf("StochasticDepth{%v, #%d}", op.prob, op.id)
}
func (op *stochasticDepthOp) DiffWRT(inputs int) []bool { return []bool{true} }

func (op *stochasticDepthOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	// The output is an input too, because it has to be computed first
	d, err := ApplyOp(stochasticDepthDiffOp{op}, grad, output)
	return Nodes{d}, err
}

// stochasticDepthDiffOp scales the gradients like the last execution of the op scaled the samples.
type stochasticDepthDiffOp struct{ of *stochasticDepthOp }

func (op stochasticDepthDiffOp) Arity() int { return 2 }

func (op stochasticDepthDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op stochasticDepthDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op stochasticDepthDiffOp) WithMaxProcs(n int) Op {
	return stochasticDepthDiffOp{op.of.WithMaxProcs(n).(*stochasticDepthOp)}
}

func (op stochasticDepthDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op stochasticDepthDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return scaleSamples(op.of.maxProcs, op, op.of.scales, prealloc, inputs)
}

func (op stochasticDepthDiffOp) ownsResult()           {}
func (op stochasticDepthDiffOp) ReturnsPtr() bool      { return false }
func (op stochasticDepthDiffOp) CallsExtern() bool     { return false }
func (op stochasticDepthDiffOp) OverwritesInput() int  { return -1 }
func (op stochasticDepthDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op stochasticDepthDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op stochasticDepthDiffOp) String() string        { return fmt.Sprintf("%vDiff", op.of) }

func scaleSamples(p maxProcs, op Op, scales []float64, prealloc Value, inputs []Value) (Value, error) {
	if len(inputs) > 0 && (inputs[0].Shape().Dims() == 0 || inputs[0].Shape()[0] != len(scales)) {
		return nil, errors.Errorf("Expected %d samples for %v. Got shape %v", len(scales), op, inputs[0].Shape())
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { scaleRows(p, out, in[0].Float32s(), scales) },
		func(out []float64, in []*tensor.Dense) { scaleRows(p, out, in[0].Float64s(), scales) })
}

func scaleRows[T float](p maxProcs, out, in []T, scales []float64) {
	if len(in) == 0 {
		return
	}
	size := len(in) / len(scales)
	p.parallelFor(len(scales), grainOf(size), func(from, to int) {
		for i := from; i < to; i++ {
			dst, src, scale := chunk(out, i, size), chunk(in, i, size), T(scales[i])
			switch scale {
			case 0:
				clear(dst) // also if there are infinities
			case 1:
				copy(dst, src)
			default:
				for j, v := range src {
					dst[j] = v * scale
				}
			}
		}
	})
}
