package gorgonia

import (
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// GELU performs a pointwise x·Φ(x), where Φ is the cumulative distribution function of the normal distribution.
// It's not the approximation with tanh. It runs on the CPU only.
func GELU(x *Node) (*Node, error) { return ApplyOp(geluOp{serial: isSerialNode(x)}, x) }

type geluOp struct {
	maxProcs

	serial bool
}

func (op geluOp) Arity() int { return 1 }

func (op geluOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (op geluOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op geluOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op geluOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op geluOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x := in[0].Float32s()
			op.loops(op.serial).parallelFor(len(x), 4096, func(from, to int) { simd.GELU(out[from:to], x[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			x := in[0].Float64s()
			op.loops(op.serial).parallelFor(len(x), 2048, func(from, to int) {
				for i := from; i < to; i++ {
					out[i] = x[i] * normCDF(x[i])
				}
			})
		})
}

func (op geluOp) ownsResult()               {}
func (op geluOp) ReturnsPtr() bool          { return false }
func (op geluOp) CallsExtern() bool         { return false }
func (op geluOp) OverwritesInput() int      { return -1 }
func (op geluOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op geluOp) Hashcode() uint32          { return simpleHash(op) }
func (op geluOp) String() string            { return "GELU" }
func (op geluOp) DiffWRT(inputs int) []bool { return []bool{true} }

func (op geluOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	d, err := ApplyOp(geluDiffOp{}, inputs[0], grad)
	return Nodes{d}, err
}

// geluDiffOp computes the gradient of x from x and the gradient of the output: g·(Φ(x) + x·φ(x))
type geluDiffOp struct{ geluOp }

func (op geluDiffOp) Arity() int { return 2 }

func (op geluDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op geluDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op geluDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op geluDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op geluDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x, g := in[0].Float32s(), in[1].Float32s()
			op.parallelFor(len(x), 4096, func(from, to int) { simd.GELUDiff(out[from:to], x[from:to], g[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			x, g := in[0].Float64s(), in[1].Float64s()
			op.parallelFor(len(x), 2048, func(from, to int) {
				for i := from; i < to; i++ {
					out[i] = g[i] * (normCDF(x[i]) + x[i]*normPDF(x[i]))
				}
			})
		})
}

func (op geluDiffOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op geluDiffOp) Hashcode() uint32          { return simpleHash(op) }
func (op geluDiffOp) String() string            { return "GELUDiff" }
func (op geluDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }
func (op geluDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

// normCDF is the cumulative distribution function of the normal distribution. Erfc keeps precision for negative numbers.
func normCDF(x float64) float64 { return math.Erfc(-x/math.Sqrt2) / 2 }

// normPDF is the density of the normal distribution.
func normPDF(x float64) float64 { return math.Exp(-x*x/2) / math.Sqrt(2*math.Pi) }
