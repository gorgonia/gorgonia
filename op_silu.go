package gorgonia

import (
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// SiLU performs a pointwise x·σ(x) = x / (1 + exp(-x)) (also known as Swish).
func SiLU(x *Node) (*Node, error) { return ApplyOp(siluOp{serial: isSerialNode(x)}, x) }

type siluOp struct {
	maxProcs

	serial bool
}

func (op siluOp) Arity() int { return 1 }

func (op siluOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (op siluOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op siluOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op siluOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op siluOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x := in[0].Float32s()
			op.loops(op.serial).parallelFor(len(x), 4096, func(from, to int) { simd.SiLU(out[from:to], x[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			x := in[0].Float64s()
			op.loops(op.serial).parallelFor(len(x), 2048, func(from, to int) {
				for i := from; i < to; i++ {
					out[i] = x[i] * sigmoidF64(x[i])
				}
			})
		})
}

func (op siluOp) ownsResult()               {}
func (op siluOp) ReturnsPtr() bool          { return false }
func (op siluOp) CallsExtern() bool         { return false }
func (op siluOp) OverwritesInput() int      { return -1 }
func (op siluOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op siluOp) Hashcode() uint32          { return simpleHash(op) }
func (op siluOp) String() string            { return "SiLU" }
func (op siluOp) DiffWRT(inputs int) []bool { return []bool{true} }

func (op siluOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	d, err := ApplyOp(siluDiffOp{}, inputs[0], grad)
	return Nodes{d}, err
}

// siluDiffOp computes the gradient of x from x and the gradient of the output: g·σ(x)·(1 + x·(1 - σ(x))).
type siluDiffOp struct{ siluOp }

func (op siluDiffOp) Arity() int { return 2 }

func (op siluDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op siluDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op siluDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op siluDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op siluDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x, g := in[0].Float32s(), in[1].Float32s()
			op.parallelFor(len(x), 4096, func(from, to int) { simd.SiLUDiff(out[from:to], x[from:to], g[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			x, g := in[0].Float64s(), in[1].Float64s()
			op.parallelFor(len(x), 2048, func(from, to int) {
				for i := from; i < to; i++ {
					s := sigmoidF64(x[i])
					v := x[i]
					if v > 87 {
						v = 87
					} else if v < -87 {
						v = -87
					}
					out[i] = g[i] * s * (1 + v*(1-s))
				}
			})
		})
}

func (op siluDiffOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op siluDiffOp) Hashcode() uint32          { return simpleHash(op) }
func (op siluDiffOp) String() string            { return "SiLUDiff" }
func (op siluDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }
func (op siluDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

func sigmoidF64(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}
