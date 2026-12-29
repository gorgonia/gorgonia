package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// AddReLU computes max(a + b, 0) elementwise in a single fused pass for
// same-shape tensors.
func AddReLU(a, b *Node) (*Node, error) {
	return ApplyOp(addReluOp{}, a, b)
}

type addReluOp struct{}

func (op addReluOp) Arity() int { return 2 }

func (op addReluOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op addReluOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if !s[0].Eq(s[1]) {
		return nil, errors.Errorf("AddReLU requires equal shapes. Got %v and %v", s[0], s[1])
	}
	return s[0].Clone(), nil
}

func (op addReluOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op addReluOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			a, b := in[0].Float32s(), in[1].Float32s()
			parallelFor(len(a), 65536, func(from, to int) { simd.AddReLU(out[from:to], a[from:to], b[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			a, b := in[0].Float64s(), in[1].Float64s()
			parallelFor(len(a), 65536, func(from, to int) {
				for i := from; i < to; i++ {
					if v := a[i] + b[i]; v > 0 {
						out[i] = v
					} else {
						out[i] = 0
					}
				}
			})
		})
}

func (op addReluOp) ownsResult()               {}
func (op addReluOp) ReturnsPtr() bool          { return false }
func (op addReluOp) CallsExtern() bool         { return false }
func (op addReluOp) OverwritesInput() int      { return -1 }
func (op addReluOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op addReluOp) Hashcode() uint32          { return simpleHash(op) }
func (op addReluOp) String() string            { return "AddReLU" }
func (op addReluOp) DiffWRT(inputs int) []bool { return []bool{true, true} }

func (op addReluOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	sum, err := Add(inputs[0], inputs[1])
	if err != nil {
		return nil, err
	}
	d, err := ApplyOp(reluDiffOp{}, sum, grad)
	return Nodes{d, d}, err
}

type reluOp struct{}

func (op reluOp) Arity() int { return 1 }

func (op reluOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (op reluOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op reluOp) Do(inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	switch v := inputs[0].(type) {
	case *F32:
		if *v > 0 {
			return NewF32(float32(*v)), nil
		}
		return NewF32(0), nil
	case *F64:
		if *v > 0 {
			return NewF64(float64(*v)), nil
		}
		return NewF64(0), nil
	}
	return doAlloc(op, inputs)
}

func (op reluOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	switch v := inputs[0].(type) {
	case *F32:
		out := prealloc.(*F32)
		if *v > 0 {
			*out = *v
		} else {
			*out = 0
		}
		return out, nil
	case *F64:
		out := prealloc.(*F64)
		if *v > 0 {
			*out = *v
		} else {
			*out = 0
		}
		return out, nil
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x := in[0].Float32s()
			parallelFor(len(x), 65536, func(from, to int) { simd.ReLU(out[from:to], x[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) { reluForward(out, in[0].Float64s()) })
}

func (op reluOp) ownsResult()               {}
func (op reluOp) ReturnsPtr() bool          { return false }
func (op reluOp) CallsExtern() bool         { return false }
func (op reluOp) OverwritesInput() int      { return -1 }
func (op reluOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op reluOp) Hashcode() uint32          { return simpleHash(op) }
func (op reluOp) String() string            { return "ReLU" }
func (op reluOp) DiffWRT(inputs int) []bool { return []bool{true} }

func (op reluOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	d, err := ApplyOp(reluDiffOp{}, inputs[0], grad)
	return Nodes{d}, err
}

// reluDiffOp computes the gradient of Rectify: grad where x >= 0, else 0.
type reluDiffOp struct{ reluOp }

func (op reluDiffOp) Arity() int { return 2 }

func (op reluDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op reluDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op reluDiffOp) Do(inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	switch x := inputs[0].(type) {
	case *F32:
		g := inputs[1].(*F32)
		if *x >= 0 {
			return NewF32(float32(*g)), nil
		}
		return NewF32(0), nil
	case *F64:
		g := inputs[1].(*F64)
		if *x >= 0 {
			return NewF64(float64(*g)), nil
		}
		return NewF64(0), nil
	}
	return doAlloc(op, inputs)
}

func (op reluDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	switch x := inputs[0].(type) {
	case *F32:
		g := inputs[1].(*F32)
		out := prealloc.(*F32)
		if *x >= 0 {
			*out = *g
		} else {
			*out = 0
		}
		return out, nil
	case *F64:
		g := inputs[1].(*F64)
		out := prealloc.(*F64)
		if *x >= 0 {
			*out = *g
		} else {
			*out = 0
		}
		return out, nil
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { reluBackward(out, in[0].Float32s(), in[1].Float32s()) },
		func(out []float64, in []*tensor.Dense) { reluBackward(out, in[0].Float64s(), in[1].Float64s()) })
}

func (op reluDiffOp) WriteHash(h hash.Hash)     { fmt.Fprint(h, op.String()) }
func (op reluDiffOp) Hashcode() uint32          { return simpleHash(op) }
func (op reluDiffOp) String() string            { return "ReLUDiff" }
func (op reluDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }
func (op reluDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

func reluForward[T float](out, x []T) {
	parallelFor(len(x), 8192, func(from, to int) {
		o, s := out[from:to], x[from:to]
		for i, v := range s {
			if v > 0 {
				o[i] = v
			} else {
				o[i] = 0
			}
		}
	})
}

func reluBackward[T float](out, x, g []T) {
	parallelFor(len(x), 8192, func(from, to int) {
		o, s, grad := out[from:to], x[from:to], g[from:to]
		for i, v := range s {
			if v >= 0 {
				o[i] = grad[i]
			} else {
				o[i] = 0
			}
		}
	})
}
