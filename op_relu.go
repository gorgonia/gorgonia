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
	return ApplyOp(addReluOp{serial: isSerialNode(a)}, a, b)
}

type addReluOp struct{ serial bool }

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
			opPar(op.serial)(len(a), 65536, func(from, to int) { simd.AddReLU(out[from:to], a[from:to], b[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) {
			a, b := in[0].Float64s(), in[1].Float64s()
			opPar(op.serial)(len(a), 65536, func(from, to int) {
				for i := from; i < to; i++ {
					if v := a[i] + b[i]; v < 0 {
						out[i] = 0
					} else {
						out[i] = v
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

func (op addReluOp) DoDiff(ctx ExecutionContext, inputs Nodes, output *Node) error {
	if err := checkArity(op, len(inputs)); err != nil {
		return err
	}
	adv, bdv := getDV(inputs[0], inputs[1])
	_, ydv := getDV(inputs[0], output)
	add := newEBOByType(addOpType, TypeOf(adv.Value), TypeOf(bdv.Value))
	sum, err := add.Do(adv.Value, bdv.Value)
	if err != nil {
		return err
	}
	grad, err := (reluDiffOp{}).Do(sum, ydv.d)
	if err != nil {
		return err
	}
	if err := addDeriv(adv, grad); err != nil {
		return err
	}
	return addDeriv(bdv, grad)
}

type reluOp struct{ serial bool }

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
		if *v < 0 {
			return NewF32(0), nil
		}
		return NewF32(float32(*v)), nil
	case *F64:
		if *v < 0 {
			return NewF64(0), nil
		}
		return NewF64(float64(*v)), nil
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
		if *v < 0 {
			*out = 0
		} else {
			*out = *v
		}
		return out, nil
	case *F64:
		out := prealloc.(*F64)
		if *v < 0 {
			*out = 0
		} else {
			*out = *v
		}
		return out, nil
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			x := in[0].Float32s()
			opPar(op.serial)(len(x), 65536, func(from, to int) { simd.ReLU(out[from:to], x[from:to]) })
		},
		func(out []float64, in []*tensor.Dense) { reluForwardPar(opPar(op.serial), out, in[0].Float64s()) })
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

func (op reluOp) DoDiff(ctx ExecutionContext, inputs Nodes, output *Node) error {
	if err := checkArity(op, len(inputs)); err != nil {
		return err
	}
	xdv, ydv := getDV(inputs[0], output)
	grad, err := (reluDiffOp{}).Do(xdv.Value, ydv.d)
	if err != nil {
		return err
	}
	return addDeriv(xdv, grad)
}

func addDeriv(dv *dualValue, grad Value) error {
	if dv.d == nil {
		cl, err := CloneValue(grad)
		if err != nil {
			return err
		}
		return dv.SetDeriv(cl)
	}
	if _, ok := dv.d.(Scalar); ok {
		if _, ok := grad.(tensor.Tensor); ok {
			// UnsafeDo writes to the tensor, which can share its memory with the derivative of the output
			cl, err := CloneValue(grad)
			if err != nil {
				return errors.Wrapf(err, cloneFail, grad)
			}
			grad = cl
		}
	}
	add := newEBOByType(addOpType, TypeOf(dv.d), TypeOf(grad))
	sum, err := add.UnsafeDo(dv.d, grad)
	if err != nil {
		return errors.Wrapf(err, unsafeDoFail, add)
	}
	return dv.SetDeriv(sum)
}

// addDerivFrom is addDeriv for a grad and a node that can be on different devices. The addition is done on the device of n.
func addDerivFrom(ctx ExecutionContext, n *Node, grad Value, from Device) error {
	dv := n.boundTo.(*dualValue)
	dev := n.Device()
	if dev != from {
		moved, err := ctx.Transfer(dev, from, grad, dev == CPU)
		if err != nil {
			return errors.Wrapf(err, "Cannot move a gradient from %v to %v", from, dev)
		}
		if dev != CPU {
			defer ctx.PutValue(dev, moved)
		}
		grad = moved
	}
	if dev == CPU {
		return addDeriv(dv, grad)
	}

	add := NewAddOp(n, n, ctx)
	add.Device = dev
	d, err := add.Do(dv.d, grad)
	if err != nil {
		return errors.Wrapf(err, doFail, add)
	}
	ctx.Signal() // the work has to be done before the memory of grad is used for something else
	return dv.SetDeriv(d)
}

// addDerivOf runs diff, the op for the derivative of an input, and adds the result to dv. The input can be used by other ops too, so its derivative
// must not be overwritten.
func addDerivOf(dv *dualValue, diff Op, inputs ...Value) error {
	grad, err := diff.Do(inputs...)
	if err != nil {
		return errors.Wrapf(err, doFail, diff)
	}
	return addDeriv(dv, grad)
}

// reluDiffOp computes the gradient of Rectify: grad where x >= 0 (or x > 0
// when strict is true, used when differentiating through a fused post-ReLU
// output), else 0.
type reluDiffOp struct {
	reluOp
	strict bool
}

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
		if op.pass(*x) {
			return NewF32(float32(*g)), nil
		}
		return NewF32(0), nil
	case *F64:
		g := inputs[1].(*F64)
		if op.pass(*x) {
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
		if op.pass(*x) {
			*out = *g
		} else {
			*out = 0
		}
		return out, nil
	case *F64:
		g := inputs[1].(*F64)
		out := prealloc.(*F64)
		if op.pass(*x) {
			*out = *g
		} else {
			*out = 0
		}
		return out, nil
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			reluBackward(out, in[0].Float32s(), in[1].Float32s(), op.strict)
		},
		func(out []float64, in []*tensor.Dense) {
			reluBackward(out, in[0].Float64s(), in[1].Float64s(), op.strict)
		})
}

func (op reluDiffOp) pass(v any) bool {
	switch x := v.(type) {
	case F32:
		if op.strict {
			return x > 0
		}
		return x >= 0
	case F64:
		if op.strict {
			return x > 0
		}
		return x >= 0
	}
	return false
}

func (op reluDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op reluDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op reluDiffOp) String() string {
	if op.strict {
		return "ReLUDiffStrict"
	}
	return "ReLUDiff"
}

// reluDiffOp is linear in its second input (grad) and piecewise constant in x.
func (op reluDiffOp) DiffWRT(inputs int) []bool { return []bool{false, true}[:inputs] }

func (op reluDiffOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	d, err := ApplyOp(op, inputs[0], grad)
	return Nodes{nil, d}, err
}

func (op reluDiffOp) DoDiff(ctx ExecutionContext, inputs Nodes, output *Node) error {
	if err := checkArity(op, len(inputs)); err != nil {
		return err
	}
	xdv, gdv := getDV(inputs[0], inputs[1])
	_, ydv := getDV(inputs[0], output)
	grad, err := op.Do(xdv.Value, ydv.d)
	if err != nil {
		return err
	}
	return addDeriv(gdv, grad)
}

func reluForward[T float](out, x []T) {
	reluForwardPar(parallelFor, out, x)
}

func reluForwardPar[T float](par func(int, int, func(int, int)), out, x []T) {
	par(len(x), 8192, func(from, to int) {
		o, s := out[from:to], x[from:to]
		for i, v := range s {
			if v < 0 {
				o[i] = 0
			} else {
				o[i] = v
			}
		}
	})
}

func reluBackward[T float](out, x, g []T, strict bool) {
	parallelFor(len(x), 8192, func(from, to int) {
		o, s, grad := out[from:to], x[from:to], g[from:to]
		if strict {
			for i, v := range s {
				if v > 0 {
					o[i] = grad[i]
				} else {
					o[i] = 0
				}
			}
			return
		}
		for i, v := range s {
			if v >= 0 {
				o[i] = grad[i]
			} else {
				o[i] = 0
			}
		}
	})
}
