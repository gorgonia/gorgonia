package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// globalMaxPoolOp returns the maximum of each channel of BCHW images, with the shape (B, C, 1, 1).
type globalMaxPoolOp struct{}

func (op globalMaxPoolOp) Arity() int { return 1 }

func (op globalMaxPoolOp) Type() hm.Type {
	t := newTensorType(4, hm.TypeVariable('a'))
	return hm.NewFnType(t, t)
}

func (op globalMaxPoolOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() != 4 {
		return nil, errors.Errorf("%v requires a shape of 4 dimensions. Got %v", op, s[0])
	}
	if s[0][2] == 0 || s[0][3] == 0 {
		return nil, errors.Errorf("%v requires images with at least one element. Got shape %v", op, s[0])
	}
	return tensor.Shape{s[0][0], s[0][1], 1, 1}, nil
}

func (op globalMaxPoolOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op globalMaxPoolOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { maxRows(out, in[0].Float32s()) },
		func(out []float64, in []*tensor.Dense) {
			if len(out) == 0 {
				return
			}
			x := in[0].Float64s()
			size := len(x) / len(out)
			parallelFor(len(out), grainOf(size), func(from, to int) {
				for i := from; i < to; i++ {
					best := x[i*size]
					for _, v := range chunk(x, i, size) {
						best = max(best, v) // NaN if one of them is
					}
					out[i] = best
				}
			})
		})
}

func (op globalMaxPoolOp) ownsResult()           {}
func (op globalMaxPoolOp) ReturnsPtr() bool      { return false }
func (op globalMaxPoolOp) CallsExtern() bool     { return false }
func (op globalMaxPoolOp) OverwritesInput() int  { return -1 }
func (op globalMaxPoolOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op globalMaxPoolOp) Hashcode() uint32      { return simpleHash(op) }
func (op globalMaxPoolOp) String() string        { return "GlobalMaxPool" }
