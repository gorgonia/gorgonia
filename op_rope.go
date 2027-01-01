package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// RoPE applies interleaved Rotary Position Embeddings to x using precomputed
// cosine and sine tables.
//
// x has shape [..., seqLen, headDim] with dims >= 2 and even headDim > 0.
// cos and sin each have shape [seqLen, headDim/2].
// For every outer index, position t in [0, seqLen), and pair p in [0, headDim/2):
//
//	y[..., t, 2p]   = x[..., t, 2p]*cos[t, p] - x[..., t, 2p+1]*sin[t, p]
//	y[..., t, 2p+1] = x[..., t, 2p]*sin[t, p] + x[..., t, 2p+1]*cos[t, p]
//
// cos and sin are treated as fixed positional tables (non-differentiable).
func RoPE(x, cos, sin *Node) (*Node, error) {
	if x == nil || cos == nil || sin == nil {
		return nil, errors.New("RoPE: nil input")
	}
	if x.Dims() < 2 {
		return nil, errors.Errorf("RoPE: x must have at least 2 dimensions, got %d", x.Dims())
	}
	return ApplyOp(ropeOp{d: x.Dims(), serial: isSerialNode(x)}, x, cos, sin)
}

type ropeOp struct {
	maxProcs

	d       int
	inverse bool
	serial  bool
}

func (op ropeOp) Arity() int { return 3 }

func (op ropeOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	tx := makeTensorType(op.d, a)
	t2 := makeTensorType(2, a)
	return hm.NewFnType(tx, t2, t2, tx)
}

func (op ropeOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	x, c, sn := s[0], s[1], s[2]
	if x.Dims() < 2 || x.TotalSize() == 0 {
		return nil, errors.Errorf("RoPE: expected non-empty input with >= 2 dims, got %v", x)
	}
	seqLen := x[x.Dims()-2]
	headDim := x[x.Dims()-1]
	if headDim <= 0 || headDim%2 != 0 {
		return nil, errors.Errorf("RoPE: headDim (last dim) must be positive and even, got %d", headDim)
	}
	want := tensor.Shape{seqLen, headDim / 2}
	if !c.Eq(want) || !sn.Eq(want) {
		return nil, errors.Errorf("RoPE: expected cos and sin of shape %v for input %v, got %v and %v", want, x, c, sn)
	}
	return x.Clone(), nil
}

func (op ropeOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op ropeOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op ropeOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			xSh := in[0].Shape()
			seqLen, headDim := xSh[xSh.Dims()-2], xSh[xSh.Dims()-1]
			outer := xSh.TotalSize() / (seqLen * headDim)
			ropeKernel(op.loops(op.serial), out, in[0].Float32s(), in[1].Float32s(), in[2].Float32s(), outer, seqLen, headDim, op.inverse)
		},
		func(out []float64, in []*tensor.Dense) {
			xSh := in[0].Shape()
			seqLen, headDim := xSh[xSh.Dims()-2], xSh[xSh.Dims()-1]
			outer := xSh.TotalSize() / (seqLen * headDim)
			ropeKernel(op.loops(op.serial), out, in[0].Float64s(), in[1].Float64s(), in[2].Float64s(), outer, seqLen, headDim, op.inverse)
		})
}

func (op ropeOp) ownsResult()           {}
func (op ropeOp) ReturnsPtr() bool      { return false }
func (op ropeOp) CallsExtern() bool     { return false }
func (op ropeOp) OverwritesInput() int  { return -1 }
func (op ropeOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op ropeOp) Hashcode() uint32      { return simpleHash(op) }
func (op ropeOp) String() string {
	return fmt.Sprintf("RoPE{dims=%d, inverse=%t}", op.d, op.inverse)
}

func (op ropeOp) DiffWRT(inputs int) []bool { return []bool{true, false, false} }

func (op ropeOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	x, cos, sin := inputs[0], inputs[1], inputs[2]
	ret := make(Nodes, 3)
	if !x.isEager() || x.requiresGrad {
		invOp := ropeOp{d: op.d, inverse: !op.inverse, serial: op.serial}
		var err error
		if ret[0], err = ApplyOp(invOp, grad, cos, sin); err != nil {
			return nil, err
		}
	}
	return ret, nil
}

func ropeKernel[T float](p maxProcs, out, x, cosT, sinT []T, outer, seqLen, headDim int, inverse bool) {
	half := headDim / 2
	totalRows := outer * seqLen
	p.parallelFor(totalRows, grainOf(4*headDim), func(from, to int) {
		for row := from; row < to; row++ {
			t := row % seqLen
			xRow := x[row*headDim : (row+1)*headDim]
			oRow := out[row*headDim : (row+1)*headDim]
			cRow := cosT[t*half : (t+1)*half]
			sRow := sinT[t*half : (t+1)*half]
			if inverse {
				for i := 0; i < half; i++ {
					x0, x1 := xRow[2*i], xRow[2*i+1]
					c, s := cRow[i], sRow[i]
					oRow[2*i] = x0*c + x1*s
					oRow[2*i+1] = -x0*s + x1*c
				}
			} else {
				for i := 0; i < half; i++ {
					x0, x1 := xRow[2*i], xRow[2*i+1]
					c, s := cRow[i], sRow[i]
					oRow[2*i] = x0*c - x1*s
					oRow[2*i+1] = x0*s + x1*c
				}
			}
		}
	})
}
