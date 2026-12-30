package gorgonia

import (
	"fmt"
	"hash"
	"math"
	"sync"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// GRN applies Global Response Normalization to a 4D BHWC float32 tensor x
// with channel-wise affine parameters gamma and beta of shape [C] or
// [1, 1, 1, C]:
//
//	Gx[n, c] = sqrt(sum_{h,w} x[n, h, w, c]^2)
//	Nx[n, c] = Gx[n, c] / (mean_c(Gx[n, c]) + eps)
//	out      = gamma * (x * Nx) + beta + x
//
// GRN is an inference-only op (no backward/SymDiff pass).
func GRN(x, gamma, beta *Node, eps float32) (*Node, error) {
	if err := checkFloat32Node("GRN", x); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("GRN", gamma); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("GRN", beta); err != nil {
		return nil, err
	}
	if eps < 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return nil, errors.Errorf("GRN: eps must be finite and >= 0, got %v", eps)
	}
	return ApplyOp(grnOp{eps: eps}, x, gamma, beta)
}

type grnOp struct {
	maxProcs

	eps float32
}

func (op grnOp) Arity() int { return 3 }

func (op grnOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t4 := makeTensorType(4, a)
	tG := hm.TypeVariable('b')
	tB := hm.TypeVariable('c')
	return hm.NewFnType(t4, tG, tB, t4)
}

func (op grnOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	xs := s[0]
	if xs.Dims() != 4 {
		return nil, errors.Errorf("GRN expects 4D BHWC input, got %v", xs)
	}
	c := xs[3]
	validParamShape := func(ps tensor.Shape) bool {
		if ps.Dims() == 1 && ps[0] == c {
			return true
		}
		return ps.Dims() == 4 && ps[0] == 1 && ps[1] == 1 && ps[2] == 1 && ps[3] == c
	}
	if !validParamShape(s[1]) {
		return nil, errors.Errorf("GRN gamma shape %v must be [%d] or [1, 1, 1, %d]", s[1], c, c)
	}
	if !validParamShape(s[2]) {
		return nil, errors.Errorf("GRN beta shape %v must be [%d] or [1, 1, 1, %d]", s[2], c, c)
	}
	return xs.Clone(), nil
}

func (op grnOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op grnOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op grnOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			sh := in[0].Shape()
			n, hw, c := sh[0], sh[1]*sh[2], sh[3]
			grnForwardF32(op.maxProcs, out, in[0].Float32s(), in[1].Float32s(), in[2].Float32s(), n, hw, c, op.eps)
		},
		func(out []float64, in []*tensor.Dense) { panic("GRN only supports float32") })
}

func (op grnOp) ownsResult()          {}
func (op grnOp) OwnsResult() bool     { return true }
func (op grnOp) ReturnsPtr() bool     { return false }
func (op grnOp) CallsExtern() bool    { return false }
func (op grnOp) OverwritesInput() int { return -1 }
func (op grnOp) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "GRN{eps=%g}", op.eps)
}
func (op grnOp) Hashcode() uint32 { return simpleHash(op) }
func (op grnOp) String() string   { return fmt.Sprintf("GRN{eps=%g}", op.eps) }

var grnF64Pool [28]sync.Pool

func borrowGRNF64(n int) (*[]float64, int) {
	idx := qBucketIdx(n)
	if p, ok := grnF64Pool[idx].Get().(*[]float64); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]float64, n, capN)
	return &b, idx
}

func grnForwardF32(p maxProcs, out, x, gamma, beta []float32, n, hw, c int, eps float32) {
	if n == 0 || hw == 0 || c == 0 {
		return
	}
	chunks := p.procs()
	if hw*c < 16384 || chunks < 1 {
		chunks = 1
	} else {
		chunks = min(chunks, hw, max(1, (hw*c)/16384))
	}

	partBuf, partIdx := borrowGRNF64(chunks * c)
	partials := *partBuf
	scaleBuf, scaleIdx := borrowQTmpF32(c)
	scale := *scaleBuf

	rowGrain := max(1, 16384/c)
	eps64 := float64(eps)

	for bi := 0; bi < n; bi++ {
		xBatch := x[bi*hw*c : (bi+1)*hw*c]
		oBatch := out[bi*hw*c : (bi+1)*hw*c]

		// Pass 1: parallel sum of squares per channel (float32 -> float64 NEON widening).
		if chunks == 1 {
			acc := partials[:c]
			clear(acc)
			for r := 0; r < hw; r++ {
				simd.AccumSqF32ToF64(acc, xBatch[r*c:(r+1)*c])
			}
		} else {
			clear(partials[:chunks*c])
			p.parallelFor(chunks, 1, func(from, to int) {
				for p := from; p < to; p++ {
					r0 := p * hw / chunks
					r1 := (p + 1) * hw / chunks
					acc := partials[p*c : (p+1)*c]
					for r := r0; r < r1; r++ {
						simd.AccumSqF32ToF64(acc, xBatch[r*c:(r+1)*c])
					}
				}
			})
			acc0 := partials[:c]
			for p := 1; p < chunks; p++ {
				ap := partials[p*c : (p+1)*c]
				for ch := 0; ch < c; ch++ {
					acc0[ch] += ap[ch]
				}
			}
		}

		// Compute Gx = sqrt(sumSq), mean(Gx), and fused scale[ch] = gamma[ch]*Nx[ch] + 1.
		acc0 := partials[:c]
		var sumGx float64
		for ch := 0; ch < c; ch++ {
			gx := math.Sqrt(acc0[ch])
			acc0[ch] = gx
			sumGx += gx
		}
		denom := sumGx/float64(c) + eps64
		if denom == 0 {
			for ch := 0; ch < c; ch++ {
				scale[ch] = 1.0
			}
		} else {
			for ch := 0; ch < c; ch++ {
				nx := acc0[ch] / denom
				scale[ch] = float32(float64(gamma[ch])*nx + 1.0)
			}
		}

		// Pass 2: out = x * scale + beta via 16-wide NEON FMLA.
		if chunks == 1 {
			for r := 0; r < hw; r++ {
				simd.MulAddVecF32(oBatch[r*c:(r+1)*c], xBatch[r*c:(r+1)*c], scale, beta)
			}
		} else {
			p.parallelFor(hw, rowGrain, func(r0, r1 int) {
				for r := r0; r < r1; r++ {
					simd.MulAddVecF32(oBatch[r*c:(r+1)*c], xBatch[r*c:(r+1)*c], scale, beta)
				}
			})
		}
	}

	qTmpF32Pools[scaleIdx].Put(scaleBuf)
	grnF64Pool[partIdx].Put(partBuf)
}
