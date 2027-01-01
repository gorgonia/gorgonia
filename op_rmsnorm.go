package gorgonia

import (
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// RMSNorm applies Root Mean Square Layer Normalization over the last axis of x
// and scales the result by scale (shape [D]):
//
//	y_i = (x_i / sqrt(mean(x^2) + epsilon)) * scale_i
func RMSNorm(x, scale *Node, epsilon float64) (*Node, error) {
	return ApplyOp(rmsNormOp{epsilon: epsilon, d: x.Dims(), serial: isSerialNode(x)}, x, scale)
}

type rmsNormOp struct {
	maxProcs

	epsilon float64
	d       int
	serial  bool
}

func (op rmsNormOp) Arity() int { return 2 }

func (op rmsNormOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, v := makeTensorType(op.d, a), makeTensorType(1, a)
	return hm.NewFnType(t, v, t)
}

func (op rmsNormOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() < 1 {
		return nil, errors.New("RMSNorm: cannot normalize a scalar")
	}
	last := s[0][s[0].Dims()-1]
	if last <= 0 {
		return nil, errors.Errorf("RMSNorm: last dimension must be > 0, got %d", last)
	}
	want := tensor.Shape{last}
	if !s[1].Eq(want) {
		return nil, errors.Errorf("RMSNorm: expected scale shape %v for input %v, got %v", want, s[0], s[1])
	}
	return s[0].Clone(), nil
}

func (op rmsNormOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op rmsNormOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op rmsNormOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			rmsNormForwardF32(op, out, in[0].Float32s(), in[1].Float32s())
		},
		func(out []float64, in []*tensor.Dense) {
			rmsNormForwardF64(op, out, in[0].Float64s(), in[1].Float64s())
		})
}

func (op rmsNormOp) ownsResult()           {}
func (op rmsNormOp) ReturnsPtr() bool      { return false }
func (op rmsNormOp) CallsExtern() bool     { return false }
func (op rmsNormOp) OverwritesInput() int  { return -1 }
func (op rmsNormOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op rmsNormOp) Hashcode() uint32      { return simpleHash(op) }
func (op rmsNormOp) String() string        { return fmt.Sprintf("RMSNorm{ε=%v, dims=%d}", op.epsilon, op.d) }

func (op rmsNormOp) DiffWRT(inputs int) []bool { return []bool{true, true} }

func (op rmsNormOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	x, scale := inputs[0], inputs[1]
	ret := make(Nodes, 2)
	if !x.isEager() || x.requiresGrad {
		var err error
		if ret[0], err = ApplyOp(rmsNormDiffOp{op, 0}, grad, x, scale); err != nil {
			return nil, err
		}
	}
	if !scale.isEager() || scale.requiresGrad {
		var err error
		if ret[1], err = ApplyOp(rmsNormDiffOp{op, 1}, grad, x); err != nil {
			return nil, err
		}
	}
	return ret, nil
}

type rmsNormDiffOp struct {
	rmsNormOp
	wrt int
}

func (op rmsNormDiffOp) Arity() int { return 3 - op.wrt }

func (op rmsNormDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, v := makeTensorType(op.d, a), makeTensorType(1, a)
	if op.wrt == 0 {
		return hm.NewFnType(t, t, v, t)
	}
	return hm.NewFnType(t, t, v)
}

func (op rmsNormDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if op.wrt == 0 {
		return s[1].Clone(), nil
	}
	return tensor.Shape{s[1][s[1].Dims()-1]}, nil
}

func (op rmsNormDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op rmsNormDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op rmsNormDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { rmsNormBackwardF32(op, out, in) },
		func(out []float64, in []*tensor.Dense) { rmsNormBackwardF64(op, out, in) })
}

func (op rmsNormDiffOp) ownsResult()           {}
func (op rmsNormDiffOp) ReturnsPtr() bool      { return false }
func (op rmsNormDiffOp) CallsExtern() bool     { return false }
func (op rmsNormDiffOp) OverwritesInput() int  { return -1 }
func (op rmsNormDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op rmsNormDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op rmsNormDiffOp) String() string {
	return fmt.Sprintf("RMSNormDiff{wrt=%d, ε=%v}", op.wrt, op.epsilon)
}
func (op rmsNormDiffOp) DiffWRT(inputs int) []bool                  { return make([]bool, inputs) }
func (op rmsNormDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) { return nil, nyi("SymDiff", op) }

func rmsNormForwardF32(op rmsNormOp, out, x, scale []float32) {
	D := len(scale)
	if D == 0 || len(x) == 0 {
		return
	}
	rows := len(x) / D
	invD := 1.0 / float64(D)
	op.loops(op.serial).parallelFor(rows, grainOf(4*D), func(from, to int) {
		_ = scale[D-1]
		for r := from; r < to; r++ {
			off := r * D
			xr := x[off : off+D]
			or := out[off : off+D]
			_ = xr[D-1]
			_ = or[D-1]
			var s0, s1, s2, s3 float64
			i := 0
			for ; i+4 <= D; i += 4 {
				v0, v1, v2, v3 := float64(xr[i]), float64(xr[i+1]), float64(xr[i+2]), float64(xr[i+3])
				s0 += v0 * v0
				s1 += v1 * v1
				s2 += v2 * v2
				s3 += v3 * v3
			}
			sumSq := (s0 + s1) + (s2 + s3)
			for ; i < D; i++ {
				v := float64(xr[i])
				sumSq += v * v
			}
			invRMS := float32(1.0 / math.Sqrt(sumSq*invD+op.epsilon))
			i = 0
			for ; i+4 <= D; i += 4 {
				or[i] = xr[i] * invRMS * scale[i]
				or[i+1] = xr[i+1] * invRMS * scale[i+1]
				or[i+2] = xr[i+2] * invRMS * scale[i+2]
				or[i+3] = xr[i+3] * invRMS * scale[i+3]
			}
			for ; i < D; i++ {
				or[i] = xr[i] * invRMS * scale[i]
			}
		}
	})
}

func rmsNormForwardF64(op rmsNormOp, out, x, scale []float64) {
	D := len(scale)
	if D == 0 || len(x) == 0 {
		return
	}
	rows := len(x) / D
	invD := 1.0 / float64(D)
	op.loops(op.serial).parallelFor(rows, grainOf(4*D), func(from, to int) {
		for r := from; r < to; r++ {
			off := r * D
			xr := x[off : off+D]
			or := out[off : off+D]
			var sumSq float64
			for i := 0; i < D; i++ {
				sumSq += xr[i] * xr[i]
			}
			invRMS := 1.0 / math.Sqrt(sumSq*invD+op.epsilon)
			for i := 0; i < D; i++ {
				or[i] = xr[i] * invRMS * scale[i]
			}
		}
	})
}

func rmsNormBackwardF32(op rmsNormDiffOp, out []float32, in []*tensor.Dense) {
	grad := in[0].Float32s()
	x := in[1].Float32s()
	if op.wrt == 1 {
		D := len(out)
		clear(out)
		if D == 0 || len(x) == 0 {
			return
		}
		rows := len(x) / D
		invD := 1.0 / float64(D)
		for r := 0; r < rows; r++ {
			off := r * D
			var sumSq float64
			for i := 0; i < D; i++ {
				v := float64(x[off+i])
				sumSq += v * v
			}
			invRMS := 1.0 / math.Sqrt(sumSq*invD+op.epsilon)
			for i := 0; i < D; i++ {
				out[i] += float32(float64(grad[off+i]) * float64(x[off+i]) * invRMS)
			}
		}
		return
	}
	scale := in[2].Float32s()
	D := len(scale)
	if D == 0 || len(x) == 0 {
		return
	}
	rows := len(x) / D
	invD := 1.0 / float64(D)
	op.parallelFor(rows, grainOf(6*D), func(from, to int) {
		for r := from; r < to; r++ {
			off := r * D
			var sumSq, dot float64
			for i := 0; i < D; i++ {
				xv := float64(x[off+i])
				sumSq += xv * xv
				dot += float64(grad[off+i]) * float64(scale[i]) * xv
			}
			invRMS := 1.0 / math.Sqrt(sumSq*invD+op.epsilon)
			coeff := dot * invD * invRMS * invRMS * invRMS
			for i := 0; i < D; i++ {
				out[off+i] = float32(float64(grad[off+i])*float64(scale[i])*invRMS - float64(x[off+i])*coeff)
			}
		}
	})
}

func rmsNormBackwardF64(op rmsNormDiffOp, out []float64, in []*tensor.Dense) {
	grad := in[0].Float64s()
	x := in[1].Float64s()
	if op.wrt == 1 {
		D := len(out)
		clear(out)
		if D == 0 || len(x) == 0 {
			return
		}
		rows := len(x) / D
		invD := 1.0 / float64(D)
		for r := 0; r < rows; r++ {
			off := r * D
			var sumSq float64
			for i := 0; i < D; i++ {
				sumSq += x[off+i] * x[off+i]
			}
			invRMS := 1.0 / math.Sqrt(sumSq*invD+op.epsilon)
			for i := 0; i < D; i++ {
				out[i] += grad[off+i] * x[off+i] * invRMS
			}
		}
		return
	}
	scale := in[2].Float64s()
	D := len(scale)
	if D == 0 || len(x) == 0 {
		return
	}
	rows := len(x) / D
	invD := 1.0 / float64(D)
	op.parallelFor(rows, grainOf(6*D), func(from, to int) {
		for r := from; r < to; r++ {
			off := r * D
			var sumSq, dot float64
			for i := 0; i < D; i++ {
				sumSq += x[off+i] * x[off+i]
				dot += grad[off+i] * scale[i] * x[off+i]
			}
			invRMS := 1.0 / math.Sqrt(sumSq*invD+op.epsilon)
			coeff := dot * invD * invRMS * invRMS * invRMS
			for i := 0; i < D; i++ {
				out[off+i] = grad[off+i]*scale[i]*invRMS - x[off+i]*coeff
			}
		}
	})
}
