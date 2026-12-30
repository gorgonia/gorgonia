package gorgonia

import (
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// LayerNorm normalizes x over its last axis, and then multiplies it with scale and adds bias, which are vectors of the size of that axis.
// It's PyTorch's layer_norm for a normalized shape of one dimension. It runs on the CPU only.
//
// To normalize over the channels of BCHW images, transpose them to BHWC first.
func LayerNorm(x, scale, bias *Node, epsilon float64) (*Node, error) {
	return ApplyOp(layerNormOp{epsilon: epsilon, d: x.Dims(), serial: isSerialNode(x)}, x, scale, bias)
}

type layerNormOp struct {
	maxProcs

	epsilon float64
	d       int
	serial  bool
}

func (op layerNormOp) Arity() int { return 3 }

func (op layerNormOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, v := makeTensorType(op.d, a), makeTensorType(1, a)
	return hm.NewFnType(t, v, v, t)
}

func (op layerNormOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() < 1 {
		return nil, errors.New("Cannot normalize a scalar")
	}
	want := tensor.Shape{s[0][s[0].Dims()-1]}
	if !s[1].Eq(want) || !s[2].Eq(want) {
		return nil, errors.Errorf("Expected scale and bias to have shape %v for an input of shape %v. Got %v and %v", want, s[0], s[1], s[2])
	}
	return s[0].Clone(), nil
}

func (op layerNormOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op layerNormOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op layerNormOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { layerNorm(op, out, in) },
		func(out []float64, in []*tensor.Dense) { layerNorm(op, out, in) })
}

func (op layerNormOp) ownsResult()           {}
func (op layerNormOp) ReturnsPtr() bool      { return false }
func (op layerNormOp) CallsExtern() bool     { return false }
func (op layerNormOp) OverwritesInput() int  { return -1 }
func (op layerNormOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op layerNormOp) Hashcode() uint32      { return simpleHash(op) }
func (op layerNormOp) String() string {
	return fmt.Sprintf("LayerNorm{ε=%v, dims=%d}", op.epsilon, op.d)
}

func (op layerNormOp) DiffWRT(inputs int) []bool { return []bool{true, true, true} }

func (op layerNormOp) SymDiff(inputs Nodes, output, grad *Node) (retVal Nodes, err error) {
	if err = checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	x, scale := inputs[0], inputs[1]
	retVal = make(Nodes, 3)
	for i, children := range []Nodes{{grad, x, scale}, {grad, x}, {grad}} {
		if inputs[i].isEager() && !inputs[i].requiresGrad {
			continue
		}
		if retVal[i], err = ApplyOp(layerNormDiffOp{op, i}, children...); err != nil {
			return nil, err
		}
	}
	return retVal, nil
}

// layerNormDiffOp computes the gradient of one of the inputs: x (from grad, x and scale), scale (from grad and x) or bias (from grad).
type layerNormDiffOp struct {
	layerNormOp
	wrt int
}

func (op layerNormDiffOp) Arity() int { return 3 - op.wrt }

func (op layerNormDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t, v := makeTensorType(op.d, a), makeTensorType(1, a)
	switch op.wrt {
	case 0:
		return hm.NewFnType(t, t, v, t)
	case 1:
		return hm.NewFnType(t, t, v)
	}
	return hm.NewFnType(t, v)
}

func (op layerNormDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if op.wrt == 0 {
		return s[0].Clone(), nil
	}
	return tensor.Shape{s[0][s[0].Dims()-1]}, nil
}

func (op layerNormDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op layerNormDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op layerNormDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { layerNormDiff(op, out, in) },
		func(out []float64, in []*tensor.Dense) { layerNormDiff(op, out, in) })
}

func (op layerNormDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op layerNormDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op layerNormDiffOp) String() string {
	return fmt.Sprintf("%vDiff{wrt=%d}", op.layerNormOp, op.wrt)
}
func (op layerNormDiffOp) DiffWRT(inputs int) []bool                  { return make([]bool, inputs) }
func (op layerNormDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) { return nil, nyi("SymDiff", op) }

// rowMoments returns the mean of row, and the inverse of its standard deviation.
func rowMoments[T float](op layerNormOp, row []T) (mean, rstd T) {
	n := T(len(row))
	mean = sumOf(row) / n
	return mean, T(1 / math.Sqrt(float64(sumOfSquaredDiffs(row, mean)/n)+op.epsilon))
}

func layerNorm[T float](op layerNormOp, out []T, in []*tensor.Dense) {
	x, scale, bias := elemsOf[T](in[0]), elemsOf[T](in[1]), elemsOf[T](in[2])
	c := len(scale)
	if len(x) == 0 {
		return
	}
	if x32, ok := any(x).([]float32); ok {
		out32 := any(out).([]float32)
		sc32 := any(scale).([]float32)
		bi32 := any(bias).([]float32)
		eps32 := float32(op.epsilon)
		op.loops(op.serial).parallelFor(len(x32)/c, grainOf(2*c), func(from, to int) {
			for i := from; i < to; i++ {
				off := i * c
				simd.LayerNormRow(out32[off:off+c], x32[off:off+c], sc32, bi32, eps32)
			}
		})
		return
	}
	op.loops(op.serial).parallelFor(len(x)/c, grainOf(2*c), func(from, to int) {
		for i := from; i < to; i++ {
			row := chunk(x, i, c)
			mean, rstd := rowMoments(op, row)
			dst, scale, bias := chunk(out, i, c)[:len(row)], scale[:len(row)], bias[:len(row)]
			for j, v := range row {
				dst[j] = (v-mean)*rstd*scale[j] + bias[j]
			}
		}
	})
}

func layerNormDiff[T float](op layerNormDiffOp, out []T, in []*tensor.Dense) {
	grad := elemsOf[T](in[0])
	c := in[0].Shape()[op.d-1]
	if op.wrt > 0 {
		var x []T
		if op.wrt == 1 {
			x = elemsOf[T](in[1])
		}
		sumRows(op.maxProcs, out, len(grad)/maxInt(c, 1), 3*c, func(sum []T, i int) {
			g := chunk(grad, i, c)
			if x == nil {
				addTo(sum, g)
				return
			}
			row := chunk(x, i, c)
			mean, rstd := rowMoments(op.layerNormOp, row)
			g, sum = g[:len(row)], sum[:len(row)]
			for j, v := range row {
				sum[j] += (v - mean) * rstd * g[j]
			}
		})
		return
	}
	if len(grad) == 0 {
		return
	}

	x, scale := elemsOf[T](in[1]), elemsOf[T](in[2])
	op.parallelFor(len(x)/c, grainOf(4*c), func(from, to int) {
		for i := from; i < to; i++ {
			row, g, dst := chunk(x, i, c), chunk(grad, i, c), chunk(out, i, c)
			mean, rstd := rowMoments(op.layerNormOp, row)
			// With g' = g·scale and the normalized row z: dx = (g' - mean(g') - z·mean(g'·z)) / σ
			g, dst, scale := g[:len(row)], dst[:len(row)], scale[:len(row)]
			var sum, sumZ T
			for j, v := range row {
				gs := g[j] * scale[j]
				dst[j] = gs
				sum += gs
				sumZ += gs * (v - mean)
			}
			gMean := sum / T(c)
			slope := sumZ * rstd * rstd / T(c)
			for j, v := range row {
				dst[j] = (dst[j] - gMean - (v-mean)*slope) * rstd
			}
		}
	})
}

// sumOfSquaredDiffs returns Σ(a - mean)².
func sumOfSquaredDiffs[T float](a []T, mean T) T {
	var s0, s1, s2, s3 T
	i := 0
	for ; i+4 <= len(a); i += 4 {
		d0, d1, d2, d3 := a[i]-mean, a[i+1]-mean, a[i+2]-mean, a[i+3]-mean
		s0 += d0 * d0
		s1 += d1 * d1
		s2 += d2 * d2
		s3 += d3 * d3
	}
	for ; i < len(a); i++ {
		d := a[i] - mean
		s0 += d * d
	}
	return s0 + s1 + s2 + s3
}

// sumRows writes the sum of what add adds to sum for each of the n rows to out.
// The rows are cut into a fixed number of parts, so that the result doesn't depend on the number of processors.
func sumRows[T float](p maxProcs, out []T, n, opsPerRow int, add func(sum []T, row int)) {
	clear(out)
	parts := minInt(16, n/grainOf(opsPerRow)+1)
	sums := make([]T, (parts-1)*len(out))
	p.parallelFor(parts, 1, func(from, to int) {
		for p := from; p < to; p++ {
			sum := out
			if p > 0 {
				sum = chunk(sums, p-1, len(out))
			}
			for i := p * n / parts; i < (p+1)*n/parts; i++ {
				add(sum, i)
			}
		}
	})
	for p := 1; p < parts; p++ {
		addTo(out, chunk(sums, p-1, len(out)))
	}
}
