package gorgonia

import (
	"fmt"
	"hash"
	"math/bits"
	"sync"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/qgemm"
	"gorgonia.org/tensor"
)

// QWeights holds static per-channel symmetrically quantized INT8 weights and
// bias pre-packed for ARM64 SDOT GEMM.
type QWeights struct {
	pw    *qgemm.PackedWeights
	shape tensor.Shape
}

// Unbind detaches any bound values from the given nodes so Go's GC can reclaim
// large parameter buffers (e.g. after packing float32 weights into QWeights).
func Unbind(nodes ...*Node) {
	for _, n := range nodes {
		if n != nil {
			n.boundTo = nil
		}
	}
}

// PackQWeights quantizes float32 weights (shape [OC, IC, KH, KW] for Conv2d or
// [Out, In] for Linear) and optional bias ([OC] / [Out]) into pre-packed INT8
// SDOT panels.
func PackQWeights(w, bias *tensor.Dense) (*QWeights, error) {
	if w == nil || w.Dtype() != Float32 {
		return nil, errors.Errorf("PackQWeights requires float32 weights")
	}
	sh := w.Shape()
	if sh.Dims() != 2 && sh.Dims() != 4 {
		return nil, errors.Errorf("PackQWeights expects 2D or 4D weights, got %v", sh)
	}
	m := sh[0]
	k := w.Size() / m
	var bData []float32
	if bias != nil {
		if bias.Dtype() != Float32 || bias.Size() != m {
			return nil, errors.Errorf("PackQWeights bias shape %v does not match out channels %d", bias.Shape(), m)
		}
		bData = bias.Float32s()
	}
	return &QWeights{
		pw:    qgemm.PackWeightsF32(w.Float32s(), bData, m, k),
		shape: sh.Clone(),
	}, nil
}

// QConv2d performs quantized 2D convolution (groups=1, dynamic per-tensor INT8
// activation quantization x static per-channel INT8 weights) with fused bias
// and optional trailing ReLU.
func QConv2d(im *Node, qw *QWeights, pad, stride, dilation []int, relu bool) (*Node, error) {
	if qw == nil || qw.shape.Dims() != 4 {
		return nil, errors.Errorf("QConv2d requires 4D QWeights")
	}
	op := qConv2dOp{
		qw:       qw,
		pad:      [2]int{0, 0},
		stride:   [2]int{1, 1},
		dilation: [2]int{1, 1},
		relu:     relu,
	}
	for _, p := range []struct {
		name string
		from []int
		to   *[2]int
		min  int
	}{{"pad", pad, &op.pad, 0}, {"stride", stride, &op.stride, 1}, {"dilation", dilation, &op.dilation, 1}} {
		if p.from == nil {
			continue
		}
		if len(p.from) != 2 || p.from[0] < p.min || p.from[1] < p.min {
			return nil, errors.Errorf("QConv2d: invalid %s %v", p.name, p.from)
		}
		copy(p.to[:], p.from)
	}
	return ApplyOp(op, im)
}

type qConv2dOp struct {
	qw                    *QWeights
	pad, stride, dilation [2]int
	relu                  bool
}

func (op qConv2dOp) Arity() int { return 1 }
func (op qConv2dOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(4, a)
	return hm.NewFnType(t, t)
}

func (op qConv2dOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	im := s[0]
	f := op.qw.shape
	if im.Dims() != 4 || im[1] != f[1] {
		return nil, errors.Errorf("QConv2d shape mismatch: im=%v filter=%v", im, f)
	}
	oh := (im[2]+2*op.pad[0]-op.dilation[0]*(f[2]-1)-1)/op.stride[0] + 1
	ow := (im[3]+2*op.pad[1]-op.dilation[1]*(f[3]-1)-1)/op.stride[1] + 1
	if oh <= 0 || ow <= 0 {
		return nil, errors.Errorf("QConv2d invalid output shape: oh=%d ow=%d", oh, ow)
	}
	return tensor.Shape{im[0], f[0], oh, ow}, nil
}

func (op qConv2dOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op qConv2dOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { qConvForward(op, out, in[0]) },
		func(out []float64, in []*tensor.Dense) { panic("QConv2d only supports float32") })
}

func (op qConv2dOp) ownsResult()           {}
func (op qConv2dOp) ReturnsPtr() bool      { return false }
func (op qConv2dOp) CallsExtern() bool     { return false }
func (op qConv2dOp) OverwritesInput() int  { return -1 }
func (op qConv2dOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op qConv2dOp) Hashcode() uint32      { return simpleHash(op) }
func (op qConv2dOp) String() string {
	return fmt.Sprintf("QConv2d{filter=%v, pad=%v, stride=%v, dil=%v, relu=%t}", op.qw.shape, op.pad, op.stride, op.dilation, op.relu)
}

var (
	qImI8Pools   [28]sync.Pool
	qColsI8Pools [28]sync.Pool
	qTmpF32Pools [28]sync.Pool
)

func qBucketIdx(n int) int {
	if n <= 1 {
		return 0
	}
	idx := bits.Len(uint(n - 1))
	if idx >= 28 {
		return 27
	}
	return idx
}

func borrowQBufI8(pools *[28]sync.Pool, n int) (*[]int8, int) {
	idx := qBucketIdx(n)
	if p, ok := pools[idx].Get().(*[]int8); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]int8, n, capN)
	return &b, idx
}

func borrowQTmpF32(n int) (*[]float32, int) {
	idx := qBucketIdx(n)
	if p, ok := qTmpF32Pools[idx].Get().(*[]float32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]float32, n, capN)
	return &b, idx
}

// quantizeParallel quantizes src -> dst in parallel using 16-wide NEON.
func quantizeParallel(dst []int8, src []float32) float32 {
	n := len(src)
	if n == 0 {
		return 0
	}
	if n < 65536 {
		return qgemm.QuantizeSymF32(dst, src)
	}
	// Parallel max-abs reduction
	const chunk = 65536
	nChunks := (n + chunk - 1) / chunk
	maxes := make([]float32, nChunks)
	parallelFor(nChunks, 1, func(from, to int) {
		for ci := from; ci < to; ci++ {
			a := ci * chunk
			b := a + chunk
			if b > n {
				b = n
			}
			maxes[ci] = qgemm.MaxAbs(src[a:b])
		}
	})
	var maxAbs float32
	for _, v := range maxes {
		if v > maxAbs {
			maxAbs = v
		}
	}
	if maxAbs == 0 {
		clear(dst[:n])
		return 0
	}
	scale := maxAbs / 127.0
	invScale := 127.0 / maxAbs
	parallelFor(nChunks, 1, func(from, to int) {
		for ci := from; ci < to; ci++ {
			a := ci * chunk
			b := a + chunk
			if b > n {
				b = n
			}
			qgemm.QuantizeSymF32WithScale(dst[a:b], src[a:b], invScale)
		}
	})
	return scale
}

func qConvForward(op qConv2dOp, out []float32, imTensor *tensor.Dense) {
	sh := imTensor.Shape()
	f := op.qw.shape
	n, ic, h, w := sh[0], sh[1], sh[2], sh[3]
	oc, kh, kw := f[0], f[2], f[3]
	oh := (h+2*op.pad[0]-op.dilation[0]*(kh-1)-1)/op.stride[0] + 1
	ow := (w+2*op.pad[1]-op.dilation[1]*(kw-1)-1)/op.stride[1] + 1
	size := oh * ow
	ks := ic * kh * kw

	imF32 := imTensor.Float32s()
	imI8Buf, imI8Idx := borrowQBufI8(&qImI8Pools, len(imF32))
	imI8 := *imI8Buf
	imScale := quantizeParallel(imI8, imF32)

	pointwise := kh == 1 && kw == 1 && op.stride == [2]int{1, 1} && op.pad == [2]int{0, 0}
	if pointwise {
		for bi := 0; bi < n; bi++ {
			src := imI8[bi*ic*size : (bi+1)*ic*size]
			dst := out[bi*oc*size : (bi+1)*oc*size]
			qgemm.GemmPackedPar(op.qw.pw, src, size, false, imScale, size, dst, size, op.relu, parallelFor)
		}
		qImI8Pools[imI8Idx].Put(imI8Buf)
		return
	}

	// 8 MB int8 im2cols strip holds 4x more rows than float32!
	const maxColsBytes = 8 << 20
	stripH := oh
	if rowBytes := ks * ow; rowBytes > 0 && ks*size > maxColsBytes {
		stripH = maxColsBytes / rowBytes
		if stripH < 1 {
			stripH = 1
		}
		if stripH > oh {
			stripH = oh
		}
	}

	colsBuf, colsIdx := borrowQBufI8(&qColsI8Pools, ks*stripH*ow)
	for bi := 0; bi < n; bi++ {
		imSlice := imI8[bi*ic*h*w : (bi+1)*ic*h*w]
		dst := out[bi*oc*size : (bi+1)*oc*size]
		for yStart := 0; yStart < oh; yStart += stripH {
			yEnd := yStart + stripH
			if yEnd > oh {
				yEnd = oh
			}
			stripSize := (yEnd - yStart) * ow
			cols := (*colsBuf)[:ks*stripSize]
			im2colsStripI8(ic, h, w, kh, kw, oh, ow, op.pad, op.stride, op.dilation, imSlice, cols, yStart, yEnd)
			qgemm.GemmPackedPar(op.qw.pw, cols, stripSize, false, imScale, stripSize, dst[yStart*ow:], size, op.relu, parallelFor)
		}
	}
	qColsI8Pools[colsIdx].Put(colsBuf)
	qImI8Pools[imI8Idx].Put(imI8Buf)
}

func im2colsStripI8(ic, h, w, kh, kw, oh, ow int, pad, stride, dil [2]int, im, cols []int8, yStart, yEnd int) {
	stripH := yEnd - yStart
	stripSize := stripH * ow
	inside := func(size, outLen, pad, stride, dil, k int) (from, to, start int) {
		offset := k*dil - pad
		if offset < 0 {
			from = (-offset + stride - 1) / stride
		}
		if last := size - 1 - offset; last >= 0 {
			to = last/stride + 1
		}
		if to > outLen {
			to = outLen
		}
		if from > to {
			from = to
		}
		return from, to, from*stride + offset
	}
	parallelFor(ic, grainOf(kh*kw*stripSize/4), func(from, to int) {
		for ch := from; ch < to; ch++ {
			inCh := im[ch*h*w : (ch+1)*h*w]
			for ky := 0; ky < kh; ky++ {
				y0, y1, sy0 := inside(h, oh, pad[0], stride[0], dil[0], ky)
				if y0 < yStart {
					sy0 += (yStart - y0) * stride[0]
					y0 = yStart
				}
				if y1 > yEnd {
					y1 = yEnd
				}
				if y0 > y1 {
					y0 = y1
				}
				for kx := 0; kx < kw; kx++ {
					x0, x1, sx0 := inside(w, ow, pad[1], stride[1], dil[1], kx)
					col := cols[((ch*kh+ky)*kw+kx)*stripSize : ((ch*kh+ky)*kw+kx+1)*stripSize]
					if y0 > yStart {
						clear(col[:(y0-yStart)*ow])
					}
					if y1 < yEnd {
						clear(col[(y1-yStart)*ow:])
					}
					for y, sy := y0, sy0; y < y1; y, sy = y+1, sy+stride[0] {
						row := col[(y-yStart)*ow : (y-yStart+1)*ow]
						if x0 > 0 {
							clear(row[:x0])
						}
						if x1 < ow {
							clear(row[x1:])
						}
						if stride[1] == 1 {
							copy(row[x0:x1], inCh[sy*w+sx0:sy*w+sx0+(x1-x0)])
						} else {
							for x, sx := x0, sx0; x < x1; x, sx = x+1, sx+stride[1] {
								row[x] = inCh[sy*w+sx]
							}
						}
					}
				}
			}
		}
	})
}

// QLinear computes Y = X @ W^T + bias (+ optional ReLU) for 2D float32 input
// X [S, In] and pre-packed INT8 weights W [Out, In].
func QLinear(x *Node, qw *QWeights, relu bool) (*Node, error) {
	if qw == nil || qw.shape.Dims() != 2 {
		return nil, errors.Errorf("QLinear requires 2D QWeights")
	}
	return ApplyOp(qLinearOp{qw: qw, relu: relu}, x)
}

type qLinearOp struct {
	qw   *QWeights
	relu bool
}

func (op qLinearOp) Arity() int { return 1 }
func (op qLinearOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(2, a)
	return hm.NewFnType(t, t)
}

func (op qLinearOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() != 2 || s[0][1] != op.qw.shape[1] {
		return nil, errors.Errorf("QLinear shape mismatch: x=%v w=%v", s[0], op.qw.shape)
	}
	return tensor.Shape{s[0][0], op.qw.shape[0]}, nil
}

func (op qLinearOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op qLinearOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			xT := in[0]
			sq, inDim := xT.Shape()[0], xT.Shape()[1]
			outDim := op.qw.shape[0]
			xF32 := xT.Float32s()
			xI8Buf, xI8Idx := borrowQBufI8(&qImI8Pools, len(xF32))
			xI8 := *xI8Buf
			xScale := quantizeParallel(xI8, xF32)

			// Compute outT [outDim, sq] = W [outDim, inDim] @ X^T [inDim, sq]
			tmpBuf, tmpIdx := borrowQTmpF32(outDim * sq)
			tmp := *tmpBuf
			qgemm.GemmPackedPar(op.qw.pw, xI8, inDim, true, xScale, sq, tmp, sq, op.relu, parallelFor)
			qImI8Pools[xI8Idx].Put(xI8Buf)

			// Transpose [outDim, sq] -> [sq, outDim]
			parallelFor(sq, grainOf(outDim/4), func(from, to int) {
				for r := from; r < to; r++ {
					dst := out[r*outDim : (r+1)*outDim]
					for c := 0; c < outDim; c++ {
						dst[c] = tmp[c*sq+r]
					}
				}
			})
			qTmpF32Pools[tmpIdx].Put(tmpBuf)
		},
		func(out []float64, in []*tensor.Dense) { panic("QLinear only supports float32") })
}

func (op qLinearOp) ownsResult()           {}
func (op qLinearOp) ReturnsPtr() bool      { return false }
func (op qLinearOp) CallsExtern() bool     { return false }
func (op qLinearOp) OverwritesInput() int  { return -1 }
func (op qLinearOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op qLinearOp) Hashcode() uint32      { return simpleHash(op) }
func (op qLinearOp) String() string {
	return fmt.Sprintf("QLinear{w=%v, relu=%t}", op.qw.shape, op.relu)
}
