package gorgonia

import (
	"fmt"
	"hash"
	"sync"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// DepthwiseConv2dBHWC applies a 2D depthwise convolution directly to a BHWC
// tensor x of shape [N, H, W, C] using PyTorch-layout depthwise filter weights
// w of shape [C, 1, kH, kW] and optional bias of shape [C], returning a BHWC
// tensor [N, oH, oW, C].
//
// Operating directly in BHWC avoids paired BHWC<->BCHW transposes in
// channel-last architectures such as ConvNeXt and ConvNeXt V2 while
// vectorizing across contiguous channels with ARM64 NEON FMA.
func DepthwiseConv2dBHWC(x, w, bias *Node, pad, stride []int) (*Node, error) {
	if x == nil || w == nil {
		return nil, errors.Errorf("DepthwiseConv2dBHWC: nil input or filter")
	}
	p := [2]int{0, 0}
	if len(pad) == 2 {
		p = [2]int{pad[0], pad[1]}
	} else if len(pad) != 0 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC: pad must have 0 or 2 elements, got %d", len(pad))
	}
	s := [2]int{1, 1}
	if len(stride) == 2 {
		s = [2]int{stride[0], stride[1]}
	} else if len(stride) != 0 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC: stride must have 0 or 2 elements, got %d", len(stride))
	}
	if p[0] < 0 || p[1] < 0 || s[0] < 1 || s[1] < 1 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC: invalid pad=%v stride=%v", p, s)
	}
	op := dwConv2dBHWCOp{pad: p, stride: s, hasBias: bias != nil, serial: isSerialNode(x)}
	if bias != nil {
		return ApplyOp(op, x, w, bias)
	}
	return ApplyOp(op, x, w)
}

type dwConv2dBHWCOp struct {
	maxProcs

	pad, stride [2]int
	hasBias     bool
	serial      bool
}

func (op dwConv2dBHWCOp) Arity() int {
	if op.hasBias {
		return 3
	}
	return 2
}

func (op dwConv2dBHWCOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t4 := makeTensorType(4, a)
	if op.hasBias {
		return hm.NewFnType(t4, t4, makeTensorType(1, a), t4)
	}
	return hm.NewFnType(t4, t4, t4)
}

func (op dwConv2dBHWCOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	x, f := s[0], s[1]
	if x.Dims() != 4 || f.Dims() != 4 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC expects 4D input and filter, got %v and %v", x, f)
	}
	n, h, w, c := x[0], x[1], x[2], x[3]
	oc, ic, kh, kw := f[0], f[1], f[2], f[3]
	if oc != c || ic != 1 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC filter %v incompatible with BHWC channels %d (expected [%d, 1, kH, kW])", f, c, c)
	}
	if op.hasBias && (s[2].Dims() != 1 || s[2][0] != c) {
		return nil, errors.Errorf("DepthwiseConv2dBHWC bias %v does not match channels %d", s[2], c)
	}
	if h+2*op.pad[0] < kh || w+2*op.pad[1] < kw {
		return nil, errors.Errorf("DepthwiseConv2dBHWC kernel %dx%d exceeds padded input %dx%d (pad %v)", kh, kw, h+2*op.pad[0], w+2*op.pad[1], op.pad)
	}
	oh := (h+2*op.pad[0]-kh)/op.stride[0] + 1
	ow := (w+2*op.pad[1]-kw)/op.stride[1] + 1
	if oh < 1 || ow < 1 {
		return nil, errors.Errorf("DepthwiseConv2dBHWC invalid output spatial size %dx%d for input %v filter %v pad %v stride %v", oh, ow, x, f, op.pad, op.stride)
	}
	return tensor.Shape{n, oh, ow, c}, nil
}

var dwKernelF32Pool sync.Pool

func borrowDWKernelF32(n int) *[]float32 {
	if p, ok := dwKernelF32Pool.Get().(*[]float32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p
	}
	b := make([]float32, n)
	return &b
}

func (op dwConv2dBHWCOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op dwConv2dBHWCOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op dwConv2dBHWCOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			dwConvBHWCForwardF32(op, out, in)
		},
		func(out []float64, in []*tensor.Dense) {
			dwConvBHWCForwardF64(op, out, in)
		})
}

func dwConvBHWCForwardF32(op dwConv2dBHWCOp, out []float32, in []*tensor.Dense) {
	xSh := in[0].Shape()
	wSh := in[1].Shape()
	n, h, w, c := xSh[0], xSh[1], xSh[2], xSh[3]
	kh, kw := wSh[2], wSh[3]
	oh := (h+2*op.pad[0]-kh)/op.stride[0] + 1
	ow := (w+2*op.pad[1]-kw)/op.stride[1] + 1

	xData := in[0].Float32s()
	wData := in[1].Float32s()
	var bData []float32
	if op.hasBias {
		bData = in[2].Float32s()
	}

	// Transpose filter [C, 1, kH, kW] -> [kH, kW, C] once (tiny: 18-150 KB, L1/L2-resident).
	kSize := kh * kw
	wBuf := borrowDWKernelF32(kSize * c)
	wKC := *wBuf
	for ch := 0; ch < c; ch++ {
		src := wData[ch*kSize : (ch+1)*kSize]
		for k := 0; k < kSize; k++ {
			wKC[k*c+ch] = src[k]
		}
	}

	inRowStride := w * c
	wRowStride := kw * c
	inBatchStride := h * inRowStride
	outBatchStride := oh * ow * c
	padH, padW := op.pad[0], op.pad[1]
	strH, strW := op.stride[0], op.stride[1]

	totalRows := n * oh
	op.loops(op.serial).parallelFor(totalRows, grainOf(max(1, ow*c*kSize/8)), func(from, to int) {
		for rowIdx := from; rowIdx < to; rowIdx++ {
			bi := rowIdx / oh
			oy := rowIdx % oh
			inBatch := xData[bi*inBatchStride : (bi+1)*inBatchStride]
			outRow := out[bi*outBatchStride+oy*ow*c : bi*outBatchStride+(oy+1)*ow*c]

			iyStart := oy*strH - padH
			ky0 := 0
			if iyStart < 0 {
				ky0 = -iyStart
			}
			ky1 := kh
			if iyStart+kh > h {
				ky1 = h - iyStart
			}
			kRows := ky1 - ky0
			iy0 := iyStart + ky0

			for ox := 0; ox < ow; {
				ixStart := ox*strW - padW
				if strW == 1 && kRows > 0 && ox+4 <= ow && ixStart >= 0 && ixStart+kw+3 <= w {
					inOff := (iy0*w + ixStart) * c
					wOff := ky0 * kw * c
					simd.DWConvBHWC4Pixels(outRow[ox*c:(ox+4)*c], inBatch[inOff:], wKC[wOff:], bData, c, kRows, kw, inRowStride, wRowStride)
					ox += 4
					continue
				}
				kx0 := 0
				if ixStart < 0 {
					kx0 = -ixStart
				}
				kx1 := kw
				if ixStart+kw > w {
					kx1 = w - ixStart
				}
				kCols := kx1 - kx0
				ix0 := ixStart + kx0
				dst := outRow[ox*c : (ox+1)*c]
				if kRows <= 0 || kCols <= 0 {
					simd.DWConvBHWCPixel(dst, nil, nil, bData, c, 0, 0, 0, 0)
					ox++
					continue
				}
				inOff := (iy0*w + ix0) * c
				wOff := (ky0*kw + kx0) * c
				simd.DWConvBHWCPixel(dst, inBatch[inOff:], wKC[wOff:], bData, c, kRows, kCols, inRowStride, wRowStride)
				ox++
			}
		}
	})
	dwKernelF32Pool.Put(wBuf)
}

func dwConvBHWCForwardF64(op dwConv2dBHWCOp, out []float64, in []*tensor.Dense) {
	xSh := in[0].Shape()
	wSh := in[1].Shape()
	n, h, w, c := xSh[0], xSh[1], xSh[2], xSh[3]
	kh, kw := wSh[2], wSh[3]
	oh := (h+2*op.pad[0]-kh)/op.stride[0] + 1
	ow := (w+2*op.pad[1]-kw)/op.stride[1] + 1

	xData := in[0].Float64s()
	wData := in[1].Float64s()
	var bData []float64
	if op.hasBias {
		bData = in[2].Float64s()
	}

	kSize := kh * kw
	wKC := make([]float64, kSize*c)
	for ch := 0; ch < c; ch++ {
		src := wData[ch*kSize : (ch+1)*kSize]
		for k := 0; k < kSize; k++ {
			wKC[k*c+ch] = src[k]
		}
	}

	padH, padW := op.pad[0], op.pad[1]
	strH, strW := op.stride[0], op.stride[1]
	for bi := 0; bi < n; bi++ {
		inBatch := xData[bi*h*w*c : (bi+1)*h*w*c]
		outBatch := out[bi*oh*ow*c : (bi+1)*oh*ow*c]
		for oy := 0; oy < oh; oy++ {
			for ox := 0; ox < ow; ox++ {
				dst := outBatch[(oy*ow+ox)*c : (oy*ow+ox+1)*c]
				if bData != nil {
					copy(dst, bData)
				} else {
					clear(dst)
				}
				for ky := 0; ky < kh; ky++ {
					iy := oy*strH - padH + ky
					if iy < 0 || iy >= h {
						continue
					}
					for kx := 0; kx < kw; kx++ {
						ix := ox*strW - padW + kx
						if ix < 0 || ix >= w {
							continue
						}
						is := inBatch[(iy*w+ix)*c : (iy*w+ix+1)*c]
						ws := wKC[(ky*kw+kx)*c : (ky*kw+kx+1)*c]
						for ch := 0; ch < c; ch++ {
							dst[ch] += is[ch] * ws[ch]
						}
					}
				}
			}
		}
	}
}

func (op dwConv2dBHWCOp) ownsResult()          {}
func (op dwConv2dBHWCOp) ReturnsPtr() bool     { return false }
func (op dwConv2dBHWCOp) CallsExtern() bool    { return false }
func (op dwConv2dBHWCOp) OverwritesInput() int { return -1 }

func (op dwConv2dBHWCOp) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "DepthwiseConv2dBHWC{pad=%v,stride=%v,bias=%t}", op.pad, op.stride, op.hasBias)
}
func (op dwConv2dBHWCOp) Hashcode() uint32 { return simpleHash(op) }
func (op dwConv2dBHWCOp) String() string {
	return fmt.Sprintf("DepthwiseConv2dBHWC{pad=%v, stride=%v}", op.pad, op.stride)
}

func (op dwConv2dBHWCOp) DiffWRT(inputs int) []bool {
	if err := checkArity(op, inputs); err != nil {
		panic(err)
	}
	res := make([]bool, inputs)
	for i := range res {
		res[i] = true
	}
	return res
}

func (op dwConv2dBHWCOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	xBHWC, filter := inputs[0], inputs[1]
	retVal := make(Nodes, len(inputs))
	for i := range inputs {
		if inputs[i].isEager() && !inputs[i].requiresGrad {
			continue
		}
		diff := dwConv2dBHWCDiffOp{dwConv2dBHWCOp: op, wrt: i}
		var children Nodes
		switch i {
		case 0:
			copy(diff.shape[:], xBHWC.Shape())
			children = Nodes{grad, filter}
		case 1:
			copy(diff.shape[:], filter.Shape())
			children = Nodes{xBHWC, grad}
		case 2:
			diff.shape[0] = inputs[2].Shape()[0]
			children = Nodes{grad}
		}
		g, err := ApplyOp(diff, children...)
		if err != nil {
			return nil, err
		}
		retVal[i] = g
	}
	return retVal, nil
}

type dwConv2dBHWCDiffOp struct {
	dwConv2dBHWCOp
	wrt   int
	shape [4]int
}

func (op dwConv2dBHWCDiffOp) Arity() int {
	if op.wrt == 2 {
		return 1
	}
	return 2
}

func (op dwConv2dBHWCDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t4 := makeTensorType(4, a)
	if op.wrt == 2 {
		return hm.NewFnType(t4, makeTensorType(1, a))
	}
	return hm.NewFnType(t4, t4, t4)
}

func (op dwConv2dBHWCDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	if _, err := shapesOf(op, inputs); err != nil {
		return nil, err
	}
	if op.wrt == 2 {
		return tensor.Shape{op.shape[0]}, nil
	}
	return tensor.Shape(op.shape[:]).Clone(), nil
}

func (op dwConv2dBHWCDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op dwConv2dBHWCDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op dwConv2dBHWCDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { dwConvBHWCBackwardF32(op, out, in) },
		func(out []float64, in []*tensor.Dense) { dwConvBHWCBackward(op, out, in) })
}

func (op dwConv2dBHWCDiffOp) ownsResult()          {}
func (op dwConv2dBHWCDiffOp) ReturnsPtr() bool     { return false }
func (op dwConv2dBHWCDiffOp) CallsExtern() bool    { return false }
func (op dwConv2dBHWCDiffOp) OverwritesInput() int { return -1 }
func (op dwConv2dBHWCDiffOp) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "DepthwiseConv2dBHWCDiff{wrt=%d,pad=%v,stride=%v,shape=%v}", op.wrt, op.pad, op.stride, op.shape)
}
func (op dwConv2dBHWCDiffOp) Hashcode() uint32 { return simpleHash(op) }
func (op dwConv2dBHWCDiffOp) String() string {
	return fmt.Sprintf("DepthwiseConv2dBHWCDiff{wrt=%d, pad=%v, stride=%v}", op.wrt, op.pad, op.stride)
}
func (op dwConv2dBHWCDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }
func (op dwConv2dBHWCDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

func dwConvBHWCBackwardF32(op dwConv2dBHWCDiffOp, out []float32, in []*tensor.Dense) {
	padH, padW := op.pad[0], op.pad[1]
	strH, strW := op.stride[0], op.stride[1]

	switch op.wrt {
	case 2: // bias gradient [C] from grad [N, oH, oW, C]
		grad := in[0].Float32s()
		c := op.shape[0]
		clear(out)
		if c == 0 || len(grad) == 0 {
			return
		}
		rows := len(grad) / c
		for r := 0; r < rows; r++ {
			gr := grad[r*c : (r+1)*c]
			_ = gr[c-1]
			_ = out[c-1]
			ch := 0
			for ; ch+4 <= c; ch += 4 {
				out[ch] += gr[ch]
				out[ch+1] += gr[ch+1]
				out[ch+2] += gr[ch+2]
				out[ch+3] += gr[ch+3]
			}
			for ; ch < c; ch++ {
				out[ch] += gr[ch]
			}
		}

	case 0: // input gradient [N, H, W, C] from grad [N, oH, oW, C] and filter [C, 1, kH, kW]
		grad := in[0].Float32s()
		filt := in[1].Float32s()
		gSh, fSh := in[0].Shape(), in[1].Shape()
		n, oh, ow, c := gSh[0], gSh[1], gSh[2], gSh[3]
		h, w := op.shape[1], op.shape[2]
		kh, kw := fSh[2], fSh[3]
		kSize := kh * kw

		if strH == 1 && strW == 1 {
			// When stride == [1, 1], dx is an exact BHWC depthwise convolution of grad
			// with the 180-degree spatially flipped filter, reusing ARM64 NEON kernels.
			wBuf := borrowDWKernelF32(kSize * c)
			wFlip := *wBuf
			for ch := 0; ch < c; ch++ {
				src := filt[ch*kSize : (ch+1)*kSize]
				for ky := 0; ky < kh; ky++ {
					for kx := 0; kx < kw; kx++ {
						fk := (kh-1-ky)*kw + (kw - 1 - kx)
						wFlip[fk*c+ch] = src[ky*kw+kx]
					}
				}
			}
			invPadH := kh - 1 - padH
			invPadW := kw - 1 - padW
			gRowStride := ow * c
			wRowStride := kw * c
			gBatchStride := oh * gRowStride
			oBatchStride := h * w * c
			totalRows := n * h
			op.loops(op.serial).parallelFor(totalRows, grainOf(max(1, w*c*kSize/8)), func(from, to int) {
				for rowIdx := from; rowIdx < to; rowIdx++ {
					bi := rowIdx / h
					iy := rowIdx % h
					gBatch := grad[bi*gBatchStride : (bi+1)*gBatchStride]
					oRow := out[bi*oBatchStride+iy*w*c : bi*oBatchStride+(iy+1)*w*c]

					oyStart := iy - invPadH
					ky0 := 0
					if oyStart < 0 {
						ky0 = -oyStart
					}
					ky1 := kh
					if oyStart+kh > oh {
						ky1 = oh - oyStart
					}
					kRows := ky1 - ky0
					oy0 := oyStart + ky0

					for ix := 0; ix < w; {
						oxStart := ix - invPadW
						if kRows > 0 && ix+4 <= w && oxStart >= 0 && oxStart+kw+3 <= ow {
							gOff := (oy0*ow + oxStart) * c
							wOff := ky0 * kw * c
							simd.DWConvBHWC4Pixels(oRow[ix*c:(ix+4)*c], gBatch[gOff:], wFlip[wOff:], nil, c, kRows, kw, gRowStride, wRowStride)
							ix += 4
							continue
						}
						kx0 := 0
						if oxStart < 0 {
							kx0 = -oxStart
						}
						kx1 := kw
						if oxStart+kw > ow {
							kx1 = ow - oxStart
						}
						kCols := kx1 - kx0
						ox0 := oxStart + kx0
						dst := oRow[ix*c : (ix+1)*c]
						if kRows <= 0 || kCols <= 0 {
							clear(dst)
							ix++
							continue
						}
						gOff := (oy0*ow + ox0) * c
						wOff := (ky0*kw + kx0) * c
						simd.DWConvBHWCPixel(dst, gBatch[gOff:], wFlip[wOff:], nil, c, kRows, kCols, gRowStride, wRowStride)
						ix++
					}
				}
			})
			dwKernelF32Pool.Put(wBuf)
			return
		}

		// Strided path: parallelize across n*h rows with contiguous channel accumulation.
		wBuf := borrowDWKernelF32(kSize * c)
		wKC := *wBuf
		for ch := 0; ch < c; ch++ {
			src := filt[ch*kSize : (ch+1)*kSize]
			for k := 0; k < kSize; k++ {
				wKC[k*c+ch] = src[k]
			}
		}
		totalRows := n * h
		op.loops(op.serial).parallelFor(totalRows, grainOf(max(1, w*c*kSize/8)), func(from, to int) {
			for rowIdx := from; rowIdx < to; rowIdx++ {
				bi := rowIdx / h
				iy := rowIdx % h
				gBatch := grad[bi*oh*ow*c : (bi+1)*oh*ow*c]
				oRow := out[(bi*h+iy)*w*c : (bi*h+iy+1)*w*c]
				clear(oRow)
				for ky := 0; ky < kh; ky++ {
					oyNum := iy + padH - ky
					if oyNum < 0 || oyNum%strH != 0 {
						continue
					}
					oy := oyNum / strH
					if oy >= oh {
						continue
					}
					gRow := gBatch[oy*ow*c : (oy+1)*ow*c]
					for kx := 0; kx < kw; kx++ {
						ws := wKC[(ky*kw+kx)*c : (ky*kw+kx+1)*c]
						_ = ws[c-1]
						for ix := 0; ix < w; ix++ {
							oxNum := ix + padW - kx
							if oxNum < 0 || oxNum%strW != 0 {
								continue
							}
							ox := oxNum / strW
							if ox >= ow {
								continue
							}
							gs := gRow[ox*c : (ox+1)*c]
							dst := oRow[ix*c : (ix+1)*c]
							_ = gs[c-1]
							_ = dst[c-1]
							ch := 0
							for ; ch+4 <= c; ch += 4 {
								dst[ch] += gs[ch] * ws[ch]
								dst[ch+1] += gs[ch+1] * ws[ch+1]
								dst[ch+2] += gs[ch+2] * ws[ch+2]
								dst[ch+3] += gs[ch+3] * ws[ch+3]
							}
							for ; ch < c; ch++ {
								dst[ch] += gs[ch] * ws[ch]
							}
						}
					}
				}
			}
		})
		dwKernelF32Pool.Put(wBuf)

	case 1: // filter gradient [C, 1, kH, kW] from x [N, H, W, C] and grad [N, oH, oW, C]
		x := in[0].Float32s()
		grad := in[1].Float32s()
		xSh, gSh := in[0].Shape(), in[1].Shape()
		n, h, w, c := xSh[0], xSh[1], xSh[2], xSh[3]
		oh, ow := gSh[1], gSh[2]
		kh, kw := op.shape[2], op.shape[3]
		kSize := kh * kw
		totalRows := n * oh

		var mu sync.Mutex
		accKC := make([]float32, kSize*c)
		op.loops(op.serial).parallelFor(totalRows, grainOf(max(1, ow*c*kSize/8)), func(from, to int) {
			local := make([]float32, kSize*c)
			for rowIdx := from; rowIdx < to; rowIdx++ {
				bi := rowIdx / oh
				oy := rowIdx % oh
				xBatch := x[bi*h*w*c : (bi+1)*h*w*c]
				gRow := grad[(bi*oh+oy)*ow*c : (bi*oh+oy+1)*ow*c]
				iy0 := oy*strH - padH
				for ky := 0; ky < kh; ky++ {
					iy := iy0 + ky
					if iy < 0 || iy >= h {
						continue
					}
					xRow := xBatch[iy*w*c : (iy+1)*w*c]
					for kx := 0; kx < kw; kx++ {
						dst := local[(ky*kw+kx)*c : (ky*kw+kx+1)*c]
						_ = dst[c-1]
						for ox := 0; ox < ow; ox++ {
							ix := ox*strW - padW + kx
							if ix < 0 || ix >= w {
								continue
							}
							xs := xRow[ix*c : (ix+1)*c]
							gs := gRow[ox*c : (ox+1)*c]
							_ = xs[c-1]
							_ = gs[c-1]
							ch := 0
							for ; ch+4 <= c; ch += 4 {
								dst[ch] += xs[ch] * gs[ch]
								dst[ch+1] += xs[ch+1] * gs[ch+1]
								dst[ch+2] += xs[ch+2] * gs[ch+2]
								dst[ch+3] += xs[ch+3] * gs[ch+3]
							}
							for ; ch < c; ch++ {
								dst[ch] += xs[ch] * gs[ch]
							}
						}
					}
				}
			}
			mu.Lock()
			for i, v := range local {
				accKC[i] += v
			}
			mu.Unlock()
		})
		for ch := 0; ch < c; ch++ {
			dst := out[ch*kSize : (ch+1)*kSize]
			for k := 0; k < kSize; k++ {
				dst[k] = accKC[k*c+ch]
			}
		}
	}
}

func dwConvBHWCBackward[T float](op dwConv2dBHWCDiffOp, out []T, in []*tensor.Dense) {
	padH, padW := op.pad[0], op.pad[1]
	strH, strW := op.stride[0], op.stride[1]

	switch op.wrt {
	case 2: // bias gradient [C] from grad [N, oH, oW, C]
		grad := elemsOf[T](in[0])
		c := op.shape[0]
		clear(out)
		if c == 0 {
			return
		}
		rows := len(grad) / c
		for r := 0; r < rows; r++ {
			gr := grad[r*c : (r+1)*c]
			for ch := 0; ch < c; ch++ {
				out[ch] += gr[ch]
			}
		}

	case 0: // input gradient [N, H, W, C] from grad [N, oH, oW, C] and filter [C, 1, kH, kW]
		grad := elemsOf[T](in[0])
		filt := elemsOf[T](in[1])
		gSh, fSh := in[0].Shape(), in[1].Shape()
		n, oh, ow, c := gSh[0], gSh[1], gSh[2], gSh[3]
		h, w := op.shape[1], op.shape[2]
		kh, kw := fSh[2], fSh[3]
		kSize := kh * kw
		wKC := make([]T, kSize*c)
		for ch := 0; ch < c; ch++ {
			for k := 0; k < kSize; k++ {
				wKC[k*c+ch] = filt[ch*kSize+k]
			}
		}
		clear(out)
		op.loops(op.serial).parallelFor(n, 1, func(from, to int) {
			for bi := from; bi < to; bi++ {
				gBatch := grad[bi*oh*ow*c : (bi+1)*oh*ow*c]
				oBatch := out[bi*h*w*c : (bi+1)*h*w*c]
				for oy := 0; oy < oh; oy++ {
					iy0 := oy*strH - padH
					for ox := 0; ox < ow; ox++ {
						ix0 := ox*strW - padW
						gs := gBatch[(oy*ow+ox)*c : (oy*ow+ox+1)*c]
						for ky := 0; ky < kh; ky++ {
							iy := iy0 + ky
							if iy < 0 || iy >= h {
								continue
							}
							for kx := 0; kx < kw; kx++ {
								ix := ix0 + kx
								if ix < 0 || ix >= w {
									continue
								}
								dst := oBatch[(iy*w+ix)*c : (iy*w+ix+1)*c]
								ws := wKC[(ky*kw+kx)*c : (ky*kw+kx+1)*c]
								for ch := 0; ch < c; ch++ {
									dst[ch] += gs[ch] * ws[ch]
								}
							}
						}
					}
				}
			}
		})

	case 1: // filter gradient [C, 1, kH, kW] from x [N, H, W, C] and grad [N, oH, oW, C]
		x := elemsOf[T](in[0])
		grad := elemsOf[T](in[1])
		xSh, gSh := in[0].Shape(), in[1].Shape()
		n, h, w, c := xSh[0], xSh[1], xSh[2], xSh[3]
		oh, ow := gSh[1], gSh[2]
		kh, kw := op.shape[2], op.shape[3]
		kSize := kh * kw
		clear(out)
		op.loops(op.serial).parallelFor(c, grainOf(max(1, n*oh*ow*kSize/4)), func(from, to int) {
			for ch := from; ch < to; ch++ {
				dst := out[ch*kSize : (ch+1)*kSize]
				for bi := 0; bi < n; bi++ {
					xBase := bi * h * w * c
					gBase := bi * oh * ow * c
					for oy := 0; oy < oh; oy++ {
						iy0 := oy*strH - padH
						for ky := 0; ky < kh; ky++ {
							iy := iy0 + ky
							if iy < 0 || iy >= h {
								continue
							}
							xRow := xBase + iy*w*c + ch
							gRow := gBase + oy*ow*c + ch
							kOff := ky * kw
							for ox := 0; ox < ow; ox++ {
								gv := grad[gRow+ox*c]
								ix0 := ox*strW - padW
								for kx := 0; kx < kw; kx++ {
									ix := ix0 + kx
									if ix >= 0 && ix < w {
										dst[kOff+kx] += x[xRow+ix*c] * gv
									}
								}
							}
						}
					}
				}
			}
		})
	}
}
