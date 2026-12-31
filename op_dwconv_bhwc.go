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
	opPar(op.serial)(totalRows, grainOf(max(1, ow*c*kSize/8)), func(from, to int) {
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
	c := xBHWC.Shape()[3]
	gBCHW, err := Transpose(grad, 0, 3, 1, 2)
	if err != nil {
		return nil, err
	}
	var xBCHW *Node
	bchwOp := conv2dOp{
		pad:      op.pad,
		stride:   op.stride,
		dilation: [2]int{1, 1},
		groups:   c,
		bias:     op.hasBias,
	}
	retVal := make(Nodes, len(inputs))
	for i := range inputs {
		if inputs[i].isEager() && !inputs[i].requiresGrad {
			continue
		}
		diff := conv2dDiffOp{conv2dOp: bchwOp, wrt: i}
		var children Nodes
		switch i {
		case 0:
			sh := xBHWC.Shape()
			diff.shape = [4]int{sh[0], sh[3], sh[1], sh[2]}
			children = Nodes{filter, gBCHW}
		case 1:
			if xBCHW == nil {
				xBCHW, err = Transpose(xBHWC, 0, 3, 1, 2)
				if err != nil {
					return nil, err
				}
			}
			copy(diff.shape[:], filter.Shape())
			children = Nodes{xBCHW, gBCHW}
		case 2:
			diff.shape[0] = inputs[2].Shape()[0]
			children = Nodes{gBCHW}
		}
		g, err := ApplyOp(diff, children...)
		if err != nil {
			return nil, err
		}
		if i == 0 {
			g, err = Transpose(g, 0, 2, 3, 1)
			if err != nil {
				return nil, err
			}
		}
		retVal[i] = g
	}
	return retVal, nil
}
