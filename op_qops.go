package gorgonia

import (
	"fmt"
	"hash"
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/qgemm"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// maxQGemmK is the maximum reduction length K such that K * 127 * 127 <= MaxInt32
// (preventing signed int32 accumulator overflow in SDOT GEMM).
const maxQGemmK = 133144

var (
	qwSeq             atomic.Uint64
	qConvMaxColsBytes = 8 << 20
)

// QWeights holds static per-channel symmetrically quantized INT8 weights and
// bias pre-packed for ARM64 SDOT GEMM.
type QWeights struct {
	id          uint64
	pw          *qgemm.PackedWeights
	groupPW     []*qgemm.PackedWeights // non-nil when groups > 1
	groups      int                    // <= 1 means groups = 1
	shape       tensor.Shape
	hasNegScale bool
}

// WithOutputScale returns a new QWeights with a per-output-channel float32
// scale vector (length M, any shape with total size M) folded into copied
// dequantization scales and bias, sharing the immutable packed int8 weights.
// When any scale is negative, the returned weights reject fused ReLU ops
// because ReLU(s*x) != s*ReLU(x) for s < 0.
func (qw *QWeights) WithOutputScale(scale *tensor.Dense) (*QWeights, error) {
	if qw == nil || (qw.pw == nil && len(qw.groupPW) == 0) {
		return nil, errors.Errorf("QWeights.WithOutputScale: nil weights")
	}
	outCh := 0
	if qw.pw != nil {
		outCh = qw.pw.M
	} else {
		for _, gpw := range qw.groupPW {
			outCh += gpw.M
		}
	}
	if scale == nil || scale.Dtype() != Float32 || scale.Size() != outCh {
		return nil, errors.Errorf("QWeights.WithOutputScale: expected float32 scale of size %d", outCh)
	}
	sRM, err := rowMajor(scale)
	if err != nil {
		return nil, errors.Wrap(err, "QWeights.WithOutputScale layout")
	}
	sData := sRM.Float32s()
	hasNeg := qw.hasNegScale
	for _, v := range sData {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.Errorf("QWeights.WithOutputScale: non-finite scale %v", v)
		}
		if v < 0 {
			hasNeg = true
		}
	}
	scalePW := func(src *qgemm.PackedWeights, s []float32) *qgemm.PackedWeights {
		newScales := append([]float32(nil), src.Scales...)
		newBias := append([]float32(nil), src.Bias...)
		for i := 0; i < src.M; i++ {
			newScales[i] *= s[i]
			newBias[i] *= s[i]
		}
		return &qgemm.PackedWeights{
			M:      src.M,
			K:      src.K,
			KPad:   src.KPad,
			Scales: newScales,
			Bias:   newBias,
			Data:   src.Data,
		}
	}
	if qw.pw != nil {
		return &QWeights{
			id:          qwSeq.Add(1),
			pw:          scalePW(qw.pw, sData),
			groups:      1,
			shape:       qw.shape.Clone(),
			hasNegScale: hasNeg,
		}, nil
	}
	newGroups := make([]*qgemm.PackedWeights, len(qw.groupPW))
	off := 0
	for g, gpw := range qw.groupPW {
		newGroups[g] = scalePW(gpw, sData[off:off+gpw.M])
		off += gpw.M
	}
	return &QWeights{
		id:          qwSeq.Add(1),
		groupPW:     newGroups,
		groups:      qw.groups,
		shape:       qw.shape.Clone(),
		hasNegScale: hasNeg,
	}, nil
}

// Unbind detaches any bound values from the given nodes so Go's GC can reclaim
// large parameter buffers (e.g. after packing float32 weights into QWeights).
// Unbind does not recycle buffers into any pool and is not safe to call
// concurrently with graph execution reading the same nodes.
func Unbind(nodes ...*Node) {
	for _, n := range nodes {
		if n != nil {
			n.boundTo = nil
			n.origBuf = nil
		}
	}
}

func checkFloat32Node(opName string, n *Node) error {
	if n == nil {
		return errors.Errorf("%s: nil input node", opName)
	}
	if dt, err := dtypeOf(n.t); err == nil && dt != Float32 {
		return errors.Errorf("%s only supports float32 inputs, got %v", opName, dt)
	}
	return nil
}

// PackQWeights quantizes float32 weights (shape [OC, IC, KH, KW] for Conv2d or
// [Out, In] for Linear) and optional bias ([OC] / [Out]) into pre-packed INT8
// SDOT panels. Non-contiguous, transposed, or column-major tensors are
// materialized into row-major order before packing.
func PackQWeights(w, bias *tensor.Dense) (*QWeights, error) {
	if w == nil || w.Dtype() != Float32 {
		return nil, errors.Errorf("PackQWeights requires float32 weights")
	}
	sh := w.Shape()
	if sh.Dims() != 2 && sh.Dims() != 4 {
		return nil, errors.Errorf("PackQWeights expects 2D or 4D weights, got %v", sh)
	}
	m := sh[0]
	if m <= 0 || w.Size() <= 0 {
		return nil, errors.Errorf("PackQWeights requires non-empty weights, got shape %v", sh)
	}
	k := w.Size() / m
	if k > maxQGemmK {
		return nil, errors.Errorf("PackQWeights: reduction dimension %d exceeds int32 accumulator limit %d", k, maxQGemmK)
	}
	wRM, err := rowMajor(w)
	if err != nil {
		return nil, errors.Wrap(err, "PackQWeights weights layout")
	}
	wData := wRM.Float32s()
	for _, v := range wData {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.Errorf("PackQWeights: weights contain non-finite value %v", v)
		}
	}
	var bData []float32
	if bias != nil {
		if bias.Dtype() != Float32 || bias.Size() != m {
			return nil, errors.Errorf("PackQWeights bias shape %v does not match out channels %d", bias.Shape(), m)
		}
		bRM, err := rowMajor(bias)
		if err != nil {
			return nil, errors.Wrap(err, "PackQWeights bias layout")
		}
		bData = bRM.Float32s()
		for _, v := range bData {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, errors.Errorf("PackQWeights: bias contains non-finite value %v", v)
			}
		}
	}
	return &QWeights{
		id:     qwSeq.Add(1),
		pw:     qgemm.PackWeightsF32(wData, bData, m, k),
		groups: 1,
		shape:  sh.Clone(),
	}, nil
}

// PackQGroupedWeights quantizes 4D grouped Conv2d weights of shape
// [OC, IC/groups, KH, KW] and optional bias [OC] into per-group pre-packed
// INT8 SDOT panels for use with QConv2d. When groups == 1 it behaves identically
// to PackQWeights.
func PackQGroupedWeights(w, bias *tensor.Dense, groups int) (*QWeights, error) {
	if groups <= 1 {
		if groups < 1 {
			return nil, errors.Errorf("PackQGroupedWeights: groups must be >= 1, got %d", groups)
		}
		return PackQWeights(w, bias)
	}
	if w == nil || w.Dtype() != Float32 {
		return nil, errors.Errorf("PackQGroupedWeights requires float32 weights")
	}
	sh := w.Shape()
	if sh.Dims() != 4 {
		return nil, errors.Errorf("PackQGroupedWeights expects 4D weights, got %v", sh)
	}
	oc, gic, kh, kw := sh[0], sh[1], sh[2], sh[3]
	if oc <= 0 || oc%groups != 0 || gic <= 0 || kh <= 0 || kw <= 0 {
		return nil, errors.Errorf("PackQGroupedWeights invalid shape %v for groups=%d", sh, groups)
	}
	goc := oc / groups
	ks := gic * kh * kw
	if ks > maxQGemmK {
		return nil, errors.Errorf("PackQGroupedWeights: reduction dimension %d exceeds int32 accumulator limit %d", ks, maxQGemmK)
	}
	wRM, err := rowMajor(w)
	if err != nil {
		return nil, errors.Wrap(err, "PackQGroupedWeights weights layout")
	}
	wData := wRM.Float32s()
	for _, v := range wData {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.Errorf("PackQGroupedWeights: weights contain non-finite value %v", v)
		}
	}
	var bData []float32
	if bias != nil {
		if bias.Dtype() != Float32 || bias.Size() != oc {
			return nil, errors.Errorf("PackQGroupedWeights bias shape %v does not match out channels %d", bias.Shape(), oc)
		}
		bRM, err := rowMajor(bias)
		if err != nil {
			return nil, errors.Wrap(err, "PackQGroupedWeights bias layout")
		}
		bData = bRM.Float32s()
		for _, v := range bData {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, errors.Errorf("PackQGroupedWeights: bias contains non-finite value %v", v)
			}
		}
	}
	groupPWs := make([]*qgemm.PackedWeights, groups)
	for g := 0; g < groups; g++ {
		wSlice := wData[g*goc*ks : (g+1)*goc*ks]
		var bSlice []float32
		if bData != nil {
			bSlice = bData[g*goc : (g+1)*goc]
		}
		groupPWs[g] = qgemm.PackWeightsF32(wSlice, bSlice, goc, ks)
	}
	return &QWeights{
		id:      qwSeq.Add(1),
		groupPW: groupPWs,
		groups:  groups,
		shape:   sh.Clone(),
	}, nil
}

// QConv2d performs quantized 2D convolution (groups >= 1 via PackQWeights or
// PackQGroupedWeights, dynamic INT8 activation quantization x static
// per-channel INT8 weights) with fused bias and optional trailing ReLU.
func QConv2d(im *Node, qw *QWeights, pad, stride, dilation []int, relu bool) (*Node, error) {
	if err := checkFloat32Node("QConv2d", im); err != nil {
		return nil, err
	}
	if qw == nil || qw.shape.Dims() != 4 {
		return nil, errors.Errorf("QConv2d requires 4D QWeights")
	}
	if relu && qw.hasNegScale {
		return nil, errors.Errorf("QConv2d: fused ReLU is incompatible with negative folded output scales")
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
	op.serial = isSerialNode(im)
	return ApplyOp(op, im)
}

// QConv2dAddReLU computes ReLU(QConv2d(im, qw) + residual) in a single fused
// pass, avoiding an intermediate conv output tensor and extra DRAM passes.
func QConv2dAddReLU(im, residual *Node, qw *QWeights, pad, stride, dilation []int) (*Node, error) {
	if err := checkFloat32Node("QConv2dAddReLU", im); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("QConv2dAddReLU", residual); err != nil {
		return nil, err
	}
	if qw == nil || qw.shape.Dims() != 4 {
		return nil, errors.Errorf("QConv2dAddReLU requires 4D QWeights")
	}
	if qw.hasNegScale {
		return nil, errors.Errorf("QConv2dAddReLU: fused ReLU is incompatible with negative folded output scales")
	}
	op := qConv2dOp{
		qw:       qw,
		pad:      [2]int{0, 0},
		stride:   [2]int{1, 1},
		dilation: [2]int{1, 1},
		relu:     true,
		hasRes:   true,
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
			return nil, errors.Errorf("QConv2dAddReLU: invalid %s %v", p.name, p.from)
		}
		copy(p.to[:], p.from)
	}
	op.serial = isSerialNode(im)
	return ApplyOp(op, im, residual)
}

type qConv2dOp struct {
	qw                    *QWeights
	pad, stride, dilation [2]int
	relu                  bool
	hasRes                bool
	serial                bool
}

func (op qConv2dOp) Arity() int {
	if op.hasRes {
		return 2
	}
	return 1
}

func (op qConv2dOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(4, a)
	if op.hasRes {
		return hm.NewFnType(t, t, t)
	}
	return hm.NewFnType(t, t)
}

func (op qConv2dOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	im := s[0]
	f := op.qw.shape
	groups := op.qw.groups
	if groups < 1 {
		groups = 1
	}
	if im.Dims() != 4 || im[1] != f[1]*groups {
		return nil, errors.Errorf("QConv2d shape mismatch: im=%v filter=%v groups=%d", im, f, groups)
	}
	numH := im[2] + 2*op.pad[0] - op.dilation[0]*(f[2]-1) - 1
	numW := im[3] + 2*op.pad[1] - op.dilation[1]*(f[3]-1) - 1
	if numH < 0 || numW < 0 {
		return nil, errors.Errorf("QConv2d kernel %v larger than padded input %v (pad=%v, dil=%v)", f, im, op.pad, op.dilation)
	}
	oh := numH/op.stride[0] + 1
	ow := numW/op.stride[1] + 1
	outSh := tensor.Shape{im[0], f[0], oh, ow}
	if op.hasRes && !s[1].Eq(outSh) {
		return nil, errors.Errorf("QConv2dAddReLU residual shape %v != output shape %v", s[1], outSh)
	}
	return outSh, nil
}

func (op qConv2dOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op qConv2dOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			var res *tensor.Dense
			if op.hasRes {
				res = in[1]
			}
			qConvForward(op, out, in[0], res)
		},
		func(out []float64, in []*tensor.Dense) { panic("QConv2d only supports float32") })
}

func (op qConv2dOp) ownsResult()          {}
func (op qConv2dOp) ReturnsPtr() bool     { return false }
func (op qConv2dOp) CallsExtern() bool    { return false }
func (op qConv2dOp) OverwritesInput() int { return -1 }
func (op qConv2dOp) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "QConv2d{id=%d,filter=%v,pad=%v,stride=%v,dil=%v,relu=%t,res=%t}",
		op.qw.id, op.qw.shape, op.pad, op.stride, op.dilation, op.relu, op.hasRes)
}
func (op qConv2dOp) Hashcode() uint32 { return simpleHash(op) }
func (op qConv2dOp) String() string {
	return fmt.Sprintf("QConv2d{filter=%v, pad=%v, stride=%v, dil=%v, relu=%t, res=%t}", op.qw.shape, op.pad, op.stride, op.dilation, op.relu, op.hasRes)
}

var (
	qImI8Pools   [28]sync.Pool
	qColsI8Pools [28]sync.Pool
	qTmpF32Pools [28]sync.Pool
	qTmpU16Pools [28]sync.Pool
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

func borrowQTmpU16(n int) (*[]uint16, int) {
	idx := qBucketIdx(n)
	if p, ok := qTmpU16Pools[idx].Get().(*[]uint16); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]uint16, n, capN)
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

// quantizeParallel quantizes src -> dst in parallel using 16-wide NEON,
// propagating NaN consistently across all input lengths.
func quantizeParallel(dst []int8, src []float32) float32 {
	n := len(src)
	if n == 0 {
		return 0
	}
	if n < 65536 {
		return qgemm.QuantizeSymF32(dst, src)
	}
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
		if v > maxAbs || v != v {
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

func quantizeWithSerial(dst []int8, src []float32, serial bool) float32 {
	if serial {
		return qgemm.QuantizeSymF32(dst, src)
	}
	return quantizeParallel(dst, src)
}

func qConvForward(op qConv2dOp, out []float32, imTensor, resTensor *tensor.Dense) {
	sh := imTensor.Shape()
	f := op.qw.shape
	n, ic, h, w := sh[0], sh[1], sh[2], sh[3]
	oc, gic, kh, kw := f[0], f[1], f[2], f[3]
	groups := op.qw.groups
	if groups < 1 {
		groups = 1
	}
	oh := (h+2*op.pad[0]-op.dilation[0]*(kh-1)-1)/op.stride[0] + 1
	ow := (w+2*op.pad[1]-op.dilation[1]*(kw-1)-1)/op.stride[1] + 1
	size := oh * ow

	par := opPar(op.serial)
	if groups > 1 {
		goc := oc / groups
		ks := gic * kh * kw
		imF32 := imTensor.Float32s()
		var resF32 []float32
		if resTensor != nil {
			resF32 = resTensor.Float32s()
		}
		inGroupElems := gic * h * w
		hw := h * w
		stripH := oh
		if rowBytes := ks * ow; rowBytes > 0 && ks*size > qConvMaxColsBytes {
			stripH = qConvMaxColsBytes / rowBytes
			if stripH < 1 {
				stripH = 1
			}
			if stripH > oh {
				stripH = oh
			}
		}
		innerSerial := op.serial || n*groups >= runtime.GOMAXPROCS(0)
		par(n*groups, 1, func(from, to int) {
			imI8Buf, imI8Idx := borrowQBufI8(&qImI8Pools, inGroupElems)
			imI8 := *imI8Buf
			colsBuf, colsIdx := borrowQBufI8(&qColsI8Pools, ks*stripH*ow)
			for idx := from; idx < to; idx++ {
				bi := idx / groups
				gi := idx % groups
				srcF32 := imF32[(bi*ic+gi*gic)*hw : (bi*ic+(gi+1)*gic)*hw]
				gScale := qgemm.QuantizeSymF32(imI8, srcF32)
				outStart := (bi*oc + gi*goc) * size
				outEnd := (bi*oc + (gi+1)*goc) * size
				dst := out[outStart:outEnd]
				var res []float32
				if resF32 != nil {
					res = resF32[outStart:outEnd]
				}
				pw := op.qw.groupPW[gi]
				for yStart := 0; yStart < oh; yStart += stripH {
					yEnd := yStart + stripH
					if yEnd > oh {
						yEnd = oh
					}
					stripSize := (yEnd - yStart) * ow
					cols := (*colsBuf)[:ks*stripSize]
					im2colsStripI8(gic, h, w, kh, kw, oh, ow, op.pad, op.stride, op.dilation, imI8, cols, yStart, yEnd, innerSerial)
					if res != nil {
						if innerSerial {
							qgemm.GemmPackedAddReLUSerial(pw, cols, stripSize, false, gScale, stripSize, dst[yStart*ow:], size, res[yStart*ow:], size)
						} else {
							qgemm.GemmPackedAddReLUPar(pw, cols, stripSize, false, gScale, stripSize, dst[yStart*ow:], size, res[yStart*ow:], size, nil)
						}
					} else if innerSerial {
						qgemm.GemmPackedSerial(pw, cols, stripSize, false, gScale, stripSize, dst[yStart*ow:], size, op.relu)
					} else {
						qgemm.GemmPacked(pw, cols, stripSize, false, gScale, stripSize, dst[yStart*ow:], size, op.relu)
					}
				}
			}
			qColsI8Pools[colsIdx].Put(colsBuf)
			qImI8Pools[imI8Idx].Put(imI8Buf)
		})
		return
	}

	ks := ic * kh * kw
	inPerBatch := ic * h * w

	var resF32 []float32
	if resTensor != nil {
		resF32 = resTensor.Float32s()
	}

	imF32 := imTensor.Float32s()
	imI8Buf, imI8Idx := borrowQBufI8(&qImI8Pools, inPerBatch)
	imI8 := *imI8Buf

	pointwise := kh == 1 && kw == 1 && op.stride == [2]int{1, 1} && op.pad == [2]int{0, 0}
	if pointwise {
		for bi := 0; bi < n; bi++ {
			imScale := quantizeWithSerial(imI8, imF32[bi*inPerBatch:(bi+1)*inPerBatch], op.serial)
			dst := out[bi*oc*size : (bi+1)*oc*size]
			if resF32 != nil {
				res := resF32[bi*oc*size : (bi+1)*oc*size]
				if op.serial {
					qgemm.GemmPackedAddReLUSerial(op.qw.pw, imI8, size, false, imScale, size, dst, size, res, size)
				} else {
					qgemm.GemmPackedAddReLUPar(op.qw.pw, imI8, size, false, imScale, size, dst, size, res, size, parallelFor)
				}
			} else if op.serial {
				qgemm.GemmPackedSerial(op.qw.pw, imI8, size, false, imScale, size, dst, size, op.relu)
			} else {
				qgemm.GemmPackedPar(op.qw.pw, imI8, size, false, imScale, size, dst, size, op.relu, parallelFor)
			}
		}
		qImI8Pools[imI8Idx].Put(imI8Buf)
		return
	}

	// 8 MB int8 im2cols strip holds 4x more rows than float32.
	stripH := oh
	if rowBytes := ks * ow; rowBytes > 0 && ks*size > qConvMaxColsBytes {
		stripH = qConvMaxColsBytes / rowBytes
		if stripH < 1 {
			stripH = 1
		}
		if stripH > oh {
			stripH = oh
		}
	}

	colsBuf, colsIdx := borrowQBufI8(&qColsI8Pools, ks*stripH*ow)
	for bi := 0; bi < n; bi++ {
		imScale := quantizeWithSerial(imI8, imF32[bi*inPerBatch:(bi+1)*inPerBatch], op.serial)
		dst := out[bi*oc*size : (bi+1)*oc*size]
		var res []float32
		if resF32 != nil {
			res = resF32[bi*oc*size : (bi+1)*oc*size]
		}
		for yStart := 0; yStart < oh; yStart += stripH {
			yEnd := yStart + stripH
			if yEnd > oh {
				yEnd = oh
			}
			stripSize := (yEnd - yStart) * ow
			cols := (*colsBuf)[:ks*stripSize]
			im2colsStripI8(ic, h, w, kh, kw, oh, ow, op.pad, op.stride, op.dilation, imI8, cols, yStart, yEnd, op.serial)
			if res != nil {
				if op.serial {
					qgemm.GemmPackedAddReLUSerial(op.qw.pw, cols, stripSize, false, imScale, stripSize, dst[yStart*ow:], size, res[yStart*ow:], size)
				} else {
					qgemm.GemmPackedAddReLUPar(op.qw.pw, cols, stripSize, false, imScale, stripSize, dst[yStart*ow:], size, res[yStart*ow:], size, parallelFor)
				}
			} else if op.serial {
				qgemm.GemmPackedSerial(op.qw.pw, cols, stripSize, false, imScale, stripSize, dst[yStart*ow:], size, op.relu)
			} else {
				qgemm.GemmPackedPar(op.qw.pw, cols, stripSize, false, imScale, stripSize, dst[yStart*ow:], size, op.relu, parallelFor)
			}
		}
	}
	qColsI8Pools[colsIdx].Put(colsBuf)
	qImI8Pools[imI8Idx].Put(imI8Buf)
}

func im2colsStripI8(ic, h, w, kh, kw, oh, ow int, pad, stride, dil [2]int, im, cols []int8, yStart, yEnd int, serial bool) {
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
	total := ic * kh * kw
	opPar(serial)(total, grainOf(max(1, stripSize/4)), func(from, to int) {
		for idx := from; idx < to; idx++ {
			ch := idx / (kh * kw)
			rem := idx % (kh * kw)
			ky, kx := rem/kw, rem%kw
			inCh := im[ch*h*w : (ch+1)*h*w]
			y0, y1, sy0 := inside(h, oh, pad[0], stride[0], dil[0], ky)
			if y0 < yStart {
				sy0 += (yStart - y0) * stride[0]
				y0 = yStart
			}
			if y1 > yEnd {
				y1 = yEnd
			}
			if y1 < yStart {
				y1 = yStart
			}
			if y0 > y1 {
				y0 = y1
			}
			x0, x1, sx0 := inside(w, ow, pad[1], stride[1], dil[1], kx)
			col := cols[idx*stripSize : (idx+1)*stripSize]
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
				if x0 < x1 {
					switch stride[1] {
					case 1:
						copy(row[x0:x1], inCh[sy*w+sx0:sy*w+sx0+(x1-x0)])
					case 2:
						simd.GatherStride2I8(row[x0:x1], inCh[sy*w+sx0:(sy+1)*w])
					default:
						for x, sx := x0, sx0; x < x1; x, sx = x+1, sx+stride[1] {
							row[x] = inCh[sy*w+sx]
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
	if err := checkFloat32Node("QLinear", x); err != nil {
		return nil, err
	}
	if qw == nil || qw.shape.Dims() != 2 {
		return nil, errors.Errorf("QLinear requires 2D QWeights")
	}
	if relu && qw.hasNegScale {
		return nil, errors.Errorf("QLinear: fused ReLU is incompatible with negative folded output scales")
	}
	return ApplyOp(qLinearOp{qw: qw, relu: relu, serial: isSerialNode(x)}, x)
}

type qLinearOp struct {
	qw     *QWeights
	relu   bool
	serial bool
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
			xScBuf, xScIdx := borrowQTmpF32(sq)
			xScales := *xScBuf
			if sq > 0 {
				grain := max(1, 65536/max(1, inDim))
				opPar(op.serial)(sq, grain, func(from, to int) {
					for r := from; r < to; r++ {
						xScales[r] = qgemm.QuantizeSymF32(xI8[r*inDim:(r+1)*inDim], xF32[r*inDim:(r+1)*inDim])
					}
				})
			}

			// Compute Y [sq, outDim] = (W [outDim, inDim] @ X^T [inDim, sq])^T directly
			// into out with per-token dynamic activation scales, avoiding both
			// outlier-induced per-tensor accuracy loss and any intermediate transpose buffer.
			if op.serial {
				qgemm.GemmPackedTransOutPerColSerial(op.qw.pw, xI8, inDim, true, xScales, sq, out, outDim, op.relu)
			} else {
				qgemm.GemmPackedTransOutPerColPar(op.qw.pw, xI8, inDim, true, xScales, sq, out, outDim, op.relu, parallelFor)
			}
			qTmpF32Pools[xScIdx].Put(xScBuf)
			qImI8Pools[xI8Idx].Put(xI8Buf)
		},
		func(out []float64, in []*tensor.Dense) { panic("QLinear only supports float32") })
}

func (op qLinearOp) ownsResult()          {}
func (op qLinearOp) ReturnsPtr() bool     { return false }
func (op qLinearOp) CallsExtern() bool    { return false }
func (op qLinearOp) OverwritesInput() int { return -1 }
func (op qLinearOp) WriteHash(h hash.Hash) {
	fmt.Fprintf(h, "QLinear{id=%d,w=%v,relu=%t}", op.qw.id, op.qw.shape, op.relu)
}
func (op qLinearOp) Hashcode() uint32 { return simpleHash(op) }
func (op qLinearOp) String() string {
	return fmt.Sprintf("QLinear{w=%v, relu=%t}", op.qw.shape, op.relu)
}

// QMultiHeadAttention computes scaled dot-product multi-head attention using
// per-row dynamic INT8 quantization and ARM64 SDOT GEMM for Q@K^T, followed by
// exact FP32 NEON SoftMax and FP32 Attn@V (preserving full probability mass
// even on arbitrarily peaked attention distributions).
func QMultiHeadAttention(q, k, v *Node, nHeads int, scale float32) (*Node, error) {
	if err := checkFloat32Node("QMultiHeadAttention", q); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("QMultiHeadAttention", k); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("QMultiHeadAttention", v); err != nil {
		return nil, err
	}
	if nHeads < 1 {
		return nil, errors.Errorf("QMultiHeadAttention: nHeads must be >= 1, got %d", nHeads)
	}
	return ApplyOp(qMHAOp{nHeads: nHeads, scale: scale, serial: isSerialNode(q)}, q, k, v)
}

// QMultiHeadAttentionPackedQK is like QMultiHeadAttention when Q and K are
// packed side-by-side in a single [S, 2*D] tensor and V has shape [S, D].
func QMultiHeadAttentionPackedQK(qk, v *Node, nHeads int, scale float32) (*Node, error) {
	if err := checkFloat32Node("QMultiHeadAttentionPackedQK", qk); err != nil {
		return nil, err
	}
	if err := checkFloat32Node("QMultiHeadAttentionPackedQK", v); err != nil {
		return nil, err
	}
	if nHeads < 1 {
		return nil, errors.Errorf("QMultiHeadAttentionPackedQK: nHeads must be >= 1, got %d", nHeads)
	}
	return ApplyOp(qMHAOp{nHeads: nHeads, scale: scale, packedQK: true, serial: isSerialNode(qk)}, qk, v)
}

type qMHAOp struct {
	nHeads   int
	scale    float32
	packedQK bool
	serial   bool
}

func (op qMHAOp) Arity() int {
	if op.packedQK {
		return 2
	}
	return 3
}

func (op qMHAOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(2, a)
	if op.packedQK {
		return hm.NewFnType(t, t, t)
	}
	return hm.NewFnType(t, t, t, t)
}

func (op qMHAOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	sh, err := mhaOp{nHeads: op.nHeads, scale: op.scale, packedQK: op.packedQK}.InferShape(inputs...)
	if err != nil {
		return nil, err
	}
	if sh[1]/op.nHeads > maxQGemmK {
		return nil, errors.Errorf("QMultiHeadAttention: headDim %d exceeds int32 accumulator limit %d", sh[1]/op.nHeads, maxQGemmK)
	}
	return sh, nil
}

func (op qMHAOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op qMHAOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { qMHAForward(op, out, in) },
		func(out []float64, in []*tensor.Dense) { panic("QMultiHeadAttention only supports float32") })
}

func (op qMHAOp) ownsResult()           {}
func (op qMHAOp) ReturnsPtr() bool      { return false }
func (op qMHAOp) CallsExtern() bool     { return false }
func (op qMHAOp) OverwritesInput() int  { return -1 }
func (op qMHAOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op qMHAOp) Hashcode() uint32      { return simpleHash(op) }
func (op qMHAOp) String() string {
	return fmt.Sprintf("QMultiHeadAttention{heads=%d, scale=%g, packedQK=%t}", op.nHeads, op.scale, op.packedQK)
}

// fp16AttnVScale returns an exact power-of-two scale pair (inScale, outScale)
// that maps vMax into [16, 32) whenever vMax falls outside [4, 512), keeping
// binary16 Attn@V values in normal range without overflow or subnormal loss.
func fp16AttnVScale(vMax float32) (inScale, outScale float32, ok bool) {
	if math.IsNaN(float64(vMax)) || math.IsInf(float64(vMax), 0) {
		return 0, 0, false
	}
	if vMax == 0 || (vMax >= 4.0 && vMax < 512.0) {
		return 1.0, 1.0, true
	}
	_, exp := math.Frexp(float64(vMax))
	shift := 5 - exp // lands vMax * 2^shift in [16, 32)
	if shift < -120 || shift > 120 {
		return 0, 0, false
	}
	return float32(math.Ldexp(1.0, shift)), float32(math.Ldexp(1.0, -shift)), true
}

func qMHAForward(op qMHAOp, out []float32, in []*tensor.Dense) {
	var q, k, v []float32
	var sq, sk, dModel, strideQ, strideK, kBase int
	if op.packedQK {
		qk := in[0].Float32s()
		v = in[1].Float32s()
		sq = in[0].Shape()[0]
		sk = sq
		dModel = in[1].Shape()[1]
		q = qk
		k = qk
		strideQ = 2 * dModel
		strideK = 2 * dModel
		kBase = dModel
	} else {
		q = in[0].Float32s()
		k = in[1].Float32s()
		v = in[2].Float32s()
		sq = in[0].Shape()[0]
		sk = in[1].Shape()[0]
		dModel = in[0].Shape()[1]
		strideQ = dModel
		strideK = dModel
	}

	headDim := dModel / op.nHeads
	if sq == 0 || headDim == 0 {
		return
	}
	if sk == 0 {
		clear(out)
		return
	}

	// Choose 8-row-aligned query tiling from a 512 KB L2 budget for scores
	// [blockRows, sk] and core-balancing when nHeads does not divide GOMAXPROCS.
	par := opPar(op.serial)
	procs := 1
	if !op.serial {
		procs = runtime.GOMAXPROCS(0)
	}
	blockRows := sq
	if sq >= 128 && sk >= 128 && (procs > 1 || sq*sk*4 > 512*1024) {
		const scoresL2Bytes = 512 * 1024
		bRows := (scoresL2Bytes / (4 * sk)) &^ 7
		if bRows < 16 {
			bRows = 16
		}
		if op.nHeads < 2*procs && bRows > sq/4 {
			if target := ((sq + 3) / 4) &^ 7; target >= 16 && target < bRows {
				bRows = target
			}
		}
		if bRows < sq {
			blockRows = bRows
		}
	}
	qBlocks := (sq + blockRows - 1) / blockRows

	if qBlocks > 1 {
		// Pre-quantize + pre-pack K_h (SDOT) and pre-pack FP16 V_h once per head.
		kPackPerHead := qgemm.PackedBTI8Size(sk, headDim)
		allKPBuf, allKPIdx := borrowQBufI8(&qColsI8Pools, op.nHeads*kPackPerHead)
		allKPacked := *allKPBuf
		kScales := make([]float32, op.nHeads)

		vPerHead := qgemm.PackedFP16BSize(sk, headDim)
		var allVF16Buf *[]uint16
		var allVF16Idx int
		var allVF16 []uint16
		var useFP16 []bool
		var vOutScales []float32
		if qgemm.HasFP16 && sq >= 8 && vPerHead > 0 {
			allVF16Buf, allVF16Idx = borrowQTmpU16(op.nHeads * vPerHead)
			allVF16 = *allVF16Buf
			useFP16 = make([]bool, op.nHeads)
			vOutScales = make([]float32, op.nHeads)
		}

		par(op.nHeads, 1, func(from, to int) {
			kI8Buf, kI8Idx := borrowQBufI8(&qImI8Pools, sk*headDim)
			kI8 := *kI8Buf
			for h := from; h < to; h++ {
				off := h * headDim
				var kMax float32
				for r := 0; r < sk; r++ {
					if m := qgemm.MaxAbs(k[r*strideK+kBase+off : r*strideK+kBase+off+headDim]); m > kMax || m != m {
						kMax = m
					}
				}
				var kScale float32
				if kMax != 0 {
					kScale = kMax / 127.0
					kInv := 127.0 / kMax
					for r := 0; r < sk; r++ {
						qgemm.QuantizeSymF32WithScale(
							kI8[r*headDim:(r+1)*headDim],
							k[r*strideK+kBase+off:r*strideK+kBase+off+headDim],
							kInv,
						)
					}
				} else {
					clear(kI8)
				}
				kScales[h] = kScale * op.scale
				qgemm.PackBTI8Into(allKPacked[h*kPackPerHead:(h+1)*kPackPerHead], kI8, headDim, sk, headDim)

				if useFP16 != nil {
					var vMax float32
					for r := 0; r < sk; r++ {
						if m := qgemm.MaxAbs(v[r*dModel+off : r*dModel+off+headDim]); m > vMax || m != m {
							vMax = m
						}
					}
					if inSc, outSc, ok := fp16AttnVScale(vMax); ok {
						qgemm.PackFP16BScaledInto(allVF16[h*vPerHead:(h+1)*vPerHead], v[off:], dModel, sk, headDim, inSc)
						vOutScales[h] = outSc
						useFP16[h] = true
					}
				}
			}
			qImI8Pools[kI8Idx].Put(kI8Buf)
		})

		totalTasks := op.nHeads * qBlocks
		par(totalTasks, 1, func(from, to int) {
			scoresBuf, scoresIdx := borrowQTmpF32(blockRows * sk)
			rowScBuf, rowScIdx := borrowQTmpF32(blockRows)
			qI8Buf, qI8Idx := borrowQBufI8(&qImI8Pools, blockRows*headDim)

			scoresAll := *scoresBuf
			rowScAll := *rowScBuf
			qI8All := *qI8Buf

			for t := from; t < to; t++ {
				h := t / qBlocks
				qb := t % qBlocks
				q0 := qb * blockRows
				q1 := min(sq, q0+blockRows)
				bq := q1 - q0
				if bq <= 0 {
					continue
				}
				off := h * headDim
				ks := kScales[h]
				kPacked := allKPacked[h*kPackPerHead : (h+1)*kPackPerHead]
				scores := scoresAll[:bq*sk]
				rowScales := rowScAll[:bq]
				qI8 := qI8All[:bq*headDim]

				for r := 0; r < bq; r++ {
					rowScales[r] = qgemm.QuantizeSymF32(
						qI8[r*headDim:(r+1)*headDim],
						q[(q0+r)*strideQ+off:(q0+r)*strideQ+off+headDim],
					) * ks
				}

				qgemm.GemmDynamicPrepackedB(qI8, headDim, kPacked, bq, sk, headDim, rowScales, scores, sk)

				for r := 0; r < bq; r++ {
					row := scores[r*sk : (r+1)*sk]
					simd.SoftmaxRow(row, row)
				}

				if useFP16 != nil && useFP16[h] {
					qgemm.GemmF16PrepackedB(scores, sk, allVF16[h*vPerHead:(h+1)*vPerHead], bq, headDim, sk, vOutScales[h], out[q0*dModel+off:], dModel)
				} else {
					gemmStridedAll(false, false, bq, headDim, sk, 1, scores, sk, v[off:], dModel, 0, out[q0*dModel+off:], dModel)
				}
			}

			qImI8Pools[qI8Idx].Put(qI8Buf)
			qTmpF32Pools[rowScIdx].Put(rowScBuf)
			qTmpF32Pools[scoresIdx].Put(scoresBuf)
		})

		if allVF16Buf != nil {
			qTmpU16Pools[allVF16Idx].Put(allVF16Buf)
		}
		qColsI8Pools[allKPIdx].Put(allKPBuf)
		return
	}

	par(op.nHeads, 1, func(from, to int) {
		scoresBuf, scoresIdx := borrowQTmpF32(sq * sk)
		rowScBuf, rowScIdx := borrowQTmpF32(sq)
		qI8Buf, qI8Idx := borrowQBufI8(&qImI8Pools, sq*headDim)
		kI8Buf, kI8Idx := borrowQBufI8(&qImI8Pools, sk*headDim)

		scores := *scoresBuf
		rowScales := *rowScBuf
		qI8 := *qI8Buf
		kI8 := *kI8Buf

		for h := from; h < to; h++ {
			off := h * headDim

			// 1. Quantize K_h per-head and Q_h per-row (propagating NaN).
			var kMax float32
			for r := 0; r < sk; r++ {
				if m := qgemm.MaxAbs(k[r*strideK+kBase+off : r*strideK+kBase+off+headDim]); m > kMax || m != m {
					kMax = m
				}
			}
			var kScale float32
			if kMax != 0 {
				kScale = kMax / 127.0
				kInv := 127.0 / kMax
				for r := 0; r < sk; r++ {
					qgemm.QuantizeSymF32WithScale(
						kI8[r*headDim:(r+1)*headDim],
						k[r*strideK+kBase+off:r*strideK+kBase+off+headDim],
						kInv,
					)
				}
			} else {
				clear(kI8)
			}
			ks := kScale * op.scale
			for r := 0; r < sq; r++ {
				rowScales[r] = qgemm.QuantizeSymF32(
					qI8[r*headDim:(r+1)*headDim],
					q[r*strideQ+off:r*strideQ+off+headDim],
				) * ks
			}

			// 2. scores = scale * Q_h @ K_h^T via L1-resident INT8 SDOT GEMM.
			qgemm.GemmDynamicSingle(qI8, headDim, kI8, headDim, true, sq, sk, headDim, rowScales, scores, sk)

			// 3. Exact FP32 NEON SoftMax on scores [sq, sk].
			for r := 0; r < sq; r++ {
				row := scores[r*sk : (r+1)*sk]
				simd.SoftmaxRow(row, row)
			}

			// 4. Attn @ V_h: use ARMv8.2-A FP16 (FMLA.8H with kBlock=32 FP32
			// accumulation and power-of-two V normalization) when available and sq >= 8.
			if qgemm.HasFP16 && sq >= 8 {
				var vMax float32
				for r := 0; r < sk; r++ {
					if m := qgemm.MaxAbs(v[r*dModel+off : r*dModel+off+headDim]); m > vMax || m != m {
						vMax = m
					}
				}
				if inSc, outSc, ok := fp16AttnVScale(vMax); ok {
					vBuf, vIdx := borrowQTmpU16(qgemm.PackedFP16BSize(sk, headDim))
					qgemm.PackFP16BScaledInto(*vBuf, v[off:], dModel, sk, headDim, inSc)
					qgemm.GemmF16PrepackedB(scores, sk, *vBuf, sq, headDim, sk, outSc, out[off:], dModel)
					qTmpU16Pools[vIdx].Put(vBuf)
					continue
				}
			}
			gemmStridedAll(false, false, sq, headDim, sk, 1, scores, sk, v[off:], dModel, 0, out[off:], dModel)
		}

		qImI8Pools[kI8Idx].Put(kI8Buf)
		qImI8Pools[qI8Idx].Put(qI8Buf)
		qTmpF32Pools[rowScIdx].Put(rowScBuf)
		qTmpF32Pools[scoresIdx].Put(scoresBuf)
	})
}
