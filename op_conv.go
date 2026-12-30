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

// GroupedConv2d is a 2D convolution in which the channels are divided into groups that are convolved separately, like PyTorch's conv2d.
// It runs on the CPU only.
//
//   - im: the images, of shape (batch, channels, height, width)
//   - filter: the kernels, of shape (output channels, channels / groups, kernel height, kernel width)
//   - bias: a vector with an element for each output channel. It may be nil
//   - pad, stride, dilation: the values for height and width. They default to 0, 1 and 1 if nil is passed
//   - groups: 1 is an ordinary convolution. If it is the number of channels, it is a depthwise convolution
func GroupedConv2d(im, filter, bias *Node, pad, stride, dilation []int, groups int) (*Node, error) {
	return groupedConv2d(im, filter, bias, pad, stride, dilation, groups, false)
}

// GroupedConv2dReLU is GroupedConv2d fused with a trailing ReLU activation so
// the activation runs on the convolution output while it is still hot in cache.
func GroupedConv2dReLU(im, filter, bias *Node, pad, stride, dilation []int, groups int) (*Node, error) {
	return groupedConv2d(im, filter, bias, pad, stride, dilation, groups, true)
}

func groupedConv2d(im, filter, bias *Node, pad, stride, dilation []int, groups int, relu bool) (*Node, error) {
	op := conv2dOp{pad: [2]int{0, 0}, stride: [2]int{1, 1}, dilation: [2]int{1, 1}, groups: groups, bias: bias != nil, relu: relu, serial: isSerialNode(im)}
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
			return nil, errors.Errorf("Expected %s to have 2 values of at least %d. Got %v", p.name, p.min, p.from)
		}
		copy(p.to[:], p.from)
	}
	if bias == nil {
		return ApplyOp(op, im, filter)
	}
	return ApplyOp(op, im, filter, bias)
}

type conv2dOp struct {
	maxProcs

	pad, stride, dilation [2]int
	groups                int
	bias                  bool
	relu                  bool
	serial                bool
}

func (op conv2dOp) Arity() int {
	if op.bias {
		return 3
	}
	return 2
}

func (op conv2dOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(4, a)
	if op.bias {
		return hm.NewFnType(t, t, makeTensorType(1, a), t)
	}
	return hm.NewFnType(t, t, t)
}

func (op conv2dOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	im, filter := s[0], s[1]
	if im.Dims() != 4 || filter.Dims() != 4 {
		return nil, errors.Errorf("Expected the image and the filter to have 4 dimensions. Got shapes %v and %v", im, filter)
	}
	if op.groups < 1 || im[1]%op.groups != 0 || filter[0]%op.groups != 0 {
		return nil, errors.Errorf("Cannot divide %d input and %d output channels into %d groups", im[1], filter[0], op.groups)
	}
	if filter[1] != im[1]/op.groups {
		return nil, errors.Errorf("Expected a filter for %d channels (%d in %d groups). Got shape %v", im[1]/op.groups, im[1], op.groups, filter)
	}
	if op.bias && (s[2].Dims() != 1 || s[2][0] != filter[0]) {
		return nil, errors.Errorf("Expected a bias of shape (%d). Got %v", filter[0], s[2])
	}
	c := op.sizes(im, filter)
	for i, size := range [][2]int{{im[2], filter[2]}, {im[3], filter[3]}} {
		if size[1] < 1 || size[0]+2*op.pad[i] < op.dilation[i]*(size[1]-1)+1 {
			return nil, errors.Errorf("A filter of shape %v does not fit in images of shape %v with %v", filter, im, op)
		}
	}
	return tensor.Shape{im[0], filter[0], c.oh, c.ow}, nil
}

func (op conv2dOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op conv2dOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op conv2dOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { convForward(op, out, in) },
		func(out []float64, in []*tensor.Dense) { convForward(op, out, in) })
}

func (op conv2dOp) ownsResult()           {}
func (op conv2dOp) ReturnsPtr() bool      { return false }
func (op conv2dOp) CallsExtern() bool     { return false }
func (op conv2dOp) OverwritesInput() int  { return -1 }
func (op conv2dOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op conv2dOp) Hashcode() uint32      { return simpleHash(op) }
func (op conv2dOp) String() string {
	if op.relu {
		return fmt.Sprintf("Conv2d{pad=%v, stride=%v, dilation=%v, groups=%d, bias=%t, relu=true}", op.pad, op.stride, op.dilation, op.groups, op.bias)
	}
	return fmt.Sprintf("Conv2d{pad=%v, stride=%v, dilation=%v, groups=%d, bias=%t}", op.pad, op.stride, op.dilation, op.groups, op.bias)
}

func (op conv2dOp) DiffWRT(inputs int) []bool { return []bool{true, true, true}[:inputs] }

func (op conv2dOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	if op.relu {
		var err error
		if grad, err = ApplyOp(reluDiffOp{strict: true}, output, grad); err != nil {
			return nil, err
		}
	}
	baseOp := op
	baseOp.relu = false
	im, filter := inputs[0], inputs[1]
	retVal := make(Nodes, len(inputs))
	for i, other := range (Nodes{filter, im, nil})[:len(inputs)] {
		if inputs[i].isEager() && !inputs[i].requiresGrad {
			continue // for instance the images themselves
		}
		diff := conv2dDiffOp{conv2dOp: baseOp, wrt: i, shape: [4]int{inputs[i].Shape()[0]}}
		children := Nodes{grad}
		if other != nil {
			copy(diff.shape[:], inputs[i].Shape())
			children = Nodes{other, grad}
		}
		var err error
		if retVal[i], err = ApplyOp(diff, children...); err != nil {
			return nil, err
		}
	}
	return retVal, nil
}

// conv2dDiffOp computes the gradient of one of the inputs of a convolution. Its inputs are
// the other one out of image and filter (nothing in the case of the bias), and the gradient of the output.
type conv2dDiffOp struct {
	conv2dOp
	wrt   int
	shape [4]int // of the result. Only the first element is used in the case of the bias
}

func (op conv2dDiffOp) Arity() int {
	if op.wrt == 2 {
		return 1
	}
	return 2
}

func (op conv2dDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(4, a)
	if op.wrt == 2 {
		return hm.NewFnType(t, makeTensorType(1, a))
	}
	return hm.NewFnType(t, t, t)
}

func (op conv2dDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	if op.wrt == 2 {
		return tensor.Shape{op.shape[0]}, nil
	}
	return tensor.Shape(op.shape[:]).Clone(), nil
}

func (op conv2dDiffOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op conv2dDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op conv2dDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { convBackward(op, out, in) },
		func(out []float64, in []*tensor.Dense) { convBackward(op, out, in) })
}

func (op conv2dDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op conv2dDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op conv2dDiffOp) String() string {
	return fmt.Sprintf("%vDiff{wrt=%d, shape=%v}", op.conv2dOp, op.wrt, op.shape)
}

// DiffWRT hides the method of the embedded op.
func (op conv2dDiffOp) DiffWRT(inputs int) []bool { return make([]bool, inputs) }

// SymDiff hides the method of the embedded op.
func (op conv2dDiffOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	return nil, nyi("SymDiff", op)
}

// convSizes holds the sizes involved in a convolution: n images with ic channels of h×w, and oc output channels of oh×ow.
type convSizes struct {
	conv2dOp
	n, ic, h, w, oc, oh, ow, kh, kw int
}

func (op conv2dOp) sizes(im, filter tensor.Shape) convSizes {
	c := convSizes{conv2dOp: op, n: im[0], ic: im[1], h: im[2], w: im[3], oc: filter[0], kh: filter[2], kw: filter[3]}
	c.oh = (c.h+2*op.pad[0]-op.dilation[0]*(c.kh-1)-1)/op.stride[0] + 1
	c.ow = (c.w+2*op.pad[1]-op.dilation[1]*(c.kw-1)-1)/op.stride[1] + 1
	return c
}

func (c convSizes) depthwise() bool { return c.ic == c.groups }

// inside returns the range of output positions along an axis (0 is height, 1 is width) for which element k of the kernel is inside of the image,
// and the position in the image that corresponds to the first one.
func (c convSizes) inside(axis, k int) (from, to, start int) {
	size, out := c.h, c.oh
	if axis == 1 {
		size, out = c.w, c.ow
	}
	stride, offset := c.stride[axis], k*c.dilation[axis]-c.pad[axis]
	if offset < 0 {
		from = (-offset + stride - 1) / stride
	}
	if last := size - 1 - offset; last >= 0 {
		to = last/stride + 1
	}
	if to > out {
		to = out
	}
	if from > to {
		from = to
	}
	return from, to, from*stride + offset
}

func convForward[T float](op conv2dOp, out []T, in []*tensor.Dense) {
	c := op.sizes(in[0].Shape(), in[1].Shape())
	im, filter := elemsOf[T](in[0]), elemsOf[T](in[1])
	var bias []T
	if op.bias {
		bias = elemsOf[T](in[2])
	}
	size := c.oh * c.ow
	fill := func(dst []T, channel int) {
		var b T
		if bias != nil {
			b = bias[channel]
		}
		if d32, ok := any(dst).([]float32); ok {
			simd.Fill(d32, float32(b))
			return
		}
		for i := range dst {
			dst[i] = b
		}
	}
	applyReLU := func(dst []T) {
		if d32, ok := any(dst).([]float32); ok {
			simd.ReLU(d32, d32)
			return
		}
		for i, v := range dst {
			if v < 0 {
				dst[i] = 0
			}
		}
	}

	p := op.loops(op.serial)
	if c.depthwise() {
		ks, mult := c.kh*c.kw, c.oc/c.ic
		p.parallelFor(c.n*c.oc, grainOf(size*ks/4), func(from, to int) {
			for i := from; i < to; i++ {
				n, o := i/c.oc, i%c.oc
				dst := out[i*size : (i+1)*size]
				src := chunk(im, n*c.ic+o/mult, c.h*c.w)
				if !correlateDense(c, dst, src, chunk(filter, o, ks), bias, o) {
					fill(dst, o)
					depthwiseForward(c, dst, src, chunk(filter, o, ks))
				}
				if op.relu {
					applyReLU(dst)
				}
			}
		})
		return
	}

	g := c.groups
	gic, goc := c.ic/g, c.oc/g
	ks := gic * c.kh * c.kw
	pointwise := c.kh == 1 && c.kw == 1 && c.stride == [2]int{1, 1} && c.pad == [2]int{0, 0}

	inner := op.inEach(c.n * g)
	fillChannels := func(dst []T, chOffset int, parallel bool) {
		if parallel {
			p.parallelFor(goc, grainOf(size/4), func(from, to int) {
				for o := from; o < to; o++ {
					fill(dst[o*size:(o+1)*size], chOffset+o)
				}
			})
			return
		}
		for o := 0; o < goc; o++ {
			fill(dst[o*size:(o+1)*size], chOffset+o)
		}
	}

	var beta T
	if bias != nil {
		beta = 1
	}

	if pointwise {
		p.parallelFor(c.n*g, 1, func(from, to int) {
			parInner := c.n*g == 1
			for i := from; i < to; i++ {
				src := im[i*gic*size : (i+1)*gic*size]
				dst := out[i*goc*size : (i+1)*goc*size]
				if bias != nil {
					fillChannels(dst, (i%g)*goc, parInner)
				}
				gemm(inner, false, false, goc, size, gic, 1, filter[(i%g)*goc*gic:(i%g+1)*goc*gic], src, beta, dst)
				if op.relu {
					if parInner {
						p.parallelFor(len(dst), 65536, func(a, b int) { applyReLU(dst[a:b]) })
					} else {
						applyReLU(dst)
					}
				}
			}
		})
		return
	}

	// Tile im2cols along output rows (oh) so the scratch buffer stays L3-cache
	// sized (~8 MB for float32) instead of allocating 140+ MB on large feature maps.
	const maxColsElems = 2 << 20
	stripH := c.oh
	if rowElems := ks * c.ow; rowElems > 0 && ks*size > maxColsElems {
		stripH = maxColsElems / rowElems
		if stripH < 1 {
			stripH = 1
		}
		if stripH > c.oh {
			stripH = c.oh
		}
	}

	p.parallelFor(c.n*g, 1, func(from, to int) {
		parInner := c.n*g == 1
		colsBuf := borrowCols[T](ks * stripH * c.ow)
		for i := from; i < to; i++ {
			imSlice := im[i*gic*c.h*c.w : (i+1)*gic*c.h*c.w]
			dst := out[i*goc*size : (i+1)*goc*size]
			filt := filter[(i%g)*goc*ks : (i%g+1)*goc*ks]
			if bias != nil {
				fillChannels(dst, (i%g)*goc, parInner)
			}
			for yStart := 0; yStart < c.oh; yStart += stripH {
				yEnd := yStart + stripH
				if yEnd > c.oh {
					yEnd = c.oh
				}
				stripSize := (yEnd - yStart) * c.ow
				cols := (*colsBuf)[:ks*stripSize]
				im2colsStrip(p, c, gic, imSlice, cols, yStart, yEnd, parInner)
				gemmStrided(inner, false, false, goc, stripSize, ks, 1, filt, cols, beta, dst[yStart*c.ow:], size)
				if op.relu {
					colOff := yStart * c.ow
					if parInner {
						p.parallelFor(goc, grainOf(stripSize/4), func(a, b int) {
							for o := a; o < b; o++ {
								applyReLU(dst[o*size+colOff : o*size+colOff+stripSize])
							}
						})
					} else {
						for o := 0; o < goc; o++ {
							applyReLU(dst[o*size+colOff : o*size+colOff+stripSize])
						}
					}
				}
			}
		}
		returnCols(colsBuf)
	})
}

func convBackward[T float](op conv2dDiffOp, out []T, in []*tensor.Dense) {
	if op.wrt == 2 {
		s := in[0].Shape()
		grad, size := elemsOf[T](in[0]), s[2]*s[3]
		for o := range out {
			var sum T
			for n := 0; n < s[0]; n++ {
				at := (n*s[1] + o) * size
				sum += sumOf(grad[at : at+size])
			}
			out[o] = sum
		}
		return
	}

	im, filter := tensor.Shape(op.shape[:]), in[0].Shape()
	if op.wrt == 1 {
		im, filter = filter, im
	}
	c := op.sizes(im, filter)
	other, grad := elemsOf[T](in[0]), elemsOf[T](in[1])
	size, imSize := c.oh*c.ow, c.h*c.w

	switch {
	case c.depthwise() && op.wrt == 0:
		ks, mult := c.kh*c.kw, c.oc/c.ic
		op.parallelFor(c.n*c.ic, grainOf(size*ks*mult/4), func(from, to int) {
			for i := from; i < to; i++ {
				n, ic := i/c.ic, i%c.ic
				dst := out[i*imSize : (i+1)*imSize]
				if mult == 1 && correlateTransposed(c, dst, chunk(grad, i, size), chunk(other, ic, ks)) {
					continue
				}
				clear(dst)
				for o := ic * mult; o < (ic+1)*mult; o++ {
					at := (n*c.oc + o) * size
					depthwiseBackwardImage(c, dst, chunk(other, o, ks), grad[at:at+size])
				}
			}
		})
	case c.depthwise():
		ks, mult := c.kh*c.kw, c.oc/c.ic
		op.parallelFor(c.oc, grainOf(size*ks*c.n/4), func(from, to int) {
			for o := from; o < to; o++ {
				dst := chunk(out, o, ks)
				clear(dst)
				for n := 0; n < c.n; n++ {
					if correlateGradient(c, dst, chunk(other, n*c.ic+o/mult, imSize), chunk(grad, n*c.oc+o, size)) {
						continue
					}
					at, src := (n*c.oc+o)*size, (n*c.ic+o/mult)*imSize
					depthwiseBackwardFilter(c, dst, other[src:src+imSize], grad[at:at+size])
				}
			}
		})
	case op.wrt == 0:
		g := c.groups
		gic, goc := c.ic/g, c.oc/g
		ks := gic * c.kh * c.kw
		inner := op.inEach(c.n * g)
		op.parallelFor(c.n*g, 1, func(from, to int) {
			cols := make([]T, ks*size)
			for i := from; i < to; i++ {
				gemm(inner, true, false, ks, size, goc, 1, other[(i%g)*goc*ks:(i%g+1)*goc*ks], grad[i*goc*size:(i+1)*goc*size], 0, cols)
				cols2im(c, gic, cols, out[i*gic*imSize:(i+1)*gic*imSize])
			}
		})
	default:
		g := c.groups
		gic, goc := c.ic/g, c.oc/g
		ks := gic * c.kh * c.kw
		// A batch is cut into a fixed number of parts, so that the result doesn't depend on the number of processors
		parts := c.n
		if parts > 8 {
			parts = 8
		}
		sums := make([][]T, parts)
		sums[0] = out
		inner := op.inEach(parts)
		op.parallelFor(parts, 1, func(from, to int) {
			cols := make([]T, ks*size)
			for p := from; p < to; p++ {
				if p > 0 {
					sums[p] = make([]T, len(out))
				} else {
					clear(out)
				}
				for i := p * c.n / parts * g; i < (p+1)*c.n/parts*g; i++ {
					im2colsStrip(inner, c, gic, other[i*gic*imSize:(i+1)*gic*imSize], cols, 0, c.oh, false)
					gemm(inner, false, true, goc, ks, size, 1, grad[i*goc*size:(i+1)*goc*size], cols, 1, sums[p][(i%g)*goc*ks:(i%g+1)*goc*ks])
				}
			}
		})
		for _, s := range sums[1:] {
			addTo(out, s)
		}
	}
}

// chunk returns the i-th slice of the given size.
func chunk[T float](a []T, i, size int) []T { return a[i*size : (i+1)*size] }

var (
	colsPool32 sync.Pool // of *[]float32
	colsPool64 sync.Pool // of *[]float64
)

func borrowCols[T float](size int) *[]T {
	var zero T
	switch any(zero).(type) {
	case float32:
		if p, ok := colsPool32.Get().(*[]float32); ok {
			if cap(*p) >= size {
				return any(p).(*[]T)
			}
			colsPool32.Put(p)
		}
		s := make([]float32, size)
		return any(&s).(*[]T)
	default:
		if p, ok := colsPool64.Get().(*[]float64); ok {
			if cap(*p) >= size {
				return any(p).(*[]T)
			}
			colsPool64.Put(p)
		}
		s := make([]float64, size)
		return any(&s).(*[]T)
	}
}

func returnCols[T float](buf *[]T) {
	var zero T
	switch any(zero).(type) {
	case float32:
		colsPool32.Put(any(buf).(*[]float32))
	default:
		colsPool64.Put(any(buf).(*[]float64))
	}
}

// im2colsStrip writes the elements of the image (with ic channels) that each element of the kernel is multiplied with, for the output rows
// [yStart, yEnd), to a row of cols.
func im2colsStrip[T float](p maxProcs, c convSizes, ic int, im, cols []T, yStart, yEnd int, parallel bool) {
	stripH := yEnd - yStart
	stripSize := stripH * c.ow
	total := ic * c.kh * c.kw
	runRange := func(from, to int) {
		for i := from; i < to; i++ {
			ch, kr, kc := i/(c.kh*c.kw), i/c.kw%c.kh, i%c.kw
			row := cols[i*stripSize : (i+1)*stripSize]
			y0, y1, iy0 := c.inside(0, kr)
			x0, x1, ix := c.inside(1, kc)

			// Intersect valid output y-range [y0, y1) with strip [yStart, yEnd).
			sy0 := y0
			if sy0 < yStart {
				sy0 = yStart
			}
			sy1 := y1
			if sy1 > yEnd {
				sy1 = yEnd
			}
			if sy0 >= sy1 || x0 >= x1 {
				clear(row)
				continue
			}
			clear(row[:(sy0-yStart)*c.ow])
			clear(row[(sy1-yStart)*c.ow:])
			for y := sy0; y < sy1; y++ {
				dst := row[(y-yStart)*c.ow : (y-yStart+1)*c.ow]
				src := im[(ch*c.h+iy0+(y-y0)*c.stride[0])*c.w:][:c.w]
				clear(dst[:x0])
				clear(dst[x1:])
				if c.stride[1] == 1 {
					copy(dst[x0:x1], src[ix:])
					continue
				}
				if c.stride[1] == 2 {
					if dstF32, ok := any(dst[x0:x1]).([]float32); ok {
						simd.GatherStride2F32(dstF32, any(src[ix:]).([]float32))
						continue
					}
				}
				for x, at := x0, ix; x < x1; x, at = x+1, at+c.stride[1] {
					dst[x] = src[at]
				}
			}
		}
	}
	if parallel {
		p.parallelFor(total, grainOf(stripSize/4), runRange)
		return
	}
	runRange(0, total)
}

// cols2im is the transpose of im2cols: elements of the image are the sum of all the elements of cols that they would have been copied to.
func cols2im[T float](c convSizes, ic int, cols, im []T) {
	clear(im)
	size := c.oh * c.ow
	for i := 0; i < ic*c.kh*c.kw; i++ {
		ch, kr, kc := i/(c.kh*c.kw), i/c.kw%c.kh, i%c.kw
		row := cols[i*size : (i+1)*size]
		y0, y1, iy := c.inside(0, kr)
		x0, x1, ix := c.inside(1, kc)
		for y := y0; y < y1; y++ {
			src := row[y*c.ow : (y+1)*c.ow]
			dst := im[(ch*c.h+iy+(y-y0)*c.stride[0])*c.w:][:c.w]
			if c.stride[1] == 1 {
				addTo(dst[ix:ix+x1-x0], src[x0:x1])
				continue
			}
			for x, at := x0, ix; x < x1; x, at = x+1, at+c.stride[1] {
				dst[at] += src[x]
			}
		}
	}
}

// forEachRow calls fn for each combination of an output row and an element of the kernel that is inside of the image. out is the position of
// the first element in the output, im the one in the image, and n is the number of elements.
func (c convSizes) forEachRow(fn func(k, out, im, n int)) {
	for y := 0; y < c.oh; y++ {
		for kr := 0; kr < c.kh; kr++ {
			iy := y*c.stride[0] + kr*c.dilation[0] - c.pad[0]
			if iy < 0 || iy >= c.h {
				continue
			}
			for kc := 0; kc < c.kw; kc++ {
				if x0, x1, ix := c.inside(1, kc); x0 < x1 {
					fn(kr*c.kw+kc, y*c.ow+x0, iy*c.w+ix, x1-x0)
				}
			}
		}
	}
}

// depthwiseForward adds the convolution of a single channel to out.
func depthwiseForward[T float](c convSizes, out, im, filter []T) {
	s := c.stride[1]
	c.forEachRow(func(k, o, i, n int) {
		w := filter[k]
		if s == 1 {
			axpy(w, im[i:i+n], out[o:o+n])
			return
		}
		for x := 0; x < n; x++ {
			out[o+x] += w * im[i+x*s]
		}
	})
}

// depthwiseBackwardImage adds the gradient of a single channel of the image to dst.
func depthwiseBackwardImage[T float](c convSizes, dst, filter, grad []T) {
	s := c.stride[1]
	c.forEachRow(func(k, o, i, n int) {
		w := filter[k]
		if s == 1 {
			axpy(w, grad[o:o+n], dst[i:i+n])
			return
		}
		for x := 0; x < n; x++ {
			dst[i+x*s] += w * grad[o+x]
		}
	})
}

// depthwiseBackwardFilter adds the gradient of the kernel of a single channel to dst.
func depthwiseBackwardFilter[T float](c convSizes, dst, im, grad []T) {
	s := c.stride[1]
	c.forEachRow(func(k, o, i, n int) {
		if s == 1 {
			dst[k] += dot(im[i:i+n], grad[o:o+n])
			return
		}
		var sum T
		for x := 0; x < n; x++ {
			sum += im[i+x*s] * grad[o+x]
		}
		dst[k] += sum
	})
}

// dense returns true if there is a faster way to convolve single channels: kernels that move by a pixel at a time and have no gaps.
func (c convSizes) dense() bool {
	one := [2]int{1, 1}
	return simd.Available && c.stride == one && c.dilation == one && c.pad[0] < c.kh && c.pad[1] < c.kw && c.ow >= 4 && c.w >= 4
}

// correlateDense writes the convolution of a single channel to out, and returns true, if that's supported.
func correlateDense[T float](c convSizes, out, im, filter, bias []T, channel int) bool {
	dst, ok := any(out).([]float32)
	if !ok || !c.dense() {
		return false
	}
	var init float32
	if bias != nil {
		init = float32(bias[channel])
	}
	padded, stride := withBorder(any(im).([]float32), c.h, c.w, c.pad[0], c.pad[1], 0)
	for y := 0; y < c.oh; y++ {
		simd.Correlate(chunk(dst, y, c.ow), (*padded)[y*stride:], stride, any(filter).([]float32), c.kh, c.kw, init)
	}
	borders.Put(padded)
	return true
}

// correlateTransposed writes the gradient of a single channel of the image to out, and returns true, if that's supported.
// It's a convolution of the gradient with the kernel turned around.
func correlateTransposed[T float](c convSizes, out, grad, filter []T) bool {
	dst, ok := any(out).([]float32)
	if !ok || !c.dense() {
		return false
	}
	turned := make([]float32, len(filter))
	for i, v := range filter {
		turned[len(filter)-1-i] = float32(v)
	}
	padded, stride := withBorder(any(grad).([]float32), c.oh, c.ow, c.kh-1-c.pad[0], c.kw-1-c.pad[1], 0)
	for y := 0; y < c.h; y++ {
		simd.Correlate(chunk(dst, y, c.w), (*padded)[y*stride:], stride, turned, c.kh, c.kw, 0)
	}
	borders.Put(padded)
	return true
}

// correlateGradient adds the gradient of the kernel of a single channel to dst, and returns true, if that's supported.
func correlateGradient[T float](c convSizes, dst, im, grad []T) bool {
	w, ok := any(dst).([]float32)
	if !ok || !c.dense() {
		return false
	}
	// The zeros after the rows make their length a multiple of 4, and let more elements be read than the kernel has
	n := (c.ow + 3) &^ 3
	a, strideA := withBorder(any(im).([]float32), c.h, c.w, c.pad[0], c.pad[1], 12)
	b, strideB := withBorder(any(grad).([]float32), c.oh, c.ow, 0, 0, n-c.ow)
	for kr := 0; kr < c.kh; kr++ {
		for kc := 0; kc < c.kw; kc += 8 {
			sums := simd.Dots8(c.oh, n, (*a)[kr*strideA+kc:], strideA, *b, strideB)
			row := chunk(w, kr, c.kw)[kc:]
			for i := range row[:minInt(8, len(row))] {
				row[i] += sums[i]
			}
		}
	}
	borders.Put(a)
	borders.Put(b)
	return true
}

var borders sync.Pool // of *[]float32

// withBorder returns a copy of an image with zeros around it, of which there are extra ones at the end of each row, and the length of the
// rows. It should be put back into borders after use.
func withBorder(im []float32, h, w, padH, padW, extra int) (*[]float32, int) {
	stride := w + 2*padW + extra
	size := (h + 2*padH) * stride
	b, ok := borders.Get().(*[]float32)
	if !ok || cap(*b) < size {
		s := make([]float32, size)
		b = &s
	}
	*b = (*b)[:size]
	clear(*b)
	for y := 0; y < h; y++ {
		copy((*b)[(y+padH)*stride+padW:], chunk(im, y, w))
	}
	return b, stride
}
