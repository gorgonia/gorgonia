package gorgonia

import (
	"math"
	"testing"

	"gorgonia.org/tensor"
)

func almostEqualF64(a, b, atol, rtol float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	if math.IsInf(a, 1) && math.IsInf(b, 1) {
		return true
	}
	if math.IsInf(a, -1) && math.IsInf(b, -1) {
		return true
	}
	diff := math.Abs(a - b)
	return diff <= atol+rtol*math.Max(math.Abs(a), math.Abs(b))
}

func checkSliceCloseF32(t testing.TB, label string, want, got []float32, atol, rtol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: length mismatch want=%d got=%d", label, len(want), len(got))
	}
	for i := range want {
		if !almostEqualF64(float64(want[i]), float64(got[i]), atol, rtol) {
			t.Fatalf("%s[%d]: want %g, got %g", label, i, want[i], got[i])
		}
	}
}

func checkSliceCloseF64(t testing.TB, label string, want, got []float64, atol, rtol float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: length mismatch want=%d got=%d", label, len(want), len(got))
	}
	for i := range want {
		if !almostEqualF64(want[i], got[i], atol, rtol) {
			t.Fatalf("%s[%d]: want %g, got %g", label, i, want[i], got[i])
		}
	}
}

// checkConv2dProperty verifies GroupedConv2d and GroupedConv2dReLU against a
// direct 6-loop float64 reference (forward) and separate Conv2d+Rectify
// (forward + backward), across random shapes, groups, pads, strides, dilations.
func checkConv2dProperty(t testing.TB, data []byte) {
	c := &choices{data}
	n := 1 + c.intn(2)
	groups := []int{1, 2, 3}[c.intn(3)]
	gic := 1 + c.intn(3)
	goc := 1 + c.intn(3)
	ic, oc := groups*gic, groups*goc
	kh := 1 + c.intn(3)
	kw := 1 + c.intn(3)
	dilH := 1 + c.intn(2)
	dilW := 1 + c.intn(2)
	padH := c.intn(2)
	padW := c.intn(2)
	strideH := 1 + c.intn(2)
	strideW := 1 + c.intn(2)
	minH := dilH*(kh-1) + 1
	minW := dilW*(kw-1) + 1
	h := max(1, minH-2*padH) + c.intn(4)
	w := max(1, minW-2*padW) + c.intn(4)
	if h+2*padH < minH {
		h = minH
	}
	if w+2*padW < minW {
		w = minW
	}
	withBias := c.bool()
	useF64 := c.bool()

	imF64 := c.float64s(n * ic * h * w)
	wF64 := c.float64s(oc * gic * kh * kw)
	var bF64 []float64
	if withBias {
		bF64 = c.float64s(oc)
	}
	// Avoid exact 0 pre-activation so GroupedConv2dReLU (strict > 0) matches Rectify (>= 0).
	for i := range imF64 {
		imF64[i] += 0.013
	}

	oh := (h+2*padH-dilH*(kh-1)-1)/strideH + 1
	ow := (w+2*padW-dilW*(kw-1)-1)/strideW + 1
	wantConv := make([]float64, n*oc*oh*ow)
	for bi := 0; bi < n; bi++ {
		for g := 0; g < groups; g++ {
			for o := 0; o < goc; o++ {
				co := g*goc + o
				for oy := 0; oy < oh; oy++ {
					for ox := 0; ox < ow; ox++ {
						var acc float64
						if withBias {
							acc = bF64[co]
						}
						for ci := 0; ci < gic; ci++ {
							inC := g*gic + ci
							for ky := 0; ky < kh; ky++ {
								iy := oy*strideH - padH + ky*dilH
								if iy < 0 || iy >= h {
									continue
								}
								for kx := 0; kx < kw; kx++ {
									ix := ox*strideW - padW + kx*dilW
									if ix < 0 || ix >= w {
										continue
									}
									acc += wF64[((co*gic+ci)*kh+ky)*kw+kx] * imF64[((bi*ic+inC)*h+iy)*w+ix]
								}
							}
						}
						wantConv[((bi*oc+co)*oh+oy)*ow+ox] = acc
					}
				}
			}
		}
	}

	pad := []int{padH, padW}
	stride := []int{strideH, strideW}
	dil := []int{dilH, dilW}
	gradOutF64 := c.float64s(len(wantConv))

	mkTensor := func(vals []float64, shape ...int) *tensor.Dense {
		if useF64 {
			return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(append([]float64(nil), vals...)))
		}
		f32 := make([]float32, len(vals))
		for i, v := range vals {
			f32[i] = float32(v)
		}
		return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(f32))
	}

	// 1. Separate GroupedConv2d + Rectify
	mSep := NewEagerMachine()
	imSep := NodeFromAny(mSep.Graph(), mkTensor(imF64, n, ic, h, w), RequiresGrad())
	wSep := NodeFromAny(mSep.Graph(), mkTensor(wF64, oc, gic, kh, kw), RequiresGrad())
	var bSep *Node
	if withBias {
		bSep = NodeFromAny(mSep.Graph(), mkTensor(bF64, oc), RequiresGrad())
	}
	yConv, err := GroupedConv2d(imSep, wSep, bSep, pad, stride, dil, groups)
	if err != nil {
		t.Fatalf("GroupedConv2d failed: %v", err)
	}
	ySep, err := Rectify(yConv)
	if err != nil {
		t.Fatalf("Rectify failed: %v", err)
	}
	gOutSep := NodeFromAny(mSep.Graph(), mkTensor(gradOutF64, n, oc, oh, ow))
	if err := mSep.Backward(Must(Sum(Must(HadamardProd(ySep, gOutSep))))); err != nil {
		t.Fatalf("separate Backward failed: %v", err)
	}

	// 2. Fused GroupedConv2dReLU
	mFused := NewEagerMachine()
	imFused := NodeFromAny(mFused.Graph(), mkTensor(imF64, n, ic, h, w), RequiresGrad())
	wFused := NodeFromAny(mFused.Graph(), mkTensor(wF64, oc, gic, kh, kw), RequiresGrad())
	var bFused *Node
	if withBias {
		bFused = NodeFromAny(mFused.Graph(), mkTensor(bF64, oc), RequiresGrad())
	}
	yFused, err := GroupedConv2dReLU(imFused, wFused, bFused, pad, stride, dil, groups)
	if err != nil {
		t.Fatalf("GroupedConv2dReLU failed: %v", err)
	}
	gOutFused := NodeFromAny(mFused.Graph(), mkTensor(gradOutF64, n, oc, oh, ow))
	if err := mFused.Backward(Must(Sum(Must(HadamardProd(yFused, gOutFused))))); err != nil {
		t.Fatalf("fused Backward failed: %v", err)
	}

	// Verify direct reference forward & fused vs separate forward
	hasNearZero := false
	for _, v := range wantConv {
		if math.Abs(v) < 1e-4 {
			hasNearZero = true
			break
		}
	}
	if useF64 {
		checkSliceCloseF64(t, "conv.f64", wantConv, yConv.Value().(*tensor.Dense).Float64s(), 1e-9, 1e-9)
		checkSliceCloseF64(t, "convReLU.f64", ySep.Value().(*tensor.Dense).Float64s(), yFused.Value().(*tensor.Dense).Float64s(), 1e-9, 1e-9)
		if !hasNearZero {
			for _, pair := range [][2]*Node{{imSep, imFused}, {wSep, wFused}} {
				gs, _ := pair[0].Grad()
				gf, _ := pair[1].Grad()
				checkSliceCloseF64(t, "convReLU.grad.f64", gs.(*tensor.Dense).Float64s(), gf.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
			}
			if withBias {
				gs, _ := bSep.Grad()
				gf, _ := bFused.Grad()
				checkSliceCloseF64(t, "convReLU.bgrad.f64", gs.(*tensor.Dense).Float64s(), gf.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
			}
		}
	} else {
		wantF32 := make([]float32, len(wantConv))
		for i, v := range wantConv {
			wantF32[i] = float32(v)
		}
		checkSliceCloseF32(t, "conv.f32", wantF32, yConv.Value().(*tensor.Dense).Float32s(), 1e-4, 1e-4)
		checkSliceCloseF32(t, "convReLU.f32", ySep.Value().(*tensor.Dense).Float32s(), yFused.Value().(*tensor.Dense).Float32s(), 1e-4, 1e-4)
		if !hasNearZero {
			for _, pair := range [][2]*Node{{imSep, imFused}, {wSep, wFused}} {
				gs, _ := pair[0].Grad()
				gf, _ := pair[1].Grad()
				checkSliceCloseF32(t, "convReLU.grad.f32", gs.(*tensor.Dense).Float32s(), gf.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
			}
			if withBias {
				gs, _ := bSep.Grad()
				gf, _ := bFused.Grad()
				checkSliceCloseF32(t, "convReLU.bgrad.f32", gs.(*tensor.Dense).Float32s(), gf.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
			}
		}
	}
}

// checkMaxPoolProperty verifies MaxPool2D forward + backward across 1x1..4x4
// kernels (including the 3x3 fast path), strides, pads, float32/float64, and NaNs.
func checkMaxPoolProperty(t testing.TB, data []byte) {
	c := &choices{data}
	n := 1 + c.intn(2)
	ch := 1 + c.intn(3)
	kh := []int{3, 2, 1, 4}[c.intn(4)]
	kw := []int{3, 2, 1, 4}[c.intn(4)]
	strideH := 1 + c.intn(2)
	strideW := 1 + c.intn(2)
	padH := c.intn(min(2, kh))
	padW := c.intn(min(2, kw))
	h := max(1, kh-padH) + c.intn(5)
	w := max(1, kw-padW) + c.intn(5)
	if h+2*padH < kh {
		h = kh
	}
	if w+2*padW < kw {
		w = kw
	}
	useF64 := c.bool()
	injectNaN := c.oneIn(6)

	inF64 := c.float64s(n * ch * h * w)
	if injectNaN && len(inF64) > 0 {
		inF64[c.intn(len(inF64))] = math.NaN()
	}

	m := NewEagerMachine()
	var x *Node
	if useF64 {
		x = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(n, ch, h, w), tensor.WithBacking(append([]float64(nil), inF64...))), RequiresGrad())
	} else {
		f32 := make([]float32, len(inF64))
		for i, v := range inF64 {
			f32[i] = float32(v)
		}
		x = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(n, ch, h, w), tensor.WithBacking(f32)), RequiresGrad())
	}

	y, err := MaxPool2D(x, tensor.Shape{kh, kw}, []int{padH, padW}, []int{strideH, strideW})
	if err != nil {
		t.Fatalf("MaxPool2D failed: %v", err)
	}
	oh, ow := y.Shape()[2], y.Shape()[3]
	wantOut := make([]float64, n*ch*oh*ow)
	wantGrad := make([]float64, len(inF64))
	allValid := true
	for b := 0; b < n; b++ {
		for ci := 0; ci < ch; ci++ {
			inBase := (b*ch + ci) * h * w
			outBase := (b*ch + ci) * oh * ow
			for oy := 0; oy < oh; oy++ {
				for ox := 0; ox < ow; ox++ {
					best := -math.MaxFloat64
					if !useF64 {
						best = -math.MaxFloat32
					}
					bestIdx := -1
					for ky := 0; ky < kh; ky++ {
						iy := oy*strideH - padH + ky
						if iy < 0 || iy >= h {
							continue
						}
						for kx := 0; kx < kw; kx++ {
							ix := ox*strideW - padW + kx
							if ix < 0 || ix >= w {
								continue
							}
							idx := iy*w + ix
							v := inF64[inBase+idx]
							if !useF64 {
								v = float64(float32(v))
							}
							if v > best {
								best = v
								bestIdx = idx
							}
						}
					}
					wantOut[outBase+oy*ow+ox] = best
					if bestIdx >= 0 {
						wantGrad[inBase+bestIdx] += 1.0
					} else {
						allValid = false
					}
				}
			}
		}
	}

	if useF64 {
		checkSliceCloseF64(t, "maxpool.out.f64", wantOut, y.Value().(*tensor.Dense).Float64s(), 1e-12, 1e-12)
	} else {
		wantF32 := make([]float32, len(wantOut))
		for i, v := range wantOut {
			wantF32[i] = float32(v)
		}
		checkSliceCloseF32(t, "maxpool.out.f32", wantF32, y.Value().(*tensor.Dense).Float32s(), 1e-6, 1e-6)
	}

	if allValid {
		if err := m.Backward(Must(Sum(y))); err != nil {
			t.Fatalf("MaxPool2D Backward failed: %v", err)
		}
		gx, err := x.Grad()
		if err != nil {
			t.Fatalf("MaxPool2D x.Grad failed: %v", err)
		}
		if useF64 {
			checkSliceCloseF64(t, "maxpool.grad.f64", wantGrad, gx.(*tensor.Dense).Float64s(), 1e-12, 1e-12)
		} else {
			wantG32 := make([]float32, len(wantGrad))
			for i, v := range wantGrad {
				wantG32[i] = float32(v)
			}
			checkSliceCloseF32(t, "maxpool.grad.f32", wantG32, gx.(*tensor.Dense).Float32s(), 1e-6, 1e-6)
		}
	}
}

// checkActivationsProperty cross-checks Rectify and AddReLU across EagerMachine,
// TapeMachine, and LispMachine (forward + backward), plus NaN propagation and
// second-order Rectify gradients.
func checkActivationsProperty(t testing.TB, data []byte) {
	c := &choices{data}
	n := 1 + c.intn(40)
	useF64 := c.bool()
	withSpecial := c.oneIn(5)

	a32 := make([]float32, n)
	b32 := make([]float32, n)
	for i := 0; i < n; i++ {
		if withSpecial {
			a32[i] = c.float32WithSpecial()
			b32[i] = c.float32WithSpecial()
		} else {
			a32[i] = c.float32()
			b32[i] = c.float32()
		}
	}

	// 1. Cross-VM parity for Rectify: EagerMachine vs TapeMachine vs LispMachine
	mk := func(vals []float32) *tensor.Dense {
		if useF64 {
			f64 := make([]float64, len(vals))
			for i, v := range vals {
				f64[i] = float64(v)
			}
			return tensor.New(tensor.WithShape(n), tensor.WithBacking(f64))
		}
		return tensor.New(tensor.WithShape(n), tensor.WithBacking(append([]float32(nil), vals...)))
	}

	mE := NewEagerMachine()
	xE := NodeFromAny(mE.Graph(), mk(a32), RequiresGrad())
	yE := Must(Rectify(xE))
	if err := mE.Backward(Must(Sum(yE))); err != nil {
		t.Fatalf("Eager Rectify backward failed: %v", err)
	}
	gE, _ := xE.Grad()

	gT := NewGraph()
	xT := NodeFromAny(gT, mk(a32), WithName("x"))
	yT := Must(Rectify(xT))
	lossT := Must(Sum(yT))
	if _, err := Grad(lossT, xT); err != nil {
		t.Fatalf("Tape Rectify Grad failed: %v", err)
	}
	vmT := NewTapeMachine(gT)
	if err := vmT.RunAll(); err != nil {
		vmT.Close()
		t.Fatalf("Tape Rectify RunAll failed: %v", err)
	}
	gTape, _ := xT.Grad()
	vmT.Close()

	gL := NewGraph()
	xL := NodeFromAny(gL, mk(a32), WithName("x"))
	yL := Must(Rectify(xL))
	Must(Sum(yL))
	vmL := NewLispMachine(gL)
	if err := vmL.RunAll(); err != nil {
		vmL.Close()
		t.Fatalf("Lisp Rectify RunAll failed: %v", err)
	}
	gLisp, _ := xL.Grad()
	vmL.Close()

	if useF64 {
		checkSliceCloseF64(t, "rectify.eager_vs_tape.out", yE.Value().(*tensor.Dense).Float64s(), yT.Value().(*tensor.Dense).Float64s(), 0, 0)
		checkSliceCloseF64(t, "rectify.eager_vs_lisp.out", yE.Value().(*tensor.Dense).Float64s(), yL.Value().(*tensor.Dense).Float64s(), 0, 0)
		checkSliceCloseF64(t, "rectify.eager_vs_tape.grad", gE.(*tensor.Dense).Float64s(), gTape.(*tensor.Dense).Float64s(), 0, 0)
		checkSliceCloseF64(t, "rectify.eager_vs_lisp.grad", gE.(*tensor.Dense).Float64s(), gLisp.(*tensor.Dense).Float64s(), 0, 0)
	} else {
		checkSliceCloseF32(t, "rectify.eager_vs_tape.out", yE.Value().(*tensor.Dense).Float32s(), yT.Value().(*tensor.Dense).Float32s(), 0, 0)
		checkSliceCloseF32(t, "rectify.eager_vs_lisp.out", yE.Value().(*tensor.Dense).Float32s(), yL.Value().(*tensor.Dense).Float32s(), 0, 0)
		checkSliceCloseF32(t, "rectify.eager_vs_tape.grad", gE.(*tensor.Dense).Float32s(), gTape.(*tensor.Dense).Float32s(), 0, 0)
		checkSliceCloseF32(t, "rectify.eager_vs_lisp.grad", gE.(*tensor.Dense).Float32s(), gLisp.(*tensor.Dense).Float32s(), 0, 0)
	}

	// 2. AddReLU parity against Rectify(Add(a, b)) forward + backward
	mA := NewEagerMachine()
	aNode := NodeFromAny(mA.Graph(), mk(a32), RequiresGrad())
	bNode := NodeFromAny(mA.Graph(), mk(b32), RequiresGrad())
	arNode := Must(AddReLU(aNode, bNode))
	if err := mA.Backward(Must(Sum(arNode))); err != nil {
		t.Fatalf("AddReLU backward failed: %v", err)
	}

	mRef := NewEagerMachine()
	aRef := NodeFromAny(mRef.Graph(), mk(a32), RequiresGrad())
	bRef := NodeFromAny(mRef.Graph(), mk(b32), RequiresGrad())
	refNode := Must(Rectify(Must(Add(aRef, bRef))))
	if err := mRef.Backward(Must(Sum(refNode))); err != nil {
		t.Fatalf("Ref Add+Rectify backward failed: %v", err)
	}

	ga, _ := aNode.Grad()
	gb, _ := bNode.Grad()
	gaRef, _ := aRef.Grad()
	gbRef, _ := bRef.Grad()
	if useF64 {
		checkSliceCloseF64(t, "addrelu.out.f64", refNode.Value().(*tensor.Dense).Float64s(), arNode.Value().(*tensor.Dense).Float64s(), 0, 0)
		checkSliceCloseF64(t, "addrelu.ga.f64", gaRef.(*tensor.Dense).Float64s(), ga.(*tensor.Dense).Float64s(), 0, 0)
		checkSliceCloseF64(t, "addrelu.gb.f64", gbRef.(*tensor.Dense).Float64s(), gb.(*tensor.Dense).Float64s(), 0, 0)
	} else {
		checkSliceCloseF32(t, "addrelu.out.f32", refNode.Value().(*tensor.Dense).Float32s(), arNode.Value().(*tensor.Dense).Float32s(), 0, 0)
		checkSliceCloseF32(t, "addrelu.ga.f32", gaRef.(*tensor.Dense).Float32s(), ga.(*tensor.Dense).Float32s(), 0, 0)
		checkSliceCloseF32(t, "addrelu.gb.f32", gbRef.(*tensor.Dense).Float32s(), gb.(*tensor.Dense).Float32s(), 0, 0)
	}
}

// checkAttentionProperty verifies MultiHeadAttention and MultiHeadAttentionPackedQK
// forward + backward against the unfused BatchedMatMul + SoftMax reference.
func checkAttentionProperty(t testing.TB, data []byte) {
	c := &choices{data}
	nHeads := []int{1, 2, 4}[c.intn(3)]
	headDim := 1 + c.intn(8)
	dModel := nHeads * headDim
	sq := 1 + c.intn(12)
	packed := c.bool()
	sk := sq
	if !packed {
		sk = 1 + c.intn(12)
	}
	useF64 := c.bool()
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// Keep inputs bounded so float32 unfused tensor.SoftMax does not hit
	// chewxy/math32 v1.10.1's Exp(x) underflow bug below -103.97.
	smallF64s := func(n int) []float64 {
		s := c.float64s(n)
		for i, v := range s {
			if v > 2 {
				s[i] = 2
			} else if v < -2 {
				s[i] = -2
			}
		}
		return s
	}
	qVals := smallF64s(sq * dModel)
	kVals := smallF64s(sk * dModel)
	vVals := smallF64s(sk * dModel)
	wVals := smallF64s(sq * dModel)

	mk := func(vals []float64, rows, cols int) *tensor.Dense {
		if useF64 {
			return tensor.New(tensor.WithShape(rows, cols), tensor.WithBacking(append([]float64(nil), vals...)))
		}
		f32 := make([]float32, len(vals))
		for i, v := range vals {
			f32[i] = float32(v)
		}
		return tensor.New(tensor.WithShape(rows, cols), tensor.WithBacking(f32))
	}

	// Reference unfused attention
	mRef := NewEagerMachine()
	qRef := NodeFromAny(mRef.Graph(), mk(qVals, sq, dModel), RequiresGrad())
	kRef := NodeFromAny(mRef.Graph(), mk(kVals, sk, dModel), RequiresGrad())
	vRef := NodeFromAny(mRef.Graph(), mk(vVals, sk, dModel), RequiresGrad())
	wRef := NodeFromAny(mRef.Graph(), mk(wVals, sq, dModel))
	toH := func(n *Node, s int) *Node {
		return Must(Transpose(Must(Reshape(n, tensor.Shape{s, nHeads, headDim})), 1, 0, 2))
	}
	var sc *Node
	if useF64 {
		sc = NewScalar(mRef.Graph(), Float64, WithValue(float64(scale)))
	} else {
		sc = NewScalar(mRef.Graph(), Float32, WithValue(scale))
	}
	scoresRef := Must(BatchedMatMul(Must(Mul(toH(qRef, sq), sc)), toH(kRef, sk), false, true))
	attnRef := Must(SoftMax(scoresRef, 2))
	ctxRef := Must(BatchedMatMul(attnRef, toH(vRef, sk)))
	outRef := Must(Reshape(Must(Transpose(ctxRef, 1, 0, 2)), tensor.Shape{sq, dModel}))
	if err := mRef.Backward(Must(Sum(Must(HadamardProd(outRef, wRef))))); err != nil {
		t.Fatalf("ref MHA backward failed: %v", err)
	}

	// Fused MultiHeadAttention / MultiHeadAttentionPackedQK
	mGot := NewEagerMachine()
	wGot := NodeFromAny(mGot.Graph(), mk(wVals, sq, dModel))
	vGot := NodeFromAny(mGot.Graph(), mk(vVals, sk, dModel), RequiresGrad())
	var outGot, qGot, kGot, qkGot *Node
	var err error
	if packed {
		qkVals := make([]float64, sq*2*dModel)
		for r := 0; r < sq; r++ {
			copy(qkVals[r*2*dModel:r*2*dModel+dModel], qVals[r*dModel:(r+1)*dModel])
			copy(qkVals[r*2*dModel+dModel:(r+1)*2*dModel], kVals[r*dModel:(r+1)*dModel])
		}
		qkGot = NodeFromAny(mGot.Graph(), mk(qkVals, sq, 2*dModel), RequiresGrad())
		outGot, err = MultiHeadAttentionPackedQK(qkGot, vGot, nHeads, scale)
	} else {
		qGot = NodeFromAny(mGot.Graph(), mk(qVals, sq, dModel), RequiresGrad())
		kGot = NodeFromAny(mGot.Graph(), mk(kVals, sk, dModel), RequiresGrad())
		outGot, err = MultiHeadAttention(qGot, kGot, vGot, nHeads, scale)
	}
	if err != nil {
		t.Fatalf("MultiHeadAttention failed: %v", err)
	}
	if err := mGot.Backward(Must(Sum(Must(HadamardProd(outGot, wGot))))); err != nil {
		t.Fatalf("MultiHeadAttention backward failed: %v", err)
	}

	wantQ, _ := qRef.Grad()
	wantK, _ := kRef.Grad()
	wantV, _ := vRef.Grad()
	gotV, _ := vGot.Grad()

	if useF64 {
		checkSliceCloseF64(t, "mha.out.f64", outRef.Value().(*tensor.Dense).Float64s(), outGot.Value().(*tensor.Dense).Float64s(), 1e-9, 1e-9)
		checkSliceCloseF64(t, "mha.dV.f64", wantV.(*tensor.Dense).Float64s(), gotV.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
		if packed {
			gotQK, _ := qkGot.Grad()
			wQ, wK := wantQ.(*tensor.Dense).Float64s(), wantK.(*tensor.Dense).Float64s()
			wantQK := make([]float64, sq*2*dModel)
			for r := 0; r < sq; r++ {
				copy(wantQK[r*2*dModel:r*2*dModel+dModel], wQ[r*dModel:(r+1)*dModel])
				copy(wantQK[r*2*dModel+dModel:(r+1)*2*dModel], wK[r*dModel:(r+1)*dModel])
			}
			checkSliceCloseF64(t, "mha.dQK.f64", wantQK, gotQK.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
		} else {
			gotQ, _ := qGot.Grad()
			gotK, _ := kGot.Grad()
			checkSliceCloseF64(t, "mha.dQ.f64", wantQ.(*tensor.Dense).Float64s(), gotQ.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
			checkSliceCloseF64(t, "mha.dK.f64", wantK.(*tensor.Dense).Float64s(), gotK.(*tensor.Dense).Float64s(), 1e-8, 1e-8)
		}
	} else {
		checkSliceCloseF32(t, "mha.out.f32", outRef.Value().(*tensor.Dense).Float32s(), outGot.Value().(*tensor.Dense).Float32s(), 1e-4, 1e-4)
		checkSliceCloseF32(t, "mha.dV.f32", wantV.(*tensor.Dense).Float32s(), gotV.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
		if packed {
			gotQK, _ := qkGot.Grad()
			wQ, wK := wantQ.(*tensor.Dense).Float32s(), wantK.(*tensor.Dense).Float32s()
			wantQK := make([]float32, sq*2*dModel)
			for r := 0; r < sq; r++ {
				copy(wantQK[r*2*dModel:r*2*dModel+dModel], wQ[r*dModel:(r+1)*dModel])
				copy(wantQK[r*2*dModel+dModel:(r+1)*2*dModel], wK[r*dModel:(r+1)*dModel])
			}
			checkSliceCloseF32(t, "mha.dQK.f32", wantQK, gotQK.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
		} else {
			gotQ, _ := qGot.Grad()
			gotK, _ := kGot.Grad()
			checkSliceCloseF32(t, "mha.dQ.f32", wantQ.(*tensor.Dense).Float32s(), gotQ.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
			checkSliceCloseF32(t, "mha.dK.f32", wantK.(*tensor.Dense).Float32s(), gotK.(*tensor.Dense).Float32s(), 1e-3, 1e-3)
		}
	}
}

// checkBatchedMatMulProperty verifies BatchedMatMul (all transA/transB
// combinations, 3D and 4D batch shapes, float32/float64) against a direct
// float64 reference matmul + backward.
func checkBatchedMatMulProperty(t testing.TB, data []byte) {
	c := &choices{data}
	b0 := 1 + c.intn(3)
	b1 := 1 + c.intn(2)
	use4D := c.bool()
	mDim := 1 + c.intn(6)
	kDim := 1 + c.intn(6)
	nDim := 1 + c.intn(6)
	transA := c.bool()
	transB := c.bool()
	useF64 := c.bool()

	batch := b0
	outer := tensor.Shape{b0}
	if use4D {
		batch = b0 * b1
		outer = tensor.Shape{b0, b1}
	}
	shapeA := append(outer.Clone(), mDim, kDim)
	if transA {
		shapeA = append(outer.Clone(), kDim, mDim)
	}
	shapeB := append(outer.Clone(), kDim, nDim)
	if transB {
		shapeB = append(outer.Clone(), nDim, kDim)
	}
	shapeC := append(outer.Clone(), mDim, nDim)

	aF64 := c.float64s(batch * mDim * kDim)
	bF64 := c.float64s(batch * kDim * nDim)
	gOutF64 := c.float64s(batch * mDim * nDim)

	wantC := make([]float64, batch*mDim*nDim)
	wantGA := make([]float64, len(aF64))
	wantGB := make([]float64, len(bF64))
	for bi := 0; bi < batch; bi++ {
		aOff := bi * mDim * kDim
		bOff := bi * kDim * nDim
		cOff := bi * mDim * nDim
		for i := 0; i < mDim; i++ {
			for j := 0; j < nDim; j++ {
				var sum float64
				gij := gOutF64[cOff+i*nDim+j]
				for l := 0; l < kDim; l++ {
					ai := aOff + i*kDim + l
					if transA {
						ai = aOff + l*mDim + i
					}
					bj := bOff + l*nDim + j
					if transB {
						bj = bOff + j*kDim + l
					}
					sum += aF64[ai] * bF64[bj]
					wantGA[ai] += gij * bF64[bj]
					wantGB[bj] += gij * aF64[ai]
				}
				wantC[cOff+i*nDim+j] = sum
			}
		}
	}

	mk := func(vals []float64, sh tensor.Shape) *tensor.Dense {
		if useF64 {
			return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(append([]float64(nil), vals...)))
		}
		f32 := make([]float32, len(vals))
		for i, v := range vals {
			f32[i] = float32(v)
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(f32))
	}

	m := NewEagerMachine()
	aN := NodeFromAny(m.Graph(), mk(aF64, shapeA), RequiresGrad())
	bN := NodeFromAny(m.Graph(), mk(bF64, shapeB), RequiresGrad())
	gN := NodeFromAny(m.Graph(), mk(gOutF64, shapeC))
	outN, err := BatchedMatMul(aN, bN, transA, transB)
	if err != nil {
		t.Fatalf("BatchedMatMul failed: %v", err)
	}
	if err := m.Backward(Must(Sum(Must(HadamardProd(outN, gN))))); err != nil {
		t.Fatalf("BatchedMatMul Backward failed: %v", err)
	}
	ga, _ := aN.Grad()
	gb, _ := bN.Grad()

	if useF64 {
		checkSliceCloseF64(t, "bmm.out.f64", wantC, outN.Value().(*tensor.Dense).Float64s(), 1e-10, 1e-10)
		checkSliceCloseF64(t, "bmm.ga.f64", wantGA, ga.(*tensor.Dense).Float64s(), 1e-10, 1e-10)
		checkSliceCloseF64(t, "bmm.gb.f64", wantGB, gb.(*tensor.Dense).Float64s(), 1e-10, 1e-10)
	} else {
		toF32 := func(s []float64) []float32 {
			r := make([]float32, len(s))
			for i, v := range s {
				r[i] = float32(v)
			}
			return r
		}
		checkSliceCloseF32(t, "bmm.out.f32", toF32(wantC), outN.Value().(*tensor.Dense).Float32s(), 1e-4, 1e-4)
		checkSliceCloseF32(t, "bmm.ga.f32", toF32(wantGA), ga.(*tensor.Dense).Float32s(), 1e-4, 1e-4)
		checkSliceCloseF32(t, "bmm.gb.f32", toF32(wantGB), gb.(*tensor.Dense).Float32s(), 1e-4, 1e-4)
	}
}

// checkEagerReleaseProperty runs random sequences of NoGrad ops with random
// Release calls (including on inputs and Reshape views) across varying shapes,
// asserting exact output parity with a release-free machine, caller-slice
// immutability, view integrity, and zero map leaks on NoGrad exit.
func checkEagerReleaseProperty(t testing.TB, data []byte) {
	c := &choices{data}
	rounds := 1 + c.intn(3)

	mPool := NewEagerMachine(EvalMode())
	mRef := NewEagerMachine(EvalMode())

	for round := 0; round < rounds; round++ {
		rows := 2 + c.intn(6)
		cols := 2 + c.intn(6)
		inData := c.float32s(rows * cols)
		inCopy := append([]float32(nil), inData...)
		inRefData := append([]float32(nil), inData...)

		var poolOut, refOut []float32
		var viewNode *Node
		var wantView []float32

		steps := 2 + c.intn(6)
		opKinds := make([]int, steps)
		relFlags := make([]bool, steps)
		for s := 0; s < steps; s++ {
			opKinds[s] = c.intn(4)
			relFlags[s] = c.bool()
		}
		releaseInput := c.bool()
		makeAlias := c.bool()

		if err := mPool.NoGrad(func() error {
			in := NodeFromAny(mPool.Graph(), tensor.New(tensor.WithShape(rows, cols), tensor.WithBacking(inData)))
			cur := in
			for s := 0; s < steps; s++ {
				prev := cur
				var next *Node
				var err error
				switch opKinds[s] {
				case 0:
					next, err = Rectify(cur)
				case 1:
					next, err = AddReLU(cur, cur)
				case 2:
					next, err = SoftMax(cur, 1)
				case 3:
					next, err = Add(cur, cur)
				}
				if err != nil {
					return err
				}
				if makeAlias && s == 0 {
					viewNode, err = Reshape(next, tensor.Shape{cols, rows})
					if err != nil {
						return err
					}
					wantView = append([]float32(nil), viewNode.Value().(*tensor.Dense).Float32s()...)
				}
				if prev == in {
					if releaseInput {
						Release(prev)
					}
				} else if relFlags[s] {
					Release(prev)
				}
				cur = next
			}
			poolOut = append([]float32(nil), cur.Value().(*tensor.Dense).Float32s()...)
			return nil
		}); err != nil {
			t.Fatalf("pooled NoGrad round %d failed: %v", round, err)
		}

		// Reference run without any Release calls
		if err := mRef.NoGrad(func() error {
			cur := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(rows, cols), tensor.WithBacking(inRefData)))
			for s := 0; s < steps; s++ {
				var err error
				switch opKinds[s] {
				case 0:
					cur, err = Rectify(cur)
				case 1:
					cur, err = AddReLU(cur, cur)
				case 2:
					cur, err = SoftMax(cur, 1)
				case 3:
					cur, err = Add(cur, cur)
				}
				if err != nil {
					return err
				}
			}
			refOut = append([]float32(nil), cur.Value().(*tensor.Dense).Float32s()...)
			return nil
		}); err != nil {
			t.Fatalf("ref NoGrad round %d failed: %v", round, err)
		}

		checkSliceCloseF32(t, "eager_release.out", refOut, poolOut, 0, 0)
		checkSliceCloseF32(t, "eager_release.caller_input", inCopy, inData, 0, 0)
		if viewNode != nil {
			checkSliceCloseF32(t, "eager_release.sibling_view", wantView, viewNode.Value().(*tensor.Dense).Float32s(), 0, 0)
		}
		if len(mPool.origF32) != 0 || len(mPool.origF64) != 0 || len(mPool.owned) != 0 || len(mPool.aliasCount) != 0 {
			t.Fatalf("tracking maps leaked after NoGrad exit: origF32=%d origF64=%d owned=%d alias=%d",
				len(mPool.origF32), len(mPool.origF64), len(mPool.owned), len(mPool.aliasCount))
		}
	}
}
