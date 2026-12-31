package gorgonia

import (
	"hash"
	"math"
	"math/rand"
	"testing"

	"github.com/chewxy/hm"
	"gorgonia.org/tensor"
)

type testOffsetViewOp struct{}

func (testOffsetViewOp) Arity() int { return 1 }
func (testOffsetViewOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(makeTensorType(2, a), makeTensorType(2, a))
}
func (testOffsetViewOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	sh := inputs[0].(tensor.Shape)
	return tensor.Shape{sh[0] / 2, sh[1]}, nil
}
func (testOffsetViewOp) Do(inputs ...Value) (Value, error) {
	src := inputs[0].(*tensor.Dense)
	sh := src.Shape()
	half := src.Size() / 2
	return tensor.New(tensor.WithShape(sh[0]/2, sh[1]), tensor.WithBacking(src.Float32s()[half:])), nil
}
func (testOffsetViewOp) ReturnsPtr() bool      { return true }
func (testOffsetViewOp) CallsExtern() bool     { return false }
func (testOffsetViewOp) OverwritesInput() int  { return -1 }
func (testOffsetViewOp) WriteHash(h hash.Hash) { _, _ = h.Write([]byte("testOffsetViewOp")) }
func (testOffsetViewOp) Hashcode() uint32      { return 0x12345678 }
func (testOffsetViewOp) String() string        { return "testOffsetViewOp" }

func TestDepthwiseConv2dBHWCParity(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	cases := []struct {
		n, h, w, c int
		kh, kw     int
		pad, str   []int
		bias       bool
	}{
		{1, 16, 16, 96, 7, 7, []int{3, 3}, []int{1, 1}, true},
		{2, 9, 11, 37, 5, 3, []int{2, 1}, []int{1, 1}, true},
		{1, 12, 10, 19, 3, 3, []int{1, 1}, []int{2, 2}, false},
		{1, 7, 7, 3, 7, 7, []int{3, 3}, []int{1, 1}, true},
		{1, 5, 5, 1, 3, 3, []int{0, 0}, []int{1, 1}, false},
	}

	m := NewEagerMachine(EvalMode())
	for _, tc := range cases {
		xData := make([]float32, tc.n*tc.h*tc.w*tc.c)
		for i := range xData {
			xData[i] = rng.Float32()*2 - 1
		}
		wData := make([]float32, tc.c*tc.kh*tc.kw)
		for i := range wData {
			wData[i] = rng.Float32()*2 - 1
		}
		var bNode *Node
		if tc.bias {
			bData := make([]float32, tc.c)
			for i := range bData {
				bData[i] = rng.Float32()*2 - 1
			}
			bNode = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c), tensor.WithBacking(bData)))
		}
		xT := tensor.New(tensor.WithShape(tc.n, tc.h, tc.w, tc.c), tensor.WithBacking(xData))
		wNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c, 1, tc.kh, tc.kw), tensor.WithBacking(wData)))

		var refOut, gotOut []float32
		err := m.NoGrad(func() error {
			x := NodeFromAny(m.Graph(), xT)
			bchw, err := Transpose(x, 0, 3, 1, 2)
			if err != nil {
				return err
			}
			conv, err := GroupedConv2d(bchw, wNode, bNode, tc.pad, tc.str, nil, tc.c)
			if err != nil {
				return err
			}
			Release(bchw)
			bhwc, err := Transpose(conv, 0, 2, 3, 1)
			if err != nil {
				return err
			}
			Release(conv)
			refOut = append([]float32(nil), bhwc.Value().(*tensor.Dense).Float32s()...)
			Release(bhwc)

			// Run twice so second run exercises EagerMachine pooled prealloc path.
			for iter := 0; iter < 2; iter++ {
				got, err := DepthwiseConv2dBHWC(x, wNode, bNode, tc.pad, tc.str)
				if err != nil {
					return err
				}
				gotOut = append([]float32(nil), got.Value().(*tensor.Dense).Float32s()...)
				Release(got)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("case %+v: %v", tc, err)
		}
		if len(gotOut) != len(refOut) {
			t.Fatalf("case %+v: len mismatch %d vs %d", tc, len(gotOut), len(refOut))
		}
		for i := range refOut {
			if diff := math.Abs(float64(gotOut[i] - refOut[i])); diff > 1e-4 {
				t.Fatalf("case %+v idx %d: want %g got %g (diff %g)", tc, i, refOut[i], gotOut[i], diff)
			}
		}
	}
}

func TestQWeightsScaleOutput(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	outDim, inDim, seq := 24, 32, 17
	wData := make([]float32, outDim*inDim)
	bData := make([]float32, outDim)
	sData := make([]float32, outDim)
	xData := make([]float32, seq*inDim)
	for i := range wData {
		wData[i] = rng.Float32()*2 - 1
	}
	for i := range bData {
		bData[i] = rng.Float32()*2 - 1
	}
	for i := range sData {
		// Mix positive, negative, and tiny layer-scale values.
		sData[i] = (rng.Float32()*2 - 1) * 0.1
	}
	for i := range xData {
		xData[i] = rng.Float32()*2 - 1
	}

	wT := tensor.New(tensor.WithShape(outDim, inDim), tensor.WithBacking(wData))
	bT := tensor.New(tensor.WithShape(outDim), tensor.WithBacking(bData))
	sT := tensor.New(tensor.WithShape(outDim, 1, 1), tensor.WithBacking(sData))

	qwRef, err := PackQWeights(wT, bT)
	if err != nil {
		t.Fatal(err)
	}
	qwScaled, err := qwRef.WithOutputScale(sT)
	if err != nil {
		t.Fatal(err)
	}
	// Verify negative folded scale rejects fused ReLU on QLinear.
	mCheck := NewEagerMachine(EvalMode())
	_ = mCheck.NoGrad(func() error {
		x := NodeFromAny(mCheck.Graph(), tensor.New(tensor.WithShape(seq, inDim), tensor.WithBacking(xData)))
		if _, err := QLinear(x, qwScaled, true); err == nil {
			t.Fatalf("expected error for QLinear(relu=true) with negative folded scale")
		}
		return nil
	})

	m := NewEagerMachine(EvalMode())
	err = m.NoGrad(func() error {
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(seq, inDim), tensor.WithBacking(xData)))
		yRef, err := QLinear(x, qwRef, false)
		if err != nil {
			return err
		}
		yGot, err := QLinear(x, qwScaled, false)
		if err != nil {
			return err
		}
		r := yRef.Value().(*tensor.Dense).Float32s()
		g := yGot.Value().(*tensor.Dense).Float32s()
		for row := 0; row < seq; row++ {
			for col := 0; col < outDim; col++ {
				want := r[row*outDim+col] * sData[col]
				got := g[row*outDim+col]
				if math.Abs(float64(got-want)) > 1e-5 {
					t.Fatalf("(%d,%d): want %g got %g", row, col, want, got)
				}
			}
		}
		Release(yRef, yGot)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestEagerReleaseAliasAndEvalStochasticDepth(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	xT := tensor.New(tensor.WithShape(1, 8, 8, 16), tensor.WithBacking(make([]float32, 1*8*8*16)))
	for i := range xT.Float32s() {
		xT.Float32s()[i] = float32(i) * 0.1
	}

	err := m.NoGrad(func() error {
		x := NodeFromAny(m.Graph(), xT)
		y, err := GELU(x)
		if err != nil {
			return err
		}
		yPtr := denseBasePtr(y.Value())
		// Alias via Reshape + Eval-mode StochasticDepth.
		flat, err := Reshape(y, tensor.Shape{64, 16})
		if err != nil {
			return err
		}
		sd, err := StochasticDepth(y, 0.2)
		if err != nil {
			return err
		}
		if denseBasePtr(sd.Value()) != yPtr {
			t.Fatalf("expected zero-copy alias from eval NoGrad StochasticDepth")
		}
		// Release aliases first, then original node — buffer MUST return to freeF32.
		Release(flat)
		Release(sd)
		if len(m.freeF32) != 0 {
			t.Fatalf("buffer recycled prematurely while y still live")
		}
		Release(y)
		if len(m.freeF32) == 0 {
			t.Fatalf("expected owned buffer to be recycled after all aliases released")
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	// Offset-view aliasing: if an op returns a non-zero offset view into an owned
	// buffer, EagerMachine must disown the parent buffer so releasing the parent
	// and a zero-offset alias cannot recycle the backing array while the offset
	// view is still live.
	m2 := NewEagerMachine(EvalMode())
	x2 := tensor.New(tensor.WithShape(4, 64), tensor.WithBacking(make([]float32, 4*64)))
	if err := m2.NoGrad(func() error {
		y, err := GELU(NodeFromAny(m2.Graph(), x2))
		if err != nil {
			return err
		}
		q, err := Reshape(y, tensor.Shape{2, 128})
		if err != nil {
			return err
		}
		// Apply a custom op returning a non-zero offset view into y's backing slice.
		k, err := ApplyOp(testOffsetViewOp{}, y)
		if err != nil {
			return err
		}
		Release(y)
		Release(q)
		if len(m2.freeF32) != 0 {
			t.Fatalf("buffer recycled while offset view k is still live")
		}
		_ = k
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	// Eval StochasticDepth on a caller-owned leaf must NOT recycle the leaf.
	m3 := NewEagerMachine(EvalMode())
	if err := m3.NoGrad(func() error {
		leaf := NodeFromAny(m3.Graph(), xT)
		sd, err := StochasticDepth(leaf, 0.2)
		if err != nil {
			return err
		}
		if sd.Value() == leaf.Value() {
			t.Fatalf("expected ShallowClone header, not identical *tensor.Dense pointer")
		}
		Release(sd)
		if len(m3.freeF32) != 0 {
			t.Fatalf("caller-owned leaf buffer must not be recycled into pool")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestDepthwiseConv2dBHWCSymDiffAndEdgeCases(t *testing.T) {
	// Reject kernel larger than padded input even with stride > 1.
	mErr := NewEagerMachine(EvalMode())
	_ = mErr.NoGrad(func() error {
		x := NodeFromAny(mErr.Graph(), tensor.New(tensor.WithShape(1, 4, 4, 8), tensor.Of(tensor.Float32)))
		w := NodeFromAny(mErr.Graph(), tensor.New(tensor.WithShape(8, 1, 5, 5), tensor.Of(tensor.Float32)))
		if _, err := DepthwiseConv2dBHWC(x, w, nil, []int{0, 0}, []int{2, 2}); err == nil {
			t.Fatalf("expected error when kernel exceeds padded input with stride > 1")
		}
		return nil
	})

	// Gradient parity against Transpose -> GroupedConv2d -> Transpose (float32 & float64).
	rng := rand.New(rand.NewSource(55))
	n, h, w, c, kh, kw := 1, 6, 6, 8, 3, 3
	xF32 := make([]float32, n*h*w*c)
	wF32 := make([]float32, c*kh*kw)
	bF32 := make([]float32, c)
	for i := range xF32 {
		xF32[i] = rng.Float32()*2 - 1
	}
	for i := range wF32 {
		wF32[i] = rng.Float32()*2 - 1
	}
	for i := range bF32 {
		bF32[i] = rng.Float32()*2 - 1
	}

	runGrad := func(useBHWC bool) (gx, gw, gb []float32) {
		m := NewEagerMachine()
		xNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(n, h, w, c), tensor.WithBacking(append([]float32(nil), xF32...))), RequiresGrad())
		wNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(c, 1, kh, kw), tensor.WithBacking(append([]float32(nil), wF32...))), RequiresGrad())
		bNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(c), tensor.WithBacking(append([]float32(nil), bF32...))), RequiresGrad())
		var y *Node
		var err error
		if useBHWC {
			y, err = DepthwiseConv2dBHWC(xNode, wNode, bNode, []int{1, 1}, []int{1, 1})
		} else {
			bchw, err2 := Transpose(xNode, 0, 3, 1, 2)
			if err2 != nil {
				t.Fatal(err2)
			}
			conv, err2 := GroupedConv2d(bchw, wNode, bNode, []int{1, 1}, []int{1, 1}, nil, c)
			if err2 != nil {
				t.Fatal(err2)
			}
			y, err = Transpose(conv, 0, 2, 3, 1)
		}
		if err != nil {
			t.Fatal(err)
		}
		loss, err := Sum(y)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Backward(loss); err != nil {
			t.Fatal(err)
		}
		gxV, err := xNode.Grad()
		if err != nil {
			t.Fatal(err)
		}
		gwV, err := wNode.Grad()
		if err != nil {
			t.Fatal(err)
		}
		gbV, err := bNode.Grad()
		if err != nil {
			t.Fatal(err)
		}
		return gxV.(*tensor.Dense).Float32s(),
			gwV.(*tensor.Dense).Float32s(),
			gbV.(*tensor.Dense).Float32s()
	}

	rx, rw, rb := runGrad(false)
	gx, gw, gb := runGrad(true)
	for _, pair := range []struct {
		name string
		a, b []float32
	}{{"dX", rx, gx}, {"dW", rw, gw}, {"dB", rb, gb}} {
		for i := range pair.a {
			if math.Abs(float64(pair.a[i]-pair.b[i])) > 1e-4 {
				t.Fatalf("%s[%d]: want %g got %g", pair.name, i, pair.a[i], pair.b[i])
			}
		}
	}

	// Float64 forward parity.
	m64 := NewEagerMachine(EvalMode())
	x64 := make([]float64, len(xF32))
	w64 := make([]float64, len(wF32))
	b64 := make([]float64, len(bF32))
	for i := range xF32 {
		x64[i] = float64(xF32[i])
	}
	for i := range wF32 {
		w64[i] = float64(wF32[i])
	}
	for i := range bF32 {
		b64[i] = float64(bF32[i])
	}
	if err := m64.NoGrad(func() error {
		x := NodeFromAny(m64.Graph(), tensor.New(tensor.WithShape(n, h, w, c), tensor.WithBacking(x64)))
		wn := NodeFromAny(m64.Graph(), tensor.New(tensor.WithShape(c, 1, kh, kw), tensor.WithBacking(w64)))
		bn := NodeFromAny(m64.Graph(), tensor.New(tensor.WithShape(c), tensor.WithBacking(b64)))
		bchw, _ := Transpose(x, 0, 3, 1, 2)
		conv, _ := GroupedConv2d(bchw, wn, bn, []int{1, 1}, []int{1, 1}, nil, c)
		ref, _ := Transpose(conv, 0, 2, 3, 1)
		got, err := DepthwiseConv2dBHWC(x, wn, bn, []int{1, 1}, []int{1, 1})
		if err != nil {
			return err
		}
		r, g := ref.Value().(*tensor.Dense).Float64s(), got.Value().(*tensor.Dense).Float64s()
		for i := range r {
			if math.Abs(r[i]-g[i]) > 1e-12 {
				t.Fatalf("f64[%d]: want %g got %g", i, r[i], g[i])
			}
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	// Strided + padded SymDiff parity against Transpose->GroupedConv2d->Transpose reference.
	for _, tc := range []struct {
		name        string
		n, h, w, c  int
		kh, kw      int
		pad, stride []int
	}{
		{"stride2_pad1_k3", 2, 9, 11, 13, 3, 3, []int{1, 1}, []int{2, 2}},
		{"stride1_pad3_k7", 2, 10, 12, 17, 7, 7, []int{3, 3}, []int{1, 1}},
		{"asym_stride_pad", 2, 11, 13, 9, 5, 3, []int{2, 1}, []int{2, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(77))
			xData := make([]float32, tc.n*tc.h*tc.w*tc.c)
			wData := make([]float32, tc.c*tc.kh*tc.kw)
			bData := make([]float32, tc.c)
			for i := range xData {
				xData[i] = float32(rng.NormFloat64())
			}
			for i := range wData {
				wData[i] = float32(rng.NormFloat64())
			}
			for i := range bData {
				bData[i] = float32(rng.NormFloat64())
			}
			runRef := func(useBHWC bool) ([]float32, []float32, []float32) {
				m := NewEagerMachine()
				xn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.n, tc.h, tc.w, tc.c), tensor.WithBacking(append([]float32(nil), xData...))), RequiresGrad())
				wn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c, 1, tc.kh, tc.kw), tensor.WithBacking(append([]float32(nil), wData...))), RequiresGrad())
				bn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c), tensor.WithBacking(append([]float32(nil), bData...))), RequiresGrad())
				var y *Node
				var err error
				if useBHWC {
					y, err = DepthwiseConv2dBHWC(xn, wn, bn, tc.pad, tc.stride)
				} else {
					bchw, err2 := Transpose(xn, 0, 3, 1, 2)
					if err2 != nil {
						t.Fatal(err2)
					}
					conv, err2 := GroupedConv2d(bchw, wn, bn, tc.pad, tc.stride, nil, tc.c)
					if err2 != nil {
						t.Fatal(err2)
					}
					y, err = Transpose(conv, 0, 2, 3, 1)
				}
				if err != nil {
					t.Fatal(err)
				}
				ct := make([]float32, y.Shape().TotalSize())
				rng2 := rand.New(rand.NewSource(99))
				for i := range ct {
					ct[i] = float32(rng2.NormFloat64())
				}
				ctNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(y.Shape().Clone()...), tensor.WithBacking(ct)))
				if err := m.Backward(Must(Sum(Must(HadamardProd(y, ctNode))))); err != nil {
					t.Fatal(err)
				}
				gxV, _ := xn.Grad()
				gwV, _ := wn.Grad()
				gbV, _ := bn.Grad()
				return gxV.(*tensor.Dense).Float32s(), gwV.(*tensor.Dense).Float32s(), gbV.(*tensor.Dense).Float32s()
			}
			rx, rw, rb := runRef(false)
			gx, gw, gb := runRef(true)
			for _, pair := range []struct {
				name string
				a, b []float32
			}{{"dX", rx, gx}, {"dW", rw, gw}, {"dB", rb, gb}} {
				for i := range pair.a {
					if math.Abs(float64(pair.a[i]-pair.b[i])) > 1e-4*(1+math.Abs(float64(pair.a[i]))) {
						t.Fatalf("%s[%d]: want %g got %g", pair.name, i, pair.a[i], pair.b[i])
					}
				}
			}
		})
	}
}
