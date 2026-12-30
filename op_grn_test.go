package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"gorgonia.org/tensor"
)

func grnReference(x, gamma, beta []float32, n, hw, c int, eps float32) []float32 {
	out := make([]float32, len(x))
	for bi := 0; bi < n; bi++ {
		xb := x[bi*hw*c : (bi+1)*hw*c]
		ob := out[bi*hw*c : (bi+1)*hw*c]
		gx := make([]float64, c)
		for r := 0; r < hw; r++ {
			for ch := 0; ch < c; ch++ {
				v := float64(xb[r*c+ch])
				gx[ch] += v * v
			}
		}
		var sumGx float64
		for ch := 0; ch < c; ch++ {
			gx[ch] = math.Sqrt(gx[ch])
			sumGx += gx[ch]
		}
		denom := sumGx/float64(c) + float64(eps)
		for r := 0; r < hw; r++ {
			for ch := 0; ch < c; ch++ {
				var nx float64
				if denom != 0 {
					nx = gx[ch] / denom
				}
				ob[r*c+ch] = float32(float64(gamma[ch])*(float64(xb[r*c+ch])*nx) + float64(beta[ch]) + float64(xb[r*c+ch]))
			}
		}
	}
	return out
}

func TestGRNForwardAndPool(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	cases := []struct {
		n, h, w, c int
		param4D    bool
		eps        float32
		zeros      bool
	}{
		{1, 2, 3, 1, false, 1e-6, false},
		{1, 4, 4, 5, true, 1e-6, false},
		{2, 7, 5, 17, false, 1e-6, false},
		// Parallel path with non-multiple-of-4 channels (tests scalar tail in parallel)
		{1, 40, 32, 17, true, 1e-6, false},
		// Large enough to exercise parallelFor Pass 1 + Pass 2
		{2, 32, 32, 64, true, 1e-6, false},
		{1, 56, 56, 384, true, 1e-6, false},
		// All-zero input with eps == 0 must yield beta without NaN
		{1, 4, 4, 8, true, 0, true},
	}

	for _, tc := range cases {
		xData := make([]float32, tc.n*tc.h*tc.w*tc.c)
		if !tc.zeros {
			for i := range xData {
				xData[i] = (rng.Float32()*2 - 1) * 3.0
			}
		}
		gData := make([]float32, tc.c)
		bData := make([]float32, tc.c)
		for i := 0; i < tc.c; i++ {
			gData[i] = rng.Float32()*2 - 1
			bData[i] = (rng.Float32()*2 - 1) * 0.5
		}
		want := grnReference(xData, gData, bData, tc.n, tc.h*tc.w, tc.c, tc.eps)

		m := NewEagerMachine(EvalMode())
		gShape := tensor.Shape{tc.c}
		if tc.param4D {
			gShape = tensor.Shape{1, 1, 1, tc.c}
		}
		gNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(gShape...), tensor.WithBacking(gData)))
		bNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(gShape...), tensor.WithBacking(bData)))

		// Run 3 passes with Release to verify buffer pool reuse and bit-exact determinism.
		var firstPass []float32
		for pass := 0; pass < 3; pass++ {
			if err := m.NoGrad(func() error {
				xNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.n, tc.h, tc.w, tc.c), tensor.WithBacking(append([]float32(nil), xData...))))
				out, err := GRN(xNode, gNode, bNode, tc.eps)
				if err != nil {
					return err
				}
				got := out.Value().(*tensor.Dense).Float32s()
				if pass == 0 {
					firstPass = append([]float32(nil), got...)
				} else {
					for i := range got {
						if got[i] != firstPass[i] {
							t.Fatalf("case %+v pass=%d idx=%d non-deterministic: pass0=%g pass=%g", tc, pass, i, firstPass[i], got[i])
						}
					}
				}
				for i, wv := range want {
					tol := 1e-5 + 1e-5*math.Abs(float64(wv))
					if math.Abs(float64(got[i]-wv)) > tol {
						t.Fatalf("case %+v pass=%d idx=%d: want %g got %g", tc, pass, i, wv, got[i])
					}
				}
				Release(out)
				return nil
			}); err != nil {
				t.Fatalf("case %+v pass=%d: %v", tc, pass, err)
			}
		}
	}
}

func TestGRNValidation(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	x4 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 2, 2, 4), tensor.Of(Float32)))
	x3 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 2, 4), tensor.Of(Float32)))
	x64 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 2, 2, 4), tensor.Of(Float64)))
	p4 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.Of(Float32)))
	p3 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3), tensor.Of(Float32)))
	pBad4D := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 4, 1, 1), tensor.Of(Float32)))

	if _, err := GRN(nil, p4, p4, 1e-6); err == nil {
		t.Fatal("expected error for nil x")
	}
	if _, err := GRN(x4, p4, p4, -1); err == nil {
		t.Fatal("expected error for negative eps")
	}
	if _, err := GRN(x4, p4, p4, float32(math.NaN())); err == nil {
		t.Fatal("expected error for NaN eps")
	}
	if _, err := GRN(x3, p4, p4, 1e-6); err == nil {
		t.Fatal("expected error for non-4D x")
	}
	if _, err := GRN(x64, p4, p4, 1e-6); err == nil {
		t.Fatal("expected error for float64 x")
	}
	if _, err := GRN(x4, p3, p4, 1e-6); err == nil {
		t.Fatal("expected error for gamma channel mismatch")
	}
	if _, err := GRN(x4, p4, p3, 1e-6); err == nil {
		t.Fatal("expected error for beta channel mismatch")
	}
	if _, err := GRN(x4, pBad4D, p4, 1e-6); err == nil {
		t.Fatal("expected error for non-[1,1,1,C] 4D gamma shape")
	}
}

func TestConv2dAndQConv2dStride2EdgeGeometries(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	cases := []struct {
		ic, oc, h, w, kh, kw, pad, dil int
	}{
		{3, 8, 17, 19, 7, 7, 3, 1}, // odd dims, 7x7 stride-2 stem
		{4, 8, 9, 11, 3, 3, 1, 1},  // odd dims, 3x3 stride-2
		{2, 4, 2, 2, 3, 3, 4, 4},   // empty interior geometry (ix >= w)
		{3, 4, 5, 7, 3, 3, 2, 2},   // dilated stride-2
	}
	for _, tc := range cases {
		imData := make([]float32, tc.ic*tc.h*tc.w)
		for i := range imData {
			imData[i] = (rng.Float32()*2 - 1) * 1.2
		}
		wData := make([]float32, tc.oc*tc.ic*tc.kh*tc.kw)
		for i := range wData {
			wData[i] = (rng.Float32()*2 - 1) * 0.4
		}
		bData := make([]float32, tc.oc)
		for i := range bData {
			bData[i] = (rng.Float32()*2 - 1) * 0.1
		}
		imT := tensor.New(tensor.WithShape(1, tc.ic, tc.h, tc.w), tensor.WithBacking(imData))
		wT := tensor.New(tensor.WithShape(tc.oc, tc.ic, tc.kh, tc.kw), tensor.WithBacking(wData))
		bT := tensor.New(tensor.WithShape(tc.oc), tensor.WithBacking(bData))
		qw, err := PackQWeights(wT, bT)
		if err != nil {
			t.Fatal(err)
		}

		// Compute direct scalar reference conv2d
		oh := (tc.h+2*tc.pad-tc.dil*(tc.kh-1)-1)/2 + 1
		ow := (tc.w+2*tc.pad-tc.dil*(tc.kw-1)-1)/2 + 1
		ref := make([]float32, tc.oc*oh*ow)
		for oc := 0; oc < tc.oc; oc++ {
			for oy := 0; oy < oh; oy++ {
				for ox := 0; ox < ow; ox++ {
					sum := bData[oc]
					for ic := 0; ic < tc.ic; ic++ {
						for ky := 0; ky < tc.kh; ky++ {
							iy := oy*2 + ky*tc.dil - tc.pad
							if iy < 0 || iy >= tc.h {
								continue
							}
							for kx := 0; kx < tc.kw; kx++ {
								ix := ox*2 + kx*tc.dil - tc.pad
								if ix < 0 || ix >= tc.w {
									continue
								}
								sum += imData[(ic*tc.h+iy)*tc.w+ix] * wData[((oc*tc.ic+ic)*tc.kh+ky)*tc.kw+kx]
							}
						}
					}
					ref[(oc*oh+oy)*ow+ox] = sum
				}
			}
		}

		m := NewEagerMachine(EvalMode())
		if err := m.NoGrad(func() error {
			imN := NodeFromAny(m.Graph(), imT)
			wN := NodeFromAny(m.Graph(), wT)
			bN := NodeFromAny(m.Graph(), bT)
			fpN, err := GroupedConv2d(imN, wN, bN, []int{tc.pad, tc.pad}, []int{2, 2}, []int{tc.dil, tc.dil}, 1)
			if err != nil {
				return err
			}
			qN, err := QConv2d(imN, qw, []int{tc.pad, tc.pad}, []int{2, 2}, []int{tc.dil, tc.dil}, false)
			if err != nil {
				return err
			}
			fp := fpN.Value().(*tensor.Dense).Float32s()
			q := qN.Value().(*tensor.Dense).Float32s()
			for i, wv := range ref {
				if math.Abs(float64(fp[i]-wv)) > 1e-4 {
					t.Fatalf("FP32 stride-2 case %+v idx=%d: want %g got %g", tc, i, wv, fp[i])
				}
				if math.Abs(float64(q[i]-wv)) > 0.2 {
					t.Fatalf("INT8 stride-2 case %+v idx=%d: want %g got %g", tc, i, wv, q[i])
				}
			}
			Release(fpN, qN)
			return nil
		}); err != nil {
			t.Fatalf("case %+v: %v", tc, err)
		}
	}
}

func TestQLinearPerTokenOutlierResilience(t *testing.T) {
	// Token 0 has 1000x larger magnitude than tokens 1..15; per-token dynamic
	// quantization must keep tokens 1..15 accurate instead of crushing them to 0.
	rng := rand.New(rand.NewSource(123))
	sq, inDim, outDim := 16, 64, 32
	w := make([]float32, outDim*inDim)
	b := make([]float32, outDim)
	x := make([]float32, sq*inDim)
	for i := range w {
		w[i] = (rng.Float32()*2 - 1) * 0.5
	}
	for i := range b {
		b[i] = (rng.Float32()*2 - 1) * 0.1
	}
	for r := 0; r < sq; r++ {
		scale := float32(1.0)
		if r == 0 {
			scale = 1000.0
		}
		for c := 0; c < inDim; c++ {
			x[r*inDim+c] = (rng.Float32()*2 - 1) * scale
		}
	}

	wT := tensor.New(tensor.WithShape(outDim, inDim), tensor.WithBacking(w))
	bT := tensor.New(tensor.WithShape(outDim), tensor.WithBacking(b))
	xT := tensor.New(tensor.WithShape(sq, inDim), tensor.WithBacking(x))
	qw, err := PackQWeights(wT, bT)
	if err != nil {
		t.Fatal(err)
	}

	m := NewEagerMachine(EvalMode())
	var refOut, qOut []float32
	if err := m.NoGrad(func() error {
		xn := NodeFromAny(m.Graph(), xT)
		wn := NodeFromAny(m.Graph(), wT)
		bn := NodeFromAny(m.Graph(), bT)
		rNode, err := Linear(xn, wn, bn)
		if err != nil {
			return err
		}
		qNode, err := QLinear(xn, qw, false)
		if err != nil {
			return err
		}
		refOut = append([]float32(nil), rNode.Value().(*tensor.Dense).Float32s()...)
		qOut = append([]float32(nil), qNode.Value().(*tensor.Dense).Float32s()...)
		Release(rNode, qNode)
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	// Non-outlier rows (1..15) would have ~100% relative error with per-tensor quant,
	// but stay well within 0.1 absolute error (and <3% relative) with per-token quant.
	// Also test an all-zero token (row 14) and a NaN token (row 15).
	for c := 0; c < inDim; c++ {
		x[14*inDim+c] = 0
	}
	x[15*inDim] = float32(math.NaN())
	xT2 := tensor.New(tensor.WithShape(sq, inDim), tensor.WithBacking(x))
	var qOut2 []float32
	if err := m.NoGrad(func() error {
		qNode, err := QLinear(NodeFromAny(m.Graph(), xT2), qw, false)
		if err != nil {
			return err
		}
		qOut2 = append([]float32(nil), qNode.Value().(*tensor.Dense).Float32s()...)
		Release(qNode)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	for c := 0; c < outDim; c++ {
		if qOut2[14*outDim+c] != b[c] {
			t.Fatalf("all-zero token col %d: want bias %g got %g", c, b[c], qOut2[14*outDim+c])
		}
		if !math.IsNaN(float64(qOut2[15*outDim+c])) {
			t.Fatalf("NaN token col %d: want NaN got %g", c, qOut2[15*outDim+c])
		}
	}

	var maxNonOutlierErr float64
	for r := 1; r < 14; r++ {
		for c := 0; c < outDim; c++ {
			d := math.Abs(float64(qOut[r*outDim+c] - refOut[r*outDim+c]))
			if d > maxNonOutlierErr {
				maxNonOutlierErr = d
			}
		}
	}
	if maxNonOutlierErr > 0.1 {
		t.Fatalf("non-outlier rows crushed by outlier token: max abs err = %g (want < 0.1)", maxNonOutlierErr)
	}
}

func TestQMultiHeadAttentionTiledAndFP16(t *testing.T) {
	// Exercise the 2D (head, qBlock) tiled path (sq*sk*4 > 512KB even at
	// GOMAXPROCS=1) and FP16 Attn@V fast path + power-of-two V scaling + NaN/Inf fallback.
	rng := rand.New(rand.NewSource(2025))
	sq, sk, nHeads, headDim := 300, 460, 6, 64
	dModel := nHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	qData := make([]float32, sq*dModel)
	kData := make([]float32, sk*dModel)
	vData := make([]float32, sk*dModel)
	for i := range qData {
		qData[i] = (rng.Float32()*2 - 1) * 0.5
	}
	for i := range kData {
		kData[i] = (rng.Float32()*2 - 1) * 0.5
	}
	// Nonzero-mean V to verify full probability mass preservation.
	for i := range vData {
		vData[i] = 2.0 + (rng.Float32()*2-1)*0.5
	}

	m := NewEagerMachine(EvalMode())
	var refOut, qOut []float32
	if err := m.NoGrad(func() error {
		qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)))
		kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)))
		vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vData)))
		rNode, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
		if err != nil {
			return err
		}
		qNode, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
		if err != nil {
			return err
		}
		refOut = append([]float32(nil), rNode.Value().(*tensor.Dense).Float32s()...)
		qOut = append([]float32(nil), qNode.Value().(*tensor.Dense).Float32s()...)
		Release(rNode, qNode)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	var diffSq, normSq float64
	for i := range refOut {
		d := float64(qOut[i] - refOut[i])
		diffSq += d * d
		normSq += float64(refOut[i]) * float64(refOut[i])
	}
	if relErr := math.Sqrt(diffSq) / math.Sqrt(normSq); relErr > 5e-3 {
		t.Fatalf("tiled QMultiHeadAttention nonzero-mean V relErr=%g (want < 5e-3)", relErr)
	}

	// Verify extreme finite V scales (1e-8 and 1e5 — beyond binary16 max 65504) match FP32,
	// and Inf/NaN fall back cleanly.
	for _, vMag := range []float32{1e-8, 1e5} {
		vScaled := make([]float32, len(vData))
		for i, v := range vData {
			vScaled[i] = v * vMag
		}
		var refS, gotS []float32
		if err := m.NoGrad(func() error {
			qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)))
			kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)))
			vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vScaled)))
			rNode, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			qNode, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			refS = append([]float32(nil), rNode.Value().(*tensor.Dense).Float32s()...)
			gotS = append([]float32(nil), qNode.Value().(*tensor.Dense).Float32s()...)
			Release(rNode, qNode)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		var d2, n2 float64
		for i := range refS {
			if math.IsNaN(float64(gotS[i])) || math.IsInf(float64(gotS[i]), 0) {
				t.Fatalf("vMag=%g idx=%d produced non-finite %v", vMag, i, gotS[i])
			}
			d := float64(gotS[i] - refS[i])
			d2 += d * d
			n2 += float64(refS[i]) * float64(refS[i])
		}
		if relErr := math.Sqrt(d2) / math.Sqrt(n2); relErr > 5e-3 {
			t.Fatalf("vMag=%g QMultiHeadAttention relErr=%g (want < 5e-3)", vMag, relErr)
		}
	}

	// Verify NaN propagation in head 1 while head 0 stays finite.
	vNaN := append([]float32(nil), vData...)
	vNaN[1*dModel+headDim] = float32(math.NaN())
	if err := m.NoGrad(func() error {
		qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)))
		kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)))
		vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vNaN)))
		qNode, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
		if err != nil {
			return err
		}
		got := qNode.Value().(*tensor.Dense).Float32s()
		if math.IsNaN(float64(got[0])) || math.IsInf(float64(got[0]), 0) {
			t.Fatalf("head 0 affected by head 1 NaN: %v", got[0])
		}
		if !math.IsNaN(float64(got[headDim])) {
			t.Fatalf("NaN V head 1 col 0: got %v, want NaN", got[headDim])
		}
		Release(qNode)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestDepthwiseConv2dBHWC4PixelDispatch(t *testing.T) {
	// Exercise op_dwconv_bhwc.go's 4-pixel interior fast path across ow % 4 = 0..3,
	// widths near kw+3, padding, and channel counts both divisible and non-divisible by 16.
	rng := rand.New(rand.NewSource(777))
	cases := []struct {
		h, w, c, k, pad int
	}{
		{8, 10, 16, 7, 3}, // w == kw+3, ow=10 (ow%4==2)
		{8, 11, 32, 7, 3}, // ow=11 (ow%4==3)
		{8, 12, 16, 7, 3}, // ow=12 (ow%4==0)
		{8, 13, 20, 7, 3}, // ow=13 (ow%4==1), c%16!=0 fallback
		{7, 9, 16, 3, 1},  // small kernel
		{6, 6, 16, 7, 3},  // w < kw+3 (no 4-pixel interior block)
	}
	for _, tc := range cases {
		xData := make([]float32, tc.h*tc.w*tc.c)
		for i := range xData {
			xData[i] = (rng.Float32()*2 - 1) * 1.5
		}
		wData := make([]float32, tc.c*tc.k*tc.k)
		for i := range wData {
			wData[i] = (rng.Float32()*2 - 1) * 0.5
		}
		bData := make([]float32, tc.c)
		for i := range bData {
			bData[i] = (rng.Float32()*2 - 1) * 0.2
		}

		// Reference via BCHW GroupedConv2d
		m := NewEagerMachine(EvalMode())
		if err := m.NoGrad(func() error {
			xBHWC := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, tc.h, tc.w, tc.c), tensor.WithBacking(xData)))
			wN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c, 1, tc.k, tc.k), tensor.WithBacking(wData)))
			bN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c), tensor.WithBacking(bData)))

			gotN, err := DepthwiseConv2dBHWC(xBHWC, wN, bN, []int{tc.pad, tc.pad}, []int{1, 1})
			if err != nil {
				return err
			}
			xBCHW, err := Transpose(xBHWC, 0, 3, 1, 2)
			if err != nil {
				return err
			}
			refBCHW, err := GroupedConv2d(xBCHW, wN, bN, []int{tc.pad, tc.pad}, []int{1, 1}, nil, tc.c)
			if err != nil {
				return err
			}
			refBHWC, err := Transpose(refBCHW, 0, 2, 3, 1)
			if err != nil {
				return err
			}
			got := gotN.Value().(*tensor.Dense).Float32s()
			ref := refBHWC.Value().(*tensor.Dense).Float32s()
			for i := range ref {
				if math.Abs(float64(got[i]-ref[i])) > 1e-4 {
					t.Fatalf("case %+v idx=%d: want %g got %g", tc, i, ref[i], got[i])
				}
			}
			Release(gotN, xBCHW, refBCHW, refBHWC)
			return nil
		}); err != nil {
			t.Fatalf("case %+v: %v", tc, err)
		}
	}
}
