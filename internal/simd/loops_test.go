package simd

import (
	"math"
	"math/rand"
	"testing"
)

func random(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

func TestDot(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 70; n++ {
		a, b := random(r, n), random(r, n+1)
		var want float64
		for i, v := range a {
			want += float64(v) * float64(b[i])
		}
		if got := float64(Dot(a, b)); math.Abs(got-want) > 1e-5 {
			t.Errorf("%d elements: want %v, got %v", n, want, got)
		}
	}
}

func TestCorrelate(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 40; n++ {
		for _, k := range [][2]int{{1, 1}, {1, 2}, {3, 3}, {7, 7}, {2, 5}, {5, 4}} {
			kh, kw := k[0], k[1]
			stride := n + kw + 2
			in, w := random(r, (kh-1)*stride+n+kw-1), random(r, kh*kw)
			out := random(r, n+3)
			after := append([]float32(nil), out[n:]...)
			Correlate(out[:n], in, stride, w, kh, kw, 0.5)
			for x := 0; x < n; x++ {
				want := 0.5
				for y := 0; y < kh; y++ {
					for c := 0; c < kw; c++ {
						want += float64(w[y*kw+c]) * float64(in[y*stride+x+c])
					}
				}
				if got := float64(out[x]); math.Abs(got-want) > 1e-5 {
					t.Fatalf("%d elements, kernel %v: want %v, got %v", n, k, want, got)
				}
			}
			for i, v := range after {
				if out[n+i] != v {
					t.Fatalf("%d elements, kernel %v: wrote after the end", n, k)
				}
			}
		}
	}
}

func TestDots8(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for h := 1; h < 6; h++ {
		for n := 4; n < 30; n += 4 {
			sa, sb := n+9, n+2
			a, b := random(r, (h-1)*sa+n+7), random(r, (h-1)*sb+n)
			for i, got := range Dots8(h, n, a, sa, b, sb) {
				var want float64
				for y := 0; y < h; y++ {
					for x := 0; x < n; x++ {
						want += float64(a[y*sa+x+i]) * float64(b[y*sb+x])
					}
				}
				if math.Abs(float64(got)-want) > 1e-5 {
					t.Fatalf("%d×%d, sum %d: want %v, got %v", h, n, i, want, got)
				}
			}
		}
	}
}

func TestGELU(t *testing.T) {
	var x []float32
	for v := float32(-30); v <= 30; v += 0.0037 {
		x = append(x, v)
	}
	x = append(x, 0, float32(math.Copysign(0, -1)), 1e10, -1e10, 1e-30, 3e38, -3e38) // the length is not a multiple of 4
	g, out, diff := make([]float32, len(x)), make([]float32, len(x)), make([]float32, len(x))
	for i := range g {
		g[i] = 2
	}
	GELU(out, x)
	GELUDiff(diff, x, g)
	for i, v := range x {
		v := float64(v)
		cdf := math.Erfc(-v/math.Sqrt2) / 2
		if want := v * cdf; math.Abs(float64(out[i])-want) > 3e-7*math.Max(1, math.Abs(want)) {
			t.Errorf("GELU(%v): want %v, got %v", v, want, out[i])
		}
		if want := 2 * (cdf + v*math.Exp(-v*v/2)/math.Sqrt(2*math.Pi)); math.Abs(float64(diff[i])-want) > 1e-6 {
			t.Errorf("gradient of GELU(%v): want %v, got %v", v, want, diff[i])
		}
	}

	special := []float32{float32(math.NaN()), float32(math.Inf(1)), 1, 2}
	GELU(special, special)
	if special[0] == special[0] || !math.IsInf(float64(special[1]), 1) {
		t.Errorf("GELU of NaN and +Inf: got %v", special[:2])
	}
}

func TestSiLU(t *testing.T) {
	var x []float32
	for v := float32(-30); v <= 30; v += 0.0037 {
		x = append(x, v)
	}
	x = append(x, 0, float32(math.Copysign(0, -1)), 100, -100, 1e10, -1e10, 1e-30, 3e38, -3e38)
	g, out, diff := make([]float32, len(x)), make([]float32, len(x)), make([]float32, len(x))
	for i := range g {
		g[i] = float32((i%7)-3) * 0.75
	}
	SiLU(out, x)
	SiLUDiff(diff, x, g)
	refSiLU := func(v float32) (val, d float64) {
		vf := float64(v)
		sig := 1.0 / (1.0 + math.Exp(-vf))
		if vf < 0 {
			e := math.Exp(vf)
			sig = e / (1.0 + e)
		}
		clamped := vf
		if clamped > 87 {
			clamped = 87
		} else if clamped < -87 {
			clamped = -87
		}
		return vf * sig, sig * (1 + clamped*(1-sig))
	}
	for i, v := range x {
		want, wantD := refSiLU(v)
		if math.Abs(float64(out[i])-want) > 3e-7*math.Max(1, math.Abs(want)) {
			t.Errorf("SiLU(%v): want %v, got %v", v, want, out[i])
		}
		wantDiff := float64(g[i]) * wantD
		if math.Abs(float64(diff[i])-wantDiff) > 1e-6*math.Max(1, math.Abs(wantDiff)) {
			t.Errorf("SiLUDiff(%v, g=%v): want %v, got %v", v, g[i], wantDiff, diff[i])
		}
	}

	// Length sweep including n=0..3 (tail-only path) and non-multiples of 4 with sentinel guard.
	r := rand.New(rand.NewSource(7))
	for n := 0; n <= 17; n++ {
		in := random(r, n)
		gr := random(r, n)
		o := make([]float32, n+3)
		d := make([]float32, n+3)
		for i := range o {
			o[i], d[i] = -99, -99
		}
		SiLU(o[:n], in)
		SiLUDiff(d[:n], in, gr)
		for i, v := range in {
			want, wantD := refSiLU(v)
			if math.Abs(float64(o[i])-want) > 3e-7*math.Max(1, math.Abs(want)) {
				t.Fatalf("n=%d i=%d SiLU(%v): want %v, got %v", n, i, v, want, o[i])
			}
			if math.Abs(float64(d[i])-float64(gr[i])*wantD) > 1e-6*math.Max(1, math.Abs(float64(gr[i])*wantD)) {
				t.Fatalf("n=%d i=%d SiLUDiff(%v): want %v, got %v", n, i, v, float64(gr[i])*wantD, d[i])
			}
		}
		for i := n; i < len(o); i++ {
			if o[i] != -99 || d[i] != -99 {
				t.Fatalf("n=%d wrote past end at %d", n, i)
			}
		}
	}

	// NaN, +Inf, -Inf at every lane position in [0..3] for both SiLU and SiLUDiff.
	nan := float32(math.NaN())
	posInf, negInf := float32(math.Inf(1)), float32(math.Inf(-1))
	for pos := 0; pos < 4; pos++ {
		in := []float32{1, -1, 0.5, -0.5}
		gr := []float32{1.5, -2.0, 0.5, 3.0}
		outS, outD := make([]float32, 4), make([]float32, 4)

		in[pos] = nan
		SiLU(outS, in)
		SiLUDiff(outD, in, gr)
		if !math.IsNaN(float64(outS[pos])) || !math.IsNaN(float64(outD[pos])) {
			t.Errorf("pos=%d NaN: SiLU=%v SiLUDiff=%v", pos, outS[pos], outD[pos])
		}

		in[pos] = posInf
		SiLU(outS, in)
		SiLUDiff(outD, in, gr)
		if !math.IsInf(float64(outS[pos]), 1) {
			t.Errorf("pos=%d +Inf SiLU=%v, want +Inf", pos, outS[pos])
		}
		if math.Abs(float64(outD[pos])-float64(gr[pos])) > 1e-6 {
			t.Errorf("pos=%d +Inf SiLUDiff=%v, want %v", pos, outD[pos], gr[pos])
		}

		in[pos] = negInf
		SiLU(outS, in)
		SiLUDiff(outD, in, gr)
		// IEEE 754: (-Inf) * sigmoid(-Inf) = (-Inf) * 0 = NaN (matches PyTorch F.silu)
		if !math.IsNaN(float64(outS[pos])) {
			t.Errorf("pos=%d -Inf SiLU=%v, want NaN", pos, outS[pos])
		}
		if outD[pos] != 0 {
			t.Errorf("pos=%d -Inf SiLUDiff=%v, want 0", pos, outD[pos])
		}
	}
}

func TestReLU(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n < 70; n++ {
		x := random(r, n)
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		ReLU(out[:n], x)
		for i, v := range x {
			want := v
			if want < 0 {
				want = 0
			}
			if out[i] != want {
				t.Fatalf("n=%d i=%d: want %v, got %v", n, i, want, out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}
	// NaN and ±Inf at every position for lengths 1..20 (verifies NEON/tail/noasm parity).
	nan := float32(math.NaN())
	posInf, negInf := float32(math.Inf(1)), float32(math.Inf(-1))
	for n := 1; n <= 20; n++ {
		for pos := 0; pos < n; pos++ {
			in := make([]float32, n)
			for i := range in {
				in[i] = -1
			}
			in[pos] = nan
			out := make([]float32, n)
			ReLU(out, in)
			if !math.IsNaN(float64(out[pos])) {
				t.Fatalf("ReLU NaN at pos %d/%d: got %v", pos, n, out[pos])
			}
			for i := range out {
				if i != pos && out[i] != 0 {
					t.Fatalf("ReLU non-NaN at %d (n=%d): got %v", i, n, out[i])
				}
			}
		}
		inInf := make([]float32, n)
		for i := range inInf {
			if i%2 == 0 {
				inInf[i] = posInf
			} else {
				inInf[i] = negInf
			}
		}
		outInf := make([]float32, n)
		ReLU(outInf, inInf)
		for i, v := range outInf {
			if i%2 == 0 && !math.IsInf(float64(v), 1) {
				t.Fatalf("ReLU +Inf at %d/%d: got %v", i, n, v)
			}
			if i%2 == 1 && v != 0 {
				t.Fatalf("ReLU -Inf at %d/%d: got %v", i, n, v)
			}
		}
	}
}

// The result for an element has the same bits at every position, also for -0 and NaN.
func TestReLU_positions(t *testing.T) {
	negativeZero := float32(math.Copysign(0, -1))
	for _, v := range []float32{negativeZero, 0, -1, 2, 1e-45, -1e-45, float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		x, zeros := make([]float32, 40), make([]float32, 40)
		for i := range x {
			x[i], zeros[i] = v, negativeZero
		}
		for name, f := range map[string]func(out []float32){
			"ReLU":    func(out []float32) { ReLU(out, x[:len(out)]) },
			"AddReLU": func(out []float32) { AddReLU(out, x[:len(out)], zeros[:len(out)]) },
		} {
			want := make([]float32, 4)
			f(want)
			for n := 1; n <= len(x); n++ {
				out := make([]float32, n)
				f(out)
				for i := range out {
					if math.Float32bits(out[i]) != math.Float32bits(want[0]) {
						t.Fatalf("%s(%v) at %d of %d: got %x, want %x", name, v, i, n, math.Float32bits(out[i]), math.Float32bits(want[0]))
					}
				}
			}
		}
	}
}

func TestAddReLU(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for n := 0; n < 70; n++ {
		a, b := random(r, n), random(r, n)
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		AddReLU(out[:n], a, b)
		for i := 0; i < n; i++ {
			want := a[i] + b[i]
			if want < 0 {
				want = 0
			}
			if out[i] != want {
				t.Fatalf("n=%d i=%d: want %v, got %v", n, i, want, out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}
	// NaN propagation at every position for lengths 1..20.
	nan := float32(math.NaN())
	for n := 1; n <= 20; n++ {
		for pos := 0; pos < n; pos++ {
			a, b, out := make([]float32, n), make([]float32, n), make([]float32, n)
			for i := range a {
				a[i], b[i] = -2, 1
			}
			a[pos] = nan
			AddReLU(out, a, b)
			if !math.IsNaN(float64(out[pos])) {
				t.Fatalf("AddReLU NaN at pos %d/%d: got %v", pos, n, out[pos])
			}
		}
	}
}

func TestFill(t *testing.T) {
	for n := 0; n < 70; n++ {
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		Fill(out[:n], 3.25)
		for i := 0; i < n; i++ {
			if out[i] != 3.25 {
				t.Fatalf("n=%d i=%d: want 3.25, got %v", n, i, out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}
}

func TestSoftmaxRow(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for n := 0; n < 70; n++ {
		x := random(r, n)
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		SoftmaxRow(out[:n], x)
		if n > 0 {
			maxV := float64(x[0])
			for _, v := range x[1:] {
				if float64(v) > maxV {
					maxV = float64(v)
				}
			}
			ref := make([]float64, n)
			var sum float64
			for i, v := range x {
				ref[i] = math.Exp(float64(v) - maxV)
				sum += ref[i]
			}
			for i := range ref {
				want := ref[i] / sum
				if math.Abs(float64(out[i])-want) > 1e-6 {
					t.Fatalf("out-of-place n=%d i=%d: want %g, got %g", n, i, want, out[i])
				}
			}
			// Verify in-place aliasing matches out-of-place.
			inPlace := append([]float32(nil), x...)
			SoftmaxRow(inPlace, inPlace)
			for i := 0; i < n; i++ {
				if math.Abs(float64(inPlace[i]-out[i])) > 1e-7 {
					t.Fatalf("in-place n=%d i=%d: want %g, got %g", n, i, out[i], inPlace[i])
				}
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}

	// Special values: NaN propagates; -Inf gets ~0 probability; +Inf dominates as NaN.
	nanRow := []float32{1, float32(math.NaN()), 2, 3, 4}
	SoftmaxRow(nanRow, nanRow)
	for i, v := range nanRow {
		if !math.IsNaN(float64(v)) {
			t.Fatalf("NaN row idx %d: expected NaN, got %v", i, v)
		}
	}
	negInfRow := []float32{float32(math.Inf(-1)), 0, 0, float32(math.Inf(-1)), 0, -100, -200, 0, float32(math.Inf(-1))}
	SoftmaxRow(negInfRow, negInfRow)
	for _, idx := range []int{0, 3, 6, 8} {
		if negInfRow[idx] != 0 {
			t.Fatalf("-Inf/underflow row idx %d: want exact 0, got %g", idx, negInfRow[idx])
		}
	}
	if negInfRow[5] > 1e-40 {
		t.Fatalf("-100 underflow idx 5: got %g", negInfRow[5])
	}
	for _, idx := range []int{1, 2, 4, 7} {
		if math.Abs(float64(negInfRow[idx])-0.25) > 1e-6 {
			t.Fatalf("-Inf row active idx %d: want 0.25, got %g", idx, negInfRow[idx])
		}
	}
	posInfRow := []float32{float32(math.Inf(1)), 0, 1, 2, 3}
	SoftmaxRow(posInfRow, posInfRow)
	if !math.IsNaN(float64(posInfRow[0])) {
		t.Fatalf("+Inf row: expected NaN at +Inf, got %v", posInfRow)
	}
}

func TestMaxPool3x3S2Row(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	for n := 0; n < 35; n++ {
		inLen := 2*n + 1
		r0, r1, r2 := random(r, inLen), random(r, inLen), random(r, inLen)
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		MaxPool3x3S2Row(out[:n], r0, r1, r2)
		for i := 0; i < n; i++ {
			j := 2 * i
			want := r0[j]
			for _, v := range [8]float32{
				r0[j+1], r0[j+2],
				r1[j], r1[j+1], r1[j+2],
				r2[j], r2[j+1], r2[j+2],
			} {
				if v > want {
					want = v
				}
			}
			if out[i] != want {
				t.Fatalf("n=%d i=%d: want %g, got %g", n, i, want, out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}
	// NaN propagation
	r0 := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	r1 := []float32{1, 2, float32(math.NaN()), 4, 5, 6, 7, 8, 9}
	r2 := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	out := make([]float32, 4)
	MaxPool3x3S2Row(out, r0, r1, r2)
	if !math.IsNaN(float64(out[0])) || !math.IsNaN(float64(out[1])) {
		t.Fatalf("expected NaN propagation at windows 0 and 1, got %v", out)
	}
	if out[2] != 7 || out[3] != 9 {
		t.Fatalf("unexpected non-NaN outputs: %v", out)
	}
}

func TestLayerNormRow(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for n := 0; n < 70; n++ {
		x := random(r, n)
		sc := random(r, n)
		bi := random(r, n)
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -99
		}
		LayerNormRow(out[:n], x, sc, bi, 1e-5)
		want := make([]float32, n)
		layerNormRowGeneric(want, x, sc, bi, 1e-5)
		for i := 0; i < n; i++ {
			if math.Abs(float64(out[i]-want[i])) > 1e-5 {
				t.Fatalf("n=%d i=%d: want %g, got %g", n, i, want[i], out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -99 {
				t.Fatalf("n=%d: wrote past end at %d", n, i)
			}
		}
	}
}

// Every element of a vector has to handle these values.
func TestSpecialValues(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()
	sigmoid := func(v float64) float64 {
		if v < 0 {
			return math.Exp(v) / (1 + math.Exp(v))
		}
		return 1 / (1 + math.Exp(-v))
	}
	normal := func(v float64) float64 { return math.Erfc(-v/math.Sqrt2) / 2 }
	for _, f := range []struct {
		name string
		run  func(out, x, ones []float32)
		want func(v float64) float64
	}{
		{"GELU", func(out, x, _ []float32) { GELU(out, x) }, func(v float64) float64 { return v * normal(v) }},
		{"GELUDiff", GELUDiff, func(v float64) float64 {
			return normal(v) + v*math.Exp(-v*v/2)/math.Sqrt(2*math.Pi)
		}},
		{"SiLU", func(out, x, _ []float32) { SiLU(out, x) }, func(v float64) float64 { return v * sigmoid(v) }},
		{"SiLUDiff", SiLUDiff, func(v float64) float64 {
			if math.IsInf(v, 0) {
				return sigmoid(v)
			}
			return sigmoid(v) * (1 + v*(1-sigmoid(v)))
		}},
		{"ReLU", func(out, x, _ []float32) { ReLU(out, x) }, func(v float64) float64 { return math.Max(v, 0) }},
	} {
		for _, v := range []float64{0, math.Copysign(0, -1), 1e-40, -1e-40, 13, -13, 86, -86, 90, -90, 1e10, -1e10, 3e38, -3e38, inf, -inf, nan} {
			if f.name == "GELUDiff" && math.IsInf(v, 0) {
				continue // the version in Go returns NaN, and the others the limit
			}
			for pos := 0; pos < 47; pos++ {
				x, out, ones := make([]float32, 47), make([]float32, 47), make([]float32, 47)
				for i := range x {
					x[i], ones[i] = 1, 1
				}
				x[pos] = float32(v)
				f.run(out, x, ones)
				for i, got := range out {
					want, got := f.want(float64(x[i])), float64(got)
					if math.IsNaN(want) != math.IsNaN(got) || math.IsInf(want, 0) != math.IsInf(got, 0) || math.Abs(got-want) > 1e-6*math.Max(1, math.Abs(want)) {
						t.Fatalf("%s(%v) at position %d: got %v, want %v", f.name, x[i], i, got, want)
					}
				}
			}
		}
	}
}

func BenchmarkLoops(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	x, y, out := random(r, 4096), random(r, 4096), make([]float32, 4096)
	b.Run("Dot56", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			Dot(x[:56], y)
		}
	})
	b.Run("Correlate56x7x7", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			Correlate(out[:56], x, 62, y[:49], 7, 7, 0)
		}
	})
	b.Run("GELU4096", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			GELU(out, x)
		}
	})
	b.Run("GELUDiff4096", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			GELUDiff(out, x, y)
		}
	})
}
