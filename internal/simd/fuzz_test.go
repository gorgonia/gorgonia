package simd

import (
	"encoding/binary"
	"math"
	"testing"
)

func floatsFromBytes(data []byte, maxLen int) []float32 {
	n := len(data) / 4
	if n > maxLen {
		n = maxLen
	}
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return out
}

func FuzzReLU(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0, 0, 0, 0, 0, 0, 0x80, 0xbf, 0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0x7f, 0, 0, 0x80, 0xff})
	f.Fuzz(func(t *testing.T, data []byte) {
		x := floatsFromBytes(data, 128)
		out := make([]float32, len(x)+3)
		for i := range out {
			out[i] = -77
		}
		ReLU(out[:len(x)], x)
		for i, v := range x {
			if math.IsNaN(float64(v)) {
				if !math.IsNaN(float64(out[i])) {
					t.Fatalf("ReLU(NaN) at %d/%d = %v", i, len(x), out[i])
				}
				continue
			}
			want := v
			if want < 0 {
				want = 0
			}
			if out[i] != want {
				t.Fatalf("ReLU(%v) at %d/%d = %v, want %v", v, i, len(x), out[i], want)
			}
		}
		for i := len(x); i < len(out); i++ {
			if out[i] != -77 {
				t.Fatalf("ReLU overwrote guard at %d", i)
			}
		}
	})
}

func FuzzAddReLU(f *testing.F) {
	f.Add([]byte{0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xbf, 0, 0, 0xc0, 0x7f, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		vals := floatsFromBytes(data, 256)
		n := len(vals) / 2
		a, b := vals[:n], vals[n:2*n]
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -77
		}
		AddReLU(out[:n], a, b)
		for i := 0; i < n; i++ {
			sum := a[i] + b[i]
			if math.IsNaN(float64(sum)) {
				if !math.IsNaN(float64(out[i])) {
					t.Fatalf("AddReLU(%v,%v) at %d/%d = %v, want NaN", a[i], b[i], i, n, out[i])
				}
				continue
			}
			want := sum
			if want < 0 {
				want = 0
			}
			if out[i] != want {
				t.Fatalf("AddReLU(%v,%v) at %d/%d = %v, want %v", a[i], b[i], i, n, out[i], want)
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -77 {
				t.Fatalf("AddReLU overwrote guard at %d", i)
			}
		}
	})
}

func FuzzSoftmaxRow(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xff, 0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0x7f})
	f.Fuzz(func(t *testing.T, data []byte) {
		x := floatsFromBytes(data, 128)
		n := len(x)
		if n == 0 {
			return
		}
		// Keep finite inputs in a sane range unless raw special value (Inf/NaN/-Inf),
		// so float64 reference comparison is well-defined while still fuzzing all edge bits.
		for i, v := range x {
			if !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) && math.Abs(float64(v)) > 1e6 {
				x[i] = float32(math.Mod(float64(v), 200.0))
			}
		}

		out := make([]float32, n+3)
		for i := range out {
			out[i] = -77
		}
		SoftmaxRow(out[:n], x)

		// Compare against float64 reference
		hasNaN := false
		hasPosInf := false
		maxV := math.Inf(-1)
		for _, v := range x {
			fv := float64(v)
			if math.IsNaN(fv) {
				hasNaN = true
			} else if math.IsInf(fv, 1) {
				hasPosInf = true
			} else if fv > maxV {
				maxV = fv
			}
		}
		if hasNaN || hasPosInf || math.IsInf(maxV, -1) {
			for i := 0; i < n; i++ {
				if !math.IsNaN(float64(out[i])) {
					t.Fatalf("SoftmaxRow special input %v: idx %d = %v, want NaN", x, i, out[i])
				}
			}
		} else {
			ref := make([]float64, n)
			var sum float64
			for i, v := range x {
				ref[i] = math.Exp(float64(v) - maxV)
				sum += ref[i]
			}
			for i := 0; i < n; i++ {
				want := ref[i] / sum
				if math.IsInf(float64(x[i]), -1) && out[i] != 0 {
					t.Fatalf("SoftmaxRow(-Inf) idx %d = %g, want exact 0", i, out[i])
				}
				if math.Abs(float64(out[i])-want) > 1e-5 {
					t.Fatalf("SoftmaxRow n=%d idx=%d: want %g, got %g (x=%v)", n, i, want, out[i], x)
				}
			}
		}

		// Verify in-place aliasing matches out-of-place bit-for-bit (modulo NaN payload).
		inPlace := append([]float32(nil), x...)
		SoftmaxRow(inPlace, inPlace)
		for i := 0; i < n; i++ {
			if math.IsNaN(float64(out[i])) {
				if !math.IsNaN(float64(inPlace[i])) {
					t.Fatalf("in-place NaN mismatch at %d/%d", i, n)
				}
			} else if inPlace[i] != out[i] {
				t.Fatalf("in-place mismatch at %d/%d: out=%g inPlace=%g", i, n, out[i], inPlace[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -77 {
				t.Fatalf("SoftmaxRow overwrote guard at %d", i)
			}
		}
	})
}

func FuzzMaxPool3x3S2Row(f *testing.F) {
	f.Add([]byte{0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xbf, 0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0xff})
	f.Fuzz(func(t *testing.T, data []byte) {
		vals := floatsFromBytes(data, 300)
		// Need 3 rows of length 2*n+1 => 6*n+3 floats
		if len(vals) < 9 {
			return
		}
		n := (len(vals) - 3) / 6
		if n < 1 {
			return
		}
		rowLen := 2*n + 1
		r0 := vals[0:rowLen]
		r1 := vals[rowLen : 2*rowLen]
		r2 := vals[2*rowLen : 3*rowLen]

		out := make([]float32, n+3)
		for i := range out {
			out[i] = -77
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
				if v > want || math.IsNaN(float64(v)) {
					want = v
				}
			}
			if math.IsNaN(float64(want)) {
				if !math.IsNaN(float64(out[i])) {
					t.Fatalf("n=%d i=%d: want NaN, got %v", n, i, out[i])
				}
			} else if out[i] != want {
				t.Fatalf("n=%d i=%d: want %g, got %g", n, i, want, out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -77 {
				t.Fatalf("MaxPool3x3S2Row overwrote guard at %d", i)
			}
		}
	})
}

func FuzzLayerNormRow(f *testing.F) {
	f.Add([]byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0x80, 0xbf, 0, 0, 0x40, 0x40})
	f.Fuzz(func(t *testing.T, data []byte) {
		vals := floatsFromBytes(data, 384)
		n := len(vals) / 3
		if n == 0 {
			return
		}
		x := append([]float32(nil), vals[:n]...)
		sc := append([]float32(nil), vals[n:2*n]...)
		bi := append([]float32(nil), vals[2*n:3*n]...)
		// Keep finite inputs in a range that avoids float32 variance overflow while still fuzzing NaN/Inf.
		for i := 0; i < n; i++ {
			for _, p := range []*float32{&x[i], &sc[i], &bi[i]} {
				v := float64(*p)
				if !math.IsNaN(v) && !math.IsInf(v, 0) && math.Abs(v) > 1e4 {
					*p = float32(math.Mod(v, 100.0))
				}
			}
		}
		out := make([]float32, n+3)
		for i := range out {
			out[i] = -77
		}
		LayerNormRow(out[:n], x, sc, bi, 1e-5)

		want := make([]float32, n)
		layerNormRowGeneric(want, x, sc, bi, 1e-5)
		for i := 0; i < n; i++ {
			if math.IsNaN(float64(want[i])) {
				if !math.IsNaN(float64(out[i])) {
					t.Fatalf("LayerNormRow n=%d i=%d: want NaN, got %v", n, i, out[i])
				}
				continue
			}
			if math.IsInf(float64(want[i]), 0) {
				if out[i] != want[i] {
					t.Fatalf("LayerNormRow n=%d i=%d: want %v, got %v", n, i, want[i], out[i])
				}
				continue
			}
			tol := 1e-4 + 1e-4*math.Abs(float64(want[i]))
			if math.Abs(float64(out[i]-want[i])) > tol {
				t.Fatalf("LayerNormRow n=%d i=%d: want %g, got %g", n, i, want[i], out[i])
			}
		}
		for i := n; i < len(out); i++ {
			if out[i] != -77 {
				t.Fatalf("LayerNormRow overwrote guard at %d", i)
			}
		}
	})
}
