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
