package qgemm

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

func TestFloat32ToF16(t *testing.T) {
	cases := []struct {
		in   float32
		want uint16
	}{
		{0, 0x0000},
		{float32(math.Copysign(0, -1)), 0x8000},
		{1.0, 0x3C00},
		{-1.0, 0xBC00},
		{0.5, 0x3800},
		{65504.0, 0x7BFF},
		{65520.0, 0x7C00}, // overflow to +Inf
		{-70000.0, 0xFC00},
		{float32(math.Inf(1)), 0x7C00},
		{float32(math.Inf(-1)), 0xFC00},
		{float32(math.Ldexp(1, -14)), 0x0400}, // smallest normal
		{float32(math.Ldexp(1, -24)), 0x0001}, // smallest subnormal
		{float32(math.Ldexp(1, -25)), 0x0000}, // exact midpoint tie -> round to even (0)
		{math.Nextafter32(float32(math.Ldexp(1, -25)), 1), 0x0001},  // (2^-25, 2^-24) -> rounds up to 0x0001
		{math.Nextafter32(float32(math.Ldexp(1, -25)), -1), 0x0000}, // below 2^-25 -> rounds down to 0
		{-math.Nextafter32(float32(math.Ldexp(1, -25)), 1), 0x8001}, // negative (2^-25, 2^-24) -> 0x8001
	}
	for _, tc := range cases {
		if got := float32ToF16(tc.in); got != tc.want {
			t.Fatalf("float32ToF16(%g) = 0x%04x, want 0x%04x", tc.in, got, tc.want)
		}
	}
	if nanBits := float32ToF16(float32(math.NaN())); (nanBits&0x7C00) != 0x7C00 || (nanBits&0x03FF) == 0 {
		t.Fatalf("float32ToF16(NaN) = 0x%04x, expected NaN", nanBits)
	}

	// Differential test against ARM64 hardware FCVTN across binary16 boundaries and midpoints.
	if HasFP16 {
		var samples []float32
		// All subnormal midpoints and neighbors around 2^-25 .. 2^-14
		for m := 0; m < 1024; m++ {
			mid := float32(m)*float32(math.Ldexp(1, -24)) + float32(math.Ldexp(1, -25))
			samples = append(samples, math.Nextafter32(mid, 0), mid, math.Nextafter32(mid, 1))
			samples = append(samples, -math.Nextafter32(mid, 0), -mid, -math.Nextafter32(mid, 1))
		}
		// Normal midpoints across exponents -14..15
		for exp := -14; exp <= 15; exp++ {
			step := float32(math.Ldexp(1, exp-10))
			base := float32(math.Ldexp(1, exp))
			for _, k := range []int{0, 1, 2, 511, 512, 1022, 1023} {
				mid := base + (float32(k)+0.5)*step
				samples = append(samples, math.Nextafter32(mid, 0), mid, math.Nextafter32(mid, math.MaxFloat32))
			}
		}
		// Pad to multiple of 16
		for len(samples)%16 != 0 {
			samples = append(samples, 0)
		}
		rows := len(samples) / 16
		hw := make([]uint16, len(samples))
		packFP16B_16(rows, &hw[0], &samples[0], 16)
		for i, v := range samples {
			sw := float32ToF16(v)
			if sw != hw[i] {
				t.Fatalf("float32ToF16 vs FCVTN mismatch for %g (bits 0x%08x): sw=0x%04x hw=0x%04x", v, math.Float32bits(v), sw, hw[i])
			}
		}
	}
}

func TestGemmF16(t *testing.T) {
	if !HasFP16 {
		t.Skip("ARM64 FEAT_FP16 not available on this platform")
	}
	rng := rand.New(rand.NewSource(77))
	cases := [][3]int{
		{1, 1, 0},
		{1, 1, 1},
		{7, 15, 3},
		{8, 16, 4},
		{8, 16, 5},
		{9, 17, 19},
		{24, 64, 129},
		{65, 64, 257},
	}
	for _, tc := range cases {
		m, n, k := tc[0], tc[1], tc[2]
		lda, ldb, ldc := k+3, n+5, n+7
		a := make([]float32, m*lda)
		b := make([]float32, max(1, k)*ldb)
		for i := 0; i < m; i++ {
			for t := 0; t < k; t++ {
				// Simulate post-softmax weights in [0, 1] summing near 1
				a[i*lda+t] = rng.Float32() / float32(max(1, k))
			}
		}
		for r := 0; r < k; r++ {
			for j := 0; j < n; j++ {
				b[r*ldb+j] = (rng.Float32()*2 - 1) * 4.0
			}
		}

		got := make([]float32, m*ldc)
		for i := range got {
			got[i] = -999
		}
		GemmF16Single(a, lda, b, ldb, m, n, k, got, ldc)

		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var want float64
				for l := 0; l < k; l++ {
					want += float64(a[i*lda+l]) * float64(b[l*ldb+j])
				}
				tol := 5e-3 + 2e-2*math.Abs(want)
				if math.Abs(float64(got[i*ldc+j])-want) > tol {
					t.Fatalf("case %v (%d,%d): want %g got %g", tc, i, j, want, got[i*ldc+j])
				}
			}
			for j := n; j < ldc; j++ {
				if got[i*ldc+j] != -999 {
					t.Fatalf("case %v: overwrote ldc padding at (%d,%d)", tc, i, j)
				}
			}
		}

		// Verify concurrent GemmF16PrepackedB on shared read-only packedB (-race).
		if k > 0 && m >= 2 {
			packedB := make([]uint16, PackedFP16BSize(k, n))
			PackFP16BInto(packedB, b, ldb, k, n)
			gotPar := make([]float32, m*ldc)
			var wg sync.WaitGroup
			mid := m / 2
			wg.Add(2)
			go func() {
				defer wg.Done()
				GemmF16PrepackedB(a[:mid*lda], lda, packedB, mid, n, k, 1.0, gotPar[:mid*ldc], ldc)
			}()
			go func() {
				defer wg.Done()
				GemmF16PrepackedB(a[mid*lda:], lda, packedB, m-mid, n, k, 1.0, gotPar[mid*ldc:], ldc)
			}()
			wg.Wait()
			for i := 0; i < m; i++ {
				for j := 0; j < n; j++ {
					if gotPar[i*ldc+j] != got[i*ldc+j] {
						t.Fatalf("prepacked mismatch case %v (%d,%d): want %g got %g", tc, i, j, got[i*ldc+j], gotPar[i*ldc+j])
					}
				}
			}
		}
	}

	// Verify long-sequence uniform attention + constant nonzero-mean V (prevents FP16
	// accumulation stagnation at sk=1370..8192) and extreme V scales (1e-8..1e5).
	for _, sk := range []int{197, 1370, 4096, 8192} {
		for _, vVal := range []float32{1e-8, 1e-4, 1.0, 1e5} {
			m, n := 8, 16
			a := make([]float32, m*sk)
			for i := range a {
				a[i] = 1.0 / float32(sk)
			}
			b := make([]float32, sk*n)
			for i := range b {
				b[i] = vVal
			}
			_, exp := math.Frexp(float64(vVal))
			shift := 5 - exp
			inSc := float32(math.Ldexp(1.0, shift))
			outSc := float32(math.Ldexp(1.0, -shift))

			packedB := make([]uint16, PackedFP16BSize(sk, n))
			PackFP16BScaledInto(packedB, b, n, sk, n, inSc)
			got := make([]float32, m*n)
			GemmF16PrepackedB(a, sk, packedB, m, n, sk, outSc, got, n)
			for idx, g := range got {
				relErr := math.Abs(float64(g-vVal)) / math.Abs(float64(vVal))
				if relErr > 5e-3 {
					t.Fatalf("long-K uniform sk=%d v=%g idx=%d: got %g want %g (relErr=%.4f)", sk, vVal, idx, g, vVal, relErr)
				}
			}
		}
	}

	// Verify NaN propagation through FP16 kernel.
	aNaN := make([]float32, 8*4)
	bZero := make([]float32, 4*16)
	aNaN[3*4+2] = float32(math.NaN())
	cNaN := make([]float32, 8*16)
	GemmF16Single(aNaN, 4, bZero, 16, 8, 16, 4, cNaN, 16)
	for j := 0; j < 16; j++ {
		if !math.IsNaN(float64(cNaN[3*16+j])) {
			t.Fatalf("NaN row col %d: got %v, want NaN", j, cNaN[3*16+j])
		}
	}
}

func TestGemmDynamicPrepackedB(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	for _, tc := range [][3]int{{1, 1, 1}, {8, 12, 16}, {17, 29, 35}, {32, 64, 64}} {
		m, n, k := tc[0], tc[1], tc[2]
		a := make([]int8, m*k)
		b := make([]int8, n*k)
		for i := range a {
			a[i] = int8(rng.Intn(255) - 127)
		}
		for i := range b {
			b[i] = int8(rng.Intn(255) - 127)
		}
		scales := make([]float32, m)
		for i := range scales {
			scales[i] = rng.Float32() * 0.05
		}
		packedB := make([]int8, PackedBTI8Size(n, k))
		for i := range packedB {
			packedB[i] = 0x7F // simulate dirty pooled buffer
		}
		PackBTI8Into(packedB, b, k, n, k)

		got := make([]float32, m*n)
		GemmDynamicPrepackedB(a, k, packedB, m, n, k, scales, got, n)

		// Independent naive int32 triple-loop oracle for A @ B^T.
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var acc int32
				for l := 0; l < k; l++ {
					acc += int32(a[i*k+l]) * int32(b[j*k+l])
				}
				want := float32(acc) * scales[i]
				if math.Abs(float64(got[i*n+j]-want)) > 1e-4+1e-5*math.Abs(float64(want)) {
					t.Fatalf("case %v (%d,%d): want %g got %g", tc, i, j, want, got[i*n+j])
				}
			}
		}
	}
}

func FuzzGemmF16(f *testing.F) {
	f.Add(8, 16, 8, int64(1))
	f.Add(17, 33, 29, int64(2))
	f.Add(9, 15, 1, int64(3))
	f.Fuzz(func(t *testing.T, m, n, k int, seed int64) {
		if !HasFP16 {
			t.Skip("ARM64 FEAT_FP16 not available")
		}
		m = 1 + absMod(m, 33)
		n = 1 + absMod(n, 49)
		k = 1 + absMod(k, 65)
		rng := rand.New(rand.NewSource(seed))
		a := make([]float32, m*k)
		b := make([]float32, k*n)
		for i := range a {
			a[i] = (rng.Float32()*2 - 1) * 0.5
		}
		for i := range b {
			b[i] = (rng.Float32()*2 - 1) * 0.5
		}
		got := make([]float32, m*n)
		GemmF16Single(a, k, b, n, m, n, k, got, n)
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var want float64
				for l := 0; l < k; l++ {
					want += float64(a[i*k+l]) * float64(b[l*n+j])
				}
				// Bound accounts for FP16 rounding across k terms of magnitude <= 0.25.
				tol := 1e-2 + 2e-2*math.Abs(want)
				if math.Abs(float64(got[i*n+j])-want) > tol {
					t.Fatalf("m=%d n=%d k=%d (%d,%d): want %g got %g", m, n, k, i, j, want, got[i*n+j])
				}
			}
		}
	})
}
