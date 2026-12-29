package qgemm

import (
	"math"
	"math/rand"
	"testing"
)

func TestGemmPackedTransOutPar(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		m, n, k int
		transB  bool
		relu    bool
	}{
		{8, 12, 16, true, false},
		{8, 12, 16, true, true},
		{1, 1, 1, true, false},
		{7, 11, 19, true, false},
		{9, 13, 35, true, true},
		{96, 128, 96, true, false},
		{384, 64, 96, true, true},
		{96, 37, 384, false, false},
		// Multi-pc path (K > kc=1024)
		{24, 30, 1100, true, false},
		{24, 30, 1100, true, true},
		// Case B small N (panels < 2*procs)
		{64, 15, 48, true, false},
		{64, 15, 48, true, true},
	}

	for _, tc := range cases {
		w := make([]float32, tc.m*tc.k)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.5
		}
		bias := make([]float32, tc.m)
		for i := range bias {
			bias[i] = (rng.Float32()*2 - 1) * 0.25
		}
		pw := PackWeightsF32(w, bias, tc.m, tc.k)

		bF32 := make([]float32, tc.n*tc.k)
		for i := range bF32 {
			bF32[i] = (rng.Float32()*2 - 1) * 1.5
		}
		bI8 := make([]int8, len(bF32))
		bScale := QuantizeSymF32(bI8, bF32)

		ldb := tc.n
		if tc.transB {
			ldb = tc.k
		}
		ref := make([]float32, tc.m*tc.n)
		GemmPackedPar(pw, bI8, ldb, tc.transB, bScale, tc.n, ref, tc.n, tc.relu, nil)

		// Test both compact (ldc == m) and padded (ldc == m + 5) output strides
		// with custom parallel dispatcher.
		parFn := func(total, grain int, fn func(from, to int)) {
			runParallel(4, total, grain, fn)
		}
		for _, pad := range []int{0, 5} {
			ldc := tc.m + pad
			got := make([]float32, tc.n*ldc)
			for i := range got {
				got[i] = -999
			}
			GemmPackedTransOutPar(pw, bI8, ldb, tc.transB, bScale, tc.n, got, ldc, tc.relu, parFn)
			for j := 0; j < tc.n; j++ {
				for i := 0; i < tc.m; i++ {
					want := ref[i*tc.n+j]
					g := got[j*ldc+i]
					if math.Abs(float64(g-want)) > 1e-5 {
						t.Fatalf("case %+v pad=%d (i=%d,j=%d): want %g, got %g", tc, pad, i, j, want, g)
					}
				}
				for i := tc.m; i < ldc; i++ {
					if got[j*ldc+i] != -999 {
						t.Fatalf("case %+v pad=%d: overwrote stride padding at (%d,%d)", tc, pad, j, i)
					}
				}
			}
		}

		// Also check bScale == 0 fast path.
		zeroGot := make([]float32, tc.n*tc.m)
		GemmPackedTransOutPar(pw, bI8, ldb, tc.transB, 0, tc.n, zeroGot, tc.m, tc.relu, nil)
		for j := 0; j < tc.n; j++ {
			for i := 0; i < tc.m; i++ {
				want := bias[i]
				if tc.relu && want < 0 {
					want = 0
				}
				if zeroGot[j*tc.m+i] != want {
					t.Fatalf("zero scale case %+v (i=%d,j=%d): want %g, got %g", tc, i, j, want, zeroGot[j*tc.m+i])
				}
			}
		}
	}
}

func FuzzGemmPackedTransOut(f *testing.F) {
	f.Add(8, 12, 16, true, false, int64(1))
	f.Add(17, 29, 53, true, true, int64(2))
	f.Add(19, 25, 1050, true, false, int64(3))
	f.Fuzz(func(t *testing.T, m, n, k int, transB, relu bool, seed int64) {
		m = 1 + absMod(m, 40)
		n = 1 + absMod(n, 48)
		k = 1 + absMod(k, 1200)
		rng := rand.New(rand.NewSource(seed))
		w := make([]float32, m*k)
		for i := range w {
			w[i] = rng.Float32()*2 - 1
		}
		bias := make([]float32, m)
		for i := range bias {
			bias[i] = rng.Float32()*2 - 1
		}
		pw := PackWeightsF32(w, bias, m, k)

		bI8 := make([]int8, n*k)
		for i := range bI8 {
			bI8[i] = int8(rng.Intn(255) - 127)
		}
		ldb := n
		if transB {
			ldb = k
		}
		ref := make([]float32, m*n)
		got := make([]float32, n*m)
		GemmPackedPar(pw, bI8, ldb, transB, 0.03, n, ref, n, relu, nil)
		GemmPackedTransOutPar(pw, bI8, ldb, transB, 0.03, n, got, m, relu, nil)
		for j := 0; j < n; j++ {
			for i := 0; i < m; i++ {
				if diff := math.Abs(float64(got[j*m+i] - ref[i*n+j])); diff > 1e-4 {
					t.Fatalf("m=%d n=%d k=%d transB=%v relu=%v (%d,%d): want %g got %g", m, n, k, transB, relu, i, j, ref[i*n+j], got[j*m+i])
				}
			}
		}
	})
}

func absMod(v, mod int) int {
	if v < 0 {
		v = -v
	}
	if v < 0 {
		return 0
	}
	return v % mod
}
