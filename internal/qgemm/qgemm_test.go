package qgemm

import (
	"math"
	"math/rand"
	"testing"
)

func TestGemmPackedParity(t *testing.T) {
	t.Logf("HasSDOT=%v", HasSDOT)
	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		m, n, k int
		transB  bool
		relu    bool
	}{
		{8, 12, 4, false, false},
		{8, 12, 16, false, true},
		{1, 1, 1, false, false},
		{7, 11, 13, false, true},
		{19, 37, 65, false, false},
		{19, 37, 65, true, true},
		{64, 128, 576, false, true},
		{33, 29, 1500, false, false}, // K > kc (1024) multi-pc path
		{33, 29, 1500, true, true},   // K > kc transB + ReLU
	}
	for _, tc := range cases {
		w := make([]float32, tc.m*tc.k)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.5
		}
		bias := make([]float32, tc.m)
		for i := range bias {
			bias[i] = (rng.Float32()*2 - 1) * 0.2
		}
		bF32 := make([]float32, tc.k*tc.n)
		for i := range bF32 {
			bF32[i] = (rng.Float32()*2 - 1) * 0.5
		}

		pw := PackWeightsF32(w, bias, tc.m, tc.k)
		bI8 := make([]int8, len(bF32))
		bScale := QuantizeSymF32(bI8, bF32)

		// Extract exact quantized weights from pw to compare integer GEMM bit-for-bit
		wI8 := make([]int8, tc.m*tc.k)
		for row := 0; row < tc.m; row++ {
			panel, sub := row/mr, row%mr
			for col := 0; col < tc.k; col++ {
				g, rem := col/4, col%4
				wI8[row*tc.k+col] = pw.Data[panel*mr*pw.KPad+g*mr*4+sub*4+rem]
			}
		}

		ldb := tc.n
		if tc.transB {
			ldb = tc.k
		}
		ldc := tc.n + 5
		got := make([]float32, tc.m*ldc)
		GemmPacked(pw, bI8, ldb, tc.transB, bScale, tc.n, got, ldc, tc.relu)

		for i := 0; i < tc.m; i++ {
			for j := 0; j < tc.n; j++ {
				var acc int32
				for l := 0; l < tc.k; l++ {
					var bv int8
					if tc.transB {
						bv = bI8[j*tc.k+l]
					} else {
						bv = bI8[l*tc.n+j]
					}
					acc += int32(wI8[i*tc.k+l]) * int32(bv)
				}
				want := float32(acc)*pw.Scales[i]*bScale + bias[i]
				if tc.relu && want < 0 {
					want = 0
				}
				g := got[i*ldc+j]
				if math.Abs(float64(g-want)) > 1e-4*math.Max(1, math.Abs(float64(want))) {
					t.Fatalf("case %+v [%d,%d]: want %g, got %g", tc, i, j, want, g)
				}
			}
		}
	}
}

func BenchmarkGemmPackedResNet(b *testing.B) {
	// ResNet-50 layer1 conv2: M=64, K=576, N=61200 (200x306)
	const (
		m = 64
		k = 576
		n = 61200
	)
	rng := rand.New(rand.NewSource(1))
	w := make([]float32, m*k)
	for i := range w {
		w[i] = rng.Float32()*2 - 1
	}
	bias := make([]float32, m)
	bF32 := make([]float32, k*n)
	for i := range bF32 {
		bF32[i] = rng.Float32()*2 - 1
	}
	pw := PackWeightsF32(w, bias, m, k)
	bI8 := make([]int8, k*n)
	bScale := QuantizeSymF32(bI8, bF32)
	c := make([]float32, m*n)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		GemmPacked(pw, bI8, n, false, bScale, n, c, n, true)
	}
}
