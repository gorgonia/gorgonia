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

func TestGemvParity(t *testing.T) {
	origHasSDOT := HasSDOT
	defer func() { HasSDOT = origHasSDOT }()

	modes := []struct {
		name string
		sdot bool
	}{{"generic", false}}
	if origHasSDOT {
		modes = append(modes, struct {
			name string
			sdot bool
		}{"sdot", true})
	}

	cases := []struct {
		m, k     int
		transB   bool
		transOut bool
		perCol   bool
		relu     bool
		serial   bool
		usePar   bool
	}{
		{1, 1, true, true, true, false, true, false},
		{7, 3, true, true, true, true, true, false},
		{8, 4, true, false, false, false, true, false},
		{9, 15, false, true, true, true, true, false},
		{16, 16, true, true, true, false, true, false},
		{19, 17, false, false, false, true, false, false},
		{384, 384, true, true, true, false, true, false},
		// Exercises parallel GEMV path (m*k >= 1<<19) with par==nil and par!=nil.
		{1024, 1024, true, true, true, true, false, false},
		{1024, 1024, true, true, true, false, false, true},
		{1024, 1024, true, false, false, true, false, false},
		{2048, 1024, true, true, true, true, false, true},
		{2048, 1024, true, false, false, true, false, false},
	}

	for _, mode := range modes {
		t.Run(mode.name, func(t *testing.T) {
			HasSDOT = mode.sdot
			rng := rand.New(rand.NewSource(99))
			for _, tc := range cases {
				w := make([]float32, tc.m*tc.k)
				for i := range w {
					w[i] = rng.Float32()*2 - 1
				}
				bias := make([]float32, tc.m)
				for i := range bias {
					bias[i] = rng.Float32()*0.5 - 0.25
				}
				bF32 := make([]float32, tc.k)
				for i := range bF32 {
					bF32[i] = rng.Float32()*2 - 1
				}
				pw := PackWeightsF32(w, bias, tc.m, tc.k)
				bI8 := make([]int8, tc.k)
				bScale := QuantizeSymF32(bI8, bF32)

				wI8 := make([]int8, tc.m*tc.k)
				for row := 0; row < tc.m; row++ {
					panel, sub := row/mr, row%mr
					for col := 0; col < tc.k; col++ {
						g, rem := col/4, col%4
						wI8[row*tc.k+col] = pw.Data[panel*mr*pw.KPad+g*mr*4+sub*4+rem]
					}
				}

				ldb := 1
				if tc.transB {
					ldb = tc.k
				}
				var parFn func(n, grain int, fn func(from, to int))
				if tc.usePar {
					parFn = func(n, grain int, fn func(from, to int)) {
						mid := n / 2
						done := make(chan struct{})
						go func() {
							fn(mid, n)
							close(done)
						}()
						fn(0, mid)
						<-done
					}
				}

				var got []float32
				if tc.transOut {
					got = make([]float32, tc.m)
					if tc.perCol {
						if tc.serial {
							GemmPackedTransOutPerColSerial(pw, bI8, ldb, tc.transB, []float32{bScale}, 1, got, tc.m, tc.relu)
						} else {
							GemmPackedTransOutPerColPar(pw, bI8, ldb, tc.transB, []float32{bScale}, 1, got, tc.m, tc.relu, parFn)
						}
					} else {
						GemmPackedTransOutPar(pw, bI8, ldb, tc.transB, bScale, 1, got, tc.m, tc.relu, parFn)
					}
				} else {
					ldc := 3
					raw := make([]float32, tc.m*ldc)
					if tc.serial {
						GemmPackedSerial(pw, bI8, ldb, tc.transB, bScale, 1, raw, ldc, tc.relu)
					} else {
						GemmPacked(pw, bI8, ldb, tc.transB, bScale, 1, raw, ldc, tc.relu)
					}
					got = make([]float32, tc.m)
					for i := 0; i < tc.m; i++ {
						got[i] = raw[i*ldc]
					}
				}

				for i := 0; i < tc.m; i++ {
					var acc int32
					for l := 0; l < tc.k; l++ {
						acc += int32(wI8[i*tc.k+l]) * int32(bI8[l])
					}
					want := float32(acc)*bScale*pw.Scales[i] + bias[i]
					if tc.relu && want < 0 {
						want = 0
					}
					if math.Abs(float64(got[i]-want)) > 1e-4*math.Max(1, math.Abs(float64(want))) {
						t.Fatalf("%s case %+v row %d: want %g, got %g", mode.name, tc, i, want, got[i])
					}
				}
			}
		})
	}
}

func TestGemmPackedSerialParity(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	const m, n, k = 19, 25, 35
	w := make([]float32, m*k)
	for i := range w {
		w[i] = rng.Float32()*2 - 1
	}
	bias := make([]float32, m)
	for i := range bias {
		bias[i] = rng.Float32()*0.4 - 0.2
	}
	bF32 := make([]float32, k*n)
	for i := range bF32 {
		bF32[i] = rng.Float32()*2 - 1
	}
	res := make([]float32, m*n)
	for i := range res {
		res[i] = rng.Float32()*2 - 1
	}
	pw := PackWeightsF32(w, bias, m, k)
	bI8 := make([]int8, k*n)
	bScale := QuantizeSymF32(bI8, bF32)

	want := make([]float32, m*n)
	got := make([]float32, m*n)
	GemmPacked(pw, bI8, n, false, bScale, n, want, n, true)
	GemmPackedSerial(pw, bI8, n, false, bScale, n, got, n, true)
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("GemmPackedSerial[%d]: want %g got %g", i, want[i], got[i])
		}
	}

	wantRes := make([]float32, m*n)
	gotRes := make([]float32, m*n)
	GemmPackedAddReLUPar(pw, bI8, n, false, bScale, n, wantRes, n, res, n, nil)
	GemmPackedAddReLUSerial(pw, bI8, n, false, bScale, n, gotRes, n, res, n)
	for i := range wantRes {
		if math.Abs(float64(gotRes[i]-wantRes[i])) > 1e-5 {
			t.Fatalf("GemmPackedAddReLUSerial[%d]: want %g got %g", i, wantRes[i], gotRes[i])
		}
	}
}
