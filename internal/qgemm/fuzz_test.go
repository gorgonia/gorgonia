package qgemm

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

func TestHasSDOTFallback(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cases := [][3]int{
		{8, 12, 16},
		{17, 29, 35},
		{64, 100, 1100}, // K > kc (multi-pc)
	}
	for _, c := range cases {
		m, n, k := c[0], c[1], c[2]
		w := make([]float32, m*k)
		bias := make([]float32, m)
		b := make([]float32, k*n)
		res := make([]float32, m*n)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.5
		}
		for i := range bias {
			bias[i] = (rng.Float32()*2 - 1) * 0.2
		}
		for i := range b {
			b[i] = (rng.Float32()*2 - 1) * 1.5
		}
		for i := range res {
			res[i] = (rng.Float32()*2 - 1) * 0.5
		}
		pw := PackWeightsF32(w, bias, m, k)
		bI8 := make([]int8, len(b))
		bScale := QuantizeSymF32(bI8, b)

		orig := HasSDOT
		defer func() { HasSDOT = orig }()

		for _, relu := range []bool{false, true} {
			outSDOT := make([]float32, m*n)
			outGen := make([]float32, m*n)
			HasSDOT = orig
			GemmPacked(pw, bI8, n, false, bScale, n, outSDOT, n, relu)
			HasSDOT = false
			GemmPacked(pw, bI8, n, false, bScale, n, outGen, n, relu)
			for i := range outSDOT {
				if math.Abs(float64(outSDOT[i]-outGen[i])) > 1e-4 {
					t.Fatalf("GemmPacked m=%d n=%d k=%d relu=%v idx=%d: sdot=%g generic=%g", m, n, k, relu, i, outSDOT[i], outGen[i])
				}
			}
		}

		outResSDOT := make([]float32, m*n)
		outResGen := make([]float32, m*n)
		HasSDOT = orig
		GemmPackedAddReLUPar(pw, bI8, n, false, bScale, n, outResSDOT, n, res, n, nil)
		HasSDOT = false
		GemmPackedAddReLUPar(pw, bI8, n, false, bScale, n, outResGen, n, res, n, nil)
		for i := range outResSDOT {
			if math.Abs(float64(outResSDOT[i]-outResGen[i])) > 1e-4 {
				t.Fatalf("GemmPackedAddReLU m=%d n=%d k=%d idx=%d: sdot=%g generic=%g", m, n, k, i, outResSDOT[i], outResGen[i])
			}
		}

		// GemmDynamicSingle fallback parity
		aI8 := make([]int8, m*k)
		aSc := QuantizeSymF32(aI8, w)
		rowSc := make([]float32, m)
		for i := range rowSc {
			rowSc[i] = aSc * bScale
		}
		outDynSDOT := make([]float32, m*n)
		outDynGen := make([]float32, m*n)
		HasSDOT = orig
		GemmDynamicSingle(aI8, k, bI8, n, false, m, n, k, rowSc, outDynSDOT, n)
		HasSDOT = false
		GemmDynamicSingle(aI8, k, bI8, n, false, m, n, k, rowSc, outDynGen, n)
		for i := range outDynSDOT {
			if math.Abs(float64(outDynSDOT[i]-outDynGen[i])) > 1e-4 {
				t.Fatalf("GemmDynamicSingle m=%d n=%d k=%d idx=%d: sdot=%g generic=%g", m, n, k, i, outDynSDOT[i], outDynGen[i])
			}
		}
	}
}

func FuzzQuantizeSym(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xbf, 0, 0, 0xc0, 0x7f})
	f.Fuzz(func(t *testing.T, data []byte) {
		n := len(data) / 4
		if n > 256 {
			n = 256
		}
		src := make([]float32, n)
		hasNaN := false
		for i := 0; i < n; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
			if math.IsNaN(float64(v)) {
				hasNaN = true
			}
			src[i] = v
		}
		dst := make([]int8, n+3)
		for i := n; i < len(dst); i++ {
			dst[i] = 77
		}
		sc := QuantizeSymF32(dst[:n], src)
		for i := n; i < len(dst); i++ {
			if dst[i] != 77 {
				t.Fatalf("QuantizeSymF32 overwrote guard byte at %d", i)
			}
		}
		if hasNaN {
			if !math.IsNaN(float64(sc)) {
				t.Fatalf("QuantizeSymF32 dropped NaN scale: got %v (n=%d)", sc, n)
			}
			return
		}
		if n == 0 && sc != 0 {
			t.Fatalf("empty QuantizeSymF32 scale=%v, want 0", sc)
		}
	})
}

func FuzzQGemmPacked(f *testing.F) {
	f.Add(uint8(8), uint8(12), uint16(16), false, false, false, int64(1))
	f.Add(uint8(17), uint8(29), uint16(35), true, true, false, int64(2))
	f.Add(uint8(19), uint8(37), uint16(1050), false, false, true, int64(3))
	f.Fuzz(func(t *testing.T, rm, rn uint8, rk uint16, transB, relu, hasRes bool, seed int64) {
		m := int(rm%40) + 1
		n := int(rn%64) + 1
		k := int(rk%1100) + 1
		rng := rand.New(rand.NewSource(seed))
		w := make([]float32, m*k)
		bias := make([]float32, m)
		b := make([]float32, k*n)
		for i := range w {
			w[i] = (rng.Float32()*2 - 1) * 0.5
		}
		for i := range bias {
			bias[i] = (rng.Float32()*2 - 1) * 0.2
		}
		for i := range b {
			b[i] = (rng.Float32()*2 - 1) * 1.5
		}
		pw := PackWeightsF32(w, bias, m, k)
		bI8 := make([]int8, len(b))
		bScale := QuantizeSymF32(bI8, b)
		ldb := n
		if transB {
			ldb = k
		}
		var res []float32
		if hasRes {
			res = make([]float32, m*n)
			for i := range res {
				res[i] = (rng.Float32()*2 - 1) * 0.5
			}
		}

		orig := HasSDOT
		outA := make([]float32, m*n)
		outB := make([]float32, m*n)
		if hasRes {
			HasSDOT = orig
			GemmPackedAddReLUPar(pw, bI8, ldb, transB, bScale, n, outA, n, res, n, nil)
			HasSDOT = false
			GemmPackedAddReLUPar(pw, bI8, ldb, transB, bScale, n, outB, n, res, n, nil)
		} else {
			HasSDOT = orig
			GemmPacked(pw, bI8, ldb, transB, bScale, n, outA, n, relu)
			HasSDOT = false
			GemmPacked(pw, bI8, ldb, transB, bScale, n, outB, n, relu)
		}
		HasSDOT = orig

		for i := range outA {
			if math.Abs(float64(outA[i]-outB[i])) > 1e-4 {
				t.Fatalf("m=%d n=%d k=%d transB=%v relu=%v res=%v idx=%d: asm=%g generic=%g",
					m, n, k, transB, relu, hasRes, i, outA[i], outB[i])
			}
		}
	})
}

func FuzzQGemmDynamicSingle(f *testing.F) {
	f.Add(uint8(8), uint8(12), uint16(32), true, int64(1))
	f.Add(uint8(25), uint8(37), uint16(63), false, int64(2))
	f.Fuzz(func(t *testing.T, rm, rn uint8, rk uint16, transB bool, seed int64) {
		m := int(rm%40) + 1
		n := int(rn%48) + 1
		k := int(rk%128) + 1
		rng := rand.New(rand.NewSource(seed))
		aI8 := make([]int8, m*k)
		bI8 := make([]int8, k*n)
		rowSc := make([]float32, m)
		for i := range aI8 {
			aI8[i] = int8(rng.Intn(255) - 127)
		}
		for i := range bI8 {
			bI8[i] = int8(rng.Intn(255) - 127)
		}
		for i := range rowSc {
			rowSc[i] = (rng.Float32() + 0.01) * 0.01
		}
		ldb := n
		if transB {
			ldb = k
		}
		orig := HasSDOT
		outA := make([]float32, m*n)
		outB := make([]float32, m*n)
		HasSDOT = orig
		GemmDynamicSingle(aI8, k, bI8, ldb, transB, m, n, k, rowSc, outA, n)
		HasSDOT = false
		GemmDynamicSingle(aI8, k, bI8, ldb, transB, m, n, k, rowSc, outB, n)
		HasSDOT = orig

		for i := range outA {
			if math.Abs(float64(outA[i]-outB[i])) > 1e-4 {
				t.Fatalf("m=%d n=%d k=%d transB=%v idx=%d: asm=%g generic=%g", m, n, k, transB, i, outA[i], outB[i])
			}
		}
	})
}
