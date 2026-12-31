//go:build !noasm

package simd

import (
	"math"
	"testing"

	"golang.org/x/sys/cpu"
)

// boundsTests has TestBounds if there is one for this operating system.
var boundsTests []func(*testing.T)

// The tests of the loops run with each of the instruction sets that this processor has.
func TestInstructionSets(t *testing.T) {
	defer func(before bool) { useAVX2 = before }(useAVX2)
	for _, set := range []struct {
		name string
		avx2 bool
	}{{"SSE2", false}, {"AVX2", true}} {
		t.Run(set.name, func(t *testing.T) {
			if set.avx2 && !(cpu.X86.HasAVX2 && cpu.X86.HasFMA) {
				t.Skip("this processor does not have AVX2 and FMA")
			}
			useAVX2 = set.avx2
			for _, test := range boundsTests {
				t.Run("Bounds", test)
			}
			t.Run("SpecialValues", TestSpecialValues)
			t.Run("Correlate", TestCorrelate)
			t.Run("Dots8", TestDots8)
			t.Run("GELU", TestGELU)
			t.Run("NoDenormals", testNoDenormals)
			t.Run("SiLU", TestSiLU)
			t.Run("ReLU", TestReLU)
			t.Run("AddReLU", TestAddReLU)
			t.Run("MaxRows", TestMaxRows)
			t.Run("MaxRowsLong", TestMaxRowsLong)
			t.Run("Binary", TestBinary)
			t.Run("DWConvBHWCPixel", TestDWConvBHWCPixel)
			t.Run("DWConvBHWC4Pixels", TestDWConvBHWC4Pixels)
		})
	}
}

// testNoDenormals checks that no result is a denormal number. Calculating with those takes these processors more than ten times as long.
// GELU and its gradient have to be 0 instead from about -12.65 on, but not before.
func testNoDenormals(t *testing.T) {
	x := []float32{100, 1e10, 3e38}
	for v := float32(0.01); v < 100; v += 0.01 {
		x = append(x, v)
	}
	for _, v := range x {
		x = append(x, -v)
	}
	out, ones := make([]float32, len(x)), make([]float32, len(x))
	for i := range ones {
		ones[i] = 1
	}
	for name, f := range map[string]func(){
		"GELU":     func() { GELU(out, x) },
		"GELUDiff": func() { GELUDiff(out, x, ones) },
		"SiLU":     func() { SiLU(out, x) },
		"SiLUDiff": func() { SiLUDiff(out, x, ones) },
	} {
		f()
		for i, v := range out {
			if v != 0 && math.Abs(float64(v)) < 0x1p-126 {
				t.Errorf("%s(%v) is a denormal number, %v", name, x[i], v)
				break
			}
			if (name == "GELU" || name == "GELUDiff") && (x[i] < -13 && v != 0 || x[i] > -12.5 && x[i] < -1 && v == 0) {
				t.Errorf("%s(%v) is %v", name, x[i], v)
				break
			}
		}
	}
}
