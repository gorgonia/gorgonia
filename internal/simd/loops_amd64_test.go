//go:build !noasm

package simd

import (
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
			t.Run("SiLU", TestSiLU)
			t.Run("ReLU", TestReLU)
			t.Run("AddReLU", TestAddReLU)
			t.Run("DWConvBHWCPixel", TestDWConvBHWCPixel)
			t.Run("DWConvBHWC4Pixels", TestDWConvBHWC4Pixels)
		})
	}
}
