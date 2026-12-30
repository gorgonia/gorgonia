//go:build !arm64 || noasm

package qgemm

// HasFP16 is false on non-ARM64 or noasm builds.
var HasFP16 = false

func kernelF16(k int, a, b *uint16, c *float32, ldc, accum int) { panic("unreachable") }
func packAF16_8(k4 int, dst *uint16, src *float32, lda int)     { panic("unreachable") }
func packBF16_16(k int, dst *uint16, src *float32, ldb int)     { panic("unreachable") }
func packBF16Scaled_16(k int, dst *uint16, src *float32, ldb int, scale float32) {
	panic("unreachable")
}
