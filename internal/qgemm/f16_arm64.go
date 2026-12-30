//go:build arm64 && !noasm

package qgemm

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

// HasFP16 reports whether ARMv8.2-A FEAT_FP16 (FMLA.8H) is available on this CPU.
var HasFP16 = cpu.ARM64.HasASIMDHP || runtime.GOOS == "darwin"

//go:noescape
func kernelF16(k int, a, b *uint16, c *float32, ldc, accum int)

//go:noescape
func packAF16_8(k4 int, dst *uint16, src *float32, lda int)

//go:noescape
func packFP16B_16(k int, dst *uint16, src *float32, ldb int)

//go:noescape
func packFP16BScaled_16(k int, dst *uint16, src *float32, ldb int, scale float32)
