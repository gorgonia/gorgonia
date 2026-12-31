//go:build arm64 && !noasm

package qgemm

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

// HasSDOT reports whether ARM64 FEAT_DotProd (SDOT) is available on this CPU.
var HasSDOT = cpu.ARM64.HasASIMDDP || runtime.GOOS == "darwin"

//go:noescape
func kernelI8(k4 int, a, b *int8, c *int32, ldc int)

//go:noescape
func kernelI8Dequant(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int)

//go:noescape
func kernelI8DequantTransOut(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int)

//go:noescape
func kernelI8DequantTransOutPerCol(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, colScale *float32, relu int)

//go:noescape
func kernelI8DequantAddReLU(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, res *float32, ldres int)

//go:noescape
func kernelI8Gemv(k4 int, a, b *int8, c, rowScale, rowBias, colScale *float32, relu int)

//go:noescape
func maxAbsF32(n int, src *float32) float32

//go:noescape
func quantizeSym(n int, dst *int8, src *float32, invScale float32)

//go:noescape
func packB12(k4 int, dst, src *int8, ldb int)

//go:noescape
func packBTrans12(k16 int, dst, src *int8, ldb int)
