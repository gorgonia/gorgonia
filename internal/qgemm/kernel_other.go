//go:build !arm64 || noasm

package qgemm

import (
	"math"
	"unsafe"
)

// HasSDOT is false on non-ARM64 or noasm builds; callers fall back to scalar int8 GEMM.
var HasSDOT = false

func kernelI8(k4 int, pa, pb *int8, pc *int32, ldc int) {
	kernelI8Generic(k4, pa, pb, pc, ldc)
}

func kernelI8Dequant(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias *float32, relu int) {
	kernelI8DequantGeneric(k4, pa, pb, pc, ldc, pScale, pBias, relu)
}

func kernelI8DequantTransOut(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias *float32, relu int) {
	kernelI8DequantTransOutGeneric(k4, pa, pb, pc, ldc, pScale, pBias, relu)
}

func kernelI8DequantTransOutPerCol(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias, pColScale *float32, relu int) {
	kernelI8DequantTransOutPerColGeneric(k4, pa, pb, pc, ldc, pScale, pBias, pColScale, relu)
}

func kernelI8DequantAddReLU(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias, pRes *float32, ldres int) {
	kernelI8DequantAddReLUGeneric(k4, pa, pb, pc, ldc, pScale, pBias, pRes, ldres)
}

func kernelI8Gemv(k4 int, pa, pb *int8, pc, pScale, pBias, pColScale *float32, relu int) {
	kernelI8GemvGeneric(k4, pa, pb, pc, pScale, pBias, pColScale, relu)
}

func maxAbsF32(n int, pSrc *float32) float32 {
	src := unsafe.Slice(pSrc, n)
	var m float32
	for _, v := range src {
		if v < 0 {
			v = -v
		}
		if v > m || v != v {
			m = v
		}
	}
	return m
}

func quantizeSym(n int, pDst *int8, pSrc *float32, invScale float32) {
	dst := unsafe.Slice(pDst, n)
	src := unsafe.Slice(pSrc, n)
	for i, v := range src {
		q := math.RoundToEven(float64(v * invScale))
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		dst[i] = int8(q)
	}
}

func packB12(k4 int, pDst, pSrc *int8, ldb int) {
	dst := unsafe.Slice(pDst, k4*nr*4)
	src := unsafe.Slice(pSrc, (k4*4-1)*ldb+nr)
	for g := 0; g < k4; g++ {
		dstBase := g * nr * 4
		r0 := src[(g*4+0)*ldb:]
		r1 := src[(g*4+1)*ldb:]
		r2 := src[(g*4+2)*ldb:]
		r3 := src[(g*4+3)*ldb:]
		for x := 0; x < nr; x++ {
			o := dstBase + x*4
			dst[o+0] = r0[x]
			dst[o+1] = r1[x]
			dst[o+2] = r2[x]
			dst[o+3] = r3[x]
		}
	}
}

func packBTrans12(k16 int, pDst, pSrc *int8, ldb int) {
	dst := unsafe.Slice(pDst, k16*4*nr*4)
	src := unsafe.Slice(pSrc, (nr-1)*ldb+k16*16)
	for x := 0; x < nr; x++ {
		row := src[x*ldb : x*ldb+k16*16]
		for g := 0; g < k16*4; g++ {
			base := g * 4
			o := g*nr*4 + x*4
			dst[o+0] = row[base+0]
			dst[o+1] = row[base+1]
			dst[o+2] = row[base+2]
			dst[o+3] = row[base+3]
		}
	}
}
