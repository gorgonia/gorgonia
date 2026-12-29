//go:build !arm64 || noasm

package qgemm

import (
	"math"
	"unsafe"
)

// HasSDOT is false on non-ARM64 or noasm builds; callers fall back to scalar int8 GEMM.
var HasSDOT = false

func kernelI8(k4 int, pa, pb *int8, pc *int32, ldc int) {
	a := unsafe.Slice(pa, k4*mr*4)
	b := unsafe.Slice(pb, k4*nr*4)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	for l := 0; l < k4; l++ {
		ab := a[l*mr*4:]
		bb := b[l*nr*4:]
		for y := 0; y < mr; y++ {
			a0, a1, a2, a3 := int32(ab[y*4]), int32(ab[y*4+1]), int32(ab[y*4+2]), int32(ab[y*4+3])
			row := c[y*ldc : y*ldc+nr]
			for x := 0; x < nr; x++ {
				row[x] += a0*int32(bb[x*4]) + a1*int32(bb[x*4+1]) + a2*int32(bb[x*4+2]) + a3*int32(bb[x*4+3])
			}
		}
	}
}

func kernelI8Dequant(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias *float32, relu int) {
	var acc [mr * nr]int32
	kernelI8(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	for y := 0; y < mr; y++ {
		sc, bi := scales[y], biases[y]
		row := c[y*ldc : y*ldc+nr]
		for x := 0; x < nr; x++ {
			v := float32(acc[y*nr+x])*sc + bi
			if relu != 0 && v < 0 {
				v = 0
			}
			row[x] = v
		}
	}
}

func kernelI8DequantAddReLU(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias, pRes *float32, ldres int) {
	var acc [mr * nr]int32
	kernelI8(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	res := unsafe.Slice(pRes, (mr-1)*ldres+nr)
	for y := 0; y < mr; y++ {
		sc, bi := scales[y], biases[y]
		row := c[y*ldc : y*ldc+nr]
		rRow := res[y*ldres : y*ldres+nr]
		for x := 0; x < nr; x++ {
			v := float32(acc[y*nr+x])*sc + bi + rRow[x]
			if v < 0 {
				v = 0
			}
			row[x] = v
		}
	}
}

func maxAbsF32(n int, pSrc *float32) float32 {
	src := unsafe.Slice(pSrc, n)
	var m float32
	for _, v := range src {
		if v < 0 {
			v = -v
		}
		if v > m {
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
