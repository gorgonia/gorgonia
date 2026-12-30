//go:build !arm64 || noasm

package simd

import (
	"math"
	"unsafe"
)

func dot(n int, pa, pb *float32) float32 {
	a, b := unsafe.Slice(pa, n), unsafe.Slice(pb, n)
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}

func fill(n int, dst *float32, val float32) {
	s := unsafe.Slice(dst, n)
	for i := range s {
		s[i] = val
	}
}

func softmaxRow(n int, out, x *float32) {
	softmaxRowGeneric(unsafe.Slice(out, n), unsafe.Slice(x, n))
}

func maxPool3x3S2Row(n int, pDst, pR0, pR1, pR2 *float32) {
	dst := unsafe.Slice(pDst, n)
	r0 := unsafe.Slice(pR0, 2*n+1)
	r1 := unsafe.Slice(pR1, 2*n+1)
	r2 := unsafe.Slice(pR2, 2*n+1)
	for i := 0; i < n; i++ {
		j := 2 * i
		m := r0[j]
		for _, v := range [8]float32{
			r0[j+1], r0[j+2],
			r1[j], r1[j+1], r1[j+2],
			r2[j], r2[j+1], r2[j+2],
		} {
			if v > m || math.IsNaN(float64(v)) {
				m = v
			}
		}
		dst[i] = m
	}
}

func layerNormRow(n int, dst, x, scale, bias *float32, eps float32) {
	layerNormRowGeneric(unsafe.Slice(dst, n), unsafe.Slice(x, n), unsafe.Slice(scale, n), unsafe.Slice(bias, n), eps)
}

func accumSqF32ToF64(n int, pAcc *float64, pX *float32) {
	acc := unsafe.Slice(pAcc, n)
	x := unsafe.Slice(pX, n)
	for i, v := range x {
		fv := float64(v)
		acc[i] += fv * fv
	}
}

func mulAddVecF32(n int, pDst, pX, pScale, pBias *float32) {
	dst := unsafe.Slice(pDst, n)
	x := unsafe.Slice(pX, n)
	sc := unsafe.Slice(pScale, n)
	bi := unsafe.Slice(pBias, n)
	for i, v := range x {
		dst[i] = v*sc[i] + bi[i]
	}
}

func gatherStride2F32(n int, pDst, pSrc *float32) {
	dst := unsafe.Slice(pDst, n)
	src := unsafe.Slice(pSrc, 2*n)
	for i := 0; i < n; i++ {
		dst[i] = src[2*i]
	}
}

func gatherStride2I8(n int, pDst, pSrc *int8) {
	dst := unsafe.Slice(pDst, n)
	src := unsafe.Slice(pSrc, 2*n)
	for i := 0; i < n; i++ {
		dst[i] = src[2*i]
	}
}
