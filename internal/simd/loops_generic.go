//go:build !arm64 || noasm

package simd

import (
	"math"
	"unsafe"
)

// Available is true if the loops are in assembly.
const Available = false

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

func correlate(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32) {
	panic("unreachable")
}

func gelu(n int, out, x *float32) {
	dst := unsafe.Slice(out, n)
	for i, v := range unsafe.Slice(x, n) {
		v := float64(v)
		dst[i] = float32(v * math.Erfc(-v/math.Sqrt2) / 2)
	}
}

func geluDiff(n int, out, x, g *float32) {
	dst, grad := unsafe.Slice(out, n), unsafe.Slice(g, n)
	for i, v := range unsafe.Slice(x, n) {
		v := float64(v)
		dst[i] = float32(float64(grad[i]) * (math.Erfc(-v/math.Sqrt2)/2 + v*math.Exp(-v*v/2)/math.Sqrt(2*math.Pi)))
	}
}

func silu(n int, out, x *float32) {
	dst := unsafe.Slice(out, n)
	for i, v := range unsafe.Slice(x, n) {
		vf := float64(v)
		var sig float64
		if vf >= 0 {
			sig = 1.0 / (1.0 + math.Exp(-vf))
		} else {
			e := math.Exp(vf)
			sig = e / (1.0 + e)
		}
		dst[i] = float32(vf * sig)
	}
}

func siluDiff(n int, out, x, g *float32) {
	dst, grad := unsafe.Slice(out, n), unsafe.Slice(g, n)
	for i, v := range unsafe.Slice(x, n) {
		vf := float64(v)
		var sig float64
		if vf >= 0 {
			sig = 1.0 / (1.0 + math.Exp(-vf))
		} else {
			e := math.Exp(vf)
			sig = e / (1.0 + e)
		}
		clamped := vf
		if clamped > 87 {
			clamped = 87
		} else if clamped < -87 {
			clamped = -87
		}
		dst[i] = float32(float64(grad[i]) * sig * (1.0 + clamped*(1.0-sig)))
	}
}

func dots8(h, n int, pa *float32, strideA int, pb *float32, strideB int, sums *[8]float32) {
	a, b := unsafe.Slice(pa, (h-1)*strideA+n+7), unsafe.Slice(pb, (h-1)*strideB+n)
	*sums = [8]float32{}
	for i := range sums {
		for y := 0; y < h; y++ {
			sums[i] += dot(n, &a[y*strideA+i], &b[y*strideB])
		}
	}
}

func relu(n int, out, x *float32) {
	dst := unsafe.Slice(out, n)
	for i, v := range unsafe.Slice(x, n) {
		if v < 0 {
			dst[i] = 0
		} else {
			dst[i] = v
		}
	}
}

func addRelu(n int, out, a, b *float32) {
	dst, sb := unsafe.Slice(out, n), unsafe.Slice(b, n)
	for i, va := range unsafe.Slice(a, n) {
		if v := va + sb[i]; v < 0 {
			dst[i] = 0
		} else {
			dst[i] = v
		}
	}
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

func dwConvBHWCPixel(c int, pDst, pIn, pW, pBias *float32, kRows, kCols, inRowStride, wRowStride int) {
	dst := unsafe.Slice(pDst, c)
	if pBias != nil {
		copy(dst, unsafe.Slice(pBias, c))
	} else {
		clear(dst)
	}
	inNeed := (kRows-1)*inRowStride + (kCols-1)*c + c
	wNeed := (kRows-1)*wRowStride + (kCols-1)*c + c
	in := unsafe.Slice(pIn, inNeed)
	w := unsafe.Slice(pW, wNeed)
	for ky := 0; ky < kRows; ky++ {
		inRow := ky * inRowStride
		wRow := ky * wRowStride
		for kx := 0; kx < kCols; kx++ {
			is := in[inRow+kx*c : inRow+(kx+1)*c]
			ws := w[wRow+kx*c : wRow+(kx+1)*c]
			for ch := 0; ch < c; ch++ {
				dst[ch] += is[ch] * ws[ch]
			}
		}
	}
}

func dwConvBHWC4Pixels16(c int, pDst, pIn, pW, pBias *float32, kRows, kCols, inRowStride, wRowStride int) {
	panic("unreachable")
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
