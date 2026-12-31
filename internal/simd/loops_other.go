//go:build (!arm64 && !amd64) || noasm

package simd

import (
	"math"
	"unsafe"
)

// Available is true if the loops are in assembly.
const Available = false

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

// The loops for operations on two operands are only used if they are in assembly.

func addVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func addVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func mulVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func mulVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func subVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func subVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func subNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func divVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func divVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
func divNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) { panic("not available") }
