// Package simd has loops over float32s that use vector instructions on arm64 and amd64. On other architectures they are written in Go.
package simd

import "math"

// Dot returns the inner product of a and b. b has to be at least as long as a.
func Dot(a, b []float32) float32 {
	if len(a) == 0 {
		return 0
	}
	b = b[:len(a)]
	return dot(len(a), &a[0], &b[0])
}

// Correlate computes out[x] = init + Σ w[r*kw+c]·in[r*stride+x+c] for each x, where r < kh and c < kw.
// This is a row of the convolution of a single channel, with a kernel of kh×kw.
func Correlate(out, in []float32, stride int, w []float32, kh, kw int, init float32) {
	if len(out) == 0 {
		return
	}
	if kh < 1 || kw < 1 || len(w) < kh*kw || len(in) < (kh-1)*stride+len(out)+kw-1 {
		panic("simd: slices are too short")
	}
	if Available && len(out) >= 4 {
		correlate(len(out), &out[0], &in[0], stride, &w[0], kh, kw, init)
		return
	}
	for x := range out {
		sum := init
		for r := 0; r < kh; r++ {
			row := in[r*stride+x:][:kw]
			for c, v := range w[r*kw:][:kw] {
				sum += v * row[c]
			}
		}
		out[x] = sum
	}
}

// Dots8 returns Σ a[y*strideA+x+i]·b[y*strideB+x], where y < h and x < n, for each i < 8. n has to be a multiple of 4.
//
// The gradient of the kernel of a convolution of a single channel is made up of these sums.
func Dots8(h, n int, a []float32, strideA int, b []float32, strideB int) (sums [8]float32) {
	if h < 1 || n < 1 {
		return sums
	}
	if n%4 != 0 || len(a) < (h-1)*strideA+n+7 || len(b) < (h-1)*strideB+n {
		panic("simd: slices are too short, or n is not a multiple of 4")
	}
	dots8(h, n, &a[0], strideA, &b[0], strideB, &sums)
	return sums
}

// GELU computes out = x·Φ(x), where Φ is the cumulative distribution function of the normal distribution.
func GELU(out, x []float32) {
	out = out[:len(x)]
	n := len(x) &^ 3
	if n > 0 {
		gelu(n, &out[0], &x[0])
	}
	if n < len(x) {
		var in, tmp [4]float32
		copy(in[:], x[n:])
		gelu(4, &tmp[0], &in[0])
		copy(out[n:], tmp[:])
	}
}

// GELUDiff computes out = g·(Φ(x) + x·φ(x)), the gradient of the input of GELU, from the gradient g of its output.
func GELUDiff(out, x, g []float32) {
	out, g = out[:len(x)], g[:len(x)]
	n := len(x) &^ 3
	if n > 0 {
		geluDiff(n, &out[0], &x[0], &g[0])
	}
	if n < len(x) {
		var in, grad, tmp [4]float32
		copy(in[:], x[n:])
		copy(grad[:], g[n:])
		geluDiff(4, &tmp[0], &in[0], &grad[0])
		copy(out[n:], tmp[:])
	}
}

// SiLU computes out = x·σ(x) = x / (1 + exp(-x)) (also known as Swish).
func SiLU(out, x []float32) {
	out = out[:len(x)]
	n := len(x) &^ 3
	if n > 0 {
		silu(n, &out[0], &x[0])
	}
	if n < len(x) {
		var in, tmp [4]float32
		copy(in[:], x[n:])
		silu(4, &tmp[0], &in[0])
		copy(out[n:], tmp[:])
	}
}

// SiLUDiff computes out = g·σ(x)·(1 + x·(1 - σ(x))), the gradient of the input of SiLU.
func SiLUDiff(out, x, g []float32) {
	out, g = out[:len(x)], g[:len(x)]
	n := len(x) &^ 3
	if n > 0 {
		siluDiff(n, &out[0], &x[0], &g[0])
	}
	if n < len(x) {
		var in, grad, tmp [4]float32
		copy(in[:], x[n:])
		copy(grad[:], g[n:])
		siluDiff(4, &tmp[0], &in[0], &grad[0])
		copy(out[n:], tmp[:])
	}
}

// ReLU computes out[i] = max(x[i], 0), propagating NaN.
func ReLU(out, x []float32) {
	out = out[:len(x)]
	n := len(x) &^ 3
	if n > 0 {
		relu(n, &out[0], &x[0])
	}
	if n < len(x) {
		var in, tmp [4]float32 // for the same zeros: -0 stays as it is on AMD64, but becomes 0 on ARM64
		copy(in[:], x[n:])
		relu(4, &tmp[0], &in[0])
		copy(out[n:], tmp[:])
	}
}

// AddReLU computes out[i] = max(a[i] + b[i], 0), propagating NaN.
func AddReLU(out, a, b []float32) {
	out, b = out[:len(a)], b[:len(a)]
	n := len(a) &^ 3
	if n > 0 {
		addRelu(n, &out[0], &a[0], &b[0])
	}
	if n < len(a) {
		var x, y, tmp [4]float32 // as in ReLU
		copy(x[:], a[n:])
		copy(y[:], b[n:])
		addRelu(4, &tmp[0], &x[0], &y[0])
		copy(out[n:], tmp[:])
	}
}

// Fill sets every element of dst to val.
func Fill(dst []float32, val float32) {
	n := len(dst) &^ 3
	if n > 0 {
		fill(n, &dst[0], val)
	}
	for i := n; i < len(dst); i++ {
		dst[i] = val
	}
}

// SoftmaxRow computes out[i] = exp(x[i] - max(x)) / sum(exp(x - max(x))).
// out and x may alias for in-place execution.
func SoftmaxRow(out, x []float32) {
	if len(x) == 0 {
		return
	}
	out = out[:len(x)]
	if Available && len(x) >= 4 {
		softmaxRow(len(x), &out[0], &x[0])
		return
	}
	softmaxRowGeneric(out, x)
}

// MaxPool3x3S2Row computes dst[i] = max(r0[2i..2i+2], r1[2i..2i+2], r2[2i..2i+2])
// for 0 <= i < len(dst), propagating NaN. Callers must ensure r0, r1, r2 each
// have length >= 2*len(dst) + 1.
func MaxPool3x3S2Row(dst, r0, r1, r2 []float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	need := 2*n + 1
	if len(r0) < need || len(r1) < need || len(r2) < need {
		panic("simd: MaxPool3x3S2Row input rows too short")
	}
	n4 := n &^ 3
	if n4 > 0 {
		maxPool3x3S2Row(n4, &dst[0], &r0[0], &r1[0], &r2[0])
	}
	for i := n4; i < n; i++ {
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

// LayerNormRow computes dst[i] = (x[i] - mean) / sqrt(var + eps) * scale[i] + bias[i]
// for float32 slices of equal length. dst and x may alias.
func LayerNormRow(dst, x, scale, bias []float32, eps float32) {
	n := len(x)
	if n == 0 {
		return
	}
	dst, scale, bias = dst[:n], scale[:n], bias[:n]
	if Available && n >= 4 {
		layerNormRow(n, &dst[0], &x[0], &scale[0], &bias[0], eps)
		return
	}
	layerNormRowGeneric(dst, x, scale, bias, eps)
}

// DWConvBHWCPixel computes one BHWC depthwise-convolution output pixel across c
// contiguous channels over a kRows x kCols window starting at inBase / wBase.
// bias may be nil. When kRows == 0 or kCols == 0, dst is initialized from bias
// (or zeroed).
func DWConvBHWCPixel(dst, inBase, wBase, bias []float32, c, kRows, kCols, inRowStride, wRowStride int) {
	if c <= 0 {
		return
	}
	if bias != nil && len(bias) < c {
		panic("simd: DWConvBHWCPixel bias shorter than channels")
	}
	dst = dst[:c]
	if kRows <= 0 || kCols <= 0 {
		if bias != nil {
			copy(dst, bias[:c])
		} else {
			clear(dst)
		}
		return
	}
	if inRowStride < 0 || wRowStride < 0 {
		panic("simd: DWConvBHWCPixel negative stride")
	}
	inNeed := (kRows-1)*inRowStride + (kCols-1)*c + c
	wNeed := (kRows-1)*wRowStride + (kCols-1)*c + c
	if len(inBase) < inNeed || len(wBase) < wNeed {
		panic("simd: DWConvBHWCPixel input or weight slice too short")
	}
	var pBias *float32
	if bias != nil {
		pBias = &bias[0]
	}
	if Available && c >= 4 {
		dwConvBHWCPixel(c, &dst[0], &inBase[0], &wBase[0], pBias, kRows, kCols, inRowStride, wRowStride)
		return
	}
	if bias != nil {
		copy(dst, bias[:c])
	} else {
		clear(dst)
	}
	for ky := 0; ky < kRows; ky++ {
		inRow := ky * inRowStride
		wRow := ky * wRowStride
		for kx := 0; kx < kCols; kx++ {
			is := inBase[inRow+kx*c : inRow+(kx+1)*c]
			ws := wBase[wRow+kx*c : wRow+(kx+1)*c]
			for ch := 0; ch < c; ch++ {
				dst[ch] += is[ch] * ws[ch]
			}
		}
	}
}

// DWConvBHWC4Pixels computes 4 horizontally adjacent BHWC depthwise-convolution
// output pixels (strideW=1, interior pixels sharing the same kRows x kCols
// window) across c contiguous channels. Caller must ensure len(dst) >= 4*c,
// len(inBase) >= (kRows-1)*inRowStride + (kCols+3)*c, and
// len(wBase) >= (kRows-1)*wRowStride + kCols*c.
func DWConvBHWC4Pixels(dst, inBase, wBase, bias []float32, c, kRows, kCols, inRowStride, wRowStride int) {
	if c <= 0 {
		return
	}
	if bias != nil && len(bias) < c {
		panic("simd: DWConvBHWC4Pixels bias shorter than channels")
	}
	if len(dst) < 4*c {
		panic("simd: DWConvBHWC4Pixels dst shorter than 4*c")
	}
	if kRows <= 0 || kCols <= 0 {
		for p := 0; p < 4; p++ {
			if bias != nil {
				copy(dst[p*c:(p+1)*c], bias[:c])
			} else {
				clear(dst[p*c : (p+1)*c])
			}
		}
		return
	}
	if inRowStride < 0 || wRowStride < 0 {
		panic("simd: DWConvBHWC4Pixels negative stride")
	}
	inNeed := (kRows-1)*inRowStride + (kCols+3)*c
	wNeed := (kRows-1)*wRowStride + kCols*c
	if len(inBase) < inNeed || len(wBase) < wNeed {
		panic("simd: DWConvBHWC4Pixels input or weight slice too short")
	}
	if Available && c >= 16 && c%16 == 0 {
		var pBias *float32
		if bias != nil {
			pBias = &bias[0]
		}
		dwConvBHWC4Pixels16(c, &dst[0], &inBase[0], &wBase[0], pBias, kRows, kCols, inRowStride, wRowStride)
		return
	}
	for p := 0; p < 4; p++ {
		DWConvBHWCPixel(dst[p*c:(p+1)*c], inBase[p*c:], wBase, bias, c, kRows, kCols, inRowStride, wRowStride)
	}
}

// AccumSqF32ToF64 accumulates acc[i] += float64(x[i]) * float64(x[i]) for 0 <= i < len(x).
func AccumSqF32ToF64(acc []float64, x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if len(acc) < n {
		panic("simd: AccumSqF32ToF64 acc shorter than x")
	}
	n4 := n &^ 3
	if Available && n4 > 0 {
		accumSqF32ToF64(n4, &acc[0], &x[0])
	} else {
		n4 = 0
	}
	for i := n4; i < n; i++ {
		v := float64(x[i])
		acc[i] += v * v
	}
}

// MulAddVecF32 computes dst[i] = x[i]*scale[i] + bias[i] for 0 <= i < len(x).
// dst may identically alias x, scale, or bias (same starting element), but must
// not partially overlap them at a shifted offset.
func MulAddVecF32(dst, x, scale, bias []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if len(dst) < n || len(scale) < n || len(bias) < n {
		panic("simd: MulAddVecF32 slice shorter than x")
	}
	n4 := n &^ 3
	if Available && n4 > 0 {
		mulAddVecF32(n4, &dst[0], &x[0], &scale[0], &bias[0])
	} else {
		n4 = 0
	}
	for i := n4; i < n; i++ {
		dst[i] = x[i]*scale[i] + bias[i]
	}
}

// GatherStride2F32 computes dst[i] = src[2*i] for 0 <= i < len(dst).
// Caller must provide len(src) >= 2*len(dst) - 1 (for non-empty dst).
func GatherStride2F32(dst, src []float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	if len(src) < 2*n-1 {
		panic("simd: GatherStride2F32 src too short")
	}
	maxPairs := len(src) / 2
	if maxPairs > n {
		maxPairs = n
	}
	nVec := maxPairs &^ 3
	if Available && nVec > 0 {
		gatherStride2F32(nVec, &dst[0], &src[0])
	} else {
		nVec = 0
	}
	for i := nVec; i < n; i++ {
		dst[i] = src[2*i]
	}
}

// GatherStride2I8 computes dst[i] = src[2*i] for 0 <= i < len(dst).
// Caller must provide len(src) >= 2*len(dst) - 1 (for non-empty dst).
func GatherStride2I8(dst, src []int8) {
	n := len(dst)
	if n == 0 {
		return
	}
	if len(src) < 2*n-1 {
		panic("simd: GatherStride2I8 src too short")
	}
	maxPairs := len(src) / 2
	if maxPairs > n {
		maxPairs = n
	}
	nVec := maxPairs &^ 15
	if Available && nVec > 0 {
		gatherStride2I8(nVec, &dst[0], &src[0])
	} else {
		nVec = 0
	}
	for i := nVec; i < n; i++ {
		dst[i] = src[2*i]
	}
}

func layerNormRowGeneric(dst, x, scale, bias []float32, eps float32) {
	n := float32(len(x))
	var sum float32
	for _, v := range x {
		sum += v
	}
	mean := sum / n
	var sq float32
	for _, v := range x {
		d := v - mean
		sq += d * d
	}
	rstd := float32(1.0 / math.Sqrt(float64(sq/n)+float64(eps)))
	for i, v := range x {
		dst[i] = (v-mean)*rstd*scale[i] + bias[i]
	}
}

func softmaxRowGeneric(out, x []float32) {
	maxVal := x[0]
	for _, v := range x[1:] {
		if v > maxVal || math.IsNaN(float64(v)) {
			maxVal = v
		}
	}
	var sum float32
	for i, v := range x {
		e := float32(math.Exp(float64(v - maxVal)))
		out[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range out {
		out[i] *= inv
	}
}
