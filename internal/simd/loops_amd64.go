//go:build amd64 && !noasm

package simd

import "golang.org/x/sys/cpu"

// Available is true if the loops are in assembly.
const Available = true

var useAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

// The lengths have to be the same as on ARM64. See loops_arm64.go.

func correlate(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32) {
	if useAVX2 {
		correlateAVX2(n, out, in, stride, w, kh, kw, init)
		return
	}
	correlateSSE2(n, out, in, stride, w, kh, kw, init)
}

func gelu(n int, out, x *float32) {
	if useAVX2 {
		geluAVX2(n, out, x)
		return
	}
	geluSSE2(n, out, x)
}

func geluDiff(n int, out, x, g *float32) {
	if useAVX2 {
		geluDiffAVX2(n, out, x, g)
		return
	}
	geluDiffSSE2(n, out, x, g)
}

func silu(n int, out, x *float32) {
	if useAVX2 {
		siluAVX2(n, out, x)
		return
	}
	siluSSE2(n, out, x)
}

func siluDiff(n int, out, x, g *float32) {
	if useAVX2 {
		siluDiffAVX2(n, out, x, g)
		return
	}
	siluDiffSSE2(n, out, x, g)
}

func dots8(h, n int, pa *float32, strideA int, pb *float32, strideB int, sums *[8]float32) {
	if useAVX2 {
		dots8AVX2(h, n, pa, strideA, pb, strideB, sums)
		return
	}
	dots8SSE2(h, n, pa, strideA, pb, strideB, sums)
}

func relu(n int, out, x *float32) {
	if useAVX2 {
		reluAVX2(n, out, x)
		return
	}
	reluSSE2(n, out, x)
}

func addRelu(n int, out, a, b *float32) {
	if useAVX2 {
		addReluAVX2(n, out, a, b)
		return
	}
	addReluSSE2(n, out, a, b)
}

func dwConvBHWCPixel(c int, pDst, pIn, pW, pBias *float32, kRows, kCols, inRowStride, wRowStride int) {
	if useAVX2 {
		dwConvBHWCPixelAVX2(c, pDst, pIn, pW, pBias, kRows, kCols, inRowStride, wRowStride)
		return
	}
	dwConvBHWCPixelSSE2(c, pDst, pIn, pW, pBias, kRows, kCols, inRowStride, wRowStride)
}

func dwConvBHWC4Pixels16(c int, pDst, pIn, pW, pBias *float32, kRows, kCols, inRowStride, wRowStride int) {
	if useAVX2 {
		dwConvBHWC4Pixels16AVX2(c, pDst, pIn, pW, pBias, kRows, kCols, inRowStride, wRowStride)
		return
	}
	dwConvBHWC4Pixels16SSE2(c, pDst, pIn, pW, pBias, kRows, kCols, inRowStride, wRowStride)
}

func addVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		addVVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	addVVSSE2(rows, n, out, a, nextA, b, nextB)
}

func addVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		addVNAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	addVNSSE2(rows, n, out, a, nextA, b, nextB)
}

func mulVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		mulVVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	mulVVSSE2(rows, n, out, a, nextA, b, nextB)
}

func mulVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		mulVNAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	mulVNSSE2(rows, n, out, a, nextA, b, nextB)
}

func subVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		subVVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	subVVSSE2(rows, n, out, a, nextA, b, nextB)
}

func subVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		subVNAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	subVNSSE2(rows, n, out, a, nextA, b, nextB)
}

func subNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		subNVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	subNVSSE2(rows, n, out, a, nextA, b, nextB)
}

func divVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		divVVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	divVVSSE2(rows, n, out, a, nextA, b, nextB)
}

func divVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		divVNAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	divVNSSE2(rows, n, out, a, nextA, b, nextB)
}

func divNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int) {
	if useAVX2 {
		divNVAVX2(rows, n, out, a, nextA, b, nextB)
		return
	}
	divNVSSE2(rows, n, out, a, nextA, b, nextB)
}

//go:noescape
func correlateAVX2(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)

//go:noescape
func correlateSSE2(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)

//go:noescape
func geluAVX2(n int, out, x *float32)

//go:noescape
func geluSSE2(n int, out, x *float32)

//go:noescape
func geluDiffAVX2(n int, out, x, grad *float32)

//go:noescape
func geluDiffSSE2(n int, out, x, grad *float32)

//go:noescape
func siluAVX2(n int, out, x *float32)

//go:noescape
func siluSSE2(n int, out, x *float32)

//go:noescape
func siluDiffAVX2(n int, out, x, grad *float32)

//go:noescape
func siluDiffSSE2(n int, out, x, grad *float32)

//go:noescape
func dots8AVX2(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)

//go:noescape
func dots8SSE2(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)

//go:noescape
func reluAVX2(n int, out, x *float32)

//go:noescape
func reluSSE2(n int, out, x *float32)

//go:noescape
func addReluAVX2(n int, out, a, b *float32)

//go:noescape
func addReluSSE2(n int, out, a, b *float32)

//go:noescape
func dwConvBHWCPixelAVX2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

//go:noescape
func dwConvBHWCPixelSSE2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

//go:noescape
func dwConvBHWC4Pixels16AVX2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

//go:noescape
func dwConvBHWC4Pixels16SSE2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

//go:noescape
func addVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func addVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func addVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func addVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subNVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subNVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divNVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divNVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
