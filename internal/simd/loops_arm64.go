//go:build arm64 && !noasm

package simd

// Available is true if the loops are in assembly.
const Available = true

//go:noescape
func dot(n int, a, b *float32) float32

// correlate needs n >= 4.
//
//go:noescape
func correlate(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)

// gelu needs n to be a positive multiple of 4.
//
//go:noescape
func gelu(n int, out, x *float32)

// geluDiff needs n to be a positive multiple of 4.
//
//go:noescape
func geluDiff(n int, out, x, grad *float32)

// silu needs n to be a positive multiple of 4.
//
//go:noescape
func silu(n int, out, x *float32)

// siluDiff needs n to be a positive multiple of 4.
//
//go:noescape
func siluDiff(n int, out, x, grad *float32)

// dots8 needs h to be positive, and n to be a positive multiple of 4.
//
//go:noescape
func dots8(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)

// relu needs n to be a positive multiple of 4.
//
//go:noescape
func relu(n int, out, x *float32)

// addRelu needs n to be a positive multiple of 4.
//
//go:noescape
func addRelu(n int, out, a, b *float32)

// fill needs n to be a positive multiple of 4.
//
//go:noescape
func fill(n int, dst *float32, val float32)

// softmaxRow needs n >= 4.
//
//go:noescape
func softmaxRow(n int, out, x *float32)

// maxPool3x3S2Row needs n to be a positive multiple of 4, and r0/r1/r2 to have
// at least 2*n+1 elements.
//
//go:noescape
func maxPool3x3S2Row(n int, dst, r0, r1, r2 *float32)

// layerNormRow needs n >= 4.
//
//go:noescape
func layerNormRow(n int, dst, x, scale, bias *float32, eps float32)

// dwConvBHWCPixel computes one BHWC depthwise convolution output pixel across c
// contiguous channels over a kRows x kCols tap window. Caller guarantees c >= 4,
// kRows >= 1, kCols >= 1. bias may be nil.
//
//go:noescape
func dwConvBHWCPixel(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

// dwConvBHWC4Pixels16 computes 4 horizontally adjacent BHWC depthwise-conv
// output pixels (strideW=1) across c channels (positive multiple of 16).
//
//go:noescape
func dwConvBHWC4Pixels16(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)

// accumSqF32ToF64 needs n to be a positive multiple of 4.
//
//go:noescape
func accumSqF32ToF64(n int, acc *float64, x *float32)

// mulAddVecF32 needs n to be a positive multiple of 4.
//
//go:noescape
func mulAddVecF32(n int, dst, x, scale, bias *float32)

// gatherStride2F32 needs n to be a positive multiple of 4 and src to have >= 2*n elements.
//
//go:noescape
func gatherStride2F32(n int, dst, src *float32)

// gatherStride2I8 needs n to be a positive multiple of 16 and src to have >= 2*n elements.
//
//go:noescape
func gatherStride2I8(n int, dst, src *int8)

// The loops for operations on two operands compute rows of n elements, which must both be positive. V in the name is an operand with n
// elements for a row, and N one with a single number for it. nextA and nextB are how many bytes it is from the end of what a row has read
// to the next one. That is not after the number, but at the number itself.

//go:noescape
func addVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func addVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func mulVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func subNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)

//go:noescape
func divNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
