package qgemm

import (
	"math"
	"sync"
)

const (
	mrF16 = 8
	nrF16 = 16
	// kBlockF16 bounds the number of binary16 FMA steps accumulated before
	// widening and accumulating into float32, preventing FP16 mantissa
	// stagnation on long sequence lengths (e.g. sk = 1370..8192).
	kBlockF16 = 32
)

var u16Pools [28]sync.Pool

func borrowU16(n int) (*[]uint16, int) {
	idx := bucketIdx(n)
	if p, ok := u16Pools[idx].Get().(*[]uint16); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]uint16, n, capN)
	return &b, idx
}

func putU16(p *[]uint16, idx int) { u16Pools[idx].Put(p) }

// float32ToF16 converts a float32 to IEEE 754 binary16 (round-to-nearest-even),
// matching ARM64 FCVTN on normals, subnormals, overflow, Inf, and NaN.
func float32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127
	frac := bits & 0x7FFFFF

	if exp == 128 { // Inf / NaN
		if frac != 0 {
			return sign | 0x7E00 | uint16(frac>>13)
		}
		return sign | 0x7C00
	}
	if exp > 15 { // Overflow -> Inf
		return sign | 0x7C00
	}
	if exp < -14 { // Subnormal or zero
		if exp < -25 {
			return sign
		}
		frac |= 0x800000
		shift := uint(-exp - 1) // 14..24
		half := uint32(1) << (shift - 1)
		mant := frac >> shift
		rem := frac & ((uint32(1) << shift) - 1)
		if rem > half || (rem == half && (mant&1) != 0) {
			mant++
		}
		return sign | uint16(mant)
	}
	// Normal
	mant := frac >> 13
	rem := frac & 0x1FFF
	if rem > 0x1000 || (rem == 0x1000 && (mant&1) != 0) {
		mant++
		if mant == 0x400 {
			mant = 0
			exp++
			if exp > 15 {
				return sign | 0x7C00
			}
		}
	}
	return sign | uint16((exp+15)<<10) | uint16(mant)
}

// PackedFP16BSize returns the uint16 buffer length required by PackFP16BInto for
// a [k, n] matrix.
func PackedFP16BSize(k, n int) int {
	if k <= 0 || n <= 0 {
		return 0
	}
	return ((n + nrF16 - 1) / nrF16) * k * nrF16
}

// PackFP16BInto converts row-major B[k, n] (float32, row stride ldb) into packed
// FP16 panels of width nrF16=16 inside dst (len >= PackedFP16BSize(k, n)).
func PackFP16BInto(dst []uint16, b []float32, ldb, k, n int) {
	PackFP16BScaledInto(dst, b, ldb, k, n, 1.0)
}

// PackFP16BScaledInto scales row-major B[k, n] (float32, row stride ldb) by
// scale and converts into packed FP16 panels of width nrF16=16 inside dst.
// Using an exact power-of-two scale normalizes arbitrary-magnitude B into
// binary16's normal range without rounding error.
func PackFP16BScaledInto(dst []uint16, b []float32, ldb, k, n int, scale float32) {
	if k <= 0 || n <= 0 {
		return
	}
	if len(dst) < PackedFP16BSize(k, n) {
		panic("qgemm: PackFP16BInto dst buffer too small")
	}
	if ldb < n || len(b) < (k-1)*ldb+n {
		panic("qgemm: PackFP16BInto b buffer too small or ldb < n")
	}
	panels := (n + nrF16 - 1) / nrF16
	for p := 0; p < panels; p++ {
		j := p * nrF16
		w := min(nrF16, n-j)
		pDst := dst[p*k*nrF16 : (p+1)*k*nrF16]
		if HasFP16 && w == nrF16 {
			if scale == 1.0 {
				packFP16B_16(k, &pDst[0], &b[j], ldb)
			} else {
				packFP16BScaled_16(k, &pDst[0], &b[j], ldb, scale)
			}
		} else {
			clear(pDst)
			for r := 0; r < k; r++ {
				sRow := b[r*ldb+j : r*ldb+j+w]
				dRow := pDst[r*nrF16 : r*nrF16+w]
				for x := 0; x < w; x++ {
					dRow[x] = float32ToF16(sRow[x] * scale)
				}
			}
		}
	}
}

// GemmF16PrepackedB computes C[M, N] = outScale * (A[M, K] * B[K, N]) using
// pre-packed FP16 B panels produced by PackFP16BInto / PackFP16BScaledInto.
// Reduction over K is blocked into kBlockF16=32 chunks widened and accumulated
// in float32 to preserve probability mass on long sequences. Safe to call
// concurrently on the same read-only packedB with disjoint C slices.
func GemmF16PrepackedB(a []float32, lda int, packedB []uint16, m, n, k int, outScale float32, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	if !HasFP16 {
		panic("qgemm: GemmF16PrepackedB requires ARM64 FEAT_FP16")
	}
	if ldc < n || len(c) < (m-1)*ldc+n {
		panic("qgemm: GemmF16PrepackedB output buffer too small or ldc < n")
	}
	if k <= 0 {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
		return
	}
	if lda < k || len(a) < (m-1)*lda+k {
		panic("qgemm: GemmF16PrepackedB input a too small or lda < k")
	}
	if len(packedB) < PackedFP16BSize(k, n) {
		panic("qgemm: GemmF16PrepackedB packedB too small")
	}

	panels := (n + nrF16 - 1) / nrF16
	paBuf, paIdx := borrowU16(k * mrF16)
	packedA := *paBuf
	var tmp [mrF16 * nrF16]float32

	for i := 0; i < m; i += mrF16 {
		h := min(mrF16, m-i)
		if h == mrF16 {
			k4 := k / 4
			if k4 > 0 {
				packAF16_8(k4, &packedA[0], &a[i*lda], lda)
			}
			for t := k4 * 4; t < k; t++ {
				for r := 0; r < mrF16; r++ {
					packedA[t*mrF16+r] = float32ToF16(a[(i+r)*lda+t])
				}
			}
		} else {
			clear(packedA)
			for r := 0; r < h; r++ {
				sRow := a[(i+r)*lda : (i+r)*lda+k]
				for t := 0; t < k; t++ {
					packedA[t*mrF16+r] = float32ToF16(sRow[t])
				}
			}
		}

		for p := 0; p < panels; p++ {
			j := p * nrF16
			w := min(nrF16, n-j)
			pbBase := p * k * nrF16
			if h == mrF16 && w == nrF16 {
				for kb := 0; kb < k; kb += kBlockF16 {
					depth := min(kBlockF16, k-kb)
					accFlag := 0
					if kb > 0 {
						accFlag = 1
					}
					kernelF16(depth, &packedA[kb*mrF16], &packedB[pbBase+kb*nrF16], &c[i*ldc+j], ldc, accFlag)
				}
			} else {
				for kb := 0; kb < k; kb += kBlockF16 {
					depth := min(kBlockF16, k-kb)
					accFlag := 0
					if kb > 0 {
						accFlag = 1
					}
					kernelF16(depth, &packedA[kb*mrF16], &packedB[pbBase+kb*nrF16], &tmp[0], nrF16, accFlag)
				}
				for y := 0; y < h; y++ {
					copy(c[(i+y)*ldc+j:(i+y)*ldc+j+w], tmp[y*nrF16:y*nrF16+w])
				}
			}
		}
		if outScale != 1.0 {
			for y := 0; y < h; y++ {
				row := c[(i+y)*ldc : (i+y)*ldc+n]
				for x := range row {
					row[x] *= outScale
				}
			}
		}
	}

	putU16(paBuf, paIdx)
}

// GemmF16Single computes C[M, N] = A[M, K] * B[K, N] on the calling goroutine
// using ARMv8.2-A FEAT_FP16 (FMLA.8H, 8 MACs/inst) with kBlockF16=32 float32
// accumulation and float32 inputs/output. Caller must verify HasFP16 is true.
func GemmF16Single(a []float32, lda int, b []float32, ldb int, m, n, k int, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	if !HasFP16 {
		panic("qgemm: GemmF16Single requires ARM64 FEAT_FP16")
	}
	if ldc < n || len(c) < (m-1)*ldc+n {
		panic("qgemm: GemmF16Single output buffer too small or ldc < n")
	}
	if k <= 0 {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
		return
	}

	pbBuf, pbIdx := borrowU16(PackedFP16BSize(k, n))
	packedB := *pbBuf
	PackFP16BInto(packedB, b, ldb, k, n)
	GemmF16PrepackedB(a, lda, packedB, m, n, k, 1.0, c, ldc)
	putU16(pbBuf, pbIdx)
}
