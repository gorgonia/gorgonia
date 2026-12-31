// Package qgemm provides symmetric per-channel INT8 weight × dynamic INT8
// activation GEMM accelerated with ARMv8.2-A SDOT (16 MACs per instruction).
package qgemm

import (
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	mr = 8  // microkernel rows
	nr = 12 // microkernel cols

	// kc is a multiple of 4 (SDOT group size). 4608 keeps the packed A+B working
	// set (36 KB + 54 KB = 90 KB) L2-resident on Graviton2/M5 while avoiding
	// multi-pass int32 accumulator round-trips and scalar dequant for ResNet-50
	// (K <= 4608), ConvNeXt (K <= 3072), and ViT-S/B/L (K <= 4096).
	kc = 4608
)

// PackedWeights holds a static [M, K] weight matrix quantized per output row
// to symmetric int8 and pre-packed into MR=8 x 4-byte SDOT panels.
type PackedWeights struct {
	M, K   int
	KPad   int       // K rounded up to multiple of 4
	Scales []float32 // length M (padded to MR multiple)
	Bias   []float32 // length M (padded to MR multiple, zeros if nil)
	// Data holds ceil(M/mr) row-panels; each panel has KPad/4 groups of mr*4 bytes.
	Data []int8
}

// PackWeightsF32 quantizes a row-major [m, k] float32 weight matrix per output
// row into symmetric int8 [-127, 127] and pre-packs it for SDOT GEMM.
func PackWeightsF32(w []float32, bias []float32, m, k int) *PackedWeights {
	kPad := (k + 3) &^ 3
	mPad := (m + mr - 1) / mr * mr
	pw := &PackedWeights{
		M:      m,
		K:      k,
		KPad:   kPad,
		Scales: make([]float32, mPad),
		Bias:   make([]float32, mPad),
		Data:   make([]int8, mPad*kPad),
	}
	if bias != nil {
		copy(pw.Bias, bias[:m])
	}

	k4 := kPad / 4
	for row := 0; row < m; row++ {
		src := w[row*k : (row+1)*k]
		maxAbs := MaxAbs(src)
		var scale, invScale float32
		if maxAbs > 0 {
			scale = maxAbs / 127.0
			invScale = 127.0 / maxAbs
		}
		pw.Scales[row] = scale

		panel := row / mr
		sub := row % mr
		panelBase := panel * mr * kPad
		for g := 0; g < k4; g++ {
			base := g * 4
			dstOff := panelBase + g*mr*4 + sub*4
			for t := 0; t < 4 && base+t < k; t++ {
				q := math.RoundToEven(float64(src[base+t] * invScale))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				pw.Data[dstOff+t] = int8(q)
			}
		}
	}
	return pw
}

// MaxAbs returns max_i |src[i]| (0 for empty slice).
func MaxAbs(src []float32) float32 {
	if len(src) == 0 {
		return 0
	}
	return maxAbsF32(len(src), &src[0])
}

// QuantizeSymF32WithScale quantizes src into dst using a precomputed invScale = 127 / maxAbs.
func QuantizeSymF32WithScale(dst []int8, src []float32, invScale float32) {
	dst = dst[:len(src)]
	n16 := len(src) &^ 15
	if n16 > 0 {
		quantizeSym(n16, &dst[0], &src[0], invScale)
	}
	for i := n16; i < len(src); i++ {
		q := math.RoundToEven(float64(src[i] * invScale))
		if q > 127 {
			q = 127
		} else if q < -127 {
			q = -127
		}
		dst[i] = int8(q)
	}
}

// QuantizeSymF32 quantizes src into dst (same length) with symmetric int8
// quantization in [-127, 127], returning scale = maxAbs / 127.
func QuantizeSymF32(dst []int8, src []float32) float32 {
	if len(src) == 0 {
		return 0
	}
	dst = dst[:len(src)]
	maxAbs := MaxAbs(src)
	if maxAbs == 0 {
		clear(dst)
		return 0
	}
	scale := maxAbs / 127.0
	QuantizeSymF32WithScale(dst, src, 127.0/maxAbs)
	return scale
}

func bucketIdx(n int) int {
	if n <= 1 {
		return 0
	}
	idx := bits.Len(uint(n - 1))
	if idx >= 28 {
		return 27
	}
	return idx
}

var (
	i8Pools    [28]sync.Pool
	i32Pools   [28]sync.Pool
	f32Pools   [28]sync.Pool
	zeroBiasMR [mr]float32
)

func borrowI8(n int) (*[]int8, int) {
	idx := bucketIdx(n)
	if p, ok := i8Pools[idx].Get().(*[]int8); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]int8, n, capN)
	return &b, idx
}

func putI8(p *[]int8, idx int) { i8Pools[idx].Put(p) }

func borrowI32(n int) (*[]int32, int) {
	idx := bucketIdx(n)
	if p, ok := i32Pools[idx].Get().(*[]int32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]int32, n, capN)
	return &b, idx
}

func putI32(p *[]int32, idx int) { i32Pools[idx].Put(p) }

func borrowF32(n int) (*[]float32, int) {
	idx := bucketIdx(n)
	if p, ok := f32Pools[idx].Get().(*[]float32); ok && cap(*p) >= n {
		*p = (*p)[:n]
		return p, idx
	}
	capN := 1 << idx
	if capN < n {
		capN = n
	}
	b := make([]float32, n, capN)
	return &b, idx
}

func putF32(p *[]float32, idx int) { f32Pools[idx].Put(p) }

// packB packs a [depth, w] submatrix of row-major b (stride ldb) starting at
// (pc, j) into nr=12 x 4-byte SDOT order: for each 4-row group g, 12 columns
// of 4 consecutive k-bytes each (48 bytes per k-group).
func packB(dst []int8, b []int8, ldb, pc, j, depth, w int) {
	depthPad := (depth + 3) &^ 3
	d4 := depthPad / 4
	if w == nr {
		fullGroups := depth / 4
		if fullGroups > 0 && j+16 <= ldb {
			packB12(fullGroups, &dst[0], &b[pc*ldb+j], ldb)
		} else if fullGroups > 0 {
			for g := 0; g < fullGroups; g++ {
				k0 := pc + g*4
				dstBase := g * nr * 4
				r0 := b[(k0+0)*ldb+j : (k0+0)*ldb+j+nr]
				r1 := b[(k0+1)*ldb+j : (k0+1)*ldb+j+nr]
				r2 := b[(k0+2)*ldb+j : (k0+2)*ldb+j+nr]
				r3 := b[(k0+3)*ldb+j : (k0+3)*ldb+j+nr]
				for x := 0; x < nr; x++ {
					o := dstBase + x*4
					dst[o+0] = r0[x]
					dst[o+1] = r1[x]
					dst[o+2] = r2[x]
					dst[o+3] = r3[x]
				}
			}
		}
		if rem := depth - fullGroups*4; rem > 0 {
			dstBase := fullGroups * nr * 4
			clear(dst[dstBase : dstBase+nr*4])
			k0 := pc + fullGroups*4
			for t := 0; t < rem; t++ {
				rt := b[(k0+t)*ldb+j : (k0+t)*ldb+j+nr]
				for x := 0; x < nr; x++ {
					dst[dstBase+x*4+t] = rt[x]
				}
			}
		}
		return
	}
	clear(dst[:d4*nr*4])
	for g := 0; g < d4; g++ {
		k0 := pc + g*4
		dstBase := g * nr * 4
		rem := depth - g*4
		if rem > 4 {
			rem = 4
		}
		for t := 0; t < rem; t++ {
			rt := b[(k0+t)*ldb+j : (k0+t)*ldb+j+w]
			for x := 0; x < w; x++ {
				dst[dstBase+x*4+t] = rt[x]
			}
		}
	}
}

// packBTrans packs a [w, depth] row-major submatrix of b^T (i.e. b is [N, K]
// row-major with stride ldb = K, so column j+x of B is row j+x of b) into
// nr=12 x 4-byte SDOT panels.
func packBTrans(dst []int8, b []int8, ldb, pc, j, depth, w int) {
	depthPad := (depth + 3) &^ 3
	d4 := depthPad / 4
	startG := 0
	if w == nr && depth >= 16 {
		k16 := depth / 16
		_ = b[(j+nr-1)*ldb+pc+k16*16-1]
		packBTrans12(k16, &dst[0], &b[j*ldb+pc], ldb)
		startG = k16 * 4
		if startG == d4 {
			return
		}
		clear(dst[startG*nr*4 : d4*nr*4])
	} else if w < nr || depthPad > depth {
		clear(dst[:d4*nr*4])
	}
	for x := 0; x < w; x++ {
		src := b[(j+x)*ldb+pc : (j+x)*ldb+pc+depth]
		for g := startG; g < d4; g++ {
			base := g * 4
			dstOff := g*nr*4 + x*4
			rem := depth - base
			if rem >= 4 {
				dst[dstOff+0] = src[base+0]
				dst[dstOff+1] = src[base+1]
				dst[dstOff+2] = src[base+2]
				dst[dstOff+3] = src[base+3]
			} else {
				for t := 0; t < rem; t++ {
					dst[dstOff+t] = src[base+t]
				}
			}
		}
	}
}

func runParallel(procs, n, size int, fn func(from, to int)) {
	workers := min(procs, (n+size-1)/size)
	if workers <= 1 {
		for from := 0; from < n; from += size {
			fn(from, min(from+size, n))
		}
		return
	}
	var next atomic.Int64
	work := func() {
		for {
			to := int(next.Add(int64(size)))
			from := to - size
			if from >= n {
				return
			}
			if to > n {
				to = n
			}
			fn(from, to)
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for i := 1; i < workers; i++ {
		go func() {
			defer wg.Done()
			work()
		}()
	}
	work()
	wg.Wait()
}

// GemmPacked computes C[M, N] = dequant(W[M, K] * B[K, N]) + bias (+ ReLU),
// where W is pre-packed per-channel int8 and B is row-major [K, N] (transB=false)
// or [N, K] (transB=true) with row stride ldb and symmetric scale bScale.
// C has row stride ldc (>= N).
func GemmPacked(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, relu bool) {
	GemmPackedPar(pw, b, ldb, transB, bScale, n, c, ldc, relu, nil)
}

// GemmPackedTransOutPerColPar computes C[N, M] = (dequant(W[M, K] * B[K, N]) + bias)^T
// with per-column activation scales bScales[N] (e.g. per-token dynamic INT8 in QLinear).
func GemmPackedTransOutPerColPar(pw *PackedWeights, b []int8, ldb int, transB bool, bScales []float32, n int, c []float32, ldc int, relu bool, par func(n, grain int, fn func(from, to int))) {
	if n > 0 && len(bScales) < n {
		panic("qgemm: bScales length < n")
	}
	gemmPackedImpl(pw, b, ldb, transB, 1, bScales, n, c, ldc, true, nil, 0, relu, par, false)
}

// GemmPackedTransOutPerColSerial is like GemmPackedTransOutPerColPar but runs
// strictly single-threaded without spawning goroutines or waking a worker pool.
func GemmPackedTransOutPerColSerial(pw *PackedWeights, b []int8, ldb int, transB bool, bScales []float32, n int, c []float32, ldc int, relu bool) {
	if n > 0 && len(bScales) < n {
		panic("qgemm: bScales length < n")
	}
	gemmPackedImpl(pw, b, ldb, transB, 1, bScales, n, c, ldc, true, nil, 0, relu, nil, true)
}

// GemmPackedPar is like GemmPacked, dispatching parallel work via par when non-nil
// (allowing callers such as gorgonia to reuse their persistent worker pool with
// zero goroutine creation overhead).
func GemmPackedPar(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, relu bool, par func(n, grain int, fn func(from, to int))) {
	gemmPackedImpl(pw, b, ldb, transB, bScale, nil, n, c, ldc, false, nil, 0, relu, par, false)
}

// GemmPackedSerial is like GemmPacked but runs strictly single-threaded.
func GemmPackedSerial(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, relu bool) {
	gemmPackedImpl(pw, b, ldb, transB, bScale, nil, n, c, ldc, false, nil, 0, relu, nil, true)
}

// GemmPackedTransOutPar computes C[N, M] = (dequant(W[M, K] * B[K, N]) + bias)^T
// directly in transposed [N, M] row-major layout (row stride ldc >= M) without
// allocating an intermediate [M, N] buffer or running a post-GEMM transpose.
func GemmPackedTransOutPar(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, relu bool, par func(n, grain int, fn func(from, to int))) {
	gemmPackedImpl(pw, b, ldb, transB, bScale, nil, n, c, ldc, true, nil, 0, relu, par, false)
}

// GemmPackedAddReLUPar computes C[M, N] = ReLU(dequant(W[M, K] * B[K, N]) + bias + res[M, N])
// in a single fused pass without allocating or writing an intermediate conv output.
func GemmPackedAddReLUPar(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, res []float32, ldres int, par func(n, grain int, fn func(from, to int))) {
	gemmPackedImpl(pw, b, ldb, transB, bScale, nil, n, c, ldc, false, res, ldres, true, par, false)
}

// GemmPackedAddReLUSerial is like GemmPackedAddReLUPar but runs strictly single-threaded.
func GemmPackedAddReLUSerial(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, n int, c []float32, ldc int, res []float32, ldres int) {
	gemmPackedImpl(pw, b, ldb, transB, bScale, nil, n, c, ldc, false, res, ldres, true, nil, true)
}

func gemmPackedImpl(pw *PackedWeights, b []int8, ldb int, transB bool, bScale float32, bScales []float32, n int, c []float32, ldc int, transOut bool, res []float32, ldres int, relu bool, par func(n, grain int, fn func(from, to int)), serial bool) {
	m, k := pw.M, pw.K
	if m <= 0 || n <= 0 {
		return
	}
	if transOut {
		if ldc < m || len(c) < (n-1)*ldc+m {
			panic("qgemm: output buffer too small or ldc < m for transposed store")
		}
	} else {
		if ldc < n || len(c) < (m-1)*ldc+n {
			panic("qgemm: output buffer too small or ldc < n")
		}
	}
	hasRes := res != nil
	perCol := bScales != nil
	if perCol && !transOut {
		panic("qgemm: per-column bScales requires transOut=true")
	}
	if perCol && len(bScales) < n {
		panic("qgemm: bScales length < n")
	}
	if k <= 0 || (!perCol && bScale == 0) {
		if transOut {
			for j := 0; j < n; j++ {
				row := c[j*ldc : j*ldc+m]
				for i := 0; i < m; i++ {
					v := pw.Bias[i]
					if relu && v < 0 {
						v = 0
					}
					row[i] = v
				}
			}
			return
		}
		for i := 0; i < m; i++ {
			bi := pw.Bias[i]
			row := c[i*ldc : i*ldc+n]
			if hasRes {
				rRow := res[i*ldres : i*ldres+n]
				for j, rv := range rRow {
					v := bi + rv
					if relu && v < 0 {
						v = 0
					}
					row[j] = v
				}
			} else {
				v := bi
				if relu && v < 0 {
					v = 0
				}
				for j := range row {
					row[j] = v
				}
			}
		}
		return
	}

	var rowScales []float32
	if perCol {
		rowScales = pw.Scales
	} else {
		mPad := len(pw.Scales)
		rsBuf, rsIdx := borrowF32(mPad)
		rs := *rsBuf
		for i := 0; i < m; i++ {
			rs[i] = pw.Scales[i] * bScale
		}
		for i := m; i < mPad; i++ {
			rs[i] = 0
		}
		defer putF32(rsBuf, rsIdx)
		rowScales = rs
	}
	rScales := rowScales

	reluFlag := 0
	if relu {
		reluFlag = 1
	}

	kPad := pw.KPad
	k4Total := kPad / 4

	// Fast matrix-vector path for n == 1 (e.g. autoregressive decoding): avoids
	// 12-column panel packing, 11 wasted columns of SDOT work, and worker-pool
	// wakeup latency on small vectors.
	if n == 1 && !hasRes {
		cs := float32(1.0)
		if perCol {
			cs = bScales[0]
		}
		var bVec []int8
		var bBuf *[]int8
		var bIdx int
		if transB && k == kPad && len(b) >= kPad {
			bVec = b[:kPad]
		} else {
			bBuf, bIdx = borrowI8(kPad)
			bVec = *bBuf
			if transB {
				copy(bVec[:k], b[:k])
			} else {
				for p := 0; p < k; p++ {
					bVec[p] = b[p*ldb]
				}
			}
			clear(bVec[k:kPad])
		}
		mTiles := (m + mr - 1) / mr
		runGemv := func(tFrom, tTo int) {
			var tmp [mr]float32
			for t := tFrom; t < tTo; t++ {
				i := t * mr
				pa := &pw.Data[t*mr*kPad]
				h := min(mr, m-i)
				if transOut {
					if h == mr {
						kernI8Gemv(k4Total, pa, &bVec[0], &c[i], &rScales[i], &pw.Bias[i], &cs, reluFlag)
						continue
					}
					kernI8Gemv(k4Total, pa, &bVec[0], &tmp[0], &rScales[i], &pw.Bias[i], &cs, reluFlag)
					copy(c[i:i+h], tmp[:h])
				} else {
					kernI8Gemv(k4Total, pa, &bVec[0], &tmp[0], &rScales[i], &pw.Bias[i], &cs, reluFlag)
					for y := 0; y < h; y++ {
						c[(i+y)*ldc] = tmp[y]
					}
				}
			}
		}
		gemvProcs := 1
		if !serial && m*k >= 1<<21 {
			gemvProcs = runtime.GOMAXPROCS(0)
		}
		if gemvProcs <= 1 || mTiles <= 4 {
			runGemv(0, mTiles)
		} else if par != nil {
			par(mTiles, max(4, mTiles/(4*gemvProcs)), runGemv)
		} else {
			runParallel(gemvProcs, mTiles, max(4, mTiles/(4*gemvProcs)), runGemv)
		}
		if bBuf != nil {
			putI8(bBuf, bIdx)
		}
		return
	}

	procs := 1
	if !serial && m*n*k >= 1<<17 {
		procs = runtime.GOMAXPROCS(0)
	}
	dispatch := func(total, grain int, fn func(from, to int)) {
		if procs <= 1 || total <= grain {
			fn(0, total)
			return
		}
		if par != nil {
			par(total, grain, fn)
			return
		}
		runParallel(procs, total, grain, fn)
	}

	singlePass := kPad <= kc
	panels := (n + nr - 1) / nr

	// Case A: enough column panels to parallelize cleanly across columns in ONE
	// single parallel dispatch. Each worker packs its own L1/L2-resident B tile
	// and runs all M rows against it with zero cross-core synchronization.
	if panels >= 2*procs || procs == 1 {
		// Keep each worker's packedB tile <= 96 KB (L1/L2-resident).
		kTile := min(kPad, kc)
		maxSubPanels := max(1, min(8, (96*1024)/(nr*kTile)))
		// For multiPass, also keep worker-local int32 acc <= 192 KB.
		if !singlePass && m > 0 {
			accLimit := max(1, (192*1024)/(m*nr*4))
			if accLimit < maxSubPanels {
				maxSubPanels = accLimit
			}
		}
		pGrain := max(1, min(maxSubPanels, panels/(4*procs)))
		if procs == 1 {
			pGrain = panels
		}

		dispatch(panels, pGrain, func(pFrom, pTo int) {
			if singlePass {
				maxSub := min(maxSubPanels, pTo-pFrom)
				pbBuf, pbIdx := borrowI8(maxSub * nr * kPad)
				packedB := *pbBuf
				var tmp [mr * nr]float32

				for p0 := pFrom; p0 < pTo; p0 += maxSub {
					sub := min(maxSub, pTo-p0)
					for p := 0; p < sub; p++ {
						j := (p0 + p) * nr
						w := min(nr, n-j)
						dst := packedB[p*nr*kPad : (p+1)*nr*kPad]
						if transB {
							packBTrans(dst, b, ldb, 0, j, k, w)
						} else {
							packB(dst, b, ldb, 0, j, k, w)
						}
					}
					for i := 0; i < m; i += mr {
						pa := &pw.Data[(i/mr)*mr*kPad]
						h := min(mr, m-i)
						for p := 0; p < sub; p++ {
							j := (p0 + p) * nr
							w := min(nr, n-j)
							pb := &packedB[p*nr*kPad]
							if hasRes {
								if h == mr && w == nr {
									kernI8DequantAddReLU(k4Total, pa, pb, &c[i*ldc+j], ldc, &rScales[i], &pw.Bias[i], &res[i*ldres+j], ldres)
									continue
								}
								kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], 0)
								for y := 0; y < h; y++ {
									cRow := c[(i+y)*ldc+j : (i+y)*ldc+j+w]
									rRow := res[(i+y)*ldres+j : (i+y)*ldres+j+w]
									tRow := tmp[y*nr : y*nr+w]
									for x := 0; x < w; x++ {
										v := tRow[x] + rRow[x]
										if v < 0 {
											v = 0
										}
										cRow[x] = v
									}
								}
								continue
							}
							if transOut {
								if perCol {
									if h == mr && w == nr {
										kernI8DequantTransOutPerCol(k4Total, pa, pb, &c[j*ldc+i], ldc, &rScales[i], &pw.Bias[i], &bScales[j], reluFlag)
										continue
									}
									kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &zeroBiasMR[0], 0)
									for x := 0; x < w; x++ {
										cs := bScales[j+x]
										cRow := c[(j+x)*ldc+i : (j+x)*ldc+i+h]
										for y := 0; y < h; y++ {
											v := tmp[y*nr+x]*cs + pw.Bias[i+y]
											if relu && v < 0 {
												v = 0
											}
											cRow[y] = v
										}
									}
									continue
								}
								if h == mr && w == nr {
									kernI8DequantTransOut(k4Total, pa, pb, &c[j*ldc+i], ldc, &rScales[i], &pw.Bias[i], reluFlag)
									continue
								}
								kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], reluFlag)
								for x := 0; x < w; x++ {
									cRow := c[(j+x)*ldc+i : (j+x)*ldc+i+h]
									for y := 0; y < h; y++ {
										cRow[y] = tmp[y*nr+x]
									}
								}
								continue
							}
							if h == mr && w == nr {
								kernI8Dequant(k4Total, pa, pb, &c[i*ldc+j], ldc, &rScales[i], &pw.Bias[i], reluFlag)
								continue
							}
							kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], reluFlag)
							for y := 0; y < h; y++ {
								copy(c[(i+y)*ldc+j:(i+y)*ldc+j+w], tmp[y*nr:y*nr+w])
							}
						}
					}
				}
				putI8(pbBuf, pbIdx)
				return
			}

			// Multi-pc path: per-worker L2-resident int32 acc across pc strips.
			maxSub := min(maxSubPanels, pTo-pFrom)
			pbBuf, pbIdx := borrowI8(maxSub * nr * kc)
			accBuf, accIdx := borrowI32(m * maxSub * nr)
			packedB := *pbBuf
			acc := *accBuf
			var tmp [mr * nr]int32

			for p0 := pFrom; p0 < pTo; p0 += maxSub {
				sub := min(maxSub, pTo-p0)
				j0 := p0 * nr
				subCols := min(sub*nr, n-j0)
				accStride := sub * nr
				clear(acc[:m*accStride])

				for pc := 0; pc < k; pc += kc {
					depth := min(kc, k-pc)
					depthPad := (depth + 3) &^ 3
					d4 := depthPad / 4
					for p := 0; p < sub; p++ {
						j := j0 + p*nr
						w := min(nr, n-j)
						dst := packedB[p*nr*depthPad : (p+1)*nr*depthPad]
						if transB {
							packBTrans(dst, b, ldb, pc, j, depth, w)
						} else {
							packB(dst, b, ldb, pc, j, depth, w)
						}
					}
					for i := 0; i < m; i += mr {
						pa := &pw.Data[(i/mr)*mr*kPad+pc*mr]
						h := min(mr, m-i)
						for p := 0; p < sub; p++ {
							pb := &packedB[p*nr*depthPad]
							if h == mr {
								kernI8(d4, pa, pb, &acc[i*accStride+p*nr], accStride)
								continue
							}
							clear(tmp[:])
							kernI8(d4, pa, pb, &tmp[0], nr)
							for y := 0; y < h; y++ {
								dstRow := acc[(i+y)*accStride+p*nr : (i+y)*accStride+p*nr+nr]
								for x := 0; x < nr; x++ {
									dstRow[x] += tmp[y*nr+x]
								}
							}
						}
					}
				}

				// Dequantize L2-hot acc -> C
				if transOut {
					for x := 0; x < subCols; x++ {
						cRow := c[(j0+x)*ldc : (j0+x)*ldc+m]
						cs := float32(1.0)
						if perCol {
							cs = bScales[j0+x]
						}
						if relu {
							for i := 0; i < m; i++ {
								f := float32(acc[i*accStride+x])*cs*rScales[i] + pw.Bias[i]
								if f < 0 {
									f = 0
								}
								cRow[i] = f
							}
						} else {
							for i := 0; i < m; i++ {
								cRow[i] = float32(acc[i*accStride+x])*cs*rScales[i] + pw.Bias[i]
							}
						}
					}
					continue
				}
				for i := 0; i < m; i++ {
					sc, bi := rScales[i], pw.Bias[i]
					aRow := acc[i*accStride : i*accStride+subCols]
					cRow := c[i*ldc+j0 : i*ldc+j0+subCols]
					if hasRes {
						rRow := res[i*ldres+j0 : i*ldres+j0+subCols]
						for x, v := range aRow {
							f := float32(v)*sc + bi + rRow[x]
							if f < 0 {
								f = 0
							}
							cRow[x] = f
						}
					} else if relu {
						for x, v := range aRow {
							f := float32(v)*sc + bi
							if f < 0 {
								f = 0
							}
							cRow[x] = f
						}
					} else {
						for x, v := range aRow {
							cRow[x] = float32(v)*sc + bi
						}
					}
				}
			}
			putI32(accBuf, accIdx)
			putI8(pbBuf, pbIdx)
		})
		return
	}

	// Case B: small N (e.g. Decoder QLinear n=100, panels=9): pack all of B once
	// (tiny, <= ~200 KB) and parallelize across M row tiles in ONE dispatch.
	pbBuf, pbIdx := borrowI8(panels * nr * kPad)
	packedB := *pbBuf
	for p := 0; p < panels; p++ {
		j := p * nr
		w := min(nr, n-j)
		dst := packedB[p*nr*kPad : (p+1)*nr*kPad]
		if transB {
			packBTrans(dst, b, ldb, 0, j, k, w)
		} else {
			packB(dst, b, ldb, 0, j, k, w)
		}
	}

	mTiles := (m + mr - 1) / mr
	mGrain := max(1, mTiles/(4*procs))
	dispatch(mTiles, mGrain, func(tFrom, tTo int) {
		var tmp [mr * nr]float32
		for t := tFrom; t < tTo; t++ {
			i := t * mr
			pa := &pw.Data[t*mr*kPad]
			h := min(mr, m-i)
			for p := 0; p < panels; p++ {
				j := p * nr
				w := min(nr, n-j)
				pb := &packedB[p*nr*kPad]
				if hasRes {
					if h == mr && w == nr {
						kernI8DequantAddReLU(k4Total, pa, pb, &c[i*ldc+j], ldc, &rScales[i], &pw.Bias[i], &res[i*ldres+j], ldres)
						continue
					}
					kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], 0)
					for y := 0; y < h; y++ {
						cRow := c[(i+y)*ldc+j : (i+y)*ldc+j+w]
						rRow := res[(i+y)*ldres+j : (i+y)*ldres+j+w]
						tRow := tmp[y*nr : y*nr+w]
						for x := 0; x < w; x++ {
							v := tRow[x] + rRow[x]
							if v < 0 {
								v = 0
							}
							cRow[x] = v
						}
					}
					continue
				}
				if transOut {
					if perCol {
						if h == mr && w == nr {
							kernI8DequantTransOutPerCol(k4Total, pa, pb, &c[j*ldc+i], ldc, &rScales[i], &pw.Bias[i], &bScales[j], reluFlag)
							continue
						}
						kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &zeroBiasMR[0], 0)
						for x := 0; x < w; x++ {
							cs := bScales[j+x]
							cRow := c[(j+x)*ldc+i : (j+x)*ldc+i+h]
							for y := 0; y < h; y++ {
								v := tmp[y*nr+x]*cs + pw.Bias[i+y]
								if relu && v < 0 {
									v = 0
								}
								cRow[y] = v
							}
						}
						continue
					}
					if h == mr && w == nr {
						kernI8DequantTransOut(k4Total, pa, pb, &c[j*ldc+i], ldc, &rScales[i], &pw.Bias[i], reluFlag)
						continue
					}
					kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], reluFlag)
					for x := 0; x < w; x++ {
						cRow := c[(j+x)*ldc+i : (j+x)*ldc+i+h]
						for y := 0; y < h; y++ {
							cRow[y] = tmp[y*nr+x]
						}
					}
					continue
				}
				if h == mr && w == nr {
					kernI8Dequant(k4Total, pa, pb, &c[i*ldc+j], ldc, &rScales[i], &pw.Bias[i], reluFlag)
					continue
				}
				kernI8Dequant(k4Total, pa, pb, &tmp[0], nr, &rScales[i], &pw.Bias[i], reluFlag)
				for y := 0; y < h; y++ {
					copy(c[(i+y)*ldc+j:(i+y)*ldc+j+w], tmp[y*nr:y*nr+w])
				}
			}
		}
	})
	putI8(pbBuf, pbIdx)
}

// packA8 packs h (<= mr=8) rows of row-major a (stride lda) starting at row i0
// into a single mr=8 x kPad SDOT panel (4-byte k-groups per row).
func packA8(dst []int8, a []int8, lda, i0, h, k int) {
	kPad := (k + 3) &^ 3
	if h < mr || kPad > k {
		clear(dst[:mr*kPad])
	}
	for r := 0; r < h; r++ {
		src := a[(i0+r)*lda : (i0+r)*lda+k]
		full := k / 4
		for g := 0; g < full; g++ {
			base := g * 4
			o := g*mr*4 + r*4
			dst[o+0] = src[base+0]
			dst[o+1] = src[base+1]
			dst[o+2] = src[base+2]
			dst[o+3] = src[base+3]
		}
		if rem := k - full*4; rem > 0 {
			base := full * 4
			o := full*mr*4 + r*4
			for t := 0; t < rem; t++ {
				dst[o+t] = src[base+t]
			}
		}
	}
}

// PackedBTI8Size returns the int8 buffer length required by PackBTI8Into for
// transB=true B of shape [n, k] (so B^T is [k, n]).
func PackedBTI8Size(n, k int) int {
	if n <= 0 || k <= 0 {
		return 0
	}
	kPad := (k + 3) &^ 3
	panels := (n + nr - 1) / nr
	return panels * nr * kPad
}

// PackBTI8Into packs row-major B[n, k] (stride ldb, representing B^T [k, n])
// into SDOT nr=12 panels inside dst (len >= PackedBTI8Size(n, k)).
func PackBTI8Into(dst []int8, b []int8, ldb, n, k int) {
	if n <= 0 || k <= 0 {
		return
	}
	if len(dst) < PackedBTI8Size(n, k) {
		panic("qgemm: PackBTI8Into dst buffer too small")
	}
	if ldb < k || len(b) < (n-1)*ldb+k {
		panic("qgemm: PackBTI8Into b buffer too small or ldb < k")
	}
	kPad := (k + 3) &^ 3
	panels := (n + nr - 1) / nr
	for p := 0; p < panels; p++ {
		j := p * nr
		w := min(nr, n-j)
		packBTrans(dst[p*nr*kPad:(p+1)*nr*kPad], b, ldb, 0, j, k, w)
	}
}

// GemmDynamicPrepackedB computes C[M, N] = dequant(A[M, K] * B[K, N]) using
// pre-packed SDOT B panels produced by PackBTI8Into. Safe to call concurrently
// on the same read-only packedB with disjoint C slices.
func GemmDynamicPrepackedB(a []int8, lda int, packedB []int8, m, n, k int, rowScales []float32, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	if ldc < n || len(c) < (m-1)*ldc+n {
		panic("qgemm: output buffer too small or ldc < n")
	}
	if k <= 0 {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
		return
	}
	if lda < k || len(a) < (m-1)*lda+k {
		panic("qgemm: GemmDynamicPrepackedB input a too small or lda < k")
	}
	if len(rowScales) < m {
		panic("qgemm: GemmDynamicPrepackedB rowScales length < m")
	}
	if len(packedB) < PackedBTI8Size(n, k) {
		panic("qgemm: GemmDynamicPrepackedB packedB too small")
	}

	kPad := (k + 3) &^ 3
	k4 := kPad / 4
	panels := (n + nr - 1) / nr

	paBuf, paIdx := borrowI8(mr * kPad)
	packedA := *paBuf

	var scTile [mr]float32
	var tmp [mr * nr]float32

	for i := 0; i < m; i += mr {
		h := min(mr, m-i)
		packA8(packedA, a, lda, i, h, k)
		var pScale *float32
		if h == mr {
			pScale = &rowScales[i]
		} else {
			clear(scTile[:])
			copy(scTile[:h], rowScales[i:i+h])
			pScale = &scTile[0]
		}
		for p := 0; p < panels; p++ {
			j := p * nr
			w := min(nr, n-j)
			pb := &packedB[p*nr*kPad]
			if h == mr && w == nr {
				kernI8Dequant(k4, &packedA[0], pb, &c[i*ldc+j], ldc, pScale, &zeroBiasMR[0], 0)
				continue
			}
			kernI8Dequant(k4, &packedA[0], pb, &tmp[0], nr, pScale, &zeroBiasMR[0], 0)
			for y := 0; y < h; y++ {
				copy(c[(i+y)*ldc+j:(i+y)*ldc+j+w], tmp[y*nr:y*nr+w])
			}
		}
	}

	putI8(paBuf, paIdx)
}

// GemmDynamicSingle computes C[M, N] = dequant(A[M, K] * B[K, N]) on the calling
// goroutine using L1-resident ARM64 SDOT microkernels, where A is row-major
// [M, K] int8 (stride lda) with per-row dequant scales rowScales[M], and B is
// row-major [K, N] (transB=false) or [N, K] (transB=true) int8 (stride ldb).
// Designed for outer-parallel callers such as multi-head attention.
func GemmDynamicSingle(a []int8, lda int, b []int8, ldb int, transB bool, m, n, k int, rowScales []float32, c []float32, ldc int) {
	if m <= 0 || n <= 0 {
		return
	}
	if ldc < n || len(c) < (m-1)*ldc+n {
		panic("qgemm: output buffer too small or ldc < n")
	}
	if k <= 0 {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
		return
	}

	kPad := (k + 3) &^ 3
	k4 := kPad / 4
	panels := (n + nr - 1) / nr

	pbBuf, pbIdx := borrowI8(panels * nr * kPad)
	packedB := *pbBuf
	for p := 0; p < panels; p++ {
		j := p * nr
		w := min(nr, n-j)
		dst := packedB[p*nr*kPad : (p+1)*nr*kPad]
		if transB {
			packBTrans(dst, b, ldb, 0, j, k, w)
		} else {
			packB(dst, b, ldb, 0, j, k, w)
		}
	}

	paBuf, paIdx := borrowI8(mr * kPad)
	packedA := *paBuf

	var zeroBias [mr]float32
	var scTile [mr]float32
	var tmp [mr * nr]float32

	for i := 0; i < m; i += mr {
		h := min(mr, m-i)
		packA8(packedA, a, lda, i, h, k)
		var pScale *float32
		if h == mr {
			pScale = &rowScales[i]
		} else {
			clear(scTile[:])
			copy(scTile[:h], rowScales[i:i+h])
			pScale = &scTile[0]
		}
		for p := 0; p < panels; p++ {
			j := p * nr
			w := min(nr, n-j)
			pb := &packedB[p*nr*kPad]
			if h == mr && w == nr {
				kernI8Dequant(k4, &packedA[0], pb, &c[i*ldc+j], ldc, pScale, &zeroBias[0], 0)
				continue
			}
			kernI8Dequant(k4, &packedA[0], pb, &tmp[0], nr, pScale, &zeroBias[0], 0)
			for y := 0; y < h; y++ {
				copy(c[(i+y)*ldc+j:(i+y)*ldc+j+w], tmp[y*nr:y*nr+w])
			}
		}
	}

	putI8(paBuf, paIdx)
	putI8(pbBuf, pbIdx)
}
