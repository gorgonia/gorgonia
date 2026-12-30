package simd

import (
	"math"
	"math/rand"
	"testing"
)

func TestDWConvBHWCPixel(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	for _, c := range []int{1, 2, 3, 4, 5, 7, 15, 16, 17, 20, 31, 32, 37, 96, 115} {
		for _, kRows := range []int{0, 1, 3, 7} {
			for _, kCols := range []int{0, 1, 4, 7} {
				for _, withBias := range []bool{false, true} {
					inW := kCols + 3
					kw := kCols + 2
					inRowStride := inW * c
					wRowStride := kw * c
					inBuf := make([]float32, max(1, kRows)*inRowStride)
					for i := range inBuf {
						inBuf[i] = rng.Float32()*2 - 1
					}
					wBuf := make([]float32, max(1, kRows)*wRowStride)
					for i := range wBuf {
						wBuf[i] = rng.Float32()*2 - 1
					}
					var bias []float32
					if withBias {
						bias = make([]float32, c)
						for i := range bias {
							bias[i] = rng.Float32()*2 - 1
						}
					}

					dst := make([]float32, c+5)
					for i := range dst {
						dst[i] = -777
					}
					DWConvBHWCPixel(dst[:c], inBuf, wBuf, bias, c, kRows, kCols, inRowStride, wRowStride)

					for ch := 0; ch < c; ch++ {
						var want float64
						if withBias {
							want = float64(bias[ch])
						}
						for ky := 0; ky < kRows; ky++ {
							for kx := 0; kx < kCols; kx++ {
								want += float64(inBuf[ky*inRowStride+kx*c+ch]) * float64(wBuf[ky*wRowStride+kx*c+ch])
							}
						}
						if math.Abs(float64(dst[ch])-want) > 1e-4 {
							t.Fatalf("c=%d k=%dx%d bias=%v ch=%d: want %g got %g", c, kRows, kCols, withBias, ch, want, dst[ch])
						}
					}
					for i := c; i < len(dst); i++ {
						if dst[i] != -777 {
							t.Fatalf("c=%d: overwrote canary at %d: %g", c, i, dst[i])
						}
					}
				}
			}
		}
	}
}

func FuzzDWConvBHWCPixel(f *testing.F) {
	f.Add(16, 3, 3, true, int64(1))
	f.Add(37, 7, 7, false, int64(2))
	f.Fuzz(func(t *testing.T, c, kRows, kCols int, withBias bool, seed int64) {
		if c < 0 {
			c = -c
		}
		if kRows < 0 {
			kRows = -kRows
		}
		if kCols < 0 {
			kCols = -kCols
		}
		c = 1 + c%128
		kRows = 1 + kRows%7
		kCols = 1 + kCols%7
		rng := rand.New(rand.NewSource(seed))
		inRowStride := (kCols + 2) * c
		wRowStride := (kCols + 1) * c
		inBuf := make([]float32, kRows*inRowStride)
		wBuf := make([]float32, kRows*wRowStride)
		for i := range inBuf {
			inBuf[i] = rng.Float32()*2 - 1
		}
		for i := range wBuf {
			wBuf[i] = rng.Float32()*2 - 1
		}
		var bias []float32
		if withBias {
			bias = make([]float32, c)
			for i := range bias {
				bias[i] = rng.Float32()*2 - 1
			}
		}
		dst := make([]float32, c)
		DWConvBHWCPixel(dst, inBuf, wBuf, bias, c, kRows, kCols, inRowStride, wRowStride)
		for ch := 0; ch < c; ch++ {
			var want float64
			if withBias {
				want = float64(bias[ch])
			}
			for ky := 0; ky < kRows; ky++ {
				for kx := 0; kx < kCols; kx++ {
					want += float64(inBuf[ky*inRowStride+kx*c+ch]) * float64(wBuf[ky*wRowStride+kx*c+ch])
				}
			}
			if math.Abs(float64(dst[ch])-want) > 1e-4 {
				t.Fatalf("c=%d k=%dx%d ch=%d: want %g got %g", c, kRows, kCols, ch, want, dst[ch])
			}
		}
	})
}

func TestDWConvBHWC4Pixels(t *testing.T) {
	rng := rand.New(rand.NewSource(109))
	for _, c := range []int{1, 5, 16, 20, 32, 48, 96} {
		for _, kRows := range []int{0, 1, 3, 7} {
			for _, kCols := range []int{0, 1, 3, 7} {
				for _, withBias := range []bool{false, true} {
					inW := kCols + 5
					kw := kCols + 1
					inRowStride := inW * c
					wRowStride := kw * c
					inBuf := make([]float32, max(1, kRows)*inRowStride)
					for i := range inBuf {
						inBuf[i] = rng.Float32()*2 - 1
					}
					wBuf := make([]float32, max(1, kRows)*wRowStride)
					for i := range wBuf {
						wBuf[i] = rng.Float32()*2 - 1
					}
					var bias []float32
					if withBias {
						bias = make([]float32, c)
						for i := range bias {
							bias[i] = rng.Float32()*2 - 1
						}
					}

					dst := make([]float32, 4*c+5)
					for i := range dst {
						dst[i] = -777
					}
					DWConvBHWC4Pixels(dst[:4*c], inBuf, wBuf, bias, c, kRows, kCols, inRowStride, wRowStride)

					for p := 0; p < 4; p++ {
						for ch := 0; ch < c; ch++ {
							var want float64
							if withBias {
								want = float64(bias[ch])
							}
							for ky := 0; ky < kRows; ky++ {
								for kx := 0; kx < kCols; kx++ {
									want += float64(inBuf[ky*inRowStride+(kx+p)*c+ch]) * float64(wBuf[ky*wRowStride+kx*c+ch])
								}
							}
							got := dst[p*c+ch]
							if math.Abs(float64(got)-want) > 1e-4 {
								t.Fatalf("c=%d k=%dx%d bias=%v p=%d ch=%d: want %g got %g", c, kRows, kCols, withBias, p, ch, want, got)
							}
						}
					}
					for i := 4 * c; i < len(dst); i++ {
						if dst[i] != -777 {
							t.Fatalf("c=%d: overwrote canary at %d: %g", c, i, dst[i])
						}
					}
				}
			}
		}
	}
}

func FuzzDWConvBHWC4Pixels(f *testing.F) {
	f.Add(16, 7, 7, true, int64(1))
	f.Add(48, 3, 5, false, int64(2))
	f.Add(23, 3, 3, true, int64(3))
	f.Fuzz(func(t *testing.T, c, kRows, kCols int, withBias bool, seed int64) {
		if c < 0 {
			c = -c
		}
		if kRows < 0 {
			kRows = -kRows
		}
		if kCols < 0 {
			kCols = -kCols
		}
		c = 1 + c%96
		kRows = 1 + kRows%7
		kCols = 1 + kCols%7
		rng := rand.New(rand.NewSource(seed))
		inRowStride := (kCols + 4) * c
		wRowStride := (kCols + 1) * c
		inBuf := make([]float32, kRows*inRowStride)
		wBuf := make([]float32, kRows*wRowStride)
		for i := range inBuf {
			inBuf[i] = rng.Float32()*2 - 1
		}
		for i := range wBuf {
			wBuf[i] = rng.Float32()*2 - 1
		}
		var bias []float32
		if withBias {
			bias = make([]float32, c)
			for i := range bias {
				bias[i] = rng.Float32()*2 - 1
			}
		}
		dst := make([]float32, 4*c)
		DWConvBHWC4Pixels(dst, inBuf, wBuf, bias, c, kRows, kCols, inRowStride, wRowStride)
		for p := 0; p < 4; p++ {
			for ch := 0; ch < c; ch++ {
				var want float64
				if withBias {
					want = float64(bias[ch])
				}
				for ky := 0; ky < kRows; ky++ {
					for kx := 0; kx < kCols; kx++ {
						want += float64(inBuf[ky*inRowStride+(kx+p)*c+ch]) * float64(wBuf[ky*wRowStride+kx*c+ch])
					}
				}
				if math.Abs(float64(dst[p*c+ch])-want) > 1e-4 {
					t.Fatalf("c=%d k=%dx%d p=%d ch=%d: want %g got %g", c, kRows, kCols, p, ch, want, dst[p*c+ch])
				}
			}
		}
	})
}
