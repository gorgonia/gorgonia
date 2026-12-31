package simd

import (
	"math"
	"math/rand"
	"syscall"
	"testing"
	"unsafe"
)

// guarded returns a slice of n random floats, next to memory that can't be accessed. That is after the slice if atEnd is true, and
// otherwise before it. Reading or writing it crashes the test.
func guarded(t *testing.T, r *rand.Rand, n int, atEnd bool) []float32 {
	page := syscall.Getpagesize()
	size := (n*4 + page - 1) / page * page
	mem, err := syscall.Mmap(-1, 0, size+2*page, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(func() { syscall.Munmap(mem) })
	for _, guard := range [][]byte{mem[:page], mem[page+size:]} {
		if err := syscall.Mprotect(guard, syscall.PROT_NONE); err != nil {
			t.Skip(err)
		}
	}
	start := page
	if atEnd {
		start += size - n*4
	}
	s := unsafe.Slice((*float32)(unsafe.Pointer(&mem[start])), n)
	for i := range s {
		s[i] = float32(r.NormFloat64())
	}
	return s
}

// The loops only access the elements of their slices, and have the same results as simple loops for random sizes.
func TestBounds(t *testing.T) {
	for _, atEnd := range []bool{false, true} {
		r := rand.New(rand.NewSource(1))
		slice := func(n int) []float32 { return guarded(t, r, n, atEnd) }
		check := func(name string, got float32, want, tolerance float64) {
			t.Helper()
			if !(math.Abs(float64(got)-want) <= tolerance) {
				t.Fatalf("%s: got %v, want %v", name, got, want)
			}
		}
		for n := 1; n < 70; n++ {
			x, y, g, out := slice(n), slice(n), slice(n), slice(n)
			testBinary(t, r, slice, n)
			GELU(out, x)
			for i, v := range x {
				check("GELU", out[i], float64(v)*math.Erfc(-float64(v)/math.Sqrt2)/2, 1e-6)
			}
			GELUDiff(out, x, g)
			for i, v := range x {
				v := float64(v)
				check("GELUDiff", out[i], float64(g[i])*(math.Erfc(-v/math.Sqrt2)/2+v*math.Exp(-v*v/2)/math.Sqrt(2*math.Pi)), 3e-6)
			}
			SiLU(out, x)
			for i, v := range x {
				check("SiLU", out[i], float64(v)/(1+math.Exp(-float64(v))), 1e-6)
			}
			SiLUDiff(out, x, g)
			for i, v := range x {
				s := 1 / (1 + math.Exp(-float64(v)))
				check("SiLUDiff", out[i], float64(g[i])*s*(1+float64(v)*(1-s)), 3e-6)
			}
			ReLU(out, x)
			for i, v := range x {
				check("ReLU", out[i], math.Max(float64(v), 0), 0)
			}
			AddReLU(out, x, y)
			for i, v := range x {
				check("AddReLU", out[i], math.Max(float64(v+y[i]), 0), 0)
			}
			rows := 1 + r.Intn(4)
			many, largest := slice(rows*n), slice(rows)
			MaxRows(largest, many)
			for i, v := range largest {
				want := math.Inf(-1)
				for _, v := range many[i*n : (i+1)*n] {
					want = math.Max(want, float64(v))
				}
				check("MaxRows", v, want, 0)
			}

			kh, kw := 1+r.Intn(8), 1+r.Intn(8)
			stride := n + kw + r.Intn(5)
			in, w := slice((kh-1)*stride+n+kw-1), slice(kh*kw)
			Correlate(out, in, stride, w, kh, kw, 0.5)
			for i, v := range out {
				want := 0.5
				for k, a := range w {
					want += float64(a) * float64(in[k/kw*stride+k%kw+i])
				}
				check("Correlate", v, want, 2e-5)
			}

			h, m := 1+r.Intn(4), 4*(1+n/4)
			strideA, strideB := m+7+r.Intn(3), m+r.Intn(3)
			a, b := slice((h-1)*strideA+m+7), slice((h-1)*strideB+m)
			for i, v := range Dots8(h, m, a, strideA, b, strideB) {
				var want float64
				for k := 0; k < h*m; k++ {
					want += float64(a[k/m*strideA+k%m+i]) * float64(b[k/m*strideB+k%m])
				}
				check("Dots8", v, want, 1e-4)
			}

			for _, pixels := range []int{1, 4} {
				inStride, wStride := (kw+pixels-1)*n+r.Intn(5), kw*n+r.Intn(5)
				in, w := slice((kh-1)*inStride+(kw+pixels-1)*n), slice((kh-1)*wStride+kw*n)
				var bias []float32
				if n%2 == 0 {
					bias = slice(n)
				}
				out := slice(pixels * n)
				if pixels == 1 {
					DWConvBHWCPixel(out, in, w, bias, n, kh, kw, inStride, wStride)
				} else {
					DWConvBHWC4Pixels(out, in, w, bias, n, kh, kw, inStride, wStride)
				}
				for i, v := range out {
					var want float64
					if bias != nil {
						want = float64(bias[i%n])
					}
					for k := 0; k < kh*kw; k++ {
						want += float64(in[k/kw*inStride+k%kw*n+i]) * float64(w[k/kw*wStride+k%kw*n+i%n])
					}
					check("depthwise convolution", v, want, 2e-5)
				}
			}
		}
	}
}
