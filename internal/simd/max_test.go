package simd

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func checkMaxRows(t *testing.T, x []float32, rows int) {
	t.Helper()
	out := make([]float32, rows+2)
	for i := range out {
		out[i] = -77
	}
	MaxRows(out[1:rows+1], x)
	if out[0] != -77 || out[rows+1] != -77 {
		t.Fatalf("%d rows of %d: wrote outside of the result", rows, len(x)/rows)
	}
	for i, got := range out[1 : rows+1] {
		n := len(x) / rows
		want := math.Inf(-1)
		for _, v := range x[i*n : (i+1)*n] {
			want = math.Max(want, float64(v)) // NaN if one of them is
			if v != v {
				want = math.NaN()
				break
			}
		}
		if float64(got) != want && !(got != got && want != want) {
			t.Fatalf("row %d of %d, with %d elements: got %v, want %v", i, rows, n, got, want)
		}
	}
}

func TestMaxRows(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 1; n < 150; n++ {
		for _, rows := range []int{1, 2, 5} {
			x := make([]float32, rows*n)
			// the largest one is in each of the positions, also when all of them are negative
			for at := 0; at < n; at++ {
				for i := range x {
					x[i] = -1 - r.Float32()
				}
				x[(rows-1)*n+at] = -0.5
				checkMaxRows(t, x, rows)
				for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN(), math.Copysign(math.NaN(), -1)} {
					x[(rows-1)*n+at] = float32(v)
					checkMaxRows(t, x, rows)
				}
			}
			for i := range x {
				x[i] = float32(math.Inf(-1))
			}
			checkMaxRows(t, x, rows)
		}
	}
}

// Rows that are too long for one call of the loop.
func TestMaxRowsLong(t *testing.T) {
	for _, n := range []int{maxPerCall - 1, maxPerCall, maxPerCall + 1, maxPerCall + 8, 2*maxPerCall + 3} {
		x := make([]float32, 2*n)
		for _, at := range []int{0, maxPerCall - 2, n - 9, n - 1, n, 2*n - 1} {
			for _, v := range []float32{1, float32(math.NaN())} {
				x[at] = v
				checkMaxRows(t, x, 2)
				x[at] = 0
			}
		}
	}
	// and many short ones
	x := make([]float32, 3*maxPerCall)
	for i := range x {
		x[i] = float32(i % 1001)
	}
	checkMaxRows(t, x, 3*maxPerCall/12)
}

func TestMaxRowsPanics(t *testing.T) {
	MaxRows(nil, nil)
	for _, lengths := range [][2]int{{1, 0}, {2, 3}, {3, 2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%v: no panic", lengths)
				}
			}()
			MaxRows(make([]float32, lengths[0]), make([]float32, lengths[1]))
		}()
	}
}

func FuzzMaxRows(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0, 0, 0, 0x80, 0xbf, 0, 0, 0xc0, 0x7f, 0, 0, 0x80, 0x7f, 0, 0, 0x80, 0xff}, byte(1))
	f.Fuzz(func(t *testing.T, data []byte, rows byte) {
		x := floatsFromBytes(data, 1024)
		if rows == 0 || len(x) < int(rows) {
			return
		}
		checkMaxRows(t, x[:len(x)/int(rows)*int(rows)], int(rows))
	})
}

func BenchmarkMaxRows(b *testing.B) {
	for _, size := range [][2]int{{64, 9}, {64, 49}, {64, 256}, {512, 2048}} {
		rows, n := size[0], size[1]
		x, out := make([]float32, rows*n), make([]float32, rows)
		for i := range x {
			x[i] = rand.Float32()
		}
		b.Run(fmt.Sprintf("%dx%d", rows, n), func(b *testing.B) {
			b.SetBytes(int64(4 * len(x)))
			for i := 0; i < b.N; i++ {
				MaxRows(out, x)
			}
		})
	}
}
