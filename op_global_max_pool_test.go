package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// randomImages returns normally distributed numbers, some of which are infinite or NaN.
func randomImages(r *rand.Rand, dt tensor.Dtype, special bool, shape ...int) *tensor.Dense {
	x := tensor.New(tensor.Of(dt), tensor.WithShape(shape...))
	for i, n := 0, x.DataSize(); i < n; i++ {
		v := r.NormFloat64()
		if special {
			switch r.Intn(300) {
			case 0:
				v = math.NaN()
			case 1:
				v = math.Inf(1)
			case 2, 3, 4:
				v = math.Inf(-1)
			}
		}
		if dt == Float32 {
			x.Float32s()[i] = float32(v)
		} else {
			x.Float64s()[i] = v
		}
	}
	return x
}

// largestOfEach prints the largest element of each image, or NaN.
func largestOfEach[T float](x []T, shape tensor.Shape) string {
	out := make([]T, shape[0]*shape[1])
	size := shape[2] * shape[3]
	for i := range out {
		out[i] = x[i*size]
		for _, v := range x[i*size : (i+1)*size] {
			if v > out[i] || v != v {
				out[i] = v
			}
			if v != v {
				break
			}
		}
	}
	return fmt.Sprint(out)
}

func TestGlobalMaxPool2D(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		for _, shape := range []tensor.Shape{
			{1, 1, 1, 1}, {2, 3, 1, 1}, {2, 3, 1, 5}, {2, 3, 4, 5}, {1, 70, 7, 9}, {0, 3, 4, 5}, {3, 0, 4, 5},
			{2, 50, 40, 40}, {1, 2, 400, 600}, {1, 900, 30, 20}, // more than one goroutine
		} {
			t.Run(fmt.Sprintf("%v%v", dt, shape), func(t *testing.T) {
				x := randomImages(r, dt, true, shape...)
				var want string
				if dt == Float32 {
					want = largestOfEach(x.Float32s(), shape)
				} else {
					want = largestOfEach(x.Float64s(), shape)
				}

				g := NewGraph()
				out, err := GlobalMaxPool2D(NodeFromAny(g, x, WithName("x")))
				require.NoError(t, err)
				m := NewTapeMachine(g)
				defer m.Close()
				require.NoError(t, m.RunAll())
				require.Equal(t, tensor.Shape{shape[0], shape[1], 1, 1}, out.Value().Shape())
				require.Equal(t, want, fmt.Sprint(out.Value().Data()))
			})
		}

		t.Run(fmt.Sprintf("%v transposed", dt), func(t *testing.T) {
			x := randomImages(r, dt, true, 2, 4, 5, 3)
			require.NoError(t, x.T(0, 3, 1, 2)) // its elements are not in the order of its shape
			got, err := globalMaxPoolOp{}.Do(x)
			require.NoError(t, err)
			want, err := globalMaxPoolOp{}.Do(x.Materialize().(*tensor.Dense))
			require.NoError(t, err)
			require.Equal(t, tensor.Shape{2, 3, 1, 1}, got.Shape())
			require.Equal(t, fmt.Sprint(want.Data()), fmt.Sprint(got.Data()))
		})
	}

	g := NewGraph()
	for _, shape := range []tensor.Shape{{2, 3, 0, 5}, {2, 3, 4, 0}, {3, 4, 5}, {1, 2, 3, 4, 5}} {
		_, err := GlobalMaxPool2D(NewTensor(g, Float32, len(shape), WithShape(shape...)))
		require.Error(t, err, "%v", shape)
	}
}

// The result is the same each time if the machine uses its memory again.
func TestGlobalMaxPool2D_memoryReuse(t *testing.T) {
	g := NewGraph()
	x := NewTensor(g, Float32, 4, WithShape(2, 3, 8, 8), WithName("x"))
	pooled := Must(GlobalMaxPool2D(Must(Rectify(x))))
	out := Must(Add(pooled, pooled))
	m := NewTapeMachine(g, WithMemoryReuse(out))
	defer m.Close()
	r := rand.New(rand.NewSource(2))
	for i := 0; i < 3; i++ {
		v := randomImages(r, Float32, false, 2, 3, 8, 8)
		want, err := globalMaxPoolOp{}.Do(v)
		require.NoError(t, err)
		require.NoError(t, Let(x, v))
		require.NoError(t, m.RunAll())
		for j, w := range want.Data().([]float32) {
			require.Equal(t, 2*max(w, 0), out.Value().Data().([]float32)[j])
		}
		m.Reset()
	}
}

func BenchmarkGlobalMaxPool2D(b *testing.B) {
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		b.Run(dt.String(), func(b *testing.B) {
			x := randomImages(rand.New(rand.NewSource(1)), dt, false, 1, 64, 64, 64)
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := (globalMaxPoolOp{}).Do(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
