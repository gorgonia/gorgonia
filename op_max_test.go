package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// maxOp has the same results as the reduction of the tensor package.
func TestMaxAlong(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	fill := func(x *tensor.Dense) {
		for i, n := 0, x.DataSize(); i < n; i++ {
			v := r.NormFloat64()
			if r.Intn(200) == 0 {
				v = math.NaN()
			}
			if x.Dtype() == tensor.Float32 {
				x.Float32s()[i] = float32(v)
			} else {
				x.Float64s()[i] = v
			}
		}
	}
	check := func(t *testing.T, x *tensor.Dense, along ...int) {
		t.Helper()
		want, err := x.Max(along...)
		require.NoError(t, err)
		got, err := maxProcs(0).maxAlong(x, along...)
		require.NoError(t, err)
		require.Equal(t, want.Shape(), got.Shape())
		require.Equal(t, want.Dtype(), got.Dtype())
		require.Equal(t, want.IsScalar(), got.IsScalar())
		require.Equal(t, fmt.Sprint(want.Data()), fmt.Sprint(got.Data()))
	}
	for _, dt := range []tensor.Dtype{tensor.Float32, tensor.Float64} {
		for _, c := range []struct {
			shape tensor.Shape
			along [][]int
		}{
			{tensor.Shape{1}, [][]int{{0}, {}}},
			{tensor.Shape{37}, [][]int{{0}, {}}},
			{tensor.Shape{1, 1}, [][]int{{0}, {1}, {0, 1}}},
			{tensor.Shape{7, 1}, [][]int{{0}, {1}, {0, 1}}},
			{tensor.Shape{1, 70}, [][]int{{0}, {1}, {1, 0}}},
			{tensor.Shape{5, 3}, [][]int{{0}, {1}, {0, 1}, {}}},
			{tensor.Shape{3, 4, 9, 11}, [][]int{{3}, {2, 3}, {3, 2}, {3, 1, 2}, {0, 1, 2, 3}, {}, {1}, {1, 2}, {0, 3}}},
			{tensor.Shape{8, 40, 32, 48}, [][]int{{3}, {2, 3}, {1, 2, 3}, {0, 1, 2, 3}, {0}}}, // more than one goroutine
		} {
			for _, along := range c.along {
				t.Run(fmt.Sprintf("%v%v%v", dt, c.shape, along), func(t *testing.T) {
					x := tensor.New(tensor.Of(dt), tensor.WithShape(c.shape...))
					fill(x)
					check(t, x, along...)
				})
			}
		}

		t.Run(fmt.Sprintf("%v memory", dt), func(t *testing.T) {
			x := tensor.New(tensor.Of(dt), tensor.WithShape(6, 30))
			fill(x)
			view, err := x.Slice(nil, tensor.S(3, 20))
			require.NoError(t, err)
			check(t, view.(*tensor.Dense), 1)
			rows, err := x.Slice(tensor.S(1, 4))
			require.NoError(t, err)
			check(t, rows.(*tensor.Dense), 1)

			transposed := x.Clone().(*tensor.Dense)
			require.NoError(t, transposed.T())
			check(t, transposed, 1)

			columns := tensor.New(tensor.Of(dt), tensor.WithShape(6, 30), tensor.AsFortran(nil))
			fill(columns)
			check(t, columns, 1)
		})
	}

	masked := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 9, 4, 9, 6}, []bool{false, false, true, false, true, false}))
	check(t, masked, 1)
	check(t, tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]int{1, 5, 2, 6, 4, 3})), 1)
	check(t, tensor.New(tensor.WithShape(0, 3), tensor.Of(tensor.Float32)), 1)

	// the errors are the same too
	x := tensor.New(tensor.WithShape(2, 0), tensor.Of(tensor.Float32))
	for _, c := range []struct {
		x     *tensor.Dense
		along []int
	}{{x, []int{1}}, {masked, []int{1, 1}}, {masked, []int{2}}} {
		_, want := c.x.Max(c.along...)
		_, err := maxProcs(0).maxAlong(c.x, c.along...)
		require.Error(t, want)
		require.EqualError(t, err, want.Error())
	}
}

// gpuEngine has memory that Go can't access. It really can, so that a test which does it anyway fails, but doesn't crash.
type gpuEngine struct{ tensor.StdEng }

type gpuMemory []float32

func (m gpuMemory) Uintptr() uintptr { return uintptr(unsafe.Pointer(&m[0])) }
func (m gpuMemory) MemSize() uintptr { return uintptr(4 * len(m)) }

func (gpuEngine) AllocAccessible() bool                   { return false }
func (gpuEngine) Alloc(size int64) (tensor.Memory, error) { return make(gpuMemory, (size+3)/4), nil }

func TestMaxInaccessibleMemory(t *testing.T) {
	x := tensor.New(tensor.WithEngine(gpuEngine{}), tensor.WithShape(4, 8), tensor.Of(tensor.Float32))
	setEngine(x, StandardEngine{}) // like the machines do
	require.False(t, x.IsNativelyAccessible())
	_, err := newMaxOp(axes{1}, 2).Do(x)
	require.Error(t, err)
}

// The value and the gradient of a maximum in a graph.
func TestMaxGlobalPool(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.Float32, tensor.Float64} {
		g := NewGraph()
		backing := tensor.Range(dt, 0, 2*3*4*5)
		x := NewTensor(g, dt, 4, WithShape(2, 3, 4, 5), WithValue(tensor.New(tensor.WithShape(2, 3, 4, 5), tensor.WithBacking(backing))))
		y := Must(Max(x, 2, 3))
		cost := Must(Sum(y))
		_, err := Grad(cost, x)
		require.NoError(t, err)
		m := NewTapeMachine(g, BindDualValues(x))
		defer m.Close()
		require.NoError(t, m.RunAll())
		require.Equal(t, tensor.Shape{2, 3}, y.Value().Shape())
		require.Equal(t, "[19 39 59 79 99 119]", fmt.Sprint(y.Value().Data()))
		grad, err := x.Grad()
		require.NoError(t, err)
		for i := 0; i < 2*3*4*5; i++ {
			want := "0"
			if i%20 == 19 {
				want = "1"
			}
			at, err := grad.(*tensor.Dense).At(i/60, i/20%3, i/5%4, i%5)
			require.NoError(t, err)
			require.Equal(t, want, fmt.Sprint(at), "element %d", i)
		}
	}
}

func BenchmarkMax(b *testing.B) {
	for _, c := range []struct {
		shape tensor.Shape
		along axes
	}{
		{tensor.Shape{1, 64, 16, 16}, axes{2, 3}},
		{tensor.Shape{8, 64, 32, 64}, axes{2, 3}},
		{tensor.Shape{512, 2048}, axes{1}},
	} {
		b.Run(fmt.Sprintf("%v%v", c.shape, c.along), func(b *testing.B) {
			x := tensor.New(tensor.WithShape(c.shape...), tensor.WithBacking(tensor.Random(tensor.Float32, c.shape.TotalSize())))
			op := newMaxOp(c.along, c.shape.Dims())
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := op.Do(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
