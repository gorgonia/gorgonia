//go:build darwin && metal

package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func newMetalMachine(t testing.TB, opts ...VMOpt) *EagerMachine {
	m, err := NewMetalMachine(opts...)
	if err != nil {
		t.Skip(err)
	}
	return m
}

func randomF32(seed int64, shape ...int) *tensor.Dense {
	r := rand.New(rand.NewSource(seed))
	a := make([]float32, tensor.Shape(shape).TotalSize())
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(a))
}

func requireNear(t *testing.T, want, got Value, name string) {
	t.Helper()
	require.True(t, want.Shape().Eq(got.Shape()), "%s: expected shape %v, got %v", name, want.Shape(), got.Shape())
	if w, ok := want.Data().(float32); ok {
		require.InDelta(t, w, got.Data(), 1e-5*(1+math.Abs(float64(w))), name)
		return
	}
	w, g := want.Data().([]float32), got.Data().([]float32)
	require.Len(t, g, len(w), name)
	var diff, norm float64
	for i := range w {
		diff += math.Pow(float64(w[i]-g[i]), 2)
		norm += math.Pow(float64(w[i]), 2)
	}
	if e := math.Sqrt(diff / (norm + 1e-30)); !(e < 3e-6) {
		t.Fatalf("%s: relative error of %v", name, e)
	}
}

// Every op has the same result and gradients as on the CPU, and only the expected ones fall back to it.
func TestMetal_ops(t *testing.T) {
	conv := func(pad, stride, dilation []int, groups int) func(Nodes) (*Node, error) {
		return func(in Nodes) (*Node, error) {
			var bias *Node
			if len(in) == 3 {
				bias = in[2]
			}
			return GroupedConv2d(in[0], in[1], bias, pad, stride, dilation, groups)
		}
	}
	for _, c := range []struct {
		name   string
		shapes [][]int
		fn     func(Nodes) (*Node, error)
	}{
		{"conv", [][]int{{2, 6, 9, 11}, {8, 6, 3, 2}, {8}}, conv([]int{1, 2}, []int{2, 1}, []int{1, 2}, 1)},
		{"conv without bias", [][]int{{2, 3, 7, 7}, {4, 3, 3, 3}}, conv(nil, nil, nil, 1)},
		{"conv, groups", [][]int{{3, 6, 9, 10}, {4, 3, 3, 3}, {4}}, conv([]int{1, 1}, []int{2, 2}, nil, 2)},
		{"conv, depthwise", [][]int{{2, 33, 14, 14}, {33, 1, 7, 7}, {33}}, conv([]int{3, 3}, nil, nil, 33)},
		{"conv, depthwise with multiplier", [][]int{{2, 5, 9, 8}, {10, 1, 3, 3}, {10}}, conv([]int{1, 1}, nil, nil, 5)},
		{"conv, depthwise, many rows", [][]int{{9, 4, 40, 5}, {4, 1, 3, 3}, {4}}, conv([]int{1, 1}, []int{2, 1}, nil, 4)},
		{"conv, patches", [][]int{{2, 5, 8, 12}, {7, 5, 4, 2}, {7}}, conv(nil, []int{4, 2}, nil, 1)},
		{"conv, patches with pixels left over", [][]int{{2, 5, 11, 13}, {7, 5, 4, 2}}, conv(nil, []int{4, 2}, nil, 1)},
		{"layer norm", [][]int{{3, 5, 7, 70}, {70}, {70}}, func(in Nodes) (*Node, error) { return LayerNorm(in[0], in[1], in[2], 1e-6) }},
		{"layer norm, many rows", [][]int{{5000, 3}, {3}, {3}}, func(in Nodes) (*Node, error) { return LayerNorm(in[0], in[1], in[2], 1e-6) }},
		{"linear", [][]int{{6, 7, 33}, {20, 33}, {20}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], in[2]) }},
		{"linear without bias", [][]int{{6, 7}, {5, 7}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], nil) }},
		{"gelu", [][]int{{50, 40}}, func(in Nodes) (*Node, error) { return GELU(in[0]) }},
		{"transpose", [][]int{{3, 4, 5, 6}}, func(in Nodes) (*Node, error) { return Transpose(in[0], 3, 1, 0, 2) }},
		{"add, sub, mul, div", [][]int{{5, 6}, {5, 6}}, func(in Nodes) (*Node, error) {
			return HadamardDiv(Must(Sub(Must(Add(in[0], in[1])), Must(HadamardProd(in[0], in[1])))), NewConstant(float32(3)))
		}},
		{"broadcast", [][]int{{4, 5, 6}, {1, 1, 6}}, func(in Nodes) (*Node, error) {
			return BroadcastHadamardProd(in[0], in[1], nil, []byte{0, 1})
		}},
		{"mean", [][]int{{4, 9, 8, 5}}, func(in Nodes) (*Node, error) { return Mean(in[0], 1, 2) }},
		{"sum, first axis", [][]int{{400, 5}}, func(in Nodes) (*Node, error) { return Sum(in[0], 0) }},
		{"sum, last axis", [][]int{{7, 50}}, func(in Nodes) (*Node, error) { return Sum(in[0], 1) }},
		{"on the CPU in between", [][]int{{6, 7}}, func(in Nodes) (*Node, error) { return GELU(Must(Tanh(Must(GELU(in[0]))))) }},
		{"reshape", [][]int{{6, 8}}, func(in Nodes) (*Node, error) { return GELU(Must(Reshape(Must(GELU(in[0])), tensor.Shape{4, 12}))) }},
	} {
		t.Run(c.name, func(t *testing.T) {
			run := func(m *EagerMachine, move bool) (*Node, Nodes) {
				var in Nodes
				for i, s := range c.shapes {
					in = append(in, NodeFromAny(m.Graph(), randomF32(int64(i), s...), WithName(fmt.Sprint(i)), RequiresGrad()))
				}
				if move {
					require.NoError(t, m.ToDevice(in...))
				}
				y, err := c.fn(in)
				require.NoError(t, err)
				ct := NodeFromAny(m.Graph(), randomF32(99, y.Shape()...))
				require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, ct))))))
				return y, in
			}
			wantY, wantIn := run(NewEagerMachine(), false)
			for _, move := range []bool{false, true} {
				m := newMetalMachine(t)
				y, in := run(m, move)
				requireNear(t, wantY.Value(), y.Value(), "result")
				for i := range in {
					want, _ := wantIn[i].Grad()
					got, err := in[i].Grad()
					require.NoError(t, err)
					requireNear(t, want, got, fmt.Sprintf("gradient of input %d", i))
				}
				for op := range m.device.(*metalDevice).onCPU {
					require.NotRegexp(t, "conv|layerNorm|linear|gelu|transpose", op)
				}
			}
		})
	}
}

// Both machines skip the same samples, since the random numbers are drawn in the same order.
func TestMetal_stochasticDepth(t *testing.T) {
	m := newMetalMachine(t)
	x := NodeFromAny(m.Graph(), randomF32(1, 64, 3, 5), RequiresGrad())
	y := Must(StochasticDepth(x, 0.5))
	require.NoError(t, m.Backward(Must(Sum(y))))
	grad, err := x.Grad()
	require.NoError(t, err)
	skipped := 0
	for i := 0; i < 64; i++ {
		g := grad.Data().([]float32)[i*15]
		if g == 0 {
			skipped++
		} else {
			require.Equal(t, float32(2), g)
		}
		require.Equal(t, x.Value().Data().([]float32)[i*15]*g, y.Value().Data().([]float32)[i*15])
	}
	require.True(t, skipped > 10 && skipped < 54, "%d skipped", skipped)
}

func TestMetal_specialValues(t *testing.T) {
	m := newMetalMachine(t)
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	x := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float32{0, inf, nan, 3e38, -3e38, -20})), RequiresGrad())
	y := Must(GELU(x))
	got := y.Value().Data().([]float32)
	require.Equal(t, []float32{0, inf}, got[:2])
	require.True(t, math.IsNaN(float64(got[2])))
	require.Equal(t, float32(3e38), got[3])
	require.Equal(t, float32(0), got[5])
}

// A part of a value that the user holds on to is not overwritten when its memory is needed for something else.
func TestMetal_memory(t *testing.T) {
	m := newMetalMachine(t)
	x := NodeFromAny(m.Graph(), randomF32(1, 256, 1024))
	require.NoError(t, m.ToDevice(x))
	want := append([]float32(nil), Must(GELU(x)).Value().Data().([]float32)[1000:1010]...)

	var parts [][]float32
	require.NoError(t, m.NoGrad(func() error {
		for i := 0; i < 300; i++ {
			y := Must(GELU(x))
			if i%30 == 0 {
				parts = append(parts, y.Value().Data().([]float32)[1000:1010]) // nothing else refers to it
			}
			Must(Add(y, x))
			if i%20 == 0 {
				runtime.GC()
			}
		}
		return nil
	}))
	x.Value() // waits
	for i, p := range parts {
		require.Equal(t, want, p, "part %d", i)
	}
	require.Less(t, m.device.(*metalDevice).Allocated, 600*4*256*1024*3/4, "memory is reused")
}

// Values that are uploaded must not go to memory that the GPU still has to read.
func TestMetal_uploads(t *testing.T) {
	m := newMetalMachine(t)
	x := make([]float32, 100000)
	var results Nodes
	for i := 0; i < 50; i++ {
		for j := range x {
			x[j] = float32(i)
		}
		results = append(results, Must(Add(NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking(x))), NewConstant(float32(1)))))
	}
	for i, r := range results {
		a := r.Value().Data().([]float32)
		require.Equal(t, float32(i+1), a[0])
		require.Equal(t, float32(i+1), a[len(a)-1])
	}
}
