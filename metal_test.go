//go:build darwin && metal

package gorgonia

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia/internal/metal"
	"gorgonia.org/tensor"
)

func newMetalMachine(t testing.TB, opts ...VMOpt) *EagerMachine {
	t.Helper()
	m, err := NewMetalMachine(opts...)
	if errors.Is(err, metal.ErrUnavailable) {
		t.Skip(err)
	}
	require.NoError(t, err)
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
		{"rms norm", [][]int{{3, 5, 7, 70}, {70}}, func(in Nodes) (*Node, error) { return RMSNorm(in[0], in[1], 1e-6) }},
		{"rms norm, many rows", [][]int{{5000, 3}, {3}}, func(in Nodes) (*Node, error) { return RMSNorm(in[0], in[1], 1e-6) }},
		{"dwconv bhwc", [][]int{{2, 12, 16, 32}, {32, 1, 7, 7}, {32}}, func(in Nodes) (*Node, error) {
			return DepthwiseConv2dBHWC(in[0], in[1], in[2], []int{3, 3}, []int{1, 1})
		}},
		{"dwconv bhwc without bias strided", [][]int{{2, 13, 15, 24}, {24, 1, 3, 3}}, func(in Nodes) (*Node, error) { return DepthwiseConv2dBHWC(in[0], in[1], nil, []int{1, 1}, []int{2, 2}) }},
		{"silu", [][]int{{50, 40}}, func(in Nodes) (*Node, error) { return SiLU(in[0]) }},
		{"linear", [][]int{{6, 7, 33}, {20, 33}, {20}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], in[2]) }},
		{"linear without bias", [][]int{{6, 7}, {5, 7}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], nil) }},
		{"matmul", [][]int{{7, 11}, {11, 5}}, func(in Nodes) (*Node, error) { return Mul(in[0], in[1]) }},
		{"matvec", [][]int{{7, 11}, {11}}, func(in Nodes) (*Node, error) { return Mul(in[0], in[1]) }},
		{"outerprod", [][]int{{7}, {11}}, func(in Nodes) (*Node, error) { return OuterProd(in[0], in[1]) }},
		{"batched matmul 3d", [][]int{{3, 5, 7}, {3, 7, 3}}, func(in Nodes) (*Node, error) { return BatchedMatMul(in[0], in[1]) }},
		{"batched matmul 4d transposed", [][]int{{2, 3, 7, 5}, {2, 3, 9, 7}}, func(in Nodes) (*Node, error) { return BatchedMatMul(in[0], in[1], true, true) }},
		{"gelu", [][]int{{50, 40}}, func(in Nodes) (*Node, error) { return GELU(in[0]) }},
		{"unary activations", [][]int{{32, 17}}, func(in Nodes) (*Node, error) {
			return Softplus(Must(Tanh(Must(Sigmoid(Must(Neg(Must(Cube(Must(Sin(Must(Cos(in[0])))))))))))))
		}},
		{"unary exp log", [][]int{{32, 17}}, func(in Nodes) (*Node, error) {
			pos := Must(Add(Must(Abs(in[0])), NewConstant(float32(2))))
			return Expm1(Must(Log1p(Must(Log2(Must(Log(Must(Exp(pos)))))))))
		}},
		{"unary sqrt inv", [][]int{{32, 17}}, func(in Nodes) (*Node, error) {
			pos := Must(Add(Must(Square(in[0])), NewConstant(float32(1))))
			return InverseSqrt(Must(Inverse(Must(Sqrt(pos)))))
		}},
		{"unary abs", [][]int{{32, 17}}, func(in Nodes) (*Node, error) { return Abs(in[0]) }},
		{"transpose 2d", [][]int{{5, 7}}, func(in Nodes) (*Node, error) { return Transpose(in[0]) }},
		{"transpose 3d", [][]int{{2, 3, 5}}, func(in Nodes) (*Node, error) { return Transpose(in[0], 2, 0, 1) }},
		{"transpose", [][]int{{3, 4, 5, 6}}, func(in Nodes) (*Node, error) { return Transpose(in[0], 3, 1, 0, 2) }},
		{"add, sub, mul, div", [][]int{{5, 6}, {5, 6}}, func(in Nodes) (*Node, error) {
			return HadamardDiv(Must(Sub(Must(Add(in[0], in[1])), Must(HadamardProd(in[0], in[1])))), NewConstant(float32(3)))
		}},
		{"scalar left and pow", [][]int{{5, 6}}, func(in Nodes) (*Node, error) {
			pos := Must(Add(Must(Abs(in[0])), NewConstant(float32(1))))
			a := Must(Sub(NewConstant(float32(2)), pos))
			b := Must(HadamardDiv(NewConstant(float32(3)), pos))
			c := Must(Pow(pos, NewConstant(float32(2.5))))
			return Add(Must(Add(a, b)), c)
		}},
		{"relu", [][]int{{16, 17}}, func(in Nodes) (*Node, error) { return Rectify(in[0]) }},
		{"broadcast", [][]int{{4, 5, 6}, {1, 1, 6}}, func(in Nodes) (*Node, error) {
			return BroadcastHadamardProd(in[0], in[1], nil, []byte{0, 1})
		}},
		{"broadcast add 4d mask", [][]int{{2, 4, 8, 8}, {1, 1, 8, 8}}, func(in Nodes) (*Node, error) {
			return BroadcastAdd(in[0], in[1], nil, []byte{0, 1})
		}},
		{"broadcast sub div", [][]int{{2, 1, 5, 4}, {1, 3, 1, 4}}, func(in Nodes) (*Node, error) {
			a := Must(BroadcastSub(in[0], in[1], []byte{1}, []byte{0, 2}))
			denom := Must(Add(Must(Abs(in[1])), NewConstant(float32(1))))
			return BroadcastHadamardDiv(a, denom, nil, []byte{0, 2})
		}},
		{"slice last axis", [][]int{{2, 5, 12}}, func(in Nodes) (*Node, error) {
			return Slice(in[0], nil, nil, S(4, 8))
		}},
		{"slice middle axis strided", [][]int{{2, 9, 4}}, func(in Nodes) (*Node, error) {
			return Slice(in[0], nil, S(1, 8, 2), nil)
		}},
		{"mean", [][]int{{4, 9, 8, 5}}, func(in Nodes) (*Node, error) { return Mean(in[0], 1, 2) }},
		{"sum, first axis", [][]int{{400, 5}}, func(in Nodes) (*Node, error) { return Sum(in[0], 0) }},
		{"sum, last axis", [][]int{{7, 50}}, func(in Nodes) (*Node, error) { return Sum(in[0], 1) }},
		{"softmax", [][]int{{8, 65}}, func(in Nodes) (*Node, error) { return SoftMax(in[0]) }},
		{"softmax inner axis", [][]int{{3, 7, 5}}, func(in Nodes) (*Node, error) { return SoftMax(in[0], 1) }},
		{"log softmax", [][]int{{8, 65}}, func(in Nodes) (*Node, error) { return LogSoftMax(in[0]) }},
		{"log softmax inner axis", [][]int{{3, 7, 5}}, func(in Nodes) (*Node, error) { return LogSoftMax(in[0], 1) }},
		{"on the CPU in between", [][]int{{2, 3, 6, 6}}, func(in Nodes) (*Node, error) {
			return GELU(Must(MaxPool2D(Must(GELU(in[0])), tensor.Shape{2, 2}, []int{0, 0}, []int{2, 2})))
		}},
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
					for _, n := range in {
						require.True(t, m.device.(*metalDevice).Has(n.Value().Data().([]float32)))
					}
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
					require.NotRegexp(t, "conv|dwConv|layerNorm|rmsNorm|linear|linAlg|gelu|silu|elemUnary|softmax|transpose|broadcast|slice|rope", op)
				}
				if c.name == "relu" || c.name == "add, sub, mul, div" {
					require.Zero(t, m.device.(*metalDevice).onCPU["gorgonia.elemBinOp"])
				}
			}
		})
	}
}

// StochasticDepth skips a subset of samples (zeroing both output and gradient) and scales the rest by 1/(1-p).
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

func TestMetal_powAndScalarLeft(t *testing.T) {
	base := tensor.New(tensor.WithShape(5), tensor.WithBacking([]float32{-2, -1, 0, 1, 2}))
	exp := tensor.New(tensor.WithShape(5), tensor.WithBacking([]float32{2, 3, 2, 0, 3}))

	run := func(m *EagerMachine) (Value, Value, Value) {
		a := NodeFromAny(m.Graph(), base.Clone())
		b := NodeFromAny(m.Graph(), exp.Clone())
		p1 := Must(Pow(a, b))
		p2 := Must(Sub(NewConstant(float32(5)), a))
		p3 := Must(Pow(NewConstant(float32(2)), b))
		return p1.Value(), p2.Value(), p3.Value()
	}
	w1, w2, w3 := run(NewEagerMachine())
	m := newMetalMachine(t)
	defer m.Close()
	g1, g2, g3 := run(m)
	requireNear(t, w1, g1, "pow tt")
	requireNear(t, w2, g2, "sub scalar left")
	requireNear(t, w3, g3, "pow scalar left")
	require.Empty(t, m.device.(*metalDevice).onCPU)
}

func TestMetal_comparisons(t *testing.T) {
	a := tensor.New(tensor.WithShape(5), tensor.WithBacking([]float32{-2, 0, 1, 2, 3}))
	b := tensor.New(tensor.WithShape(5), tensor.WithBacking([]float32{-1, 0, 2, 2, 1}))
	for _, tc := range []struct {
		name string
		fn   func(*Node, *Node, bool) (*Node, error)
	}{
		{"lt", Lt},
		{"gt", Gt},
		{"lte", Lte},
		{"gte", Gte},
		{"eq", Eq},
		{"ne", Ne},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, mode := range []string{"tt", "ts", "st"} {
				run := func(m *EagerMachine) Value {
					na, nb := NodeFromAny(m.Graph(), a.Clone()), NodeFromAny(m.Graph(), b.Clone())
					if mode == "ts" {
						nb = NewConstant(float32(1))
					} else if mode == "st" {
						na = NewConstant(float32(1))
					}
					y, err := tc.fn(na, nb, true)
					require.NoError(t, err)
					return y.Value()
				}
				want := run(NewEagerMachine())
				m := newMetalMachine(t)
				defer m.Close()
				got := run(m)
				require.Equal(t, want.Data(), got.Data(), mode)
				require.Empty(t, m.device.(*metalDevice).onCPU, mode)
			}
		})
	}
}

func TestMetal_unaryNonDiff(t *testing.T) {
	in := tensor.New(tensor.WithShape(6), tensor.WithBacking([]float32{-2.7, -0.5, 0, 0.5, 2.3, float32(math.NaN())}))
	for _, tc := range []struct {
		name string
		fn   func(*Node) (*Node, error)
	}{
		{"sign", Sign},
		{"ceil", Ceil},
		{"floor", Floor},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cpu := NewEagerMachine()
			want, err := tc.fn(NodeFromAny(cpu.Graph(), in.Clone()))
			require.NoError(t, err)

			m := newMetalMachine(t)
			defer m.Close()
			got, err := tc.fn(NodeFromAny(m.Graph(), in.Clone()))
			require.NoError(t, err)
			w, g := want.Value().Data().([]float32), got.Value().Data().([]float32)
			require.Len(t, g, len(w))
			for i := range w {
				if math.IsNaN(float64(w[i])) {
					require.True(t, math.IsNaN(float64(g[i])))
				} else {
					require.Equal(t, w[i], g[i])
				}
			}
			require.Empty(t, m.device.(*metalDevice).onCPU)
		})
	}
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

// Each machine can be used by its own goroutine.
func TestMetal_severalMachines(t *testing.T) {
	x, w := randomF32(1, 32, 64), randomF32(2, 64, 64)
	run := func(m *EagerMachine) (Value, error) {
		xn, wn := NodeFromAny(m.Graph(), x), NodeFromAny(m.Graph(), w, RequiresGrad())
		y, err := GELU(Must(Linear(xn, wn, nil)))
		if err != nil {
			return nil, err
		}
		if err = m.Backward(Must(Sum(y))); err != nil {
			return nil, err
		}
		return wn.Grad()
	}
	want, err := run(NewEagerMachine())
	require.NoError(t, err)

	machines := make([]*EagerMachine, 4)
	results := make([]Value, len(machines))
	errs := make([]error, len(machines))
	for i := range machines {
		machines[i] = newMetalMachine(t)
	}
	var wg sync.WaitGroup
	for i, m := range machines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50 && errs[i] == nil; j++ {
				results[i], errs[i] = run(m)
			}
		}()
	}
	wg.Wait()
	for i := range machines {
		require.NoError(t, errs[i])
		requireNear(t, want, results[i], fmt.Sprintf("machine %d", i))
	}
}

// Machines that are dropped, also while the GPU is still working for them, are garbage collected with their memory.
func TestMetal_droppedMachines(t *testing.T) {
	newMetalMachine(t)
	var kept [][]float32
	x := randomF32(1, 1024, 1024)
	want := append([]float32(nil), Must(GELU(NodeFromAny(NewEagerMachine().Graph(), x))).Value().Data().([]float32)[:10]...)
	var stats runtime.MemStats
	for i := 0; i < 60; i++ {
		m := newMetalMachine(t)
		y := Must(GELU(NodeFromAny(m.Graph(), x)))
		if i%20 == 0 {
			kept = append(kept, y.Value().Data().([]float32)[:10])
		}
		for j := 0; j < 5; j++ {
			y = Must(Add(y, y)) // not waited for
		}
		runtime.GC()
	}
	for i := 0; i < 20; i++ {
		runtime.GC()
		time.Sleep(5 * time.Millisecond) // for the finalizers
	}
	runtime.ReadMemStats(&stats)
	require.Less(t, stats.HeapAlloc, uint64(300<<20), "60 machines used about 28 MB each")
	for _, k := range kept {
		for i := range want {
			require.InDelta(t, want[i], k[i], 1e-5)
		}
	}
}

func TestMetal_resetAndClose(t *testing.T) {
	m := newMetalMachine(t)
	x := NodeFromAny(m.Graph(), randomF32(1, 128, 256), RequiresGrad())
	w := NodeFromAny(m.Graph(), randomF32(2, 64, 256), RequiresGrad())
	require.NoError(t, m.ToDevice(x, w))

	y := Must(GELU(Must(Linear(x, w, nil))))
	require.NoError(t, m.Backward(Must(Sum(y))))
	require.NoError(t, m.Sync())

	// Keep a copy of a slice from a Metal-backed result to verify it survives Reset and Close.
	keptSlice := y.Value().Data().([]float32)[:16]
	want := append([]float32(nil), keptSlice...)

	beforeReset := m.device.(*metalDevice).Allocated
	require.Greater(t, beforeReset, 0)

	// Reset releases pooled backward buffers while keeping live tensors valid and the machine usable.
	m.Reset()
	require.Less(t, m.device.(*metalDevice).Allocated, beforeReset)
	require.Equal(t, want, keptSlice)

	y2, err := GELU(Must(Linear(x, w, nil)))
	require.NoError(t, err)
	var readVal Value
	Read(y2, &readVal)
	require.NotNil(t, readVal)
	require.Equal(t, want, readVal.Data().([]float32)[:16])

	// Close is idempotent, keeps live slices intact, and rejects subsequent GPU allocations cleanly.
	require.NoError(t, m.Close())
	require.NoError(t, m.Close())
	runtime.GC()
	require.Equal(t, want, keptSlice)

	_, err = GELU(x)
	require.Error(t, err)
	err = m.ToDevice(NodeFromAny(m.Graph(), randomF32(3, 8, 8)))
	require.Error(t, err)
}

func TestMetal_crossEntropy(t *testing.T) {
	targets := tensor.New(tensor.WithShape(6), tensor.WithBacking([]int{0, 3, 17, 64, 12, 69}))
	for _, smoothing := range []float64{0, 0.1} {
		t.Run(fmt.Sprintf("smoothing=%v", smoothing), func(t *testing.T) {
			run := func(m *EagerMachine, move bool) (Value, Value) {
				logits := NodeFromAny(m.Graph(), randomF32(42, 6, 70), RequiresGrad())
				if move {
					require.NoError(t, m.ToDevice(logits))
				}
				tgt := NodeFromAny(m.Graph(), targets.Clone())
				loss, err := CrossEntropy(logits, tgt, smoothing)
				require.NoError(t, err)
				require.NoError(t, m.Backward(loss))
				g, err := logits.Grad()
				require.NoError(t, err)
				return loss.Value(), g
			}
			wantLoss, wantGrad := run(NewEagerMachine(), false)
			for _, move := range []bool{false, true} {
				m := newMetalMachine(t)
				defer m.Close()
				gotLoss, gotGrad := run(m, move)
				requireNear(t, wantLoss, gotLoss, "loss")
				requireNear(t, wantGrad, gotGrad, "grad")
				for op := range m.device.(*metalDevice).onCPU {
					require.NotRegexp(t, "crossEntropy", op)
				}
			}
		})
	}

	// Out-of-range target returns a clean error on Metal, just like CPU.
	m := newMetalMachine(t)
	defer m.Close()
	logits := NodeFromAny(m.Graph(), randomF32(1, 2, 4), RequiresGrad())
	badTargets := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{0, 4})))
	_, err := CrossEntropy(logits, badTargets, 0)
	require.Error(t, err)
}

func TestMetal_adamW(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []SolverOpt
		move bool
	}{
		{"default moved", []SolverOpt{WithLearnRate(0.1), WithWeightDecay(0.05)}, true},
		{"default cpu weights", []SolverOpt{WithLearnRate(0.1), WithWeightDecay(0.05)}, false},
		{"all options moved", []SolverOpt{WithLearnRate(0.1), WithWeightDecay(0.05), WithL1Reg(0.3), WithL2Reg(0.2), WithBatchSize(4), WithClip(1.5)}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := func(m *EagerMachine, move bool) (Value, Value, int) {
				p := NodeFromAny(m.Graph(), randomF32(1, 32, 16), RequiresGrad())
				q := NodeFromAny(m.Graph(), randomF32(2, 32), RequiresGrad())
				if move {
					require.NoError(t, m.ToDevice(p, q))
				}
				s := NewAdamW(tc.opts...)
				x := NodeFromAny(m.Graph(), randomF32(3, 8, 16))
				if move {
					require.NoError(t, m.ToDevice(x))
				}
				var syncsDuringStep int
				for i := 0; i < 5; i++ {
					y := Must(GELU(Must(Linear(x, p, q))))
					loss := Must(Sum(Must(Square(y))))
					var before int
					if d, ok := m.device.(*metalDevice); ok {
						before = d.Syncs
					}
					require.NoError(t, m.Backward(loss))
					require.NoError(t, s.Step(NodesToValueGrads(Nodes{p, q})))
					if d, ok := m.device.(*metalDevice); ok {
						syncsDuringStep += d.Syncs - before
					}
				}
				return p.Value(), q.Value(), syncsDuringStep
			}
			wantP, wantQ, _ := run(NewEagerMachine(), false)
			m := newMetalMachine(t)
			defer m.Close()
			gotP, gotQ, syncs := run(m, tc.move)
			requireNear(t, wantP, gotP, "p")
			requireNear(t, wantQ, gotQ, "q")
			if tc.move {
				// Backward + AdamW.Step stay completely asynchronous on GPU when weights are on Metal.
				require.Zero(t, syncs)
			}
		})
	}

	// Verify GPU gradient accumulation and ZeroGrad on Metal.
	m := newMetalMachine(t)
	defer m.Close()
	w := NodeFromAny(m.Graph(), randomF32(7, 8, 8), RequiresGrad())
	require.NoError(t, m.ToDevice(w))
	loss := Must(Sum(Must(Square(w))))
	require.NoError(t, m.Backward(loss))
	require.NoError(t, m.Backward(loss))
	g, err := w.Grad()
	require.NoError(t, err)
	wv, gv := w.Value().Data().([]float32), g.Data().([]float32)
	for i := range wv {
		require.InDelta(t, 4*wv[i], gv[i], 1e-4)
	}
	m.ZeroGrad(w)
	g, err = w.Grad()
	require.NoError(t, err)
	for _, v := range g.Data().([]float32) {
		require.Zero(t, v)
	}

	// After Close, AdamW.Step surfaces the closed device error without changing weights.
	before := append([]float32(nil), w.Value().Data().([]float32)...)
	require.NoError(t, m.Backward(loss))
	require.NoError(t, m.Close())
	require.Error(t, NewAdamW().Step([]ValueGrad{w}))
	require.Equal(t, before, w.value().Data().([]float32))
}

func TestMetal_adamWClipPreservesNaN(t *testing.T) {
	run := func(m *EagerMachine, move bool) []float32 {
		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1.0, 1.0})), RequiresGrad())
		if move {
			require.NoError(t, m.ToDevice(w))
		}
		// Inject a gradient of [NaN, 2.0] via Mul with [NaN, 2.0].
		scale := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{float32(math.NaN()), 2.0})))
		if move {
			require.NoError(t, m.ToDevice(scale))
		}
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(w, scale))))))
		opt := NewAdamW(WithLearnRate(0.1), WithWeightDecay(0.01), WithClip(1.0))
		require.NoError(t, opt.Step(NodesToValueGrads(Nodes{w})))
		return append([]float32(nil), w.Value().Data().([]float32)...)
	}
	want := run(NewEagerMachine(), false)
	m := newMetalMachine(t)
	defer m.Close()
	got := run(m, true)
	require.True(t, math.IsNaN(float64(want[0])))
	require.True(t, math.IsNaN(float64(got[0])), "Metal AdamW with clip must preserve NaN gradients")
	require.InDelta(t, want[1], got[1], 1e-5)
}

func TestMetal_clipGradNormOverflowFallback(t *testing.T) {
	run := func(m *EagerMachine, move bool) (float64, []float32) {
		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1, 1})), RequiresGrad())
		c := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1e20, 1e20})))
		if move {
			require.NoError(t, m.ToDevice(w, c))
		}
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(w, c))))))
		norm, err := ClipGradNorm(NodesToValueGrads(Nodes{w}), 1.0)
		require.NoError(t, err)
		g, err := w.Grad()
		require.NoError(t, err)
		return norm, append([]float32(nil), g.(*tensor.Dense).Float32s()...)
	}
	wantNorm, wantG := run(NewEagerMachine(), false)
	m := newMetalMachine(t)
	defer m.Close()
	gotNorm, gotG := run(m, true)
	require.InDelta(t, wantNorm, gotNorm, 1e-5*wantNorm)
	for i := range wantG {
		require.InDelta(t, wantG[i], gotG[i], 1e-5)
	}
}

func TestMetal_oneSidedDivAndPow(t *testing.T) {
	// Division gradient with tiny denominator where b^2 underflows in float32.
	runDiv := func(m *EagerMachine, move bool) Value {
		a := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1e-22, 2e-22})))
		b := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1e-23, 1e-23})), RequiresGrad())
		if move {
			require.NoError(t, m.ToDevice(a, b))
		}
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardDiv(a, b))))))
		g, err := b.Grad()
		require.NoError(t, err)
		return g
	}
	wantDiv := runDiv(NewEagerMachine(), false)
	m := newMetalMachine(t)
	defer m.Close()
	gotDiv := runDiv(m, true)
	requireNear(t, wantDiv, gotDiv, "div small b")
	for _, v := range gotDiv.(*tensor.Dense).Float32s() {
		require.False(t, math.IsInf(float64(v), 0) || math.IsNaN(float64(v)))
	}

	// One-sided Pow(variable, constant) in eager mode.
	runPow := func(m *EagerMachine, move bool) Value {
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{1.5, 2.0, 3.0})), RequiresGrad())
		if move {
			require.NoError(t, m.ToDevice(x))
		}
		require.NoError(t, m.Backward(Must(Sum(Must(Pow(x, NewConstant(float32(2.5))))))))
		g, err := x.Grad()
		require.NoError(t, err)
		return g
	}
	wantPow := runPow(NewEagerMachine(), false)
	gotPow := runPow(m, true)
	requireNear(t, wantPow, gotPow, "pow one-sided")
}

func TestMetal_embedding(t *testing.T) {
	indices := tensor.New(tensor.WithShape(2, 5), tensor.WithBacking([]int{3, 0, 3, 15, 7, 3, 1, 15, 0, 14}))
	run := func(m *EagerMachine, move bool) (Value, Value) {
		w := NodeFromAny(m.Graph(), randomF32(11, 16, 24), RequiresGrad())
		if move {
			require.NoError(t, m.ToDevice(w))
		}
		idx := NodeFromAny(m.Graph(), indices.Clone())
		y, err := Embedding(w, idx)
		require.NoError(t, err)
		ct := NodeFromAny(m.Graph(), randomF32(22, 2, 5, 24))
		if move {
			require.NoError(t, m.ToDevice(ct))
		}
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, ct))))))
		g, err := w.Grad()
		require.NoError(t, err)
		return y.Value(), g
	}
	wantY, wantG := run(NewEagerMachine(), false)
	for _, move := range []bool{false, true} {
		m := newMetalMachine(t)
		defer m.Close()
		gotY, gotG := run(m, move)
		requireNear(t, wantY, gotY, "y")
		requireNear(t, wantG, gotG, "grad")
		for op := range m.device.(*metalDevice).onCPU {
			require.NotRegexp(t, "embedding", op)
		}
	}

	// Out-of-range index returns a clean error on Metal.
	m := newMetalMachine(t)
	defer m.Close()
	w := NodeFromAny(m.Graph(), randomF32(1, 4, 8), RequiresGrad())
	bad := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{0, 4})))
	_, err := Embedding(w, bad)
	require.Error(t, err)
}

func TestMetal_rope(t *testing.T) {
	for _, shape := range [][]int{{7, 16}, {2, 7, 16}, {2, 4, 7, 16}} {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			seqLen, headDim := shape[len(shape)-2], shape[len(shape)-1]
			run := func(m *EagerMachine, move bool) (Value, Value) {
				x := NodeFromAny(m.Graph(), randomF32(1, shape...), RequiresGrad())
				cosN := NodeFromAny(m.Graph(), randomF32(2, seqLen, headDim/2))
				sinN := NodeFromAny(m.Graph(), randomF32(3, seqLen, headDim/2))
				ct := NodeFromAny(m.Graph(), randomF32(4, shape...))
				if move {
					require.NoError(t, m.ToDevice(x, cosN, sinN, ct))
				}
				y, err := RoPE(x, cosN, sinN)
				require.NoError(t, err)
				require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, ct))))))
				g, err := x.Grad()
				require.NoError(t, err)
				return y.Value(), g
			}
			wantY, wantG := run(NewEagerMachine(), false)
			for _, move := range []bool{false, true} {
				m := newMetalMachine(t)
				defer m.Close()
				gotY, gotG := run(m, move)
				requireNear(t, wantY, gotY, "y")
				requireNear(t, wantG, gotG, "grad")
				for op := range m.device.(*metalDevice).onCPU {
					require.NotRegexp(t, "rope", op)
				}
			}
		})
	}
}

func TestMetal_crossEntropyIgnore(t *testing.T) {
	targets := tensor.New(tensor.WithShape(6), tensor.WithBacking([]int{0, -100, 17, 64, -100, 69}))
	for _, smoothing := range []float64{0, 0.1} {
		t.Run(fmt.Sprintf("smoothing=%v", smoothing), func(t *testing.T) {
			run := func(m *EagerMachine, move bool) (Value, Value) {
				logits := NodeFromAny(m.Graph(), randomF32(42, 6, 70), RequiresGrad())
				if move {
					require.NoError(t, m.ToDevice(logits))
				}
				tgt := NodeFromAny(m.Graph(), targets.Clone())
				loss, err := CrossEntropyIgnore(logits, tgt, smoothing, -100)
				require.NoError(t, err)
				require.NoError(t, m.Backward(loss))
				g, err := logits.Grad()
				require.NoError(t, err)
				return loss.Value(), g
			}
			wantLoss, wantGrad := run(NewEagerMachine(), false)
			for _, move := range []bool{false, true} {
				m := newMetalMachine(t)
				defer m.Close()
				gotLoss, gotGrad := run(m, move)
				requireNear(t, wantLoss, gotLoss, "loss")
				requireNear(t, wantGrad, gotGrad, "grad")
				require.Empty(t, m.device.(*metalDevice).onCPU)
			}
		})
	}

	// All-ignored targets yield zero loss and zero gradients on Metal.
	m := newMetalMachine(t)
	defer m.Close()
	logits := NodeFromAny(m.Graph(), randomF32(9, 4, 10), RequiresGrad())
	require.NoError(t, m.ToDevice(logits))
	allIgn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.WithBacking([]int{-1, -1, -1, -1})))
	loss, err := CrossEntropyIgnore(logits, allIgn, 0.1, -1)
	require.NoError(t, err)
	require.Zero(t, loss.Value().Data().(float32))
	require.NoError(t, m.Backward(loss))
	g, err := logits.Grad()
	require.NoError(t, err)
	for _, v := range g.(*tensor.Dense).Float32s() {
		require.Zero(t, v)
	}
	require.Empty(t, m.device.(*metalDevice).onCPU)
}

func TestMetal_clipGradNorm(t *testing.T) {
	run := func(m *EagerMachine, move bool) (float64, Value, Value) {
		p1 := NodeFromAny(m.Graph(), randomF32(1, 64, 32), RequiresGrad())
		p2 := NodeFromAny(m.Graph(), randomF32(2, 64), RequiresGrad())
		x := NodeFromAny(m.Graph(), randomF32(3, 8, 32))
		if move {
			require.NoError(t, m.ToDevice(p1, p2, x))
		}
		y := Must(SiLU(Must(Linear(x, p1, p2))))
		require.NoError(t, m.Backward(Must(Sum(Must(Square(y))))))
		norm, err := ClipGradNorm(NodesToValueGrads(Nodes{p1, p2}), 1.0)
		require.NoError(t, err)
		g1, err := p1.Grad()
		require.NoError(t, err)
		g2, err := p2.Grad()
		require.NoError(t, err)
		return norm, g1, g2
	}
	wantNorm, wantG1, wantG2 := run(NewEagerMachine(), false)
	require.Greater(t, wantNorm, 1.0)

	m := newMetalMachine(t)
	defer m.Close()
	gotNorm, gotG1, gotG2 := run(m, true)
	require.InDelta(t, wantNorm, gotNorm, 1e-4*wantNorm)
	requireNear(t, wantG1, gotG1, "g1")
	requireNear(t, wantG2, gotG2, "g2")
	for op := range m.device.(*metalDevice).onCPU {
		require.NotRegexp(t, "silu|linear|elemBin|elemUnary", op)
	}
}

// TestMetal_visionTransformerZeroFallback exercises a full mini ConvNeXt + RoPE
// Attention + SwiGLU + Embedding + CrossEntropyIgnore + ClipGradNorm + AdamW step
// on Metal and asserts exact parity with CPU and zero CPU op fallbacks.
func TestMetal_visionTransformerZeroFallback(t *testing.T) {
	const (
		B       = 2
		C       = 16
		H, W    = 4, 6
		N       = H * W
		heads   = 4
		headDim = C / heads
		T       = 5
		vocab   = 20
	)
	cosEnc := make([]float32, N*(headDim/2))
	sinEnc := make([]float32, N*(headDim/2))
	for i := range cosEnc {
		ang := float64(i) * 0.1
		cosEnc[i] = float32(math.Cos(ang))
		sinEnc[i] = float32(math.Sin(ang))
	}
	cosDec := make([]float32, T*(headDim/2))
	sinDec := make([]float32, T*(headDim/2))
	for i := range cosDec {
		ang := float64(i) * 0.2
		cosDec[i] = float32(math.Cos(ang))
		sinDec[i] = float32(math.Sin(ang))
	}
	maskData := make([]float32, T*T)
	for i := 0; i < T; i++ {
		for j := i + 1; j < T; j++ {
			maskData[i*T+j] = -1e9
		}
	}
	decToks := []int{19, 3, 7, 2, 0, 19, 5, 1, 0, 0}
	tgtToks := []int{3, 7, 2, 0, -100, 5, 1, 0, -100, -100}

	run := func(m *EagerMachine, move bool) (Value, Nodes) {
		g := m.Graph()
		dwW := NodeFromAny(g, randomF32(1, C, 1, 3, 3), RequiresGrad())
		dwB := NodeFromAny(g, randomF32(2, C), RequiresGrad())
		lnW := NodeFromAny(g, randomF32(3, C), RequiresGrad())
		lnB := NodeFromAny(g, randomF32(4, C), RequiresGrad())
		rms1 := NodeFromAny(g, randomF32(5, C), RequiresGrad())
		qkvW := NodeFromAny(g, randomF32(6, 3*C, C), RequiresGrad())
		w1 := NodeFromAny(g, randomF32(7, 2*C, C), RequiresGrad())
		w3 := NodeFromAny(g, randomF32(8, 2*C, C), RequiresGrad())
		w2 := NodeFromAny(g, randomF32(9, C, 2*C), RequiresGrad())
		embW := NodeFromAny(g, randomF32(10, vocab, C), RequiresGrad())
		decQKV := NodeFromAny(g, randomF32(11, 3*C, C), RequiresGrad())
		lmW := NodeFromAny(g, randomF32(12, vocab, C), RequiresGrad())

		params := Nodes{dwW, dwB, lnW, lnB, rms1, qkvW, w1, w3, w2, embW, decQKV, lmW}
		xImg := NodeFromAny(g, randomF32(20, B, H, W, C))
		cEnc := NodeFromAny(g, tensor.New(tensor.WithShape(N, headDim/2), tensor.WithBacking(cosEnc)))
		sEnc := NodeFromAny(g, tensor.New(tensor.WithShape(N, headDim/2), tensor.WithBacking(sinEnc)))
		cDec := NodeFromAny(g, tensor.New(tensor.WithShape(T, headDim/2), tensor.WithBacking(cosDec)))
		sDec := NodeFromAny(g, tensor.New(tensor.WithShape(T, headDim/2), tensor.WithBacking(sinDec)))
		mask := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1, T, T), tensor.WithBacking(maskData)))
		if move {
			require.NoError(t, m.ToDevice(append(Nodes{xImg, cEnc, sEnc, cDec, sDec, mask}, params...)...))
		}

		// ConvNeXt BHWC block
		h := Must(DepthwiseConv2dBHWC(xImg, dwW, dwB, []int{1, 1}, []int{1, 1}))
		h = Must(LayerNorm(h, lnW, lnB, 1e-6))
		h = Must(Reshape(h, tensor.Shape{B, N, C}))

		// Encoder self-attention with RMSNorm + Slice + RoPE + SwiGLU
		hN := Must(RMSNorm(h, rms1, 1e-6))
		qkv := Must(Linear(hN, qkvW, nil))
		q := Must(Transpose(Must(Reshape(Must(Slice(qkv, nil, nil, S(0, C))), tensor.Shape{B, N, heads, headDim})), 0, 2, 1, 3))
		k := Must(Transpose(Must(Reshape(Must(Slice(qkv, nil, nil, S(C, 2*C))), tensor.Shape{B, N, heads, headDim})), 0, 2, 1, 3))
		v := Must(Transpose(Must(Reshape(Must(Slice(qkv, nil, nil, S(2*C, 3*C))), tensor.Shape{B, N, heads, headDim})), 0, 2, 1, 3))
		q = Must(RoPE(q, cEnc, sEnc))
		k = Must(RoPE(k, cEnc, sEnc))
		sc := Must(Mul(Must(BatchedMatMul(q, k, false, true)), NewConstant(float32(1.0/math.Sqrt(headDim)))))
		attn := Must(BatchedMatMul(Must(SoftMax(sc)), v))
		mem := Must(Reshape(Must(Transpose(attn, 0, 2, 1, 3)), tensor.Shape{B, N, C}))
		ffn := Must(Linear(Must(HadamardProd(Must(SiLU(Must(Linear(mem, w1, nil)))), Must(Linear(mem, w3, nil)))), w2, nil))
		mem = Must(Add(mem, ffn))

		// Decoder: Embedding + causal self-attn (BroadcastAdd) + cross-attn + LM head + CrossEntropyIgnore
		tokNode := NodeFromAny(g, tensor.New(tensor.WithShape(B, T), tensor.WithBacking(decToks)))
		dec := Must(Embedding(embW, tokNode))
		dqkv := Must(Linear(dec, decQKV, nil))
		dq := Must(RoPE(Must(Transpose(Must(Reshape(Must(Slice(dqkv, nil, nil, S(0, C))), tensor.Shape{B, T, heads, headDim})), 0, 2, 1, 3)), cDec, sDec))
		dk := Must(RoPE(Must(Transpose(Must(Reshape(Must(Slice(dqkv, nil, nil, S(C, 2*C))), tensor.Shape{B, T, heads, headDim})), 0, 2, 1, 3)), cDec, sDec))
		dv := Must(Transpose(Must(Reshape(Must(Slice(dqkv, nil, nil, S(2*C, 3*C))), tensor.Shape{B, T, heads, headDim})), 0, 2, 1, 3))
		dsc := Must(BroadcastAdd(Must(BatchedMatMul(dq, dk, false, true)), mask, nil, []byte{0, 1}))
		decH := Must(Reshape(Must(Transpose(Must(BatchedMatMul(Must(SoftMax(dsc)), dv)), 0, 2, 1, 3)), tensor.Shape{B, T, C}))

		// Cross-attention against encoder memory
		mk := Must(Transpose(Must(Reshape(mem, tensor.Shape{B, N, heads, headDim})), 0, 2, 1, 3))
		cq := Must(Transpose(Must(Reshape(decH, tensor.Shape{B, T, heads, headDim})), 0, 2, 1, 3))
		cOut := Must(Reshape(Must(Transpose(Must(BatchedMatMul(Must(SoftMax(Must(BatchedMatMul(cq, mk, false, true)))), mk)), 0, 2, 1, 3)), tensor.Shape{B * T, C}))

		logits := Must(Linear(cOut, lmW, nil))
		tgtNode := NodeFromAny(g, tensor.New(tensor.WithShape(B*T), tensor.WithBacking(tgtToks)))
		loss, err := CrossEntropyIgnore(logits, tgtNode, 0.1, -100)
		require.NoError(t, err)
		require.NoError(t, m.Backward(loss))

		_, err = ClipGradNorm(NodesToValueGrads(params), 1.0)
		require.NoError(t, err)
		opt := NewAdamW(WithLearnRate(1e-3), WithWeightDecay(0.01))
		require.NoError(t, opt.Step(NodesToValueGrads(params)))
		return loss.Value(), params
	}

	wantLoss, wantParams := run(NewEagerMachine(), false)
	m := newMetalMachine(t)
	defer m.Close()
	gotLoss, gotParams := run(m, true)

	requireNear(t, wantLoss, gotLoss, "loss")
	for i := range wantParams {
		requireNear(t, wantParams[i].Value(), gotParams[i].Value(), fmt.Sprintf("param %d", i))
	}
	for op := range m.device.(*metalDevice).onCPU {
		// Only zero-copy metadata ops (reshapeOp, sizeOp) may bypass GPU dispatch.
		require.Contains(t, []string{"gorgonia.reshapeOp", "gorgonia.sizeOp"}, op, "unexpected CPU fallback op %s", op)
	}
}

// TestMetal_crossSizePoolReuse verifies that freeing a buffer and requesting a
// slightly smaller buffer within 2x reuses the existing Metal allocation instead
// of growing Allocated across multi-shape workloads.
func TestMetal_crossSizePoolReuse(t *testing.T) {
	m := newMetalMachine(t)
	defer m.Close()
	d := m.device.(*metalDevice)

	// Allocate and free a 4 MiB float32 buffer (1M floats).
	big, err := d.Alloc(1<<20, false)
	require.NoError(t, err)
	allocAfterBig := d.Allocated
	d.Free(big)

	// Request a smaller buffer within 2x (700k floats) -> must reuse big's allocation.
	small, err := d.Alloc(700_000, false)
	require.NoError(t, err)
	require.Equal(t, allocAfterBig, d.Allocated, "expected cross-size-class pool reuse without new allocation")
	require.Len(t, small, 700_000)
	d.Free(small)
}

// TestMetal_im2colConvParity exercises general groups==1 convolutions that take
// the im2col/col2im + MPS GEMM path (including non-unit stride, padding, and dilation).
func TestMetal_im2colConvParity(t *testing.T) {
	for _, tc := range []struct {
		name          string
		inSh, fSh     []int
		pad, str, dil []int
	}{
		{"3x3_s1_p1", []int{3, 32, 12, 16}, []int{48, 32, 3, 3}, []int{1, 1}, []int{1, 1}, []int{1, 1}},
		{"3x3_s21_p1_d2", []int{2, 24, 15, 19}, []int{32, 24, 3, 3}, []int{2, 2}, []int{2, 1}, []int{2, 2}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			run := func(m *EagerMachine, move bool) (Value, Value, Value, Value) {
				x := NodeFromAny(m.Graph(), randomF32(1, tc.inSh...), RequiresGrad())
				w := NodeFromAny(m.Graph(), randomF32(2, tc.fSh...), RequiresGrad())
				b := NodeFromAny(m.Graph(), randomF32(3, tc.fSh[0]), RequiresGrad())
				if move {
					require.NoError(t, m.ToDevice(x, w, b))
				}
				y, err := GroupedConv2d(x, w, b, tc.pad, tc.str, tc.dil, 1)
				require.NoError(t, err)
				ct := NodeFromAny(m.Graph(), randomF32(9, y.Shape()...))
				if move {
					require.NoError(t, m.ToDevice(ct))
				}
				require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, ct))))))
				gx, _ := x.Grad()
				gw, _ := w.Grad()
				gb, _ := b.Grad()
				return y.Value(), gx, gw, gb
			}
			wy, wgx, wgw, wgb := run(NewEagerMachine(), false)
			m := newMetalMachine(t)
			defer m.Close()
			gy, ggx, ggw, ggb := run(m, true)
			requireNear(t, wy, gy, "y")
			requireNear(t, wgx, ggx, "gx")
			requireNear(t, wgw, ggw, "gw")
			requireNear(t, wgb, ggb, "gb")
		})
	}
}

// TestMetal_backwardRangeGuardsOffsetView verifies that trackedBackwardRange
// covers the full underlying buffer so an offset view into a backward buffer
// prevents premature recycling.
func TestMetal_backwardRangeGuardsOffsetView(t *testing.T) {
	m := newMetalMachine(t)
	defer m.Close()
	d := m.device.(*metalDevice)

	buf, err := d.Alloc(1024, true)
	require.NoError(t, err)
	d.trackBackward(buf)

	full := tensor.New(tensor.WithShape(1024), tensor.WithBacking(buf))
	offsetView := tensor.New(tensor.WithShape(512), tensor.WithBacking(buf[512:]))

	start, end, ok := d.trackedBackwardRange(full)
	require.True(t, ok)
	vStart, vEnd := denseByteRange(offsetView)
	require.True(t, vStart >= start && vEnd <= end, "offset view must fall within tracked backward range")
	d.recycle()
}
