package gorgonia

import (
	"math"
	"math/rand"
	"runtime"
	"testing"
	"time"

	"github.com/pkg/errors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func eagerDense(seed int64, shape ...int) *tensor.Dense {
	r := rand.New(rand.NewSource(seed))
	data := make([]float64, tensor.Shape(shape).TotalSize())
	for i := range data {
		data[i] = 0.2 + r.Float64() // positive, so that log and sqrt are defined
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(data))
}

func eagerFloats(t testing.TB, v Value) []float64 {
	switch d := v.Data().(type) {
	case float64:
		return []float64{d}
	case []float64:
		return d
	}
	t.Fatalf("unexpected data %T", v.Data())
	return nil
}

func eagerScalar(g *ExprGraph, v float64, name string) *Node {
	return NewScalar(g, Float64, WithValue(v), WithName(name), RequiresGrad())
}

func eagerGrad(t testing.TB, n *Node) []float64 {
	grad, err := n.Grad()
	require.NoError(t, err)
	return eagerFloats(t, grad)
}

type eagerGradCase struct {
	name   string
	shapes [][]int
	f      func(in Nodes) (*Node, error)
}

func eagerGradCases() []eagerGradCase {
	un := func(f func(*Node) (*Node, error)) func(Nodes) (*Node, error) {
		return func(in Nodes) (*Node, error) { return f(in[0]) }
	}
	bin := func(f func(a, b *Node) (*Node, error)) func(Nodes) (*Node, error) {
		return func(in Nodes) (*Node, error) { return f(in[0], in[1]) }
	}
	one := [][]int{{2, 3}}
	two := [][]int{{2, 3}, {2, 3}}
	return []eagerGradCase{
		{name: "Add", shapes: two, f: bin(Add)},
		{name: "Sub", shapes: two, f: bin(Sub)},
		{name: "HadamardProd", shapes: two, f: bin(HadamardProd)},
		{name: "HadamardDiv", shapes: two, f: bin(HadamardDiv)},
		{name: "Pow", shapes: two, f: bin(Pow)},
		{name: "MatMul", shapes: [][]int{{2, 3}, {3, 4}}, f: bin(Mul)},
		{name: "MatVec", shapes: [][]int{{2, 3}, {3}}, f: bin(Mul)},
		{name: "VecDot", shapes: [][]int{{3}, {3}}, f: bin(Mul)},
		{name: "OuterProd", shapes: [][]int{{3}, {2}}, f: bin(OuterProd)},
		{name: "BatchedMatMul", shapes: [][]int{{2, 2, 3}, {2, 3, 2}}, f: func(in Nodes) (*Node, error) { return BatchedMatMul(in[0], in[1]) }},
		{name: "BroadcastAdd", shapes: [][]int{{2, 3}, {1, 3}}, f: func(in Nodes) (*Node, error) { return BroadcastAdd(in[0], in[1], nil, []byte{0}) }},
		{name: "Tanh", shapes: one, f: un(Tanh)},
		{name: "Sigmoid", shapes: one, f: un(Sigmoid)},
		{name: "Exp", shapes: one, f: un(Exp)},
		{name: "Log", shapes: one, f: un(Log)},
		{name: "Log1p", shapes: one, f: un(Log1p)},
		{name: "Sqrt", shapes: one, f: un(Sqrt)},
		{name: "Square", shapes: one, f: un(Square)},
		{name: "Softplus", shapes: one, f: un(Softplus)},
		{name: "Rectify", shapes: one, f: un(Rectify)},
		{name: "SoftMax", shapes: one, f: func(in Nodes) (*Node, error) { return SoftMax(in[0]) }},
		{name: "SumAxis", shapes: one, f: func(in Nodes) (*Node, error) { return Sum(in[0], 1) }},
		{name: "Mean", shapes: one, f: func(in Nodes) (*Node, error) { return Mean(in[0]) }},
		{name: "Transpose", shapes: one, f: func(in Nodes) (*Node, error) { return Transpose(in[0], 1, 0) }},
		{name: "Reshape", shapes: one, f: func(in Nodes) (*Node, error) { return Reshape(in[0], tensor.Shape{3, 2}) }},
		{name: "Slice", shapes: one, f: func(in Nodes) (*Node, error) { return Slice(in[0], nil, S(1)) }},
		{name: "Concat", shapes: two, f: func(in Nodes) (*Node, error) { return Concat(0, in...) }},
		{name: "Conv2d", shapes: [][]int{{1, 1, 4, 4}, {2, 1, 3, 3}}, f: func(in Nodes) (*Node, error) {
			return Conv2d(in[0], in[1], tensor.Shape{3, 3}, []int{1, 1}, []int{1, 1}, []int{1, 1})
		}},
		{name: "MaxPool2D", shapes: [][]int{{1, 1, 4, 4}}, f: func(in Nodes) (*Node, error) {
			return MaxPool2D(in[0], tensor.Shape{2, 2}, []int{0, 0}, []int{2, 2})
		}},
		{name: "SharedInput", shapes: one, f: func(in Nodes) (*Node, error) {
			a, err := Tanh(in[0])
			if err != nil {
				return nil, err
			}
			b, err := HadamardProd(a, in[0])
			if err != nil {
				return nil, err
			}
			return Add(a, b)
		}},
	}
}

// eagerCost squares before summing, so that the gradient flowing into the op under test isn't merely ones.
func eagerCost(n *Node, err error) (*Node, error) {
	if err != nil {
		return nil, err
	}
	if n, err = Square(n); err != nil || n.IsScalar() {
		return n, err
	}
	return Sum(n)
}

func TestEagerMachine_gradients(t *testing.T) {
	for _, tc := range eagerGradCases() {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			vals := make([]*tensor.Dense, len(tc.shapes))
			for i, s := range tc.shapes {
				vals[i] = eagerDense(int64(i+1), s...)
			}

			run := func() (*EagerMachine, *Node, Nodes) {
				m := NewEagerMachine()
				in := make(Nodes, len(vals))
				for i, v := range vals {
					in[i] = NodeFromAny(m.Graph(), v.Clone().(*tensor.Dense), RequiresGrad())
				}
				cost, err := eagerCost(tc.f(in))
				require.NoError(t, err)
				return m, cost, in
			}
			m, cost, in := run()
			require.NoError(t, m.Backward(cost))
			for i, n := range in {
				assert.Equal(t, vals[i].Data(), n.Value().Data(), "input %d was modified", i)
				grad, err := n.Grad()
				require.NoError(t, err)
				assert.Equal(t, n.Value().Shape().TotalSize(), grad.Shape().TotalSize())
			}

			// again, but with memory left over from the first time
			first := make([][]float64, len(in))
			for i, n := range in {
				first[i] = append([]float64(nil), eagerGrad(t, n)...)
			}
			for rep := 0; rep < 2; rep++ {
				m.ZeroGrad(in...)
				require.NoError(t, m.Backward(cost))
				for i, n := range in {
					assert.Equal(t, first[i], eagerGrad(t, n), "input %d", i)
				}
			}

			// against central differences
			const h = 1e-5
			for i := range vals {
				data := vals[i].Data().([]float64)
				got := eagerGrad(t, in[i])
				for j, orig := range data {
					data[j] = orig + h
					_, hi, _ := run()
					data[j] = orig - h
					_, lo, _ := run()
					data[j] = orig
					want := (eagerFloats(t, hi.Value())[0] - eagerFloats(t, lo.Value())[0]) / (2 * h)
					assert.InDelta(t, want, got[j], 1e-4*(1+math.Abs(want)), "input %d, element %d", i, j)
				}
			}

			// against the tape machine
			g := NewGraph()
			tin := make(Nodes, len(vals))
			for i, v := range vals {
				tin[i] = NodeFromAny(g, v.Clone().(*tensor.Dense), WithName(string(rune('a'+i))))
			}
			tcost, err := eagerCost(tc.f(tin))
			require.NoError(t, err)
			_, err = Grad(tcost, tin...)
			require.NoError(t, err)
			tm := NewTapeMachine(g, BindDualValues(tin...))
			defer tm.Close()
			require.NoError(t, tm.RunAll())
			assert.InDeltaSlice(t, eagerFloats(t, tcost.Value()), eagerFloats(t, cost.Value()), 1e-9)
			for i := range in {
				assert.InDeltaSlice(t, eagerGrad(t, tin[i]), eagerGrad(t, in[i]), 1e-9, "input %d", i)
			}
		})
	}
}

func TestEagerMachine_executesImmediately(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	x := eagerScalar(g, 3, "x")

	// the number of iterations depends on computed values
	y, steps := x, 0
	for y.Value().Data().(float64) < 100 {
		y = Must(Mul(y, x))
		steps++
	}
	assert.Equal(t, 4, steps)
	assert.Equal(t, 243.0, y.Value().Data())
	require.NoError(t, m.Backward(y))
	assert.InDelta(t, 5*81.0, eagerGrad(t, x)[0], 1e-9)

	var read Value
	Read(y, &read)
	assert.Equal(t, 243.0, read.Data())

	for _, r := range (Nodes{
		UniformRandomNode(g, Float64, 0, 1, 2, 2),
		GaussianRandomNode(g, Float64, 0, 1, 2, 2),
		BinomialRandomNode(g, Float64, 1, 0.5, 2, 2),
	}) {
		require.NotNil(t, r.Value(), "%v", r)
		assert.NotNil(t, Must(Add(r, r)).Value(), "%v", r)
	}
}

func TestEagerMachine_seesUpdatedValues(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	w := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 2})), WithName("w"))
	assert.Equal(t, []float64{1, 4}, Must(Square(w)).Value().Data())
	w.Value().Data().([]float64)[0] = 5
	assert.Equal(t, []float64{25, 4}, Must(Square(w)).Value().Data())
	require.NoError(t, Let(w, tensor.New(tensor.WithBacking([]float64{3, 3}))))
	assert.Equal(t, []float64{9, 9}, Must(Square(w)).Value().Data())

	// same name and shape, but different nodes
	w2 := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{7, 7})), WithName("w"))
	assert.Equal(t, []float64{49, 49}, Must(Square(w2)).Value().Data())
	assert.Equal(t, []float64{3, 3}, w.Value().Data())
}

func TestEagerMachine_accumulatesGrads(t *testing.T) {
	m := NewEagerMachine()
	x := eagerScalar(m.Graph(), 3, "x")
	v := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float64{1, 2})), RequiresGrad())
	y := Must(Add(Must(Square(x)), Must(Sum(v))))
	require.NoError(t, m.Backward(y))
	require.NoError(t, m.Backward(y))
	assert.Equal(t, []float64{12}, eagerGrad(t, x))
	assert.Equal(t, []float64{2, 2}, eagerGrad(t, v))
	m.ZeroGrad(x, v)
	assert.Equal(t, []float64{0}, eagerGrad(t, x))
	assert.Equal(t, []float64{0, 0}, eagerGrad(t, v))
	require.NoError(t, m.Backward(y))
	assert.Equal(t, []float64{6}, eagerGrad(t, x))
}

func TestEagerMachine_higherOrderGrad(t *testing.T) {
	m := NewEagerMachine()
	x := eagerScalar(m.Graph(), 2, "x")
	y := Must(Mul(Must(Square(x)), x))
	for _, want := range []float64{12, 12, 6} { // 3x², 6x, 6
		grads, err := Grad(y, x)
		require.NoError(t, err)
		y = grads[0]
		assert.InDelta(t, want, y.Value().Data(), 1e-9)
	}
	_, err := x.Grad()
	assert.Error(t, err, "Grad should leave the accumulated gradients alone")

	// with regards to an intermediate node
	mid := Must(Square(x))
	grads, err := m.Grad(Must(Square(mid)), mid, x)
	require.NoError(t, err)
	assert.InDelta(t, 8, grads[0].Value().Data(), 1e-9)
	assert.InDelta(t, 32, grads[1].Value().Data(), 1e-9)
}

func TestEagerMachine_noGrad(t *testing.T) {
	m := NewEagerMachine()
	x := eagerScalar(m.Graph(), 2, "x")
	var y *Node
	sentinel := errors.New("sentinel")
	assert.Equal(t, sentinel, m.NoGrad(func() error {
		y = Must(Square(x))
		return sentinel
	}))
	assert.Equal(t, 4.0, y.Value().Data())
	assert.Error(t, m.Backward(y))

	// acts as a constant from here on
	z := Must(Mul(y, x))
	require.NoError(t, m.Backward(z))
	assert.Equal(t, []float64{4}, eagerGrad(t, x))

	// leaving a nested NoGrad doesn't resume recording, but leaving the outermost one does
	m.ZeroGrad(x)
	require.NoError(t, m.NoGrad(func() error {
		if err := m.NoGrad(func() error { return nil }); err != nil {
			return err
		}
		y = Must(Square(x))
		return nil
	}))
	assert.Error(t, m.Backward(y))
	require.NoError(t, m.Backward(Must(Square(x))))
	assert.Equal(t, []float64{4}, eagerGrad(t, x))
}

func TestEagerMachine_nodesSurviveReuse(t *testing.T) {
	m := NewEagerMachine()
	x := eagerScalar(m.Graph(), 1, "x")
	a := Must(Add(x, NewConstant(1.0)))
	l := Must(Log(a)) // stabilization would've destroyed a
	require.Equal(t, 2.0, a.Value().Data())
	require.NoError(t, m.Backward(Must(Mul(l, a)))) // d((x+1)ln(x+1)) = ln(x+1) + 1
	assert.InDelta(t, math.Log(2)+1, eagerGrad(t, x)[0], 1e-9)

	// the slice passed to an op may be reused by the caller
	p := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float64{1, 2})), RequiresGrad())
	q := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float64{3, 4})), RequiresGrad())
	parts := Nodes{p, q}
	c := Must(Concat(0, parts...))
	parts[0], parts[1] = nil, nil
	require.NoError(t, m.Backward(Must(Sum(Must(Square(c))))))
	assert.Equal(t, []float64{2, 4}, eagerGrad(t, p))
	assert.Equal(t, []float64{6, 8}, eagerGrad(t, q))
}

func TestEagerMachine_errors(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	x := eagerScalar(g, 2, "x")

	_, err := Square(NewScalar(g, Float64, WithName("unbound")))
	assert.Error(t, err)
	assert.Error(t, m.Backward(Must(Square(NewScalar(g, Float64, WithValue(1.0))))), "no RequiresGrad")
	assert.Error(t, m.Backward(NodeFromAny(g, eagerDense(1, 2), RequiresGrad())), "not a scalar")
	assert.Error(t, NewEagerMachine().Backward(Must(Square(x))), "wrong machine")
	_, err = m.Grad(Must(Square(x)), eagerScalar(g, 1, "unrelated"))
	assert.Error(t, err)
	_, err = Backpropagate(Nodes{x}, Nodes{x}, Nodes{x})
	assert.Error(t, err)
	_, _, err = Compile(g)
	assert.Error(t, err)
	assert.Panics(t, func() { Set(x, x) })

	nan := NewEagerMachine(WithNaNWatch(), WithInfWatch())
	_, err = Log(eagerScalar(nan.Graph(), -1, "x"))
	assert.Error(t, err)
	_, err = Log(eagerScalar(nan.Graph(), 0, "x"))
	assert.Error(t, err)
}

func TestEagerMachine_dropoutEvalMode(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	x := NodeFromAny(m.Graph(), tensor.Ones(Float64, 100), RequiresGrad())
	assert.Equal(t, x.Value().Data(), Must(Dropout(x, 0.5)).Value().Data())

	m.SetEvalMode(false)
	y := Must(Dropout(x, 0.5))
	assert.NotEqual(t, x.Value().Data(), y.Value().Data())
	require.NoError(t, m.Backward(Must(Sum(y))))
	assert.Equal(t, y.Value().Data(), eagerGrad(t, x)) // x is ones, so the mask is both the output and the gradient
}

func TestEagerMachine_batchNorm(t *testing.T) {
	val := eagerDense(1, 4, 2)
	build := func(g *ExprGraph, opts ...NodeConsOpt) (cost *Node, in Nodes, op *BatchNormOp) {
		mk := func(name string, v *tensor.Dense) *Node {
			return NodeFromAny(g, v, append([]NodeConsOpt{WithName(name)}, opts...)...)
		}
		in = Nodes{mk("x", val.Clone().(*tensor.Dense)), mk("s", eagerDense(2, 4, 2)), mk("b", eagerDense(3, 4, 2))}
		y, _, _, op, err := BatchNorm(in[0], in[1], in[2], 0.9, 1e-5)
		require.NoError(t, err)
		return Must(Sum(Must(Square(y)))), in, op
	}

	m := NewEagerMachine()
	cost, in, op := build(m.Graph(), RequiresGrad())
	require.NoError(t, m.Backward(cost))

	g := NewGraph()
	tcost, tin, _ := build(g)
	_, err := Grad(tcost, tin...)
	require.NoError(t, err)
	tm := NewTapeMachine(g, BindDualValues(tin...))
	defer tm.Close()
	require.NoError(t, tm.RunAll())
	assert.InDeltaSlice(t, eagerFloats(t, tcost.Value()), eagerFloats(t, cost.Value()), 1e-9)
	for i := range in {
		assert.InDeltaSlice(t, eagerGrad(t, tin[i]), eagerGrad(t, in[i]), 1e-9, "input %d", i)
	}

	// the op carries the statistics over to evaluation
	m.SetEvalMode(true)
	a := Must(ApplyOp(op, in[0]))
	b := Must(ApplyOp(op, in[0]))
	assert.Equal(t, a.Value().Data(), b.Value().Data())
	assert.False(t, hasNaN(a.Value(), CPU))
}

// xor isn't linearly separable, so solving it takes working gradients through both layers.
func TestEagerMachine_training(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	r := rand.New(rand.NewSource(1))
	param := func(shape ...int) *Node {
		data := make([]float64, tensor.Shape(shape).TotalSize())
		for i := range data {
			data[i] = r.NormFloat64()
		}
		return NodeFromAny(g, tensor.New(tensor.WithShape(shape...), tensor.WithBacking(data)), RequiresGrad())
	}
	w1, b1, w2 := param(2, 8), param(1, 8), param(8, 1)
	model := NodesToValueGrads(Nodes{w1, b1, w2})
	solver := NewAdamSolver(WithLearnRate(0.05))

	xs := tensor.New(tensor.WithShape(4, 2), tensor.WithBacking([]float64{0, 0, 0, 1, 1, 0, 1, 1}))
	ys := tensor.New(tensor.WithShape(4, 1), tensor.WithBacking([]float64{0, 1, 1, 0}))
	var loss float64
	for i := 0; i < 500; i++ {
		x, y := NodeFromAny(g, xs), NodeFromAny(g, ys)
		h := Must(Tanh(Must(BroadcastAdd(Must(Mul(x, w1)), b1, nil, []byte{0}))))
		cost := Must(Mean(Must(Square(Must(Sub(Must(Mul(h, w2)), y))))))
		loss = cost.Value().Data().(float64)
		require.NoError(t, m.Backward(cost))
		require.NoError(t, solver.Step(model))
	}
	assert.Less(t, loss, 1e-3)
}

func TestEagerMachine_releasesHistory(t *testing.T) {
	m := NewEagerMachine()
	x := NodeFromAny(m.Graph(), eagerDense(1, 2, 2), RequiresGrad())
	collected := make(chan struct{}, 1)
	func() {
		mid := Must(Tanh(x))
		runtime.SetFinalizer(mid, func(*Node) { collected <- struct{}{} })
		require.NoError(t, m.Backward(Must(Sum(mid))))
	}()
	assert.Empty(t, m.Graph().AllNodes())

	deadline := time.After(5 * time.Second)
	for {
		runtime.GC()
		select {
		case <-collected:
			runtime.KeepAlive(m)
			runtime.KeepAlive(x)
			return
		case <-deadline:
			t.Fatal("the history of a computation is still reachable after its results are gone")
		case <-time.After(10 * time.Millisecond):
		}
	}
}

// The memory that Backward reuses must not be shared with anything that the user can get a hold of.
func TestEagerMachine_recyclingIsInvisible(t *testing.T) {
	m := NewEagerMachine()
	x := NodeFromAny(m.Graph(), eagerDense(1, 3, 3), RequiresGrad())
	f := func(scale float64) *Node {
		h := Must(Tanh(Must(Mul(x, x))))
		return Must(Sum(Must(HadamardProd(Must(HadamardProd(h, h)), NewConstant(scale)))))
	}

	grads, err := m.Grad(f(1), x)
	require.NoError(t, err)
	want := append([]float64(nil), eagerFloats(t, grads[0].Value())...)

	mid := Must(Tanh(x))
	midWant := append([]float64(nil), eagerFloats(t, mid.Value())...)
	require.NoError(t, m.Backward(f(1)))
	assert.InDeltaSlice(t, want, eagerGrad(t, x), 1e-12)
	held, err := x.Grad()
	require.NoError(t, err)
	assert.NotEmpty(t, m.free)
	for _, bufs := range m.free {
		for _, buf := range bufs {
			for _, v := range []Value{held, x.Value(), mid.Value(), grads[0].Value()} {
				assert.NotEqual(t, v.Uintptr(), buf.Uintptr())
			}
		}
	}

	// another input, going through the same shapes with different values
	other := NodeFromAny(m.Graph(), eagerDense(2, 3, 3), RequiresGrad())
	require.NoError(t, m.Backward(Must(Sum(Must(Tanh(Must(Mul(other, other))))))))
	assert.InDeltaSlice(t, want, eagerGrad(t, x), 1e-12)
	assert.Equal(t, want, eagerFloats(t, grads[0].Value()))
	assert.Equal(t, midWant, eagerFloats(t, mid.Value()))

	// a failure halfway doesn't poison the next one
	require.Error(t, m.Backward(x))
	m.ZeroGrad(x)
	require.NoError(t, m.Backward(f(2)))
	for i := range want {
		assert.InDelta(t, 2*want[i], eagerGrad(t, x)[i], 1e-12)
	}
	m.Reset()
	assert.Empty(t, m.free)
}

// Cached types must not let through what would've been refused otherwise.
func TestEagerMachine_typeCache(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	a := NodeFromAny(g, eagerDense(1, 2, 3))
	f32 := NodeFromAny(g, tensor.New(tensor.WithShape(2, 3), tensor.Of(Float32)))
	for i := 0; i < 2; i++ {
		_, err := Add(a, f32)
		assert.Error(t, err)
		for _, tc := range []struct {
			along []int
			dims  int
		}{{[]int{0}, 1}, {[]int{1}, 1}, {[]int{0, 1}, 0}} {
			assert.Equal(t, tc.dims, Must(Sum(a, tc.along...)).Dims())
		}
		assert.Equal(t, 1, Must(Reshape(a, tensor.Shape{6})).Dims())
		assert.Equal(t, 3, Must(Reshape(a, tensor.Shape{1, 2, 3})).Dims())
		assert.Equal(t, Float64, Must(Gt(a, a, true)).Dtype())
		assert.Equal(t, Bool, Must(Gt(a, a, false)).Dtype())
	}
}

func TestEagerMachine_gradWithoutNodes(t *testing.T) {
	m := NewEagerMachine()
	x := NewScalar(m.Graph(), Float64, WithValue(3.0), RequiresGrad())
	_, err := Grad(Must(Square(x)))
	require.Error(t, err)
}

func TestEagerMachine_WithSerialOpsParityAndPool(t *testing.T) {
	// Large enough (> parallelFor grains & qgemm 1<<17 threshold) so non-serial
	// mode genuinely dispatches parallel work while serial mode stays on-thread.
	const rows, inDim, outDim = 256, 256, 256
	wData := make([]float32, outDim*inDim)
	for i := range wData {
		wData[i] = float32((i%11)-5) * 0.05
	}
	bData := make([]float32, outDim)
	for i := range bData {
		bData[i] = float32(i%5) * 0.05
	}
	qw, err := PackQWeights(
		tensor.New(tensor.WithShape(outDim, inDim), tensor.WithBacking(wData)),
		tensor.New(tensor.WithShape(outDim), tensor.WithBacking(bData)),
	)
	require.NoError(t, err)

	scaleData := make([]float32, inDim)
	biasData := make([]float32, inDim)
	for i := range scaleData {
		scaleData[i] = 1.0 + float32(i%7)*0.02
		biasData[i] = float32(i%5) * 0.01
	}
	xData := make([]float32, rows*inDim)
	for i := range xData {
		xData[i] = float32((i%9)-4) * 0.25
	}

	run := func(serial bool) ([]float32, *EagerMachine) {
		opts := []VMOpt{EvalMode()}
		if serial {
			opts = append(opts, WithSerialOps())
		}
		m := NewEagerMachine(opts...)
		g := m.Graph()
		scale := NodeFromAny(g, tensor.New(tensor.WithShape(inDim), tensor.WithBacking(append([]float32(nil), scaleData...))))
		bias := NodeFromAny(g, tensor.New(tensor.WithShape(inDim), tensor.WithBacking(append([]float32(nil), biasData...))))
		var out []float32
		err := m.NoGrad(func() error {
			x := NodeFromAny(g, tensor.New(tensor.WithShape(rows, inDim), tensor.WithBacking(append([]float32(nil), xData...))))
			h1, err := RMSNorm(x, scale, 1e-5)
			if err != nil {
				return err
			}
			h2, err := LayerNorm(h1, scale, bias, 1e-5)
			Release(h1)
			if err != nil {
				return err
			}
			h3, err := QLinear(h2, qw, false)
			Release(h2)
			if err != nil {
				return err
			}
			h4, err := SiLU(h3)
			Release(h3)
			if err != nil {
				return err
			}
			h5, err := GELU(h4)
			Release(h4)
			if err != nil {
				return err
			}
			h6, err := Rectify(h5)
			Release(h5)
			if err != nil {
				return err
			}
			h7, err := AddReLU(h6, x)
			Release(h6)
			if err != nil {
				return err
			}
			out = append([]float32(nil), h7.Value().(*tensor.Dense).Float32s()...)
			Release(h7)
			return nil
		})
		require.NoError(t, err)
		return out, m
	}

	want, mPar := run(false)
	got, mSer := run(true)
	require.Equal(t, len(want), len(got))
	for i := range want {
		assert.InDelta(t, want[i], got[i], 1e-4, "idx %d", i)
	}
	assert.True(t, mSer.serialOps)
	assert.False(t, mPar.serialOps)

	// Verify power-of-2 NoGrad pool activates only after first Release, recycles
	// backing memory across non-power-of-2 sizes in the same bucket, preserves
	// full capacity across Reshape views, and never recycles stale origBuf after
	// UnsafeLet.
	mPool := NewEagerMachine(EvalMode(), WithSerialOps())
	g := mPool.Graph()
	err = mPool.NoGrad(func() error {
		// Before any Release, outputs allocate exact size (no 2x pow2 bloat).
		x0 := NodeFromAny(g, tensor.New(tensor.WithShape(300), tensor.WithBacking(make([]float32, 300))))
		y0, err := SiLU(x0)
		if err != nil {
			return err
		}
		if y0.origBuf != nil {
			t.Fatalf("expected no pow2 prealloc before first Release, got origBuf=%T", y0.origBuf)
		}
		Release(y0)

		// After first Release, pow2 rounding activates for subsequent allocations.
		x1 := NodeFromAny(g, tensor.New(tensor.WithShape(300), tensor.WithBacking(make([]float32, 300))))
		y1, err := SiLU(x1)
		if err != nil {
			return err
		}
		// Release y1's warm 300-cap buffer, then allocate a fresh 301-elem node
		// which misses the 300-cap buffer and allocates a 512-cap pow2 buffer.
		Release(y1)
		x1b := NodeFromAny(g, tensor.New(tensor.WithShape(301), tensor.WithBacking(make([]float32, 301))))
		y1b, err := SiLU(x1b)
		if err != nil {
			return err
		}
		ptr1 := denseBasePtr(y1b.Value())

		// Zero-copy Reshape view must inherit origBuf so releasing parent first
		// still returns full 512-elem capacity to the pool.
		view, err := Reshape(y1b, tensor.Shape{1, 301})
		if err != nil {
			return err
		}
		Release(y1b)
		Release(view)

		x2 := NodeFromAny(g, tensor.New(tensor.WithShape(450), tensor.WithBacking(make([]float32, 450))))
		y2, err := SiLU(x2)
		if err != nil {
			return err
		}
		ptr2 := denseBasePtr(y2.Value())
		if ptr1 != ptr2 {
			t.Fatalf("expected pow2 bucket reuse across 301 -> view -> 450 elems, got %#x != %#x", ptr1, ptr2)
		}

		// UnsafeLet replacing a node's bound value must NOT recycle its old origBuf
		// when a view still references that old buffer.
		liveView, err := Reshape(y2, tensor.Shape{1, 450})
		if err != nil {
			return err
		}
		sentinel := make([]float32, 450)
		for i := range sentinel {
			sentinel[i] = 7.5
		}
		copy(liveView.Value().(*tensor.Dense).Float32s(), sentinel)
		other := tensor.New(tensor.WithShape(450), tensor.WithBacking(make([]float32, 450)))
		UnsafeLet(y2, other)
		Release(y2)
		// Allocate a fresh 450-elem op: it must NOT overwrite liveView.
		y3, err := SiLU(x2)
		if err != nil {
			return err
		}
		if got := liveView.Value().(*tensor.Dense).Float32s()[0]; got != 7.5 {
			t.Fatalf("liveView corrupted after UnsafeLet+Release: got %v, want 7.5", got)
		}
		Release(y3)
		Release(liveView)

		// Unbind must clear origBuf alongside boundTo.
		y4, err := SiLU(x2)
		if err != nil {
			return err
		}
		Unbind(y4)
		if y4.origBuf != nil || y4.boundTo != nil {
			t.Fatalf("Unbind did not clear boundTo/origBuf")
		}
		return nil
	})
	require.NoError(t, err)
	assert.NotEmpty(t, mPool.freeF32)

	// Verify float64 Rectify also runs cleanly in serial mode.
	err = mPool.NoGrad(func() error {
		d64 := make([]float64, 16384)
		for i := range d64 {
			d64[i] = float64(i%7 - 3)
		}
		xf64 := NodeFromAny(g, tensor.New(tensor.WithShape(16384), tensor.WithBacking(d64)))
		yf64, err := Rectify(xf64)
		if err != nil {
			return err
		}
		out := yf64.Value().(*tensor.Dense).Float64s()
		for i, v := range d64 {
			want := v
			if want < 0 {
				want = 0
			}
			if out[i] != want {
				t.Fatalf("Rectify f64[%d] = %v, want %v", i, out[i], want)
			}
		}
		Release(yf64)
		return nil
	})
	require.NoError(t, err)
}
