package gorgonia

import (
	"fmt"
	"hash"
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/chewxy/hm"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// poison makes any use of memory after it was recycled visible in the results
func poison(backing interface{}) {
	switch b := backing.(type) {
	case []float64:
		for i := range b {
			b[i] = math.NaN()
		}
	case []float32:
		for i := range b {
			b[i] = float32(math.NaN())
		}
	case []int32:
		for i := range b {
			b[i] = -12345
		}
	}
}

// randomGraph creates a graph out of random operations. The cost depends on all of them, but mostly not directly, so that
// there are results that aren't needed for long.
func randomGraph(r *rand.Rand, dt tensor.Dtype) (g *ExprGraph, cost *Node, inputs, all Nodes) {
	g = NewGraph()
	newInput := func(shape ...int) {
		in := NewTensor(g, dt, len(shape), WithShape(shape...), WithName(fmt.Sprintf("in%d", len(inputs))), WithInit(Uniform(-1, 1)))
		inputs = append(inputs, in)
	}
	newInput(2, 3)
	newInput(3, 2)
	newInput(3, 3)
	newInput(3)
	all = append(all, inputs...)

	pick := func(ok func(n *Node) bool) *Node {
		for {
			if n := all[r.Intn(len(all))]; ok(n) {
				return n
			}
		}
	}
	matrix := func(n *Node) bool { return n.Dims() == 2 }
	like := func(a *Node) *Node { return pick(func(n *Node) bool { return n.Shape().Eq(a.Shape()) }) }
	var two interface{} = 2.0
	if dt == Float32 {
		two = float32(2)
	}

	for i, count := 0, 5+r.Intn(20); i < count; i++ {
		a := pick(func(*Node) bool { return true })
		m := pick(matrix)
		var n *Node
		switch r.Intn(18) {
		case 0:
			n = Must(Square(a))
		case 1:
			n = Must(Tanh(a))
		case 2:
			n = Must(Sigmoid(a))
		case 3:
			n = Must(Cos(a))
		case 4:
			n = Must(Neg(a))
		case 5, 6:
			n = Must(Reshape(m, tensor.Shape{m.Shape()[1], m.Shape()[0]}))
		case 7:
			n = Must(Transpose(m, 1, 0))
		case 8:
			n = Must(HadamardProd(a, like(a)))
		case 9:
			n = Must(Sub(a, like(a)))
		case 10:
			b := pick(func(n *Node) bool { return matrix(n) && n.Shape()[0] == m.Shape()[1] })
			n = Must(Tanh(Must(Mul(m, b))))
		case 11:
			w := pick(func(n *Node) bool { return matrix(n) && n.Shape()[1] == 3 })
			n = Must(Mul(w, inputs[3]))
		case 12:
			n = Must(Sub(NewConstant(two), a))
		case 13:
			n = Must(Mul(a, Must(Tanh(Must(Sum(a))))))
		case 14:
			n = Must(Sum(m, r.Intn(2)))
		case 15:
			n = Must(Max(m, r.Intn(2)))
		case 16:
			n = Must(Mul(Must(SizeOf(0, a)), a))
		default:
			n = Must(Add(a, like(a)))
		}
		all = append(all, n)
	}
	for _, n := range all {
		if !n.isRoot() && r.Intn(10) > 0 {
			continue
		}
		if s := Must(Sum(n)); cost == nil {
			cost = s
		} else {
			cost = Must(Add(cost, s))
		}
	}
	return
}

func floatsOf(t *testing.T, v Value) (retVal []float64) {
	switch d := v.Data().(type) {
	case []float64:
		return append(retVal, d...)
	case []float32:
		for _, f := range d {
			retVal = append(retVal, float64(f))
		}
	case float64:
		return []float64{d}
	case float32:
		return []float64{float64(d)}
	default:
		t.Fatalf("Unexpected %T", d)
	}
	return
}

// evalAlone executes every operation by itself, on copies of its inputs, so that no memory is shared.
func evalAlone(t *testing.T, n *Node, results map[*Node]Value) Value {
	if v, ok := results[n]; ok {
		return v
	}
	var v Value
	var err error
	if n.isArg() {
		v, err = CloneValue(n.Value())
	} else {
		inputs := make([]Value, len(n.children))
		for i, child := range n.children {
			if inputs[i], err = CloneValue(evalAlone(t, child, results)); err != nil {
				t.Fatal(err)
			}
		}
		v, err = n.op.Do(inputs...)
	}
	if err != nil {
		t.Fatal(err)
	}
	results[n] = v
	return v
}

func TestWithMemoryReuse_randomGraphs(t *testing.T) {
	var recycled, dropped int
	for seed := int64(0); seed < 300; seed++ {
		for _, dt := range []tensor.Dtype{Float64, Float32} {
			for _, withGrad := range []bool{false, true} {
				desc := fmt.Sprintf("seed %d, %v, gradient: %t", seed, dt, withGrad)
				r := rand.New(rand.NewSource(seed))
				g, cost, inputs, all := randomGraph(r, dt)
				keep := all[r.Intn(len(all))]
				var read Value
				readNode := all[r.Intn(len(all))]
				Read(readNode, &read)
				required := append(Nodes{cost, keep}, inputs...)
				if withGrad {
					grads, err := Grad(cost, inputs...)
					if err != nil {
						t.Fatalf("%v: %v", desc, err)
					}
					required = append(required, grads...)
				}

				expected := make(map[*Node]Value)
				for _, n := range g.AllNodes() {
					if !n.isStmt {
						evalAlone(t, n, expected)
					}
				}
				check := func(what string, n *Node, got Value) {
					want := floatsOf(t, expected[n])
					for i, f := range floatsOf(t, got) {
						tolerance := 1e-9
						if dt == Float32 {
							tolerance = 2e-3
						}
						if !(math.Abs(f-want[i]) <= tolerance*(1+math.Abs(want[i]))) {
							t.Fatalf("%v: %v is %v, expected %v", desc, what, got, expected[n])
						}
					}
				}

				m := NewTapeMachine(g, WithMemoryReuse(keep))
				m.mem.onRecycle = func(backing interface{}) { recycled++; poison(backing) }
				for run := 0; run < 3; run++ {
					if err := m.RunAll(); err != nil {
						t.Fatalf("%v: %v", desc, err)
					}
					for _, n := range required {
						if n.Value() == nil {
							if m.p.df.replacements[n] != n {
								continue // only the node that replaces it has a value, with or without memory reuse
							}
							t.Fatalf("%v: no value for %v", desc, n)
						}
					}
					check("read", readNode, read)
					for _, n := range g.AllNodes() {
						if n.isStmt {
							continue
						}
						if n.Value() == nil {
							dropped++
							continue
						}
						check(n.String(), n, n.Value())
					}
					m.Reset()
				}
				m.Close()
			}
		}
	}
	if recycled == 0 || dropped == 0 {
		t.Errorf("Expected memory to be reused. Recycled: %d, dropped: %d", recycled, dropped)
	}
}

// The gradient of b is also used to compute the gradient of w. It has to remain available nevertheless.
func TestWithMemoryReuse_keepsUsedGradients(t *testing.T) {
	for _, opts := range [][]VMOpt{{WithMemoryReuse()}, {WithMemoryReuse(), BindDualValues()}, {TraceExec(), WithMemoryReuse()}} {
		c := require.New(t)
		g := NewGraph()
		newInput := func(name string, backing ...float64) *Node {
			return NewVector(g, Float64, WithName(name), WithShape(3), WithValue(tensor.New(tensor.WithBacking(backing))))
		}
		x, w, b := newInput("x", 1, 2, 3), newInput("w", 4, 5, 6), newInput("b", 7, 8, 9)
		hidden := Must(HadamardProd(w, x))
		cost := Must(Sum(Must(Square(Must(Add(hidden, b))))))
		grads, err := Grad(cost, w, b)
		c.NoError(err)

		m := NewTapeMachine(g, opts...)
		defer m.Close()
		c.NoError(m.RunAll())
		c.Equal(11.0*11+18*18+27*27, cost.Value().Data())
		c.False(grads[1].isRoot())
		for i, expected := range [][]float64{{22, 72, 162}, {22, 36, 54}} {
			c.Equal(expected, grads[i].Value().Data())
			grad, err := Nodes{w, b}[i].Grad()
			c.NoError(err)
			c.Equal(expected, grad.Data())
		}
		if !m.trace() {
			c.Nil(hidden.Value())
		}
	}
}

func Test_elemUnaryOp_UsePreallocDo(t *testing.T) {
	for _, dt := range []tensor.Dtype{Float64, Float32} {
		for _, typ := range []ʘUnaryOperatorType{absOpType, signOpType, ceilOpType, floorOpType, sinOpType, cosOpType, expOpType,
			lnOpType, log2OpType, negOpType, squareOpType, sqrtOpType, inverseOpType, inverseSqrtOpType, cubeOpType, tanhOpType,
			sigmoidOpType, log1pOpType, expm1OpType, softplusOpType} {
			c := require.New(t)
			op := newElemUnaryOp(typ, NewVector(NewGraph(), dt, WithShape(4)))
			in := tensor.New(tensor.WithBacking(tensor.Range(dt, 1, 5)))
			original := in.Clone().(*tensor.Dense)
			expected, err := op.Do(original)
			c.NoError(err)

			prealloc := tensor.New(tensor.Of(dt), tensor.WithShape(4))
			poison(prealloc.Data())
			v, err := op.UsePreallocDo(prealloc, in)
			c.NoError(err)
			c.Equal(expected.Data(), v.Data(), "%v", op)
			c.Equal(prealloc.Uintptr(), v.Uintptr(), "%v should use the preallocated memory", op)
			c.Equal(original.Data(), in.Data(), "%v should not change its input", op)
		}
	}
}

func TestWithMemoryReuse_heldMemory(t *testing.T) {
	const size, layers = 500 * 1000, 20
	held := func(opts ...VMOpt) float64 {
		g := NewGraph()
		x := NewMatrix(g, Float64, WithShape(500, 1000), WithInit(Ones()), WithName("x"))
		n := x
		for i := 0; i < layers; i++ {
			n = Must(Tanh(Must(Add(n, x))))
		}
		if _, err := Grad(Must(Sum(n)), x); err != nil {
			t.Fatal(err)
		}
		m := NewTapeMachine(g, opts...)
		defer m.Close()

		heap := func() float64 {
			for i := 0; i < 3; i++ { // the memory in a sync.Pool or with a finalizer takes more than one cycle to be collected
				runtime.GC()
			}
			var stats runtime.MemStats
			runtime.ReadMemStats(&stats)
			return float64(stats.HeapAlloc)
		}
		before := heap()
		for i := 0; i < 4; i++ {
			if err := m.RunAll(); err != nil {
				t.Fatal(err)
			}
			m.Reset()
		}
		after := heap()
		runtime.KeepAlive(g)
		return (after - before) / (size * 8)
	}

	without, with := held(), held(WithMemoryReuse())
	t.Logf("matrices held after running: %.1f, with memory reuse: %.1f", without, with)
	if with > without/2 {
		t.Errorf("Expected less memory to be held. Without memory reuse: %.1f matrices, with: %.1f", without, with)
	}
}

func TestWithMemoryReuse_training(t *testing.T) {
	train := func(opts ...VMOpt) (weights []float64) {
		c := require.New(t)
		r := rand.New(rand.NewSource(1))
		random := func(shape ...int) *tensor.Dense {
			backing := make([]float64, tensor.Shape(shape).TotalSize())
			for i := range backing {
				backing[i] = r.NormFloat64()
			}
			return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(backing))
		}
		g := NewGraph()
		x := NewMatrix(g, Float64, WithShape(8, 4), WithName("x"))
		y := NewMatrix(g, Float64, WithShape(8, 2), WithName("y"))
		w0 := NewMatrix(g, Float64, WithShape(4, 6), WithName("w0"), WithValue(random(4, 6)))
		w1 := NewMatrix(g, Float64, WithShape(6, 2), WithName("w1"), WithValue(random(6, 2)))
		pred := Must(Mul(Must(Rectify(Must(Mul(x, w0)))), w1))
		cost := Must(Mean(Must(Square(Must(Sub(pred, y))))))
		_, err := Grad(cost, w0, w1)
		c.NoError(err)

		m := NewTapeMachine(g, opts...)
		defer m.Close()
		solver := NewAdamSolver(WithLearnRate(0.01))
		for i := 0; i < 30; i++ {
			c.NoError(Let(x, random(8, 4)))
			c.NoError(Let(y, random(8, 2)))
			c.NoError(m.RunAll())
			c.NotNil(cost.Value())
			c.NoError(solver.Step(NodesToValueGrads(Nodes{w0, w1})))
			m.Reset()
		}
		return append(floatsOf(t, w0.Value()), floatsOf(t, w1.Value())...)
	}

	expected := train(BindDualValues())
	require.Equal(t, expected, train(BindDualValues(), WithMemoryReuse()))
}

// addOneOp is an op that the package doesn't know
type addOneOp struct {
	prealloced *int // counts the calls of UsePreallocDo
}

func (op addOneOp) Arity() int { return 1 }
func (op addOneOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}
func (op addOneOp) InferShape(in ...DimSizer) (tensor.Shape, error) {
	return in[0].(tensor.Shape).Clone(), nil
}
func (op addOneOp) ReturnsPtr() bool      { return false }
func (op addOneOp) CallsExtern() bool     { return false }
func (op addOneOp) OverwritesInput() int  { return -1 }
func (op addOneOp) WriteHash(h hash.Hash) { h.Write([]byte(op.String())) }
func (op addOneOp) Hashcode() uint32      { return simpleHash(op) }
func (op addOneOp) String() string        { return "addOne" }

func (op addOneOp) Do(in ...Value) (Value, error) {
	return op.write(tensor.New(tensor.WithShape(in[0].Shape().Clone()...), tensor.Of(in[0].Dtype())), in[0])
}
func (op addOneOp) UsePreallocDo(prealloc Value, in ...Value) (Value, error) {
	*op.prealloced++
	return op.write(prealloc, in[0])
}
func (op addOneOp) write(out, in Value) (Value, error) {
	for i, f := range in.Data().([]float64) {
		out.Data().([]float64)[i] = f + 1
	}
	return out, nil
}

// markedAddOneOp is the same, but takes part in the reuse of memory
type markedAddOneOp struct{ addOneOp }

func (op markedAddOneOp) OwnsResult() bool { return true }

func TestWithMemoryReuse_customOp(t *testing.T) {
	for _, marked := range []bool{false, true} {
		t.Run(fmt.Sprintf("marked %v", marked), func(t *testing.T) {
			var prealloced int
			var op Op = addOneOp{&prealloced}
			if marked {
				op = markedAddOneOp{addOneOp{&prealloced}}
			}

			g := NewGraph()
			x := NewVector(g, Float64, WithShape(3), WithValue(tensor.New(tensor.WithBacking([]float64{1, 2, 3}))))
			early := Must(ApplyOp(op, x))
			n := early
			for i := 0; i < 5; i++ {
				n = Must(ApplyOp(op, n))
			}
			out := Must(Add(n, early)) // early has to survive all the others

			m := NewTapeMachine(g, WithMemoryReuse())
			defer m.Close()
			recycled := 0
			m.mem.onRecycle = func(backing interface{}) {
				recycled++
				poison(backing)
			}
			for i := 0; i < 3; i++ {
				require.NoError(t, m.RunAll())
				require.Equal(t, []float64{9, 11, 13}, out.Value().Data())
				require.Equal(t, []float64{1, 2, 3}, x.Value().Data())
				m.Reset()
			}
			if marked {
				require.NotZero(t, prealloced)
				require.NotZero(t, recycled)
			} else {
				require.Zero(t, prealloced)
				require.Zero(t, recycled)
			}
		})
	}
}

// The ops that are loops over slices write to recycled memory too, and overwrite everything in it
func TestWithMemoryReuse_kernels(t *testing.T) {
	shape := tensor.Shape{2, 4, 6, 6}
	random := func(seed int64, shape ...int) *tensor.Dense {
		r := rand.New(rand.NewSource(seed))
		data := make([]float32, tensor.Shape(shape).TotalSize())
		for i := range data {
			data[i] = float32(r.NormFloat64())
		}
		return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(data))
	}
	run := func(opts func(keep ...*Node) []VMOpt, onRecycle func(interface{})) (results [][]float32) {
		g := NewGraph()
		x := NodeFromAny(g, random(1, shape...), WithName("x"))
		w := NodeFromAny(g, random(2, 4, 4, 3, 3), WithName("w"))
		bias := NodeFromAny(g, random(3, 4), WithName("bias"))
		scale := NodeFromAny(g, random(4, 6), WithName("scale"))
		offset := NodeFromAny(g, random(5, 6), WithName("offset"))
		one := []int{1, 1}

		n := x
		for i := 0; i < 3; i++ {
			n = Must(GroupedConv2d(n, w, bias, one, one, one, 1))
			n = Must(Rectify(n))
			n = Must(MaxPool2D(n, tensor.Shape{3, 3}, one, one))
			n = Must(LayerNorm(n, scale, offset, 1e-5))
			n = Must(GELU(n))
			n = Must(AddReLU(n, x))
			n = Must(Transpose(Must(Transpose(n, 0, 2, 3, 1)), 0, 3, 1, 2))
		}
		grads, err := Grad(Must(Sum(n)), x, w, bias, scale, offset)
		require.NoError(t, err)

		keep := append(Nodes{n}, grads...)
		m := NewTapeMachine(g, opts(keep...)...)
		defer m.Close()
		if onRecycle != nil {
			m.mem.onRecycle = onRecycle
		}
		for i := 0; i < 3; i++ {
			require.NoError(t, m.RunAll())
			for _, k := range keep {
				results = append(results, append([]float32(nil), k.Value().Data().([]float32)...))
			}
			m.Reset()
		}
		return results
	}

	recycled := 0
	expected := run(func(...*Node) []VMOpt { return nil }, nil)
	actual := run(func(keep ...*Node) []VMOpt { return []VMOpt{WithMemoryReuse(keep...)} }, func(backing interface{}) {
		if len(backing.([]float32)) == shape.TotalSize() {
			recycled++
		}
		poison(backing)
	})
	require.Equal(t, expected, actual)
	require.Greater(t, recycled, 3*18) // at least all but the last of the ops of the forward pass, in each of the runs
}

// castOp converts to float32 or int32
type castOp struct{ to tensor.Dtype }

func (op castOp) Arity() int { return 1 }
func (op castOp) Type() hm.Type {
	from := Float32
	if op.to == Float32 {
		from = Int32
	}
	return hm.NewFnType(TensorType{Dims: 1, Of: from}, TensorType{Dims: 1, Of: op.to})
}
func (op castOp) InferShape(in ...DimSizer) (tensor.Shape, error) {
	return in[0].(tensor.Shape).Clone(), nil
}
func (op castOp) ReturnsPtr() bool      { return false }
func (op castOp) CallsExtern() bool     { return false }
func (op castOp) OverwritesInput() int  { return -1 }
func (op castOp) WriteHash(h hash.Hash) { h.Write([]byte(op.String())) }
func (op castOp) Hashcode() uint32      { return simpleHash(op) }
func (op castOp) String() string        { return "castTo" + op.to.String() }
func (op castOp) OwnsResult() bool      { return true }

func (op castOp) Do(in ...Value) (Value, error) {
	return op.UsePreallocDo(tensor.New(tensor.Of(op.to), tensor.WithShape(in[0].Shape()...)), in...)
}

func (op castOp) UsePreallocDo(prealloc Value, in ...Value) (Value, error) {
	if op.to == Float32 {
		for i, v := range in[0].Data().([]int32) {
			prealloc.Data().([]float32)[i] = float32(v)
		}
	} else {
		for i, v := range in[0].Data().([]float32) {
			prealloc.Data().([]int32)[i] = int32(v)
		}
	}
	return prealloc, nil
}

// One block of memory is enough for results of different sizes, and there are blocks for types other than floats.
func TestWithMemoryReuse_blocks(t *testing.T) {
	g := NewGraph()
	n := NewMatrix(g, Float32, WithName("x"), WithShape(6, 4), WithValue(tensor.New(tensor.WithShape(6, 4), tensor.WithBacking(tensor.Range(Float32, 0, 24)))))
	for _, size := range []int{4, 2, 3} {
		n = Must(Square(n))
		n = Must(Sqrt(n))
		n = Must(ApplyOp(newSliceOp(S(0, size), 0, 2), n))
	}
	n = Must(Reshape(n, tensor.Shape{8}))
	for i := 0; i < 4; i++ {
		n = Must(ApplyOp(castOp{Int32}, n))
		n = Must(ApplyOp(castOp{Float32}, n))
	}
	m := NewTapeMachine(g, WithMemoryReuse(n))
	defer m.Close()
	m.mem.onRecycle = poison
	for i := 0; i < 3; i++ {
		require.NoError(t, m.RunAll())
		require.Equal(t, []float32{0, 1, 2, 3, 4, 5, 6, 7}, n.Value().Data())
		m.Reset()
	}
	blocks := map[tensor.Dtype][]int{}
	for _, b := range m.mem.blocks {
		blocks[b.dt] = append(blocks[b.dt], b.size)
	}
	require.Equal(t, map[tensor.Dtype][]int{Float32: {24, 24}, Int32: {8}}, blocks)
}

func TestWithResultReuse(t *testing.T) {
	for _, reuse := range []bool{false, true} {
		g := NewGraph()
		x := NewVector(g, Float64, WithName("x"), WithShape(3))
		early := Must(Square(x)) // a result that is also used during the run
		out := Must(Reshape(Must(Tanh(Must(Neg(early)))), tensor.Shape{3, 1}))
		opts := []VMOpt{WithMemoryReuse(early, out)}
		if reuse {
			opts = append(opts, WithResultReuse())
		}
		m := NewTapeMachine(g, opts...)
		var previous []Value
		for i := 1; i < 4; i++ {
			f := float64(i)
			require.NoError(t, Let(x, tensor.New(tensor.WithBacking([]float64{f, 2 * f, 3 * f}))))
			require.NoError(t, m.RunAll())
			require.Equal(t, []float64{f * f, 4 * f * f, 9 * f * f}, early.Value().Data())
			require.Equal(t, []float64{math.Tanh(-f * f), math.Tanh(-4 * f * f), math.Tanh(-9 * f * f)}, out.Value().Data())
			for j, v := range previous {
				same := v.Uintptr() == []Value{early.Value(), out.Value()}[j].Uintptr()
				require.Equal(t, reuse, same, "result %d, reuse %v", j, reuse)
			}
			previous = []Value{early.Value(), out.Value()}
			m.Reset()
		}
		require.NoError(t, m.Close())
		for _, b := range m.mem.blocks {
			require.False(t, b.data.IsValid(), "block backing should be released after Close")
		}
		for _, o := range m.mem.offers {
			require.Nil(t, o.value, "offer cached value should be cleared after Close")
		}
		// Running again after Close reallocates cleanly.
		require.NoError(t, m.RunAll())
		require.Equal(t, []float64{9, 36, 81}, early.Value().Data())
		require.NoError(t, m.Close())
	}

	// WithResultReuse alone enables memory reuse rather than acting as a silent no-op.
	g := NewGraph()
	x := NewVector(g, Float64, WithName("x"), WithShape(3), WithValue(tensor.New(tensor.WithBacking([]float64{1, 2, 3}))))
	out := Must(Add(Must(Square(x)), x))
	m := NewTapeMachine(g, WithResultReuse())
	defer m.Close()
	require.NotNil(t, m.mem)
	require.NoError(t, m.RunAll())
	require.Equal(t, []float64{2, 6, 12}, out.Value().Data())
}

// Sums, maxima and sizes never share memory with the input, so they don't keep it from being reused.
func TestWithMemoryReuse_reductions(t *testing.T) {
	g := NewGraph()
	x := NewMatrix(g, Float64, WithShape(3, 4), WithInit(Ones()), WithName("x"))
	square := Must(Square(x))
	keep := Nodes{Must(Sum(square, 0)), Must(Max(square, 1)), Must(SizeOf(1, square))}
	m := NewTapeMachine(g, WithMemoryReuse(keep...))
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Len(t, m.mem.blocks, 1)
	require.Equal(t, 12, m.mem.blocks[0].size)
	require.Equal(t, []float64{3, 3, 3, 3}, keep[0].Value().Data())
	require.Equal(t, []float64{1, 1, 1}, keep[1].Value().Data())
	require.Equal(t, 4.0, keep[2].Value().Data())
}

// The ops that the compiler allocates memory for write to that of earlier results too.
func TestWithMemoryReuse_alloc(t *testing.T) {
	g := NewGraph()
	x := NewMatrix(g, Float64, WithShape(3, 3), WithValue(tensor.New(tensor.WithShape(3, 3), tensor.WithBacking([]float64{0, 1, 0, 0, 0, 1, 1, 0, 0}))), WithName("x"))
	y := NewVector(g, Float64, WithShape(3), WithValue(tensor.New(tensor.WithBacking([]float64{1, 2, 3}))), WithName("y"))
	n := x
	var products Nodes
	for i := 0; i < 3; i++ {
		n = Must(Mul(n, x))
		products = append(products, n)
	}
	out := Must(Mul(n, y))
	products = append(products, out)

	m := NewTapeMachine(g, WithMemoryReuse(out), WithResultReuse())
	defer m.Close()
	m.mem.onRecycle = poison
	allocs := 0
	for _, instr := range m.p.instructions {
		if _, ok := instr.(alloc); ok {
			allocs++
		}
	}
	require.Equal(t, len(products), allocs)
	require.Len(t, m.mem.blocks, 2)

	var memory []uintptr
	for i := 0; i < 3; i++ {
		require.NoError(t, m.RunAll())
		require.Equal(t, []float64{2, 3, 1}, out.Value().Data())
		memory = append(memory, out.Value().Uintptr())
		m.Reset()
	}
	require.Equal(t, memory[0], memory[1])
	require.Equal(t, memory[0], memory[2])
}

// There is no point in memory for results that the op doesn't write to it.
func TestWithMemoryReuse_transposeOfInts(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2, 3, 4), tensor.WithBacking(tensor.Range(Int32, 0, 24))), WithName("x"))
	n := Must(Transpose(x, 0, 2, 3, 1))
	n = Must(Transpose(n, 0, 3, 1, 2))
	n = Must(Reshape(n, tensor.Shape{24}))
	m := NewTapeMachine(g, WithMemoryReuse(n))
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, x.Value().Data(), n.Value().Data())
	require.Empty(t, m.mem.blocks)
}

// A small result that is needed for long doesn't take the memory that large ones could share.
func TestWithMemoryReuse_smallLongLived(t *testing.T) {
	const layers, size = 8, 1000
	g := NewGraph()
	x := NewMatrix(g, Float32, WithShape(size, 10), WithInit(Ones()), WithName("x"))
	n := x
	var small Nodes
	for i := 0; i < layers; i++ {
		n = Must(Sqrt(Must(Square(n))))
		small = append(small, Must(Tanh(Must(Sum(n, 0)))))
	}
	out := small[0]
	for _, s := range small[1:] {
		out = Must(Add(out, s))
	}
	m := NewTapeMachine(g, WithMemoryReuse(out))
	defer m.Close()
	m.mem.onRecycle = poison
	total := 0
	for _, b := range m.mem.blocks {
		total += b.size
	}
	require.LessOrEqual(t, total, 2*size*10+layers*10+10)
	for i := 0; i < 2; i++ {
		require.NoError(t, m.RunAll())
		require.InDelta(t, layers, out.Value().Data().([]float32)[0], 1e-4)
		m.Reset()
	}
}

// UnsafeLet can change how much a slice takes. Then the memory that was planned is of the wrong size.
func TestWithMemoryReuse_changedSlice(t *testing.T) {
	for _, size := range []int{2, 4, 6} {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithShape(6, 1, 2, 2), tensor.WithBacking(tensor.Range(Float32, 0, 24))), WithName("x"))
		slice := Must(Slice(x, S(0, 4)))
		pool := Must(MaxPool2D(slice, tensor.Shape{2, 2}, []int{0, 0}, []int{1, 1}))
		out := Must(Square(Must(Square(pool))))
		require.NoError(t, UnsafeLet(slice, S(0, size)))
		m := NewTapeMachine(g, WithMemoryReuse(out))
		for i := 0; i < 2; i++ {
			require.NoError(t, m.RunAll())
			var want []float32
			for j := 0; j < size; j++ {
				f := float32(4*j + 3)
				want = append(want, f*f*f*f)
			}
			require.Equal(t, want, out.Value().Data(), "size %d", size)
			m.Reset()
		}
		require.NoError(t, m.Close())
	}

	// Growing the slice on the same machine must resize maxPoolOp.mask instead of panicking.
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(6, 1, 2, 2), tensor.WithBacking(tensor.Range(Float32, 0, 24))), WithName("x"))
	slice := Must(Slice(x, S(0, 2)))
	pool := Must(MaxPool2D(slice, tensor.Shape{2, 2}, []int{0, 0}, []int{1, 1}))
	out := Must(Square(pool))
	m := NewTapeMachine(g, WithMemoryReuse(out))
	defer m.Close()
	for _, size := range []int{2, 6} {
		require.NoError(t, UnsafeLet(slice, S(0, size)))
		require.NoError(t, m.RunAll())
		var want []float32
		for j := 0; j < size; j++ {
			f := float32(4*j + 3)
			want = append(want, f*f)
		}
		require.Equal(t, want, out.Value().Data(), "size %d", size)
		m.Reset()
	}
}

func TestMaxPoolOp_UsePreallocDoChecks(t *testing.T) {
	op := newMaxPoolOp(tensor.Shape{2, 1, 2, 2}, tensor.Shape{2, 2}, []int{0, 0}, []int{1, 1})
	in := tensor.New(tensor.WithShape(2, 1, 2, 2), tensor.WithBacking(tensor.Range(Float32, 0, 8)))

	wrongShape := tensor.New(tensor.WithShape(3, 1, 1, 1), tensor.Of(Float32))
	_, err := op.UsePreallocDo(wrongShape, in)
	require.Error(t, err)
	require.Contains(t, err.Error(), "Expected prealloc to have shape")

	wrongDtype := tensor.New(tensor.WithShape(2, 1, 1, 1), tensor.Of(Float64))
	_, err = op.UsePreallocDo(wrongDtype, in)
	require.Error(t, err)
	require.Contains(t, err.Error(), "Expected prealloc to have dtype")

	intIn := tensor.New(tensor.WithShape(2, 1, 2, 2), tensor.WithBacking(tensor.Range(Int32, 0, 8)))
	_, err = op.Do(intIn)
	require.Error(t, err)
}
