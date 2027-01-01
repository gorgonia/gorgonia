package gorgonia

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"math/rand"
	"reflect"
	"runtime"
	"runtime/metrics"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// countGoroutines returns how many goroutines fn starts, and those that parallelFor would use. Without canCount it only calls fn.
func countGoroutines(fn func()) int {
	// Without the workers that are always there, parallelFor starts goroutines
	if p := getParPool(); p != nil {
		for !p.busy.CompareAndSwap(0, 1) {
			runtime.Gosched()
		}
		defer p.busy.Store(0)
	}
	before, _ := goroutinesCreated()
	fn()
	after, _ := goroutinesCreated()
	return int(after - before)
}

// goroutinesCreated returns the number of goroutines since the start. It returns false if this version of Go doesn't count them.
func goroutinesCreated() (uint64, bool) {
	count := []metrics.Sample{{Name: "/sched/goroutines-created:goroutines"}}
	metrics.Read(count)
	if count[0].Value.Kind() == metrics.KindBad {
		return 0, false
	}
	return count[0].Value.Uint64(), true
}

func randomDense(r *rand.Rand, dt tensor.Dtype, shape ...int) *tensor.Dense {
	n := tensor.Shape(shape).TotalSize()
	if dt == Float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(x))
	}
	x := make([]float64, n)
	for i := range x {
		x[i] = r.NormFloat64()
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(x))
}

// parallelGraphs returns functions that build something with ops that use several processors. input creates an input of the graph with
// random values.
func parallelGraphs() map[string]func(input func(shape ...int) *Node) (*Node, error) {
	pair := func(a, b int) []int { return []int{a, b} }
	return map[string]func(input func(shape ...int) *Node) (*Node, error){
		"MatMul":     func(in func(...int) *Node) (*Node, error) { return Mul(in(300, 200), in(200, 310)) },
		"BatchedMul": func(in func(...int) *Node) (*Node, error) { return BatchedMatMul(in(3, 200, 150), in(3, 150, 210)) },
		"Tensordot": func(in func(...int) *Node) (*Node, error) {
			return Tensordot([]int{2}, []int{0}, in(20, 15, 200), in(200, 310))
		},
		"Transpose": func(in func(...int) *Node) (*Node, error) { return Transpose(in(2, 64, 50, 60), 0, 2, 3, 1) },
		"Broadcast": func(in func(...int) *Node) (*Node, error) {
			return BroadcastAdd(in(600, 1000), in(600, 1), nil, []byte{1})
		},
		"Max":     func(in func(...int) *Node) (*Node, error) { return Max(in(400, 2000), 1) },
		"ReLU":    func(in func(...int) *Node) (*Node, error) { return Rectify(in(300, 1000)) },
		"AddReLU": func(in func(...int) *Node) (*Node, error) { return AddReLU(in(300, 1000), in(300, 1000)) },
		"GELU":    func(in func(...int) *Node) (*Node, error) { return GELU(in(300, 1000)) },
		"SiLU":    func(in func(...int) *Node) (*Node, error) { return SiLU(in(300, 1000)) },
		"SoftMax": func(in func(...int) *Node) (*Node, error) { return SoftMax(in(300, 1000)) },
		"LogSoftMax": func(in func(...int) *Node) (*Node, error) {
			return LogSoftMax(in(300, 1000), 0)
		},
		"Sparsemax": func(in func(...int) *Node) (*Node, error) { return Sparsemax(in(1000, 40), 0) },
		"LayerNorm": func(in func(...int) *Node) (*Node, error) { return LayerNorm(in(300, 1000), in(1000), in(1000), 1e-5) },
		"RMSNorm":   func(in func(...int) *Node) (*Node, error) { return RMSNorm(in(300, 1000), in(1000), 1e-5) },
		"Linear":    func(in func(...int) *Node) (*Node, error) { return Linear(in(300, 200), in(310, 200), in(310)) },
		"Attention": func(in func(...int) *Node) (*Node, error) {
			return MultiHeadAttention(in(150, 256), in(150, 256), in(150, 256), 4, 0.1)
		},
		"Conv": func(in func(...int) *Node) (*Node, error) {
			return GroupedConv2dReLU(in(1, 16, 60, 60), in(32, 16, 3, 3), in(32), pair(1, 1), pair(1, 1), pair(1, 1), 1)
		},
		"Pointwise": func(in func(...int) *Node) (*Node, error) {
			return GroupedConv2dReLU(in(1, 32, 90, 90), in(48, 32, 1, 1), in(48), pair(0, 0), pair(1, 1), pair(1, 1), 1)
		},
		"GroupedConv": func(in func(...int) *Node) (*Node, error) {
			return GroupedConv2d(in(2, 32, 60, 60), in(64, 16, 3, 3), in(64), pair(1, 1), pair(1, 1), pair(1, 1), 2)
		},
		"DepthwiseConv": func(in func(...int) *Node) (*Node, error) {
			return GroupedConv2d(in(2, 32, 60, 60), in(32, 1, 3, 3), in(32), pair(1, 1), pair(1, 1), pair(1, 1), 32)
		},
		"DepthwiseBHWC": func(in func(...int) *Node) (*Node, error) {
			return DepthwiseConv2dBHWC(in(2, 60, 60, 32), in(32, 1, 7, 7), in(32), pair(3, 3), pair(1, 1))
		},
		"DepthwiseBHWCStrided": func(in func(...int) *Node) (*Node, error) {
			return DepthwiseConv2dBHWC(in(2, 60, 60, 32), in(32, 1, 7, 7), in(32), pair(3, 3), pair(2, 2))
		},
		"RoPE": func(in func(...int) *Node) (*Node, error) {
			x := in(50, 100, 64)
			cos := NewMatrix(x.g, x.Dtype(), WithShape(100, 32), WithName("cos"), WithInit(Ones()))
			sin := NewMatrix(x.g, x.Dtype(), WithShape(100, 32), WithName("sin"), WithInit(Ones()))
			return RoPE(x, cos, sin)
		},
		"Embedding": func(in func(...int) *Node) (*Node, error) {
			weight, indices := in(50, 1000), make([]int, 300)
			for i := range indices {
				indices[i] = i * 7 % 50
			}
			return Embedding(weight, NodeFromAny(weight.g, tensor.New(tensor.WithShape(300), tensor.WithBacking(indices)), WithName("indices")))
		},
		"Im2Col": func(in func(...int) *Node) (*Node, error) {
			return Im2Col(in(3, 4, 20, 20), tensor.Shape{3, 3}, tensor.Shape{1, 1}, tensor.Shape{1, 1}, tensor.Shape{1, 1})
		},
		"MaxPool": func(in func(...int) *Node) (*Node, error) {
			return MaxPool2D(in(3, 16, 40, 40), tensor.Shape{2, 2}, pair(0, 0), pair(2, 2))
		},
		"GlobalAveragePool": func(in func(...int) *Node) (*Node, error) { return GlobalAveragePool2D(in(8, 64, 40, 40)) },
		"BatchNorm": func(in func(...int) *Node) (*Node, error) {
			y, _, _, _, err := BatchNorm(in(4, 16, 20, 20), in(1, 16, 1, 1), in(1, 16, 1, 1), 0.9, 1e-5)
			return y, err
		},
		"GroupNorm": func(in func(...int) *Node) (*Node, error) {
			return GroupNorm(in(4, 16, 20, 20), in(1, 16, 1, 1), in(1, 16, 1, 1), 4, 16, 1e-5)
		},
		"StochasticDepth": func(in func(...int) *Node) (*Node, error) {
			y, err := StochasticDepth(in(8, 30000), 0.5)
			if err == nil {
				y.op.(*stochasticDepthOp).random = func() float64 { return 0.75 }
			}
			return y, err
		},
		"CTCLoss": func(in func(...int) *Node) (*Node, error) {
			logProbs, err := LogSoftMax(in(200, 8, 100), 2)
			if err != nil {
				return nil, err
			}
			ints := func(n, value int, shape ...int) *Node {
				x := make([]int, n)
				for i := range x {
					x[i] = value + i%3
				}
				return NodeFromAny(logProbs.g, tensor.New(tensor.WithShape(shape...), tensor.WithBacking(x)), WithName(fmt.Sprint("ints", n, value)))
			}
			return CTCLoss(logProbs, ints(8*20, 1, 8, 20), ints(8, 190, 8), ints(8, 15, 8), ReductionSum)
		},
	}
}

// float32Graphs is like parallelGraphs, for ops that only support float32.
func float32Graphs(t *testing.T, r *rand.Rand) map[string]func(input func(shape ...int) *Node) (*Node, error) {
	weights := func(groups int, bias int, shape ...int) *QWeights {
		w, err := PackQGroupedWeights(randomDense(r, Float32, shape...), randomDense(r, Float32, bias), groups)
		require.NoError(t, err)
		return w
	}
	conv, pointwise, grouped := weights(1, 32, 32, 16, 3, 3), weights(1, 48, 48, 32, 1, 1), weights(2, 64, 64, 16, 3, 3)
	linear, err := PackQWeights(randomDense(r, Float32, 310, 200), randomDense(r, Float32, 310))
	require.NoError(t, err)
	one, zero := []int{1, 1}, []int{0, 0}
	return map[string]func(input func(shape ...int) *Node) (*Node, error){
		"GRN": func(in func(...int) *Node) (*Node, error) {
			return GRN(in(2, 40, 40, 32), in(1, 1, 1, 32), in(1, 1, 1, 32), 1e-6)
		},
		"QConv": func(in func(...int) *Node) (*Node, error) {
			return QConv2d(in(1, 16, 90, 90), conv, one, one, one, true)
		},
		"QPointwise": func(in func(...int) *Node) (*Node, error) {
			return QConv2d(in(1, 32, 90, 90), pointwise, zero, one, one, true)
		},
		"QGroupedConv": func(in func(...int) *Node) (*Node, error) {
			return QConv2d(in(2, 32, 60, 60), grouped, one, one, one, false)
		},
		"QConvAddReLU": func(in func(...int) *Node) (*Node, error) {
			return QConv2dAddReLU(in(2, 32, 60, 60), in(2, 64, 60, 60), grouped, one, one, one)
		},
		"QLinear": func(in func(...int) *Node) (*Node, error) { return QLinear(in(500, 200), linear, true) },
		"QAttention": func(in func(...int) *Node) (*Node, error) {
			return QMultiHeadAttention(in(100, 256), in(100, 256), in(100, 256), 4, 0.1)
		},
		"QAttentionLarge": func(in func(...int) *Node) (*Node, error) {
			return QMultiHeadAttention(in(300, 256), in(300, 256), in(300, 256), 4, 0.1)
		},
	}
}

// Each op uses only the goroutine that it is called from if the limit is 1, and the limit doesn't change results.
func TestWithMaxProcs_ops(t *testing.T) {
	_, canCount := goroutinesCreated()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC()                  // starts goroutines of its own when it runs for the first time
	parallel := map[string]bool{} // the types of the ops that did use goroutines without a limit
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		r := rand.New(rand.NewSource(1))
		graphs := parallelGraphs()
		if dt == Float32 {
			for name, f := range float32Graphs(t, r) {
				graphs[name] = f
			}
		}
		for name, build := range graphs {
			t.Run(fmt.Sprintf("%s %v", name, dt), func(t *testing.T) {
				g := NewGraph()
				var inputs Nodes
				y, err := build(func(shape ...int) *Node {
					x := NodeFromAny(g, randomDense(r, dt, shape...), WithName(fmt.Sprint("x", len(inputs))))
					inputs = append(inputs, x)
					return x
				})
				require.NoError(t, err)
				differentiable := true
				for _, n := range g.AllNodes() {
					if _, ok := n.op.(SDOp); n.op != nil && !ok {
						differentiable = false
					}
				}
				if differentiable {
					cost := y
					if !y.IsScalar() {
						squares, err := Square(y)
						require.NoError(t, err)
						cost, err = Sum(squares)
						require.NoError(t, err)
					}
					_, err = Grad(cost, inputs...)
					require.NoError(t, err)
				}

				sorted, err := Sort(g)
				require.NoError(t, err)
				reverseNodes(sorted)
				run := func(limit int) []Value {
					values, results := map[*Node]Value{}, []Value{}
					for _, n := range sorted {
						if n.op == nil {
							values[n] = n.boundTo
							continue
						}
						in := make([]Value, len(n.children))
						for i, c := range n.children {
							in[i] = values[c]
						}
						op := limitOp(n.op, limit)
						require.Equal(t, reflect.TypeOf(n.op), reflect.TypeOf(op))
						var v Value
						started := countGoroutines(func() { v, err = op.Do(in...) })
						require.NoError(t, err)
						if d, ok := v.(*tensor.Dense); ok && limit > 0 {
							require.Equal(t, tensor.StdEng{}, d.Engine(), "%v returned a tensor with a limit", op)
						}
						switch {
						case limit == 1:
							require.Zero(t, started, "goroutines of %v with a limit of 1", op)
						case limit == 0 && started > 0:
							parallel[strings.TrimPrefix(fmt.Sprintf("%T", op), "*")] = true
						}
						values[n] = v
						results = append(results, v)
					}
					return results
				}
				// The run without a limit is the last one, because it leaves the state of the ops that the derivatives need
				limited := [][]Value{}
				for _, limit := range []int{1, 3, 100, -1} {
					limited = append(limited, run(limit))
				}
				want := run(0)
				for _, results := range limited {
					for i, got := range results {
						requireClose(t, want[i], got)
					}
				}
			})
		}
	}

	if !canCount {
		return
	}
	// Is there an op that isn't tested?
	pkgs, err := parser.ParseDir(token.NewFileSet(), ".", nil, 0)
	require.NoError(t, err)
	if pkgs["gorgonia"] == nil {
		t.Skip("The source isn't here")
	}
	for _, f := range pkgs["gorgonia"].Files {
		for _, d := range f.Decls {
			if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == "WithMaxProcs" && fn.Recv != nil {
				recv := fn.Recv.List[0].Type
				if p, ok := recv.(*ast.StarExpr); ok {
					recv = p.X
				}
				name := recv.(*ast.Ident).Name
				if name == "maxPoolDiffOp" {
					continue // it has the method only because the one of maxPoolOp would return a maxPoolOp
				}
				if name == "maxOp" && !simd.Available {
					continue // it uses the function of the tensor package then
				}
				if name == "broadcastOp" && CUDA {
					continue // it isn't used then
				}
				if !parallel["gorgonia."+name] {
					t.Errorf("%s has a limit, but didn't use several processors in this test", name)
				}
			}
		}
	}
}

func requireClose(t *testing.T, want, got Value) {
	t.Helper()
	require.Equal(t, want.Shape(), got.Shape())
	a, b := reflect.ValueOf(want.Data()), reflect.ValueOf(got.Data())
	if a.Kind() != reflect.Slice {
		require.InDelta(t, a.Float(), b.Float(), 1e-4*(1+math.Abs(a.Float())))
		return
	}
	if a.Type().Elem().Kind() != reflect.Float32 && a.Type().Elem().Kind() != reflect.Float64 {
		require.Equal(t, want.Data(), got.Data())
		return
	}
	largest := 0.0
	for i := 0; i < a.Len(); i++ {
		if x := math.Abs(a.Index(i).Float()); x < math.Inf(1) {
			largest = math.Max(largest, x)
		}
	}
	for i := 0; i < a.Len(); i++ {
		if x, y := a.Index(i).Float(), b.Index(i).Float(); x != y && !(math.Abs(x-y) <= 1e-5*largest) && !(math.IsNaN(x) && math.IsNaN(y)) {
			t.Fatalf("Element %d is %v instead of %v", i, y, x)
		}
	}
}

// All machines pass the limit on, also for derivatives.
func TestWithMaxProcs_machines(t *testing.T) {
	_, canCount := goroutinesCreated()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC() // starts goroutines of its own when it runs for the first time
	r := rand.New(rand.NewSource(1))
	a, b := randomDense(r, Float32, 300, 200), randomDense(r, Float32, 200, 310)
	build := func(x, w *Node) *Node {
		return Must(Sum(Must(Rectify(Must(Mul(x, w))))))
	}
	for name, run := range map[string]func(opts ...VMOpt) error{
		"tape": func(opts ...VMOpt) error {
			g := NewGraph()
			x, w := NodeFromAny(g, a, WithName("x")), NodeFromAny(g, b, WithName("w"))
			if _, err := Grad(build(x, w), x, w); err != nil {
				return err
			}
			m := NewTapeMachine(g, opts...)
			defer m.Close()
			return m.RunAll()
		},
		"lisp": func(opts ...VMOpt) error {
			g := NewGraph()
			build(NodeFromAny(g, a.Clone(), WithName("x")), NodeFromAny(g, b.Clone(), WithName("w")))
			m := NewLispMachine(g, opts...)
			defer m.Close()
			return m.RunAll()
		},
		"eager": func(opts ...VMOpt) error {
			m := NewEagerMachine(opts...)
			defer m.Close()
			x, w := NodeFromAny(m.Graph(), a, RequiresGrad()), NodeFromAny(m.Graph(), b, RequiresGrad())
			return m.Backward(build(x, w))
		},
	} {
		t.Run(name, func(t *testing.T) {
			count := func(opts ...VMOpt) int {
				return countGoroutines(func() { require.NoError(t, run(opts...)) })
			}
			count() // starts what is only started once
			unlimited, one, two := count(), count(WithMaxProcs(1)), count(WithMaxProcs(2))
			if !canCount {
				return
			}
			require.Less(t, one, two)
			require.Less(t, two, unlimited)

			runtime.GOMAXPROCS(1)
			defer runtime.GOMAXPROCS(8)
			require.LessOrEqual(t, one, count())
		})
	}
}

func TestMaxProcs_inEach(t *testing.T) {
	for _, tc := range []struct{ limit, parts, want int }{
		{0, 1, 0}, {0, 5, 0}, {1, 1, 1}, {1, 9, 1}, {4, 1, 4}, {4, 2, 2}, {4, 3, 1}, {4, 9, 1}, {8, 3, 2}, {3, 0, 3},
	} {
		require.Equal(t, maxProcs(tc.want), maxProcs(tc.limit).inEach(tc.parts), "%v", tc)
	}
}

func TestMaxProcs_parallelFor(t *testing.T) {
	_, canCount := goroutinesCreated()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC() // starts goroutines of its own when it runs for the first time
	for limit := 0; limit < 10; limit++ {
		calls := make([]int, 100)
		started := countGoroutines(func() {
			maxProcs(limit).parallelFor(100, 1, func(from, to int) {
				for i := from; i < to; i++ {
					calls[i]++
				}
			})
		})
		want := limit
		if limit == 0 || limit > 8 {
			want = 8
		}
		if canCount {
			require.Equal(t, want-1, started, "limit %d", limit)
		}
		for i, n := range calls {
			require.Equal(t, 1, n, "calls for %d with a limit of %d", i, limit)
		}
	}
}

// Derivatives without a node of their own have the limit as well.
func TestWithMaxProcs_DoDiff(t *testing.T) {
	_, canCount := goroutinesCreated()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC()
	tested := 0
	graphs := parallelGraphs()
	// The DoDiff of these wants more inputs than the op has
	delete(graphs, "Sparsemax")
	delete(graphs, "BatchNorm")
	for name, build := range graphs {
		t.Run(name, func(t *testing.T) {
			run := func(opts ...VMOpt) (grads []Value, started int) {
				r := rand.New(rand.NewSource(1))
				g := NewGraph()
				var inputs Nodes
				y, err := build(func(shape ...int) *Node {
					x := NodeFromAny(g, randomDense(r, Float32, shape...), WithName(fmt.Sprint("x", len(inputs))))
					inputs = append(inputs, x)
					return x
				})
				require.NoError(t, err)
				for _, n := range g.AllNodes() {
					if _, ok := n.op.(ADOp); n.op != nil && !ok {
						t.Skipf("%v has no DoDiff", n.op)
					}
				}
				if !y.IsScalar() {
					Must(Sum(y))
				}
				m := NewLispMachine(g, opts...)
				defer m.Close()
				started = countGoroutines(func() { err = m.RunAll() })
				require.NoError(t, err)
				for _, x := range inputs {
					grad, err := x.Grad()
					require.NoError(t, err)
					grads = append(grads, grad)
				}
				return grads, started
			}
			want, _ := run()
			got, started := run(WithMaxProcs(1))
			if canCount {
				require.Equal(t, 1, started, "goroutines with a limit of 1") // the machine starts one to walk through the graph
			}
			for i := range want {
				requireClose(t, want[i], got[i])
			}
			tested++
		})
	}
	require.NotZero(t, tested)
}

// opWithin has the WithMaxProcs of the op that it embeds, which returns an op without its Do.
type opWithin struct{ ParallelOp }

func (op opWithin) Do(inputs ...Value) (Value, error) {
	return tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{7, 7})), nil
}

func TestWithMaxProcs_embedded(t *testing.T) {
	x := tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{-1, 1}))
	for name, machine := range map[string]func(g *ExprGraph) VM{
		"tape": func(g *ExprGraph) VM { return NewTapeMachine(g, WithMaxProcs(2)) },
		"lisp": func(g *ExprGraph) VM { return NewLispMachine(g, WithMaxProcs(2), ExecuteFwdOnly()) },
	} {
		t.Run(name, func(t *testing.T) {
			g := NewGraph()
			y := Must(ApplyOp(opWithin{reluOp{}}, NodeFromAny(g, x, WithName("x"))))
			m := machine(g)
			defer m.Close()
			require.NoError(t, m.RunAll())
			require.Equal(t, []float32{7, 7}, y.Value().Data())
		})
	}
	t.Run("eager", func(t *testing.T) {
		m := NewEagerMachine(WithMaxProcs(2))
		defer m.Close()
		y := Must(ApplyOp(opWithin{reluOp{}}, NodeFromAny(m.Graph(), x)))
		require.Equal(t, []float32{7, 7}, y.Value().Data())
	})
}

// The functions of the tensor package have the limit with each of the standard engines, and their results keep the engine of the input.
func TestWithMaxProcs_engines(t *testing.T) {
	_, canCount := goroutinesCreated()
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(8))
	runtime.GC()
	for _, tc := range []struct {
		e  tensor.Engine
		dt tensor.Dtype
	}{
		{tensor.StdEng{}, Float32}, {StandardEngine{}, Float32}, {&StandardEngine{}, Float32}, {tensor.Float32Engine{}, Float32}, {tensor.Float64Engine{}, Float64},
	} {
		t.Run(fmt.Sprintf("%T", tc.e), func(t *testing.T) {
			require.True(t, isStandardEngine(tc.e))
			r := rand.New(rand.NewSource(1))
			g := NewGraph()
			a, b := randomDense(r, tc.dt, 300, 200), randomDense(r, tc.dt, 200, 310)
			tensor.WithEngine(tc.e)(a)
			tensor.WithEngine(tc.e)(b)
			op := Must(Mul(NodeFromAny(g, a, WithName("a")), NodeFromAny(g, b, WithName("b")))).op
			run := func(limit int) (y *tensor.Dense, started int) {
				started = countGoroutines(func() {
					v, err := limitOp(op, limit).Do(a, b)
					require.NoError(t, err)
					y = v.(*tensor.Dense)
				})
				require.Equal(t, tc.e, y.Engine())
				return y, started
			}
			want, unlimited := run(0)
			got, one := run(1)
			requireClose(t, want, got)
			if canCount {
				require.NotZero(t, unlimited)
				require.Zero(t, one)
			}
		})
	}
}
