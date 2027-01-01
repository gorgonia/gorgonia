package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// gradientCases returns functions that build something with an op. Those with a name that ends in eval are for evaluation mode. input creates an input with random values, or a scalar without a shape.
func gradientCases() map[string]func(input func(shape ...int) *Node) (*Node, error) {
	type in = func(shape ...int) *Node
	positive := func(x *Node) *Node { return Must(Exp(x)) }
	indices := func(x *Node) *Node {
		return NodeFromAny(x.g, tensor.New(tensor.WithBacking([]int{1, 3, 1})), WithName("indices"))
	}
	dropout := func(probability float64) func(in in) (*Node, error) {
		return func(in in) (*Node, error) {
			i := 0
			op := newDropoutOp(probability, func() float64 { i++; return math.Mod(float64(i%35)*0.37, 1) }) // the same for each run
			return ApplyOp(op, in(5, 7))
		}
	}
	return map[string]func(in in) (*Node, error){
		"BatchNorm eval": func(in in) (*Node, error) {
			x := in(3, 2, 4, 5)
			y, _, _, op, err := BatchNorm(x, in(1, 2, 1, 1), in(1, 2, 1, 1), 0.9, 1e-5)
			if err != nil {
				return nil, err
			}
			return y, setStats(op, x.Dtype(), []float64{0.5, -1}, []float64{2, 0.3})
		},
		"BatchNorm 2D eval": func(in in) (*Node, error) {
			x := in(6, 2)
			y, _, _, op, err := BatchNorm(x, in(1, 2), in(1, 2), 0.9, 1e-5)
			if err != nil {
				return nil, err
			}
			return y, setStats(op, x.Dtype(), []float64{0.5, -1}, []float64{2, 0.3})
		},
		"BatchNorm 2D": func(in in) (*Node, error) {
			y, _, _, _, err := BatchNorm(in(6, 4), in(1, 4), in(1, 4), 0.9, 1e-5)
			return y, err
		},
		"BatchNorm": func(in in) (*Node, error) {
			y, _, _, _, err := BatchNorm(in(3, 2, 4, 5), in(1, 2, 1, 1), in(1, 2, 1, 1), 0.9, 1e-5)
			return y, err
		},
		"GroupNorm": func(in in) (*Node, error) {
			return GroupNorm(in(3, 4, 4, 5), in(1, 4, 1, 1), in(1, 4, 1, 1), 2, 4, 1e-5)
		},
		"SoftMax":      func(in in) (*Node, error) { return SoftMax(in(5, 7)) },
		"SoftMax 0":    func(in in) (*Node, error) { return SoftMax(in(5, 7), 0) },
		"LogSoftMax":   func(in in) (*Node, error) { return LogSoftMax(in(5, 7), 1) },
		"Sparsemax":    func(in in) (*Node, error) { return Sparsemax(in(5, 7)) },
		"Sparsemax 0":  func(in in) (*Node, error) { return Sparsemax(in(5, 7), 0) },
		"Sparsemax 1D": func(in in) (*Node, error) { return Sparsemax(in(7)) },
		"Sparsemax 3D": func(in in) (*Node, error) { return Sparsemax(in(3, 4, 5), 1) },
		"ReLU":         func(in in) (*Node, error) { return Rectify(in(5, 7)) },
		"AddReLU":      func(in in) (*Node, error) { return AddReLU(in(5, 7), in(5, 7)) },
		"MaxPool": func(in in) (*Node, error) {
			return MaxPool2D(in(2, 3, 6, 8), tensor.Shape{3, 3}, []int{1, 1}, []int{2, 2})
		},
		"Upsample": func(in in) (*Node, error) { return Upsample2D(in(2, 3, 3, 4), 2) },
		"AveragePool": func(in in) (*Node, error) {
			return AveragePool2D(in(2, 3, 6, 8), tensor.Shape{2, 2}, []int{0, 0}, []int{2, 2})
		},
		"Conv2d": func(in in) (*Node, error) {
			return Conv2d(in(2, 3, 5, 6), in(4, 3, 3, 3), tensor.Shape{3, 3}, []int{1, 1}, []int{1, 1}, []int{1, 1})
		},
		// In a build with CUDA the first ops run on the GPU, and the others don't
		"Reshape after Tanh": func(in func(...int) *Node) (*Node, error) {
			return SoftMax(Must(Reshape(Must(Tanh(Must(Add(in(2, 6), in(2, 6))))), tensor.Shape{3, 4})))
		},
		"MaxBetween after Tanh": func(in func(...int) *Node) (*Node, error) {
			return MaxBetween(Must(Tanh(in(3, 4))), Must(Square(in(3, 4))))
		},
		"MinBetween before Tanh": func(in func(...int) *Node) (*Node, error) {
			return Tanh(Must(MinBetween(Must(Tanh(in(3, 4))), Must(Square(in(3, 4))))))
		},
		"Dropout 0.2":    dropout(0.2),
		"Dropout 0.5":    dropout(0.5),
		"Dropout 0":      dropout(0),
		"Dropout eval":   dropout(0.2),
		"ByIndices 0":    func(in in) (*Node, error) { x := in(5, 7); return ByIndices(x, indices(x), 0) },
		"ByIndices 1":    func(in in) (*Node, error) { x := in(5, 7); return ByIndices(x, indices(x), 1) },
		"MinBetween":     func(in in) (*Node, error) { return MinBetween(in(5, 7), in(5, 7)) },
		"MaxBetween":     func(in in) (*Node, error) { return MaxBetween(in(5, 7), in(5, 7)) },
		"Slice":          func(in in) (*Node, error) { return Slice(in(5, 7), S(1, 4)) },
		"Concat":         func(in in) (*Node, error) { return Concat(0, in(5, 7), in(3, 7)) },
		"Reshape":        func(in in) (*Node, error) { return Reshape(in(5, 8), tensor.Shape{4, 10}) },
		"Reshape scalar": func(in in) (*Node, error) { return Reshape(in(), tensor.Shape{1, 1}) },
		"Transpose":      func(in in) (*Node, error) { return Transpose(in(5, 8, 3), 2, 0, 1) },
		"Sum":            func(in in) (*Node, error) { return Sum(in(5, 8), 1) },
		"Broadcast":      func(in in) (*Node, error) { return BroadcastHadamardProd(in(5, 8), in(1, 8), nil, []byte{0}) },
		"MatMul":         func(in in) (*Node, error) { return Mul(in(5, 8), in(8, 4)) },
		"MatVecMul":      func(in in) (*Node, error) { return Mul(in(5, 8), in(8)) },
		"Dot":            func(in in) (*Node, error) { return Mul(in(8), in(8)) },
		"OuterProd":      func(in in) (*Node, error) { return OuterProd(in(8), in(5)) },
		"BatchedMatMul":  func(in in) (*Node, error) { return BatchedMatMul(in(3, 5, 8), in(3, 8, 4)) },
		"Tensordot":      func(in in) (*Node, error) { return Tensordot([]int{2}, []int{0}, in(2, 3, 5), in(5, 4)) },

		"Add":               func(in in) (*Node, error) { return Add(in(5, 7), in(5, 7)) },
		"Add scalar":        func(in in) (*Node, error) { return Add(in(5, 7), in()) },
		"scalar Add":        func(in in) (*Node, error) { return Add(in(), in(5, 7)) },
		"Sub":               func(in in) (*Node, error) { return Sub(in(5, 7), in(5, 7)) },
		"Sub scalar":        func(in in) (*Node, error) { return Sub(in(5, 7), in()) },
		"scalar Sub":        func(in in) (*Node, error) { return Sub(in(), in(5, 7)) },
		"HadamardProd":      func(in in) (*Node, error) { return HadamardProd(in(5, 7), in(5, 7)) },
		"scalar Prod":       func(in in) (*Node, error) { return HadamardProd(in(), in(5, 7)) },
		"HadamardDiv":       func(in in) (*Node, error) { return HadamardDiv(in(5, 7), positive(in(5, 7))) },
		"scalar Div":        func(in in) (*Node, error) { return HadamardDiv(in(), positive(in(5, 7))) },
		"Div scalar":        func(in in) (*Node, error) { return HadamardDiv(in(5, 7), positive(in())) },
		"scalars":           func(in in) (*Node, error) { return HadamardProd(in(), in()) },
		"Pow":               func(in in) (*Node, error) { return Pow(positive(in(5, 7)), in(5, 7)) },
		"Pow scalar":        func(in in) (*Node, error) { return Pow(positive(in(5, 7)), in()) },
		"scalar Pow":        func(in in) (*Node, error) { return Pow(positive(in()), in(5, 7)) },
		"Pow scalars":       func(in in) (*Node, error) { return Pow(positive(in()), in()) },
		"Pow of a negative": func(in in) (*Node, error) { x := in(5, 7); return Pow(x, x.g.Constant(anyScalar(x, 3))) },

		"Abs":                func(in in) (*Node, error) { return Abs(in(5, 7)) },
		"Neg":                func(in in) (*Node, error) { return Neg(in(5, 7)) },
		"Exp":                func(in in) (*Node, error) { return Exp(in(5, 7)) },
		"Expm1":              func(in in) (*Node, error) { return Expm1(in(5, 7)) },
		"Log":                func(in in) (*Node, error) { return Log(positive(in(5, 7))) },
		"Log2":               func(in in) (*Node, error) { return Log2(positive(in(5, 7))) },
		"Log2 scalar":        func(in in) (*Node, error) { return Log2(positive(in())) },
		"Log1p":              func(in in) (*Node, error) { return Log1p(Must(Square(in(5, 7)))) },
		"Sin":                func(in in) (*Node, error) { return Sin(in(5, 7)) },
		"Cos":                func(in in) (*Node, error) { return Cos(in(5, 7)) },
		"Square":             func(in in) (*Node, error) { return Square(in(5, 7)) },
		"Cube":               func(in in) (*Node, error) { return Cube(in(5, 7)) },
		"Sqrt":               func(in in) (*Node, error) { return Sqrt(positive(in(5, 7))) },
		"Inverse":            func(in in) (*Node, error) { return Inverse(positive(in(5, 7))) },
		"InverseSqrt":        func(in in) (*Node, error) { return InverseSqrt(positive(in(5, 7))) },
		"InverseSqrt scalar": func(in in) (*Node, error) { return InverseSqrt(positive(in())) },
		"Tanh":               func(in in) (*Node, error) { return Tanh(in(5, 7)) },
		"Sigmoid":            func(in in) (*Node, error) { return Sigmoid(in(5, 7)) },
		"Softplus":           func(in in) (*Node, error) { return Softplus(in(5, 7)) },
	}
}

func setStats(op *BatchNormOp, dt tensor.Dtype, mean, variance []float64) error {
	if dt == Float64 {
		return op.SetStats(tensor.New(tensor.WithBacking(mean)), tensor.New(tensor.WithBacking(variance)))
	}
	f32s := func(x []float64) *tensor.Dense {
		y := make([]float32, len(x))
		for i := range x {
			y[i] = float32(x[i])
		}
		return tensor.New(tensor.WithBacking(y))
	}
	return op.SetStats(f32s(mean), f32s(variance))
}

func anyScalar(like *Node, x float64) Value {
	if like.Dtype() == Float32 {
		return NewF32(float32(x))
	}
	return NewF64(x)
}

// gradientGraph is a graph with a scalar cost that depends on all elements of the result of an op.
type gradientGraph struct {
	*ExprGraph
	inputs Nodes
	cost   *Node
}

// When the inputs of the op are used by other ops too
const (
	usedOnce = iota
	usedBefore
	usedAfter
)

// newGradientGraph takes the values of the inputs from values, or adds random ones to it if it is empty.
func newGradientGraph(t *testing.T, build func(func(shape ...int) *Node) (*Node, error), dt tensor.Dtype, values *[][]float64, use int) gradientGraph {
	t.Helper()
	g := gradientGraph{ExprGraph: NewGraph()}
	node := func(name string, x []float64, shape ...int) *Node {
		if len(shape) == 0 {
			if dt == Float32 {
				return NewScalar(g.ExprGraph, dt, WithName(name), WithValue(float32(x[0])))
			}
			return NewScalar(g.ExprGraph, dt, WithName(name), WithValue(x[0]))
		}
		var backing interface{} = append([]float64(nil), x...)
		if dt == Float32 {
			f32 := make([]float32, len(x))
			for i := range x {
				f32[i] = float32(x[i])
			}
			backing = f32
		}
		return NodeFromAny(g.ExprGraph, tensor.New(tensor.WithShape(shape...), tensor.WithBacking(backing)), WithName(name))
	}
	random := func(seed int64, shape ...int) []float64 {
		r := rand.New(rand.NewSource(seed))
		x := make([]float64, tensor.Shape(shape).TotalSize())
		for i := range x {
			x[i] = r.NormFloat64()
		}
		return x
	}
	// weigh adds x to the cost, with a different weight for each element
	weigh := func(name string, x *Node) {
		if !x.IsScalar() {
			x = Must(Sum(Must(HadamardProd(x, node("weights of "+name, random(int64(len(name)*31+int(name[len(name)-1])), x.Shape()...), x.Shape()...)))))
		}
		if g.cost != nil {
			x = Must(Add(g.cost, x))
		}
		g.cost = x
	}

	useElsewhere := func(i int) { weigh(fmt.Sprint("x", i), Must(Tanh(g.inputs[i]))) }
	y, err := build(func(shape ...int) *Node {
		i := len(g.inputs)
		if i == len(*values) {
			*values = append(*values, random(int64(i+1), shape...))
		}
		x := node(fmt.Sprint("x", i), (*values)[i], shape...)
		g.inputs = append(g.inputs, x)
		if use == usedBefore {
			useElsewhere(i)
		}
		return x
	})
	require.NoError(t, err)
	weigh("y", y)
	if use == usedAfter {
		for i := range g.inputs {
			useElsewhere(i)
		}
	}
	return g
}

// The gradients of both machines have to be the same as the slope of the cost, also if other ops add something to the gradient of an input.
func TestGradients(t *testing.T) {
	for name, build := range gradientCases() {
		t.Run(name, func(t *testing.T) {
			var opts []VMOpt
			if strings.HasSuffix(name, " eval") {
				opts = append(opts, EvalMode())
			}
			for use, when := range []string{"once", "before", "after"} {
				var values [][]float64
				newGradientGraph(t, build, Float64, &values, use)
				cost := func() float64 {
					g := newGradientGraph(t, build, Float64, &values, use)
					m := NewLispMachine(g.ExprGraph, append([]VMOpt{ExecuteFwdOnly()}, opts...)...)
					defer m.Close()
					require.NoError(t, m.RunAll())
					return toFloat64s(g.cost.Value())[0]
				}
				want := make([][]float64, len(values))
				for i, x := range values {
					want[i] = make([]float64, len(x))
					for j, old := range x {
						const h = 1e-5
						x[j] = old + h
						up := cost()
						x[j] = old - h
						want[i][j] = (up - cost()) / (2 * h)
						x[j] = old
					}
				}

				for _, dt := range []tensor.Dtype{Float64, Float32} {
					for _, machine := range []string{"lisp", "tape"} {
						g := newGradientGraph(t, build, dt, &values, use)
						var m VM
						if machine == "lisp" {
							m = NewLispMachine(g.ExprGraph, opts...)
						} else {
							_, err := Grad(g.cost, g.inputs...)
							require.NoError(t, err)
							m = NewTapeMachine(g.ExprGraph, append([]VMOpt{BindDualValues(g.inputs...)}, opts...)...)
						}
						require.NoError(t, m.RunAll(), "%s, %v, input used %s", machine, dt, when)
						for i, x := range g.inputs {
							grad, err := x.Grad()
							require.NoError(t, err)
							got := toFloat64s(grad)
							require.Len(t, got, len(want[i]))
							for j := range got {
								tolerance := 1e-5 * (1 + math.Abs(want[i][j]))
								if dt == Float32 {
									tolerance *= 100
								}
								require.InDelta(t, want[i][j], got[j], tolerance, "%s, %v, input %d used %s, element %d", machine, dt, i, when, j)
							}
						}
						m.Close() // not earlier, because memory on a GPU is freed then
					}
				}
			}
		})
	}
}

func toFloat64s(v Value) []float64 {
	switch x := v.Data().(type) {
	case []float64:
		return x
	case float64:
		return []float64{x}
	case float32:
		return []float64{float64(x)}
	case []float32:
		retVal := make([]float64, len(x))
		for i := range x {
			retVal[i] = float64(x[i])
		}
		return retVal
	}
	panic(fmt.Sprintf("unexpected %T", v.Data()))
}

// The gradient of the result stays what it is when the gradient of the input is calculated.
func TestLispMachine_gradientOfOutput(t *testing.T) {
	for name, build := range map[string]func(x *Node) (*Node, error){
		"SoftMax": func(x *Node) (*Node, error) { return SoftMax(x) },
		"Reshape": func(x *Node) (*Node, error) { return Reshape(x, tensor.Shape{6}) },
	} {
		t.Run(name, func(t *testing.T) {
			g := NewGraph()
			y := Must(build(NodeFromAny(g, tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 2, 3, 4, 5, 7})), WithName("x"))))
			weights := []float64{6, 5, 4, 3, 2, 1}
			Must(Sum(Must(HadamardProd(y, NodeFromAny(g, tensor.New(tensor.WithShape(y.Shape()...), tensor.WithBacking(weights)), WithName("w"))))))
			m := NewLispMachine(g)
			defer m.Close()
			require.NoError(t, m.RunAll())
			grad, err := y.Grad()
			require.NoError(t, err)
			require.Equal(t, y.Shape(), grad.Shape())
			require.Equal(t, weights, grad.Data())
		})
	}
}

func TestSparsemax_axis(t *testing.T) {
	x := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 0, 5, 0.5, 0, 1}))
	for axis, want := range map[int][]float64{0: {0.75, 0.5, 1, 0.25, 0.5, 0}, 1: {0, 0, 1, 0.25, 0, 0.75}, -1: {0, 0, 1, 0.25, 0, 0.75}} {
		y, err := newSparsemaxOp(axis).Do(x)
		require.NoError(t, err)
		require.Equal(t, tensor.Shape{2, 3}, y.Shape())
		require.InDeltaSlice(t, want, y.Data(), 1e-12, "axis %d", axis)
	}
	for _, axis := range []int{-2, 2} {
		_, err := newSparsemaxOp(axis).Do(x)
		require.Error(t, err)
		_, err = Sparsemax(NodeFromAny(NewGraph(), x, WithName("x")), axis)
		require.Error(t, err)
	}

	// Different axes are different ops
	g := NewGraph()
	n := NodeFromAny(g, x, WithName("x"))
	require.NotEqual(t, Must(Sparsemax(n, 0)), Must(Sparsemax(n, 1)))
}

// The order of the elements in memory makes no difference.
func TestSparsemax_transposedInput(t *testing.T) {
	rows := []float64{1, 0.5, 0, 0, 5, 1}
	columnMajor := tensor.New(tensor.WithShape(3, 2), tensor.AsFortran(append([]float64{}, rows...)))
	lazy := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 0, 5, 0.5, 0, 1}))
	require.NoError(t, lazy.T())
	for axis := -1; axis < 2; axis++ {
		want, err := newSparsemaxOp(axis).Do(tensor.New(tensor.WithShape(3, 2), tensor.WithBacking(append([]float64{}, rows...))))
		require.NoError(t, err)
		for name, x := range map[string]*tensor.Dense{"column-major": columnMajor, "lazily transposed": lazy} {
			got, err := newSparsemaxOp(axis).Do(x)
			require.NoError(t, err)
			require.Equal(t, want.Shape(), got.Shape())
			require.Equal(t, want.Data(), got.Data(), "%s, axis %d", name, axis)
		}
	}
}

// Clones of a graph share the ops. The race detector checks that they can run at the same time.
func TestDropout_concurrentClones(t *testing.T) {
	g := NewGraph()
	x := NewVector(g, Float64, WithShape(100), WithName("x"), WithInit(Ones()))
	_, err := Grad(Must(Sum(Must(Dropout(x, 0.5)))), x)
	require.NoError(t, err)
	var wg sync.WaitGroup
	for range 4 {
		clone := g.Clone().(*ExprGraph)
		wg.Add(1)
		go func() {
			defer wg.Done()
			m := NewTapeMachine(clone)
			defer m.Close()
			for range 10 {
				if err := m.RunAll(); err != nil {
					t.Error(err)
				}
				m.Reset()
			}
		}()
	}
	wg.Wait()
}

func TestDropout_prealloc(t *testing.T) {
	x := tensor.New(tensor.WithBacking([]float64{1, 1}))
	r := []float64{0, 0.9}
	op := newDropoutOp(0.5, func() float64 { r = append(r[1:], r[0]); return r[1] })
	y, err := op.UsePreallocDo(tensor.New(tensor.WithBacking([]float64{8, 8})), x)
	require.NoError(t, err)
	require.Equal(t, []float64{2, 0}, y.Data())
}

// Gradients fit to the mode that the op had when it ran, also if the machine has another one when they are calculated.
func TestEagerMachine_modeBeforeBackward(t *testing.T) {
	for name, build := range map[string]func(x *Node) (*Node, error){
		"Dropout": func(x *Node) (*Node, error) {
			i := 0
			return ApplyOp(newDropoutOp(0.2, func() float64 { i++; return math.Mod(float64(i)*0.37, 1) }), x)
		},
		"BatchNorm": func(x *Node) (*Node, error) {
			y, _, _, _, err := BatchNorm(x, NodeFromAny(x.g, tensor.Ones(Float64, 1, 2, 1, 1)), NodeFromAny(x.g, tensor.Ones(Float64, 1, 2, 1, 1)), 0.9, 1e-5)
			return y, err
		},
	} {
		t.Run(name, func(t *testing.T) {
			gradient := func(eval, evalBackward bool) interface{} {
				m := NewEagerMachine()
				defer m.Close()
				m.SetEvalMode(eval)
				x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3, 2, 2, 2), tensor.WithBacking(tensor.Range(Float64, 1, 25))), RequiresGrad())
				loss := Must(Sum(Must(Cube(Must(build(x))))))
				m.SetEvalMode(evalBackward)
				require.NoError(t, m.Backward(loss))
				grad, err := x.Grad()
				require.NoError(t, err)
				return grad.Data()
			}
			require.Equal(t, gradient(false, false), gradient(false, true))
			require.Equal(t, gradient(true, true), gradient(true, false))
			require.NotEqual(t, gradient(false, false), gradient(true, true))
		})
	}
}

// Leaving evaluation mode resets the statistics, but not what the last run did.
func TestBatchNorm_trainingBeforeBackward(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2, 1, 2), tensor.WithBacking([]float64{1, 2, 3, 4})), WithName("x"))
	ones := func(name string) *Node { return NodeFromAny(g, tensor.Ones(Float64, 1, 2, 1, 1), WithName(name)) }
	_, _, _, op, err := BatchNorm(x, ones("scale"), ones("bias"), 0.9, 1e-5)
	require.NoError(t, err)
	require.NoError(t, op.SetTraining(false))
	require.NoError(t, setStats(op, Float64, []float64{1, 1}, []float64{0.25, 4}))
	y, err := op.Do(x.Value())
	require.NoError(t, err)

	require.NoError(t, op.SetTraining(true))
	grad, err := (&batchnormDiffOp{op}).Do(x.Value(), tensor.Ones(Float64, 1, 2, 1, 2), y)
	require.NoError(t, err)
	require.InDeltaSlice(t, []float64{2, 2, 0.5, 0.5}, grad.Data(), 1e-4)
}

// Values without a derivative don't stop a LispMachine.
func TestReshape_boolOnLispMachine(t *testing.T) {
	g := NewGraph()
	mask := NodeFromAny(g, tensor.New(tensor.WithShape(2, 2), tensor.WithBacking([]bool{true, false, false, true})), WithName("mask"))
	var reshaped Value
	Read(Must(Reshape(mask, tensor.Shape{4})), &reshaped)
	x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 2})), WithName("x"))
	Must(Sum(Must(Square(x))))
	m := NewLispMachine(g, WithManualGradient())
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, []bool{true, false, false, true}, reshaped.Data())
}

func TestConcat_emptyInputOnLispMachine(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 2, 3, 4, 5, 6})), WithName("x"))
	empty := NodeFromAny(g, tensor.New(tensor.WithShape(0, 3), tensor.WithBacking([]float64{})), WithName("empty"))
	Must(Sum(Must(Square(Must(Concat(0, x, empty))))))
	m := NewLispMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	grad, err := x.Grad()
	require.NoError(t, err)
	require.Equal(t, []float64{2, 4, 6, 8, 10, 12}, grad.Data())
}

func TestConcat_boolOnLispMachine(t *testing.T) {
	g := NewGraph()
	a := NodeFromAny(g, tensor.New(tensor.WithBacking([]bool{true, false})), WithName("a"))
	b := NodeFromAny(g, tensor.New(tensor.WithBacking([]bool{false, true})), WithName("b"))
	var joined Value
	Read(Must(Concat(0, a, b)), &joined)
	x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 2})), WithName("x"))
	Must(Sum(Must(Square(x))))
	m := NewLispMachine(g, WithManualGradient())
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, []bool{true, false, false, true}, joined.Data())
}

// The derivatives of these ops use what the forward run has kept. So the op has to run first, also in a program that only calculates a gradient
// which doesn't depend on the result otherwise.
func TestGradients_withoutCost(t *testing.T) {
	x := tensor.New(tensor.WithShape(3, 2, 1, 2), tensor.WithBacking([]float64{1, 5, 2, 0, -1, 3, 4, 4, 2, -2, 0, 1}))
	weights := tensor.New(tensor.WithBacking([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 8, 7, 6}))
	for name, norm := range map[string]func(x, scale, bias *Node) error{
		"BatchNorm": func(x, scale, bias *Node) error {
			_, _, _, _, err := BatchNorm(x, scale, bias, 0.9, 1e-5)
			return err
		},
		"GroupNorm": func(x, scale, bias *Node) error {
			_, err := GroupNorm(x, scale, bias, 1, 2, 1e-5)
			return err
		},
	} {
		// The result of the op before the scale is applied, because the gradient of that needs it
		build := func(x *Node) (*Node, error) {
			ones := func(name string) *Node { return NodeFromAny(x.g, tensor.Ones(Float64, 1, 2, 1, 1), WithName(name)) }
			if err := norm(x, ones("scale"), ones("bias")); err != nil {
				return nil, err
			}
			for _, n := range x.g.AllNodes() {
				switch n.op.(type) {
				case *BatchNormOp, *GroupNormOp:
					return n, nil
				}
			}
			return nil, fmt.Errorf("no node of %s", name)
		}
		for _, opts := range [][]VMOpt{nil, {EvalMode()}} {
			gradient := func(onlyGradient bool) interface{} {
				g := NewGraph()
				in := NodeFromAny(g, x.Clone(), WithName("x"))
				cost := Must(Mul(Must(Reshape(Must(build(in)), tensor.Shape{12})), NodeFromAny(g, weights, WithName("w"))))
				grads, err := Grad(cost, in)
				require.NoError(t, err)
				if onlyGradient {
					g = g.SubgraphRoots(grads[0])
				}
				m := NewTapeMachine(g, opts...)
				defer m.Close()
				require.NoError(t, m.RunAll())
				return grads[0].Value().Data()
			}
			require.Equal(t, gradient(false), gradient(true), "%s, %d options", name, len(opts))
		}
	}
}

// Grad looks at all nodes of the graph, also at the derivatives of a cost that has nothing to do with this one.
func TestGrad_unrelatedCosts(t *testing.T) {
	cases := gradientCases()
	for _, name := range []string{"BatchNorm", "GroupNorm"} {
		var values [][]float64
		g := newGradientGraph(t, cases[name], Float64, &values, usedOnce)
		_, err := Grad(g.cost, g.inputs...)
		require.NoError(t, err)
		x := NewScalar(g.ExprGraph, Float64, WithName("another input"), WithValue(3.0))
		grads, err := Grad(Must(Square(x)), x)
		require.NoError(t, err)
		m := NewTapeMachine(g.ExprGraph)
		require.NoError(t, m.RunAll())
		require.InDelta(t, 6.0, grads[0].Value().Data(), 1e-12, name)
		m.Close()
	}
}

// Grad can be called again after the derivative of Upsample2D is in the graph. Second derivatives return an error.
func TestUpsample_secondGrad(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1, 1, 2), tensor.WithBacking([]float64{1, 2})), WithName("x"))
	first, err := Grad(Must(Sum(Must(Upsample2D(x, 2)))), x)
	require.NoError(t, err)
	y := NewScalar(g, Float64, WithName("y"), WithValue(3.0))
	second, err := Grad(Must(Square(y)), y)
	require.NoError(t, err)
	m := NewTapeMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, []float64{4, 4}, first[0].Value().Data())
	require.Equal(t, 6.0, second[0].Value().Data())

	g = NewGraph()
	x = NodeFromAny(g, tensor.New(tensor.WithShape(1, 1, 1, 2), tensor.WithBacking([]float64{1, 2})), WithName("x"))
	first, err = Grad(Must(Sum(Must(Square(Must(Upsample2D(x, 2)))))), x)
	require.NoError(t, err)
	Must(Sum(first[0]))
	lisp := NewLispMachine(g)
	defer lisp.Close()
	require.Error(t, lisp.RunAll())
}

// The derivative of the output is for its own consumers only, also if the input is a scalar that other ops use.
func TestLispMachine_gradientOfScalar(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(2.0))
	y := Must(Reshape(x, tensor.Shape{1, 1}))
	five := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1), tensor.WithBacking([]float64{5})), WithName("five"))
	Must(Add(Must(Sum(Must(HadamardProd(y, five)))), Must(Square(x))))
	m := NewLispMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	for n, want := range map[*Node]float64{x: 9, y: 5} {
		grad, err := n.Grad()
		require.NoError(t, err)
		require.Equal(t, []float64{want}, toFloat64s(grad), "%v", n)
	}
}

// An element that is kept has a derivative, also if it is 0. Clones of a graph share the op, so it can run again before the derivative is calculated.
func TestDropout_gradientOfZero(t *testing.T) {
	for _, dt := range []tensor.Dtype{Float64, Float32} {
		for _, zero := range []float64{0, math.Copysign(0, -1)} {
			x := tensor.New(tensor.WithShape(4), tensor.Of(dt))
			if dt == Float64 {
				require.NoError(t, x.Memset(zero))
			} else {
				require.NoError(t, x.Memset(float32(zero)))
			}
			r := []float64{0.1, 0.8, 0, 0.9, 0.7, 0.2, 0.6, 0.3}
			op := newDropoutOp(0.5, func() float64 { r = append(r[1:], r[0]); return r[7] })
			y, err := op.Do(x)
			require.NoError(t, err)
			y2, err := op.Do(x)
			require.NoError(t, err)
			for _, run := range []struct {
				y    Value
				want []float64
			}{{y, []float64{2, 0, 2, 0}}, {y2, []float64{0, 2, 0, 2}}} {
				grad, err := (&dropoutDiffOp{op}).Do(x, run.y, tensor.Ones(dt, 4))
				require.NoError(t, err)
				require.Equal(t, run.want, toFloat64s(grad))
			}
		}
	}
}

// The gradient of the result of an op with a scalar can be read after the run.
func TestElemBinOp_gradientOfOutput(t *testing.T) {
	for name, op := range map[string]func(a, b *Node) (*Node, error){"Add": Add, "Sub": Sub, "HadamardProd": HadamardProd, "HadamardDiv": HadamardDiv} {
		for _, scalarFirst := range []bool{true, false} {
			g := NewGraph()
			x := NewScalar(g, Float64, WithName("x"), WithValue(2.0))
			y := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 2})), WithName("y"))
			a, b := x, y
			if !scalarFirst {
				a, b = y, x
			}
			z := Must(op(a, b))
			weights := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{3, 4})), WithName("weights"))
			Must(Sum(Must(HadamardProd(z, weights))))
			m := NewLispMachine(g)
			require.NoError(t, m.RunAll())
			grad, err := z.Grad()
			require.NoError(t, err)
			require.Equal(t, []float64{3, 4}, grad.Data(), name)
			require.Equal(t, tensor.Shape{2}, grad.Shape(), name)
			m.Close()
		}
	}
}

// If the derivative of an op fails, the scalar keeps what other ops have added to it.
func TestElemBinOp_gradientAfterError(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(2.0))
	y := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 2})), WithName("y"))
	z := Must(HadamardProd(x, y))
	for n, v := range map[*Node]*dualValue{
		x: {Value: NewF64(2), d: NewF64(7)},
		y: {Value: y.Value(), d: tensor.New(tensor.WithBacking([]float64{0, 0}))},
		z: {Value: tensor.New(tensor.WithBacking([]float64{2, 4})), d: tensor.New(tensor.WithBacking([]float64{1, 1, 1}))}, // the wrong size
	} {
		n.boundTo = v
	}
	m := NewLispMachine(g)
	defer m.Close()
	require.Error(t, z.op.(ADOp).DoDiff(ExecutionContext{External: m, Device: CPU}, Nodes{x, y}, z))
	grad, err := x.Grad()
	require.NoError(t, err)
	require.Equal(t, []float64{7}, toFloat64s(grad))
}
