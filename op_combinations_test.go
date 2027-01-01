package gorgonia

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// neighbours returns functions that keep the shape of their input, to use before and after another op. Those in scalars also work for a scalar.
func neighbours() (all map[string]func(x *Node) (*Node, error), scalars map[string]bool) {
	number := func(x *Node, v float64) *Node {
		if x.Dtype() == Float32 {
			return NewConstant(float32(v))
		}
		return NewConstant(v)
	}
	all = map[string]func(x *Node) (*Node, error){
		"Tanh":             Tanh,
		"Square":           Square,
		"Neg":              Neg,
		"ReLU":             Rectify,
		"log(sigmoid)":     func(x *Node) (*Node, error) { return Log(Must(Sigmoid(x))) }, // this and the next two are replaced by something else
		"log1p(exp)":       func(x *Node) (*Node, error) { return Log1p(Must(Exp(x))) },
		"log(2 * softmax)": func(x *Node) (*Node, error) { return Log(Must(HadamardProd(number(x, 2), Must(SoftMax(x))))) },
		"x + x":            func(x *Node) (*Node, error) { return Add(x, x) },
		"x * x":            func(x *Node) (*Node, error) { return HadamardProd(x, x) },
		"x - 0.25":         func(x *Node) (*Node, error) { return Sub(x, number(x, 0.25)) },
		"p * log(p)": func(x *Node) (*Node, error) {
			p := Must(SoftMax(x))
			return HadamardProd(p, Must(Log(p)))
		},
		"SoftMax":    func(x *Node) (*Node, error) { return SoftMax(x) },
		"LogSoftMax": func(x *Node) (*Node, error) { return LogSoftMax(x) },
		"MaxBetween": func(x *Node) (*Node, error) { return MaxBetween(x, Must(Neg(x))) },
		"Dropout": func(x *Node) (*Node, error) {
			i := 0
			return ApplyOp(newDropoutOp(0.3, func() float64 { i++; return math.Mod(float64(i%35)*0.37, 1) }), x)
		},
		"Reshape": func(x *Node) (*Node, error) {
			s := x.Shape().Clone()
			return Reshape(Must(Reshape(x, tensor.Shape{s.TotalSize()})), s)
		},
		"Transpose": func(x *Node) (*Node, error) {
			reversed := make([]int, x.Dims())
			for i := range reversed {
				reversed[i] = len(reversed) - 1 - i
			}
			return Transpose(Must(Transpose(x, reversed...)), reversed...)
		},
		"Slice and Concat": func(x *Node) (*Node, error) {
			for axis, n := range x.Shape() {
				if n < 2 {
					continue
				}
				parts := make(Nodes, 2)
				for i, s := range []tensor.Slice{S(0, 1), S(1, n)} {
					slices := make([]tensor.Slice, axis+1)
					slices[axis] = s
					shape := x.Shape().Clone()
					shape[axis] = s.End() - s.Start()
					parts[i] = Must(Reshape(Must(Slice(x, slices...)), shape))
				}
				return Concat(axis, parts...)
			}
			return x, nil
		},
	}
	scalars = map[string]bool{"Tanh": true, "Square": true, "Neg": true, "log(sigmoid)": true, "log1p(exp)": true, "x + x": true, "x * x": true, "x - 0.25": true}
	return all, scalars
}

// Ops work the same next to others as they do alone. Everything of TestGradients is used directly before and after other ops, with both machines.
// The values have to be those of the ops in graphs of their own, and the gradients have to fit to the slope of the cost in random directions.
func TestOpCombinations(t *testing.T) {
	type in = func(shape ...int) *Node
	type build = func(in in) (*Node, error)
	all, scalars := neighbours()

	// alone runs op in a graph with nothing else
	alone := func(x Value, op func(x *Node) (*Node, error), opts []VMOpt) []float64 {
		g := NewGraph()
		y := Must(op(NodeFromAny(g, x, WithName("x"))))
		m := NewTapeMachine(g, opts...)
		defer m.Close()
		require.NoError(t, m.RunAll())
		return append([]float64(nil), toFloat64s(y.Value())...)
	}
	check := func(t *testing.T, op build, want func(values [][]float64) []float64, opts []VMOpt) {
		for use, when := range []string{"once", "before", "after"} {
			for _, machine := range []string{"lisp", "tape"} {
				var values [][]float64
				var y *Node
				capture := func(in in) (_ *Node, err error) { y, err = op(in); return y, err }
				newGradientGraph(t, capture, Float64, &values, use)
				cost := func() float64 {
					g := newGradientGraph(t, op, Float64, &values, use)
					m := NewLispMachine(g.ExprGraph, append([]VMOpt{ExecuteFwdOnly()}, opts...)...)
					defer m.Close()
					require.NoError(t, m.RunAll())
					return toFloat64s(g.cost.Value())[0]
				}

				g := newGradientGraph(t, capture, Float64, &values, use)
				var m VM
				if machine == "lisp" {
					m = NewLispMachine(g.ExprGraph, opts...)
				} else {
					_, err := Grad(g.cost, g.inputs...)
					require.NoError(t, err)
					m = NewTapeMachine(g.ExprGraph, append([]VMOpt{BindDualValues(g.inputs...)}, opts...)...)
				}
				require.NoError(t, m.RunAll(), "%s, input used %s", machine, when)
				if want != nil {
					require.InDeltaSlice(t, want(values), toFloat64s(y.Value()), 1e-9, "%s, input used %s", machine, when)
				}

				r := rand.New(rand.NewSource(5))
				for i, x := range g.inputs {
					dual, err := x.Grad()
					require.NoError(t, err)
					grad := toFloat64s(dual)
					require.Len(t, grad, len(values[i]))
					old := append([]float64(nil), values[i]...)
					dir := make([]float64, len(old))
					var got, size float64
					for j := range dir {
						dir[j] = r.NormFloat64()
						got += dir[j] * grad[j]
						size += math.Abs(dir[j] * grad[j])
					}
					at := func(h float64) float64 {
						for j := range dir {
							values[i][j] = old[j] + h*dir[j]
						}
						return cost()
					}
					const h = 1e-6
					slope := (at(h) - at(-h)) / (2 * h)
					copy(values[i], old)
					require.InDelta(t, slope, got, 1e-4*(1+size), "%s, input %d used %s", machine, i, when)
				}
				m.Close()
			}
		}
	}

	for name, op := range gradientCases() {
		for neighbour, other := range all {
			name, op, neighbour := name, op, neighbour
			next := func(x *Node) (*Node, error) {
				if x.IsScalar() && !scalars[neighbour] {
					return x, nil
				}
				return other(x)
			}
			var opts []VMOpt
			if strings.HasSuffix(name, " eval") {
				opts = append(opts, EvalMode())
			}
			t.Run(name+"/after "+neighbour, func(t *testing.T) {
				t.Parallel()
				check(t, func(in in) (*Node, error) {
					return op(func(shape ...int) *Node { return Must(next(in(shape...))) })
				}, nil, opts)
			})
			t.Run(name+"/before "+neighbour, func(t *testing.T) {
				t.Parallel()
				check(t, func(in in) (*Node, error) {
					y, err := op(in)
					if err != nil {
						return nil, err
					}
					return next(y)
				}, func(values [][]float64) []float64 {
					var y *Node
					g := newGradientGraph(t, func(in in) (_ *Node, err error) { y, err = op(in); return y, err }, Float64, &values, 0)
					m := NewTapeMachine(g.ExprGraph, opts...)
					defer m.Close()
					require.NoError(t, m.RunAll())
					v, err := CloneValue(y.Value())
					require.NoError(t, err)
					return alone(v, next, opts)
				}, opts)
			})
		}
	}
}
