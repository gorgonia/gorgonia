package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

type kernelCase struct {
	name   string
	shapes []tensor.Shape // of the inputs
	apply  func(in Nodes) (*Node, error)
}

func kernelCases() []kernelCase {
	conv := func(pad, stride, dilation []int, groups int) func(in Nodes) (*Node, error) {
		return func(in Nodes) (*Node, error) {
			var bias *Node
			if len(in) > 2 {
				bias = in[2]
			}
			return GroupedConv2d(in[0], in[1], bias, pad, stride, dilation, groups)
		}
	}
	linear := func(in Nodes) (*Node, error) {
		var bias *Node
		if len(in) > 2 {
			bias = in[2]
		}
		return Linear(in[0], in[1], bias)
	}
	return []kernelCase{
		{"conv", []tensor.Shape{{2, 3, 5, 6}, {4, 3, 3, 2}, {4}}, conv([]int{1, 0}, []int{2, 1}, nil, 1)},
		{"conv without bias", []tensor.Shape{{1, 2, 4, 4}, {3, 2, 2, 2}}, conv(nil, nil, []int{2, 1}, 1)},
		{"grouped conv", []tensor.Shape{{2, 4, 5, 5}, {6, 2, 3, 3}, {6}}, conv([]int{1, 1}, nil, nil, 2)},
		{"depthwise conv", []tensor.Shape{{2, 3, 5, 6}, {3, 1, 3, 3}, {3}}, conv([]int{1, 1}, nil, nil, 3)},
		{"depthwise conv with stride", []tensor.Shape{{2, 2, 7, 6}, {4, 1, 3, 3}, {4}}, conv([]int{2, 1}, []int{2, 3}, []int{1, 2}, 2)},
		{"layer norm", []tensor.Shape{{2, 3, 5}, {5}, {5}}, func(in Nodes) (*Node, error) { return LayerNorm(in[0], in[1], in[2], 1e-5) }},
		{"layer norm of a vector", []tensor.Shape{{5}, {5}, {5}}, func(in Nodes) (*Node, error) { return LayerNorm(in[0], in[1], in[2], 1e-5) }},
		{"linear", []tensor.Shape{{2, 3, 4}, {5, 4}, {5}}, linear},
		{"linear of a matrix without bias", []tensor.Shape{{3, 4}, {5, 4}}, linear},
		{"gelu", []tensor.Shape{{3, 7}}, func(in Nodes) (*Node, error) { return GELU(in[0]) }},
	}
}

func randomValues(seed int64, dt tensor.Dtype, shapes []tensor.Shape) []*tensor.Dense {
	r := rand.New(rand.NewSource(seed))
	retVal := make([]*tensor.Dense, len(shapes))
	for i, s := range shapes {
		f64s, f32s := make([]float64, s.TotalSize()), make([]float32, s.TotalSize())
		for j := range f64s {
			f64s[j] = r.NormFloat64()
			f32s[j] = float32(f64s[j])
		}
		var backing interface{} = f64s
		if dt == Float32 {
			backing = f32s
		}
		retVal[i] = tensor.New(tensor.WithShape(s.Clone()...), tensor.WithBacking(backing))
	}
	return retVal
}

// weighted returns a scalar to which each element of the result contributes differently.
func weighted(y *Node) *Node {
	weights := randomValues(9, y.Dtype(), []tensor.Shape{y.Shape()})[0]
	return Must(Sum(Must(HadamardProd(y, NodeFromAny(y.Graph(), weights, WithName("weights"))))))
}

func float64sOf(t testing.TB, v Value) []float64 {
	switch data := v.Data().(type) {
	case float32:
		return []float64{float64(data)}
	case float64:
		return []float64{data}
	case []float64:
		return data
	case []float32:
		retVal := make([]float64, len(data))
		for i, f := range data {
			retVal[i] = float64(f)
		}
		return retVal
	}
	t.Fatalf("unexpected type %T", v.Data())
	return nil
}

func TestKernels_gradients(t *testing.T) {
	for _, c := range kernelCases() {
		t.Run(c.name, func(t *testing.T) {
			eager := func(values []*tensor.Dense) (*EagerMachine, Nodes, *Node) {
				m := NewEagerMachine()
				var in Nodes
				for _, v := range values {
					in = append(in, NodeFromAny(m.Graph(), v, RequiresGrad()))
				}
				y, err := c.apply(in)
				require.NoError(t, err)
				return m, in, weighted(y)
			}

			values := randomValues(1, Float64, c.shapes)
			m, in, loss := eager(values)
			require.NoError(t, m.Backward(loss))
			var grads [][]float64
			for i, n := range in {
				grad, err := n.Grad()
				require.NoError(t, err)
				grads = append(grads, float64sOf(t, grad))
				data := values[i].Float64s()
				for j := range data {
					const h = 1e-5
					saved := data[j]
					data[j] = saved + h
					_, _, up := eager(values)
					data[j] = saved - h
					_, _, down := eager(values)
					data[j] = saved
					want := (up.Value().Data().(float64) - down.Value().Data().(float64)) / (2 * h)
					require.InDelta(t, want, grads[i][j], 1e-6, "input %d, element %d", i, j)
				}
			}

			// float32 has loops of its own
			m32, in32, loss32 := eager(randomValues(1, Float32, c.shapes))
			require.InDelta(t, loss.Value().Data(), loss32.Value().Data(), 1e-4)
			require.NoError(t, m32.Backward(loss32))
			for i, n := range in32 {
				grad, err := n.Grad()
				require.NoError(t, err)
				require.InDeltaSlice(t, grads[i], float64sOf(t, grad), 1e-4, "input %d", i)
			}

			// The tape machine has the same results
			g := NewGraph()
			var tapeIn Nodes
			for i, v := range randomValues(1, Float64, c.shapes) {
				tapeIn = append(tapeIn, NodeFromAny(g, v, WithName(string(rune('a'+i)))))
			}
			y, err := c.apply(tapeIn)
			require.NoError(t, err)
			cost := weighted(y)
			_, err = Grad(cost, tapeIn...)
			require.NoError(t, err)
			vm := NewTapeMachine(g, BindDualValues(tapeIn...))
			defer vm.Close()
			require.NoError(t, vm.RunAll())
			require.InDelta(t, loss.Value().Data(), cost.Value().Data(), 1e-9)
			for i, n := range tapeIn {
				grad, err := n.Grad()
				require.NoError(t, err)
				require.InDeltaSlice(t, grads[i], float64sOf(t, grad), 1e-9, "input %d", i)
			}
		})
	}
}

// The memory of intermediate gradients is reused, which must not change results.
func TestKernels_repeatedBackward(t *testing.T) {
	m := NewEagerMachine()
	values := randomValues(1, Float32, []tensor.Shape{{2, 3, 8, 8}, {3, 1, 3, 3}, {3}, {8}, {8}, {8, 8}})
	var in Nodes
	for _, v := range values {
		in = append(in, NodeFromAny(m.Graph(), v, RequiresGrad()))
	}
	var first [][]float64
	for i := 0; i < 3; i++ {
		y := Must(GroupedConv2d(in[0], in[1], in[2], []int{1, 1}, nil, nil, 3))
		y = Must(GELU(Must(Linear(Must(LayerNorm(y, in[3], in[4], 1e-6)), in[5], nil))))
		y = Must(Add(y, Must(GroupedConv2d(y, in[1], nil, []int{1, 1}, nil, nil, 3)))) // the filter has two gradients
		require.NoError(t, m.Backward(weighted(y)))
		for j, n := range in {
			grad, err := n.Grad()
			require.NoError(t, err)
			got := append([]float64(nil), float64sOf(t, grad)...)
			if i == 0 {
				first = append(first, got)
				continue
			}
			require.Equal(t, first[j], got, "gradient %d of run %d", j, i)
		}
		m.ZeroGrad(in...)
	}
}

func TestCrossEntropy(t *testing.T) {
	logits := []float64{1, 2, -1, 0.5, 0, 3}
	targets := []int{1, 0}
	for _, smoothing := range []float64{0, 0.1, 1} {
		loss := func(x []float64) (sum float64) {
			for i, target := range targets {
				row := x[i*3 : i*3+3]
				total := math.Exp(row[0]) + math.Exp(row[1]) + math.Exp(row[2])
				for j, v := range row {
					p := smoothing / 3
					if j == target {
						p += 1 - smoothing
					}
					sum -= p * (v - math.Log(total)) / 2
				}
			}
			return sum
		}
		m := NewEagerMachine()
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking(append([]float64(nil), logits...))), RequiresGrad())
		y := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking(targets)))
		n, err := CrossEntropy(x, y, smoothing)
		require.NoError(t, err)
		assert.InDelta(t, loss(logits), n.Value().Data(), 1e-12)
		require.NoError(t, m.Backward(n))
		grad, err := x.Grad()
		require.NoError(t, err)
		for i := range logits {
			up, down := append([]float64(nil), logits...), append([]float64(nil), logits...)
			up[i] += 1e-5
			down[i] -= 1e-5
			assert.InDelta(t, (loss(up)-loss(down))/2e-5, grad.Data().([]float64)[i], 1e-8)
		}
	}

	// large logits don't overflow, and classes have to exist
	m := NewEagerMachine()
	x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 2), tensor.WithBacking([]float32{1000, 0})))
	target := func(c int) *Node {
		return NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1), tensor.WithBacking([]int{c})))
	}
	assert.InDelta(t, 1000, Must(CrossEntropy(x, target(1), 0)).Value().Data(), 1e-3)
	for _, c := range []int{-1, 2} {
		_, err := CrossEntropy(x, target(c), 0)
		assert.Error(t, err)
	}
}

func TestStochasticDepth(t *testing.T) {
	const samples, size = 2000, 3
	run := func(prob float64, opts ...VMOpt) (rows []float64, grads []float64) {
		m := NewEagerMachine(opts...)
		ones := tensor.New(tensor.WithShape(samples, size), tensor.Of(Float64))
		require.NoError(t, ones.Memset(1.0))
		x := NodeFromAny(m.Graph(), ones, RequiresGrad())
		y, err := StochasticDepth(x, prob)
		require.NoError(t, err)
		require.NoError(t, m.Backward(Must(Sum(y))))
		grad, err := x.Grad()
		require.NoError(t, err)
		return y.Value().Data().([]float64), grad.Data().([]float64)
	}

	out, grad := run(0.25)
	assert.Equal(t, out, grad, "the gradients are scaled like the samples")
	kept := 0
	for i := 0; i < samples; i++ {
		row := out[i*size : (i+1)*size]
		assert.True(t, row[0] == row[1] && row[1] == row[2], "all of a sample is kept or not")
		if row[0] != 0 {
			assert.InDelta(t, 1/0.75, row[0], 1e-12)
			kept++
		}
	}
	assert.InDelta(t, 0.75, float64(kept)/samples, 0.06)

	for _, c := range []struct {
		prob float64
		opts []VMOpt
	}{{0, nil}, {0.25, []VMOpt{EvalMode()}}} {
		out, _ = run(c.prob, c.opts...)
		for _, v := range out {
			require.Equal(t, 1.0, v)
		}
	}
	for _, prob := range []float64{-0.1, 1} {
		_, err := StochasticDepth(NewScalar(NewGraph(), Float64), prob)
		assert.Error(t, err)
	}
}

func TestKernels_invalid(t *testing.T) {
	apply := func(shapes []tensor.Shape, fn func(in Nodes) (*Node, error)) error {
		m := NewEagerMachine()
		var in Nodes
		for _, v := range randomValues(1, Float32, shapes) {
			in = append(in, NodeFromAny(m.Graph(), v))
		}
		_, err := fn(in)
		return err
	}
	conv := func(pad, stride []int, groups int) func(in Nodes) (*Node, error) {
		return func(in Nodes) (*Node, error) { return GroupedConv2d(in[0], in[1], nil, pad, stride, nil, groups) }
	}
	for name, err := range map[string]error{
		"groups":        apply([]tensor.Shape{{1, 3, 4, 4}, {4, 1, 2, 2}}, conv(nil, nil, 2)),
		"no groups":     apply([]tensor.Shape{{1, 3, 4, 4}, {4, 3, 2, 2}}, conv(nil, nil, 0)),
		"channels":      apply([]tensor.Shape{{1, 3, 4, 4}, {4, 2, 2, 2}}, conv(nil, nil, 1)),
		"large filter":  apply([]tensor.Shape{{1, 3, 4, 4}, {4, 3, 5, 5}}, conv(nil, nil, 1)),
		"stride":        apply([]tensor.Shape{{1, 3, 4, 4}, {4, 3, 2, 2}}, conv(nil, []int{0, 1}, 1)),
		"padding":       apply([]tensor.Shape{{1, 3, 4, 4}, {4, 3, 2, 2}}, conv([]int{1}, nil, 1)),
		"layer norm":    apply([]tensor.Shape{{2, 3}, {2}, {3}}, func(in Nodes) (*Node, error) { return LayerNorm(in[0], in[1], in[2], 0) }),
		"linear":        apply([]tensor.Shape{{2, 3}, {3, 2}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], nil) }),
		"linear's bias": apply([]tensor.Shape{{2, 3}, {4, 3}, {3}}, func(in Nodes) (*Node, error) { return Linear(in[0], in[1], in[2]) }),
	} {
		assert.Error(t, err, name)
	}
}

// Ops that work on each element have the same value and gradient for a scalar as for the element of a tensor.
func TestKernels_scalars(t *testing.T) {
	for name, f := range map[string]func(x *Node) (*Node, error){
		"GELU":    GELU,
		"SiLU":    SiLU,
		"AddReLU": func(x *Node) (*Node, error) { return AddReLU(x, x) },
		"Rectify": Rectify,
	} {
		for _, dt := range []tensor.Dtype{Float32, Float64} {
			for _, v := range []float64{0.75, -0.5} {
				run := func(scalar bool) (value, grad float64) {
					g := NewGraph()
					var x, cost *Node
					if scalar {
						var val interface{} = v
						if dt == Float32 {
							val = float32(v)
						}
						x = NewScalar(g, dt, WithName("x"), WithValue(val))
						cost = Must(f(x))
					} else {
						var vals interface{} = []float64{v, 0}
						if dt == Float32 {
							vals = []float32{float32(v), 0}
						}
						x = NewVector(g, dt, WithShape(2), WithName("x"), WithValue(tensor.New(tensor.WithBacking(vals))))
						cost = Must(Sum(Must(f(x))))
					}
					_, err := Grad(cost, x)
					require.NoError(t, err)
					m := NewTapeMachine(g, BindDualValues(x), WithMemoryReuse(cost))
					defer m.Close()
					for i := 0; i < 2; i++ {
						m.Reset()
						require.NoError(t, m.RunAll(), "%v of a %v", name, dt)
					}
					d, err := x.Grad()
					require.NoError(t, err)
					return float64sOf(t, cost.Value())[0], float64sOf(t, d)[0]
				}
				value, grad := run(true)
				wantValue, wantGrad := run(false)
				assert.InDelta(t, wantValue, value, 1e-6, "%v(%v) of type %v", name, v, dt)
				assert.InDelta(t, wantGrad, grad, 1e-6, "gradient of %v(%v) of type %v", name, v, dt)
			}
		}
	}
}

// Ops that need tensors return an error for a scalar.
func TestKernels_invalidScalars(t *testing.T) {
	for _, op := range []Op{&stochasticDepthOp{prob: 0.5, training: true}, &globalAveragePoolOp{}, rmsNormOp{}} {
		_, err := op.Do(NewF32(1))
		require.Error(t, err, "%T", op)
	}
}
