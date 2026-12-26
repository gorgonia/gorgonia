package gorgonia

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// mlpBench is a two layer perceptron, trained with Adam on random data.
type mlpBench struct{ batch, in, hidden, out int }

func (c mlpBench) String() string {
	return fmt.Sprintf("batch=%d/%dx%dx%d", c.batch, c.in, c.hidden, c.out)
}

func (c mlpBench) dense(seed int64, scale float32, shape ...int) *tensor.Dense {
	r := rand.New(rand.NewSource(seed))
	data := make([]float32, tensor.Shape(shape).TotalSize())
	for i := range data {
		data[i] = float32(r.NormFloat64()) * scale
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(data))
}

func (c mlpBench) data() (x, y *tensor.Dense) {
	return c.dense(1, 1, c.batch, c.in), c.dense(2, 1, c.batch, c.out)
}

func (c mlpBench) params(g *ExprGraph) Nodes {
	mk := func(name string, seed int64, shape ...int) *Node {
		return NodeFromAny(g, c.dense(seed, 0.1, shape...), WithName(name), RequiresGrad())
	}
	return Nodes{mk("w1", 3, c.in, c.hidden), mk("b1", 4, 1, c.hidden), mk("w2", 5, c.hidden, c.out), mk("b2", 6, 1, c.out)}
}

func (c mlpBench) cost(p Nodes, x, y *Node) *Node {
	h := Must(Tanh(Must(BroadcastAdd(Must(Mul(x, p[0])), p[1], nil, []byte{0}))))
	o := Must(BroadcastAdd(Must(Mul(h, p[2])), p[3], nil, []byte{0}))
	return Must(Mean(Must(Square(Must(Sub(o, y))))))
}

// eager returns the parameters, and a function that performs a training step.
func (c mlpBench) eager(tb testing.TB) (Nodes, func()) {
	m := NewEagerMachine()
	g := m.Graph()
	p := c.params(g)
	model, solver := NodesToValueGrads(p), NewAdamSolver(WithLearnRate(0.001))
	xv, yv := c.data()
	return p, func() {
		require.NoError(tb, m.Backward(c.cost(p, NodeFromAny(g, xv), NodeFromAny(g, yv))))
		require.NoError(tb, solver.Step(model))
	}
}

// tape is like eager, but compiles the graph up front.
func (c mlpBench) tape(tb testing.TB) (Nodes, func(), func()) {
	g := NewGraph()
	p := c.params(g)
	x := NewMatrix(g, Float32, WithShape(c.batch, c.in), WithName("x"))
	y := NewMatrix(g, Float32, WithShape(c.batch, c.out), WithName("y"))
	_, err := Grad(c.cost(p, x, y), p...)
	require.NoError(tb, err)
	m := NewTapeMachine(g, BindDualValues(p...))
	model, solver := NodesToValueGrads(p), NewAdamSolver(WithLearnRate(0.001))
	xv, yv := c.data()
	return p, func() {
		require.NoError(tb, Let(x, xv))
		require.NoError(tb, Let(y, yv))
		require.NoError(tb, m.RunAll())
		require.NoError(tb, solver.Step(model))
		m.Reset()
	}, func() { m.Close() }
}

func TestEagerMachine_trainsLikeTapeMachine(t *testing.T) {
	c := mlpBench{16, 8, 12, 3}
	ep, estep := c.eager(t)
	tp, tstep, done := c.tape(t)
	defer done()
	for i := 0; i < 50; i++ {
		estep()
		tstep()
	}
	for i := range ep {
		assert.InDeltaSlice(t, tp[i].Value().Data(), ep[i].Value().Data(), 1e-4, "parameter %d", i)
		assert.NotEqual(t, c.params(NewGraph())[i].Value().Data(), ep[i].Value().Data(), "parameter %d was not trained", i)
	}
}

func BenchmarkTrainingStep(b *testing.B) {
	for _, c := range []mlpBench{{32, 10, 32, 1}, {64, 64, 128, 10}, {256, 256, 512, 10}} {
		b.Run(c.String()+"/tape", func(b *testing.B) {
			_, step, done := c.tape(b)
			defer done()
			step()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				step()
			}
		})
		b.Run(c.String()+"/eager", func(b *testing.B) {
			_, step := c.eager(b)
			step()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				step()
			}
		})
	}
}

// BenchmarkTrainingSetup measures what it takes to get to the first step, including compilation.
func BenchmarkTrainingSetup(b *testing.B) {
	c := mlpBench{32, 10, 32, 1}
	b.Run("tape", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, _, done := c.tape(b)
			done()
		}
	})
	b.Run("eager", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			c.eager(b)
		}
	})
}
