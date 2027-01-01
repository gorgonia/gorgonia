package gorgonia

import (
	"io/ioutil"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestLogStabilization(t *testing.T) {
	g := NewGraph()

	// log(a+1)
	x := NewVector(g, Float64, WithName("x"), WithShape(2))
	p := Must(Add(x, onef64))
	lp := Must(Log(p))
	if lp.children[0] != x {
		t.Error("Oops.")
		ioutil.WriteFile("log(a+1).dot", []byte(lp.ToDot()), 0644)
	}

	// log(1+a)
	p = Must(Add(onef64, x))
	lp = Must(Log(p))
	if lp.children[0] != x {
		t.Error("Oops.")
		ioutil.WriteFile("log(1+a).dot", []byte(lp.ToDot()), 0644)
	}

	//log(1-a)
	m := Must(Sub(onef64, x))
	lp = Must(Log(m))
	if euo, ok := lp.children[0].op.(elemUnaryOp); !ok {
		t.Error("Oops.")
	} else {
		if euo.unaryOpType() != negOpType {
			t.Error("Expected Neg Op")
		}

		if lp.children[0].children[0] != x {
			t.Error("Oops.")
		}
	}

	if t.Failed() {
		ioutil.WriteFile("log(1-a).dot", []byte(lp.ToDot()), 0644)
	}

	//log(a-1)
	m = Must(Sub(x, onef64))
	lp = Must(Log(m))
	//TODO: surely there is a better way to test?
	if lp.children[0] == x {
		t.Error("Oops.")
	}

	// log(a+2)
	// We expect to keep the same operation tree, without stabilization
	p = Must(Add(x, twof64))
	lp = Must(Log(p))
	if lp.children[0] != p {
		t.Error("Oops.")
		ioutil.WriteFile("log(a+2).dot", []byte(lp.ToDot()), 0644)
	}
}

func TestExpStabilization(t *testing.T) {
	g := NewGraph()

	x := NewVector(g, Float64, WithName("x"), WithShape(2))
	e := Must(Exp(x))
	s := Must(Sub(e, onef64))

	if s.children[0] != x {
		t.Error("oops")
	}

	if euo, ok := s.op.(elemUnaryOp); !ok || (ok && euo.unaryOpType() != expm1OpType) {
		t.Error("oops")
	}

	if t.Failed() {
		ioutil.WriteFile("exp(a)-1.dot", []byte(s.ToDot()), 0644)
	}
}

func TestLogSigmoidStabilization(t *testing.T) {
	g := NewGraph()

	stabilization = true
	x := NewVector(g, Float64, WithName("x"), WithShape(2))
	y := Must(Sigmoid(x))
	WithName("y")(y)
	logY := Must(Log(y))
	WithName("log(sigmoid(x))")(logY)

	if euo, ok := logY.op.(elemUnaryOp); !ok || (ok && euo.unaryOpType() != negOpType) {
		t.Error("Oops")
	}

	if euo, ok := logY.children[0].op.(elemUnaryOp); !ok || (ok && euo.unaryOpType() != softplusOpType) {
		t.Error("Oops2")
	}

	if euo, ok := logY.children[0].children[0].op.(elemUnaryOp); !ok || (ok && euo.unaryOpType() != negOpType) {
		t.Error("Oops3")
	}

	if logY.children[0].children[0].children[0] != x {
		t.Errorf("Oops4: %v", logY.children[0].children[0].children[0].Name())
	}

	if t.Failed() {
		ioutil.WriteFile("fullGraph.dot", []byte(g.ToDot()), 0644)
		ioutil.WriteFile("logY.dot", []byte(logY.ToDot()), 0644)
	}
}

// Log uses a more stable expression for some inputs. That must not change the input, which can be used elsewhere, or read after the run.
func TestLog_keepsInput(t *testing.T) {
	x := []float64{0.3, -1.2, 2}
	var sum float64
	for _, v := range x {
		sum += math.Exp(v)
	}
	softmax := func(v float64) float64 { return math.Exp(v) / sum }
	sigmoid := func(v float64) float64 { return 1 / (1 + math.Exp(-v)) }
	for name, c := range map[string]struct {
		in   func(x *Node) (*Node, error)
		want func(v float64) float64
	}{
		"softmax":     {func(x *Node) (*Node, error) { return SoftMax(x) }, softmax},
		"2 * softmax": {func(x *Node) (*Node, error) { return Mul(NewConstant(2.0), Must(SoftMax(x))) }, func(v float64) float64 { return 2 * softmax(v) }},
		"sigmoid":     {Sigmoid, sigmoid},
	} {
		for _, logFirst := range []bool{true, false} {
			g := NewGraph()
			in := Must(c.in(NodeFromAny(g, tensor.New(tensor.WithBacking(x)), WithName("x"))))
			var log, square *Node
			if logFirst {
				log = Must(Log(in))
				square = Must(Square(in))
			} else {
				square = Must(Square(in))
				log = Must(Log(in))
			}
			product := Must(HadamardProd(in, log))
			m := NewTapeMachine(g)
			require.NoError(t, m.RunAll())
			for i, v := range x {
				p := c.want(v)
				require.InDelta(t, p, in.Value().Data().([]float64)[i], 1e-12, name)
				require.InDelta(t, math.Log(p), log.Value().Data().([]float64)[i], 1e-12, name)
				require.InDelta(t, p*p, square.Value().Data().([]float64)[i], 1e-12, name)
				require.InDelta(t, p*math.Log(p), product.Value().Data().([]float64)[i], 1e-12, name)
			}
			m.Close()
		}
	}
}

// A node that a more stable expression has replaced is still a cost if the caller says so.
func TestLispMachine_replacedCost(t *testing.T) {
	sigmoid := 1 / (1 + math.Exp(-0.5))
	for name, subgraph := range map[string]func(g *ExprGraph, x, loss *Node) *ExprGraph{
		"SubgraphRoots":      func(g *ExprGraph, x, loss *Node) *ExprGraph { return g.SubgraphRoots(loss) },
		"ExactSubgraphRoots": func(g *ExprGraph, x, loss *Node) *ExprGraph { return g.ExactSubgraphRoots(loss) },
		"Subgraph":           func(g *ExprGraph, x, loss *Node) *ExprGraph { return g.Subgraph(x, loss) },
		"Subgraph with an unused input": func(g *ExprGraph, x, loss *Node) *ExprGraph {
			return g.Subgraph(x, loss, NewScalar(g, Float64, WithName("unused"), WithValue(1.0)))
		},
		"Subgraph with another cost": func(g *ExprGraph, x, loss *Node) *ExprGraph {
			w := NewScalar(g, Float64, WithName("w"), WithValue(1.0))
			return g.Subgraph(x, w, loss, Must(Square(w)))
		},
	} {
		g := NewGraph()
		x := NewScalar(g, Float64, WithName("x"), WithValue(0.5))
		loss := Must(Sigmoid(x))
		Must(Log(loss))
		m := NewLispMachine(subgraph(g, x, loss))
		require.NoError(t, m.RunAll(), name)
		grad, err := x.Grad()
		require.NoError(t, err, name)
		require.InDelta(t, sigmoid*(1-sigmoid), grad.Data(), 1e-12, name)
		m.Close()
	}
}

// The input of a log isn't a cost, whether the log is calculated in another way or not.
func TestLispMachine_logOfResult(t *testing.T) {
	sigmoid := 1 / (1 + math.Exp(-0.5))
	for name, c := range map[string]struct {
		f, log func(*Node) (*Node, error)
		want   float64
	}{
		"log(square)":  {Square, Log, 2 / 0.5},
		"log(sigmoid)": {Sigmoid, Log, 1 - sigmoid},
		"log1p(exp)":   {Exp, Log1p, sigmoid},
	} {
		g := NewGraph()
		x := NewScalar(g, Float64, WithName("x"), WithValue(0.5))
		var value Value
		Read(Must(c.log(Must(c.f(x)))), &value)
		m := NewLispMachine(g)
		require.NoError(t, m.RunAll(), name)
		grad, err := x.Grad()
		require.NoError(t, err, name)
		require.InDelta(t, c.want, grad.Data(), 1e-12, name)
		m.Close()
	}
}

// A subgraph with all the nodes has the same costs as the graph, and so has a clone.
func TestLispMachine_replacedInSubgraph(t *testing.T) {
	for _, clone := range []bool{false, true} {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{0, 0})), WithName("x"))
		p := Must(SoftMax(x))
		log := Must(Log(p))
		Must(Sum(Must(HadamardProd(log, NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 3})), WithName("weights"))))))
		if clone {
			g = g.Clone().(*ExprGraph)
			x = g.ByName("x")[0]
		}
		m := NewLispMachine(g.Subgraph(g.AllNodes()...))
		require.NoError(t, m.RunAll(), "clone: %v", clone)
		grad, err := x.Grad()
		require.NoError(t, err)
		require.InDeltaSlice(t, []float64{-1, 1}, grad.Data(), 1e-12, "clone: %v", clone)
		m.Close()
	}
}

// SubgraphRoots also finds what reads a node that has been replaced.
func TestSubgraphRoots_readReplaced(t *testing.T) {
	for name, machine := range map[string]func(g *ExprGraph) VM{
		"tape": func(g *ExprGraph) VM { return NewTapeMachine(g) },
		"lisp": func(g *ExprGraph) VM { return NewLispMachine(g) },
	} {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{0, math.Log(3)})), WithName("x"))
		p := Must(SoftMax(x))
		double := Must(Mul(NewConstant(2.0), p))
		var pValue, doubleValue Value
		Read(p, &pValue)
		Read(double, &doubleValue)
		sub := g.SubgraphRoots(Must(Sum(Must(Log(double)))))
		require.Len(t, sub.Roots(), 1, name)
		m := machine(sub)
		require.NoError(t, m.RunAll(), name)
		require.NotNil(t, pValue, name)
		require.NotNil(t, doubleValue, name)
		require.InDeltaSlice(t, []float64{0.25, 0.75}, pValue.Data(), 1e-12, name)
		require.InDeltaSlice(t, []float64{0.5, 1.5}, doubleValue.Data(), 1e-12, name)
		m.Close()
	}
}

// Reading a node that other nodes in the subgraph use, or its log, doesn't make it a cost.
func TestSubgraph_readIsNoCost(t *testing.T) {
	sigmoid := 1 / (1 + math.Exp(-0.5))
	for name, c := range map[string]struct {
		f    func(*Node) (*Node, error)
		want float64
	}{"square": {Square, 2 / 0.5}, "sigmoid": {Sigmoid, 1 - sigmoid}} {
		for _, listed := range []bool{true, false} {
			g := NewGraph()
			x := NewScalar(g, Float64, WithName("x"), WithValue(0.5))
			y := Must(c.f(x))
			var value Value
			Read(y, &value)
			log := Must(Log(y))
			nodes := g.walkFromRoots(log) // contains the square, but not the sigmoid
			if listed && !nodes.Contains(y) {
				nodes = append(nodes, y)
			}
			m := NewLispMachine(g.Subgraph(nodes...))
			require.NoError(t, m.RunAll(), name)
			grad, err := x.Grad()
			require.NoError(t, err)
			require.InDelta(t, c.want, grad.Data(), 1e-12, name)
			require.NotNil(t, value, name)
			m.Close()
		}
	}
}

// A node whose log is calculated in another way stays in the graph, and the nodes after it are costs.
func TestLog_keepsSum(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, 3})), WithName("x"))
	sum := Must(Add(x, onef64))
	cost := Must(Sum(Must(Log(sum))))
	require.Nil(t, cost.replacedBy)
	require.Contains(t, g.AllNodes(), sum)
	m := NewLispMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	grad, err := x.Grad()
	require.NoError(t, err)
	require.Equal(t, []float64{0.5, 0.25}, grad.Data())
	require.Equal(t, []float64{2, 4}, sum.Value().Data())
}

// An infinite value that the cost isn't calculated from doesn't change the gradient.
func TestLispMachine_unusedInfinity(t *testing.T) {
	for name, cost := range map[string]func(exp *Node) *Node{
		"log(1 + exp)":                 func(exp *Node) *Node { return Must(Log(Must(Add(onef32, exp)))) },
		"used elsewhere, log1p(exp)":   func(exp *Node) *Node { Must(Square(exp)); return Must(Log1p(exp)) },
		"used elsewhere, log(1 + exp)": func(exp *Node) *Node { Must(Square(exp)); return Must(Log(Must(Add(exp, onef32)))) },
	} {
		for _, read := range []bool{true, false} {
			g := NewGraph()
			x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float32{100, 0})), WithName("x"))
			exp := Must(Exp(x))
			var value Value
			if read {
				Read(exp, &value)
			}
			m := NewLispMachine(g.SubgraphRoots(Must(Sum(cost(exp)))))
			require.NoError(t, m.RunAll(), name)
			grad, err := x.Grad()
			require.NoError(t, err)
			require.InDeltaSlice(t, []float32{1, 0.5}, grad.Data(), 1e-6, "%v, read: %v", name, read)
			m.Close()
		}
	}
}

// The more stable expressions are also used behind a double negation.
func TestLog_doubleNegation(t *testing.T) {
	double := func(n *Node) *Node { return Must(Neg(Must(Neg(n)))) }
	inf := math.Inf(1)
	for name, c := range map[string]struct {
		f    func(x *Node) *Node
		want []float64
		grad []float64
	}{
		"log1p(exp)":       {func(x *Node) *Node { return Must(Log1p(double(Must(Exp(x))))) }, []float64{1000, math.Ln2}, []float64{1, 0.5}},
		"log(1 - -exp)":    {func(x *Node) *Node { return Must(Log(Must(Sub(onef64, Must(Neg(Must(Exp(x)))))))) }, []float64{1000, math.Ln2}, []float64{1, 0.5}},
		"log(sigmoid(-x))": {func(x *Node) *Node { return Must(Log(double(Must(Sigmoid(Must(Neg(x))))))) }, []float64{-1000, -math.Ln2}, []float64{-1, -0.5}},
		"log1p(-sigmoid)":  {func(x *Node) *Node { return Must(Log1p(double(Must(Neg(Must(Sigmoid(x))))))) }, []float64{-1000, -math.Ln2}, []float64{-1, -0.5}},
		"log(softmax)":     {func(x *Node) *Node { return Must(Log(double(Must(SoftMax(x))))) }, []float64{0, -1000}, []float64{1, -1}},
		"log(1 * softmax)": {func(x *Node) *Node { return Must(Log(Must(Mul(NewConstant(1.0), double(Must(SoftMax(x))))))) }, []float64{0, -1000}, []float64{1, -1}},
		"four times":       {func(x *Node) *Node { return Must(Log1p(double(double(Must(Exp(x)))))) }, []float64{1000, math.Ln2}, []float64{1, 0.5}},
	} {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1000, 0})), WithName("x"))
		y := c.f(x)
		// the sum of the gradients of a softmax is 0, so the elements need different weights
		weights := []float64{1, 1}
		if c.grad[0] == -c.grad[1] {
			weights[1] = 2
			c.grad = []float64{-2, 2}
		}
		Must(Sum(Must(HadamardProd(y, NodeFromAny(g, tensor.New(tensor.WithBacking(weights)), WithName("weights"))))))
		m := NewLispMachine(g)
		require.NoError(t, m.RunAll(), name)
		require.NotContains(t, y.Value().Data(), inf, name)
		require.InDeltaSlice(t, c.want, y.Value().Data(), 1e-12, name)
		grad, err := x.Grad()
		require.NoError(t, err)
		require.InDeltaSlice(t, c.grad, grad.Data(), 1e-12, name)
		m.Close()
	}
}

func TestSub_doubleNegation(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(40.0))
	small := NewScalar(g, Float64, WithName("small"), WithValue(1e-17))
	oneMinusSigmoid := Must(Sub(onef64, Must(Neg(Must(Neg(Must(Sigmoid(x))))))))
	expMinusOne := Must(Sub(Must(Neg(Must(Neg(Must(Exp(small)))))), onef64))
	m := NewTapeMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.InEpsilon(t, math.Exp(-40), oneMinusSigmoid.Value().Data(), 1e-12)
	require.InEpsilon(t, 1e-17, expMinusOne.Value().Data(), 1e-12)
}

// An assignment of a replaced node belongs to a subgraph only if the node does.
func TestSubgraphRoots_assignReplaced(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(0.0))
	p := Must(Sigmoid(x))
	Set(NewScalar(g, Float64, WithName("q"), WithValue(0.0)), p)
	sub := g.SubgraphRoots(Must(Log(p)))
	require.NotContains(t, sub.AllNodes(), p)
	m := NewLispMachine(sub)
	defer m.Close()
	require.NoError(t, m.RunAll())
	grad, err := x.Grad()
	require.NoError(t, err)
	require.InDelta(t, 0.5, grad.Data(), 1e-12)
}

// A value that is assigned to another node isn't a cost.
func TestSubgraph_assignedIsNoCost(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(3.0))
	Must(Square(x))
	Set(x, Must(Sub(x, NewScalar(g, Float64, WithName("step"), WithValue(0.5)))))
	m := NewLispMachine(g.Subgraph(g.AllNodes()...))
	defer m.Close()
	require.NoError(t, m.RunAll())
	grad, err := x.Grad()
	require.NoError(t, err)
	require.Equal(t, 6.0, grad.Data())
}

// Reading the value of a replaced node changes nothing, also if that value is infinite.
func TestLispMachine_readReplaced(t *testing.T) {
	for reads := 0; reads <= 2; reads++ {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithBacking([]float32{100, 0})), WithName("x"))
		exp := Must(Exp(x))
		values := make([]Value, reads)
		for i := range values {
			Read(exp, &values[i])
		}
		Must(Sum(Must(Log1p(exp))))
		m := NewLispMachine(g)
		require.NoError(t, m.RunAll(), "%d reads", reads)
		grad, err := x.Grad()
		require.NoError(t, err)
		require.InDeltaSlice(t, []float32{1, 0.5}, grad.Data(), 1e-6, "%d reads", reads)
		for _, v := range values {
			require.Equal(t, []float32{float32(math.Inf(1)), 1}, v.Data())
		}
		m.Close()
	}
}
