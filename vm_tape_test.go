package gorgonia

import (
	"fmt"
	"hash"
	"hash/fnv"
	"reflect"
	"strings"
	"testing"

	"github.com/chewxy/hm"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func Test_tapeMachine_Reset(t *testing.T) {
	g := NewGraph()

	var x, y, z *Node
	var err error

	// define the expression
	x = NewScalar(g, Float64, WithName("x"))
	y = NewScalar(g, Float64, WithName("y"))
	if z, err = Add(x, y); err != nil {
		t.Fatal(err)
	}

	// create a VM to run the program on
	m1 := NewTapeMachine(g)
	m2 := NewTapeMachine(g)
	defer m1.Close()
	defer m2.Close()

	// set initial values then run
	Let(x, 2.0)
	Let(y, 2.5)
	if err = m1.RunAll(); err != nil {
		t.Fatal(err)
	}
	if z.Value().Data().(float64) != 4.5 {
		t.Fatalf("Expected %v, got %v", 4.5, z.Value())
	}
	m1.Reset()
	if !reflect.DeepEqual(m1.locMap, m2.locMap) {
		t.Fatalf("expected locmap\n\n%#v, got\n\n%#v", m1, m2)
	}
	if !reflect.DeepEqual(m1.p, m2.p) {
		t.Fatalf("expected program\n\n%#v, got\n\n%#v", m1, m2)
	}
	if !reflect.DeepEqual(m1.cpumem, m2.cpumem) {
		t.Fatalf("expected cpumem\n\n%#v, got\n\n%#v", m1, m2)
	}
	if !reflect.DeepEqual(m1.gpumem, m2.gpumem) {
		t.Fatalf("expected gpumem\n\n%#v, got\n\n%#v", m1, m2)
	}
	if !reflect.DeepEqual(m1.pc, m2.pc) {
		t.Fatalf("expected pc\n\n%#v, got\n\n%#v", m1, m2)
	}
}

func Test_tapeMachineEvalMode(t *testing.T) {
	c := require.New(t)

	g := NewGraph()

	x := NewTensor(g, Float32, 2, WithShape(3, 2), WithInit(GlorotN(1)), WithName("x"))
	scale := NewTensor(g, Float32, 2, WithShape(1, 2), WithInit(GlorotN(1)), WithName("scale"))
	bias := NewTensor(g, Float32, 2, WithShape(1, 2), WithInit(GlorotN(1)), WithName("bias"))

	y, _, _, op, err := BatchNorm(x, scale, bias, 0.9, 1e-5)
	c.NoError(err)

	op.SetTraining(true)

	var yVal, scaleVal Value
	Read(y, &yVal)
	Read(scale, &scaleVal)

	cost, _ := Mean(y)

	if _, err := Grad(cost, x, scale, bias); err != nil {
		t.Fatal(err)
	}

	trainVM := NewTapeMachine(g, BindDualValues(x, scale, bias), TraceExec())

	err = trainVM.RunAll()
	c.NoError(err)

	evalVM := NewTapeMachine(g, EvalMode())
	err = evalVM.RunAll()
	c.NoError(err)
}

type faultyOp struct{}

// Arity returns 1
func (i faultyOp) Arity() int { return 2 }

func (i faultyOp) Type() hm.Type {
	a := hm.TypeVariable('a')

	return hm.NewFnType(a, a, a)
}

func (i faultyOp) InferShape(ds ...DimSizer) (tensor.Shape, error) { return ds[0].(tensor.Shape), nil }

func (i faultyOp) Do(vs ...Value) (Value, error) {
	return vs[0], nil
}

func (i faultyOp) ReturnsPtr() bool      { return true }
func (i faultyOp) CallsExtern() bool     { return false }
func (i faultyOp) OverwritesInput() int  { return -1 }
func (i faultyOp) WriteHash(h hash.Hash) { fmt.Fprintf(h, "I") }

func (i faultyOp) Hashcode() uint32 {
	h := fnv.New32a()
	i.WriteHash(h)
	return h.Sum32()
}

func (i faultyOp) String() string { return "FaultyOp" }

func Test_tapeMachinePointerWatchOk(t *testing.T) {
	var err error

	c := require.New(t)

	g := NewGraph()

	a := NewTensor(g, Float32, 2, WithShape(2, 2), WithInit(GlorotN(1)), WithName("a"))

	out := Must(Mul(a, a))
	out = Must(Mul(a, out))
	out = Must(Mul(a, out))

	trainVM := NewTapeMachine(g, WithPointerWatch())

	for i := 0; i < 3; i++ {
		err = trainVM.RunAll()
		c.NoError(err)
	}
}

func Test_tapeMachinePointerWatchFail(t *testing.T) {
	var err error

	c := require.New(t)

	g := NewGraph()

	ts := tensor.New(tensor.WithShape(2, 2), tensor.WithBacking([]float32{1, 2, 3, 4}))

	a := NewTensor(g, Float32, 2, WithShape(2, 2), WithValue(ts), WithName("a"))
	b := NewTensor(g, Float32, 2, WithShape(2, 2), WithValue(ts), WithName("b"))

	prod := Must(HadamardProd(a, b))
	out := Must(ApplyOp(&faultyOp{}, prod, b))

	trainVM := NewTapeMachine(g, WithPointerWatch())
	err = trainVM.RunAll()
	c.Error(err)
	t.Logf("error: %v", err)

	// in this test, prod and out both have the same value which is not right
	t.Logf("prod: %v", prod.Value())
	t.Logf("out: %v", out.Value())

	c.True(strings.Contains(err.Error(), "Pointer clash found in value."))
}

// Test_tapeMachineRegisterReuse tests that intermediate values are not overwritten
// when they shouldn't be. This is a regression test for issue #576.
// See: https://github.com/gorgonia/gorgonia/issues/576
func Test_tapeMachineRegisterReuse(t *testing.T) {
	c := require.New(t)

	g := NewGraph()

	// Create input tensors
	aVal := tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{1, 2, 3, 4}))
	bVal := tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{10, 20, 30, 40}))

	a := NewTensor(g, Float64, 1, WithShape(4), WithValue(aVal), WithName("a"))
	b := NewTensor(g, Float64, 1, WithShape(4), WithValue(bVal), WithName("b"))

	// squared = a * a (element-wise)
	squared := Must(Square(a))

	// result = squared + b
	result := Must(Add(squared, b))

	// Run the tape machine
	vm := NewTapeMachine(g)
	defer vm.Close()

	err := vm.RunAll()
	c.NoError(err)

	// Verify result is correct: [1+10, 4+20, 9+30, 16+40] = [11, 24, 39, 56]
	resultData := result.Value().Data().([]float64)
	c.Equal([]float64{11, 24, 39, 56}, resultData, "result should be [11, 24, 39, 56]")

	// CRITICAL: Verify squared retains its correct value: [1, 4, 9, 16]
	// Before the fix for issue #576, squared would incorrectly show [11, 24, 39, 56]
	// because it shared the same register as result.
	squaredData := squared.Value().Data().([]float64)
	c.Equal([]float64{1, 4, 9, 16}, squaredData, "squared should be [1, 4, 9, 16], not aliased with result")

	// Verify they don't share the same backing memory
	squaredPtr := reflect.ValueOf(squared.Value().Data()).Pointer()
	resultPtr := reflect.ValueOf(result.Value().Data()).Pointer()
	c.NotEqual(squaredPtr, resultPtr, "squared and result should not share the same backing memory")
}

// The result of a reshape shares its memory with the input. If a later operation is allowed to overwrite that
// result, it overwrites the input too, and every following run computes something else.
func Test_tapeMachineReshapeKeepsInput(t *testing.T) {
	reshape := func(n *Node) *Node { return Must(Reshape(n, tensor.Shape{3, 2})) }

	testCases := []struct {
		desc     string
		f        func(x, c *Node) *Node
		expected float64
	}{
		{"sub", func(x, c *Node) *Node { return Must(Sub(reshape(x), c)) }, 15},
		{"square", func(x, c *Node) *Node { return Must(Square(reshape(x))) }, 91},
		{"used twice", func(x, c *Node) *Node {
			r := reshape(x)
			return Must(Add(r, Must(Square(r))))
		}, 112},
	}

	for _, tC := range testCases {
		for _, withGrad := range []bool{false, true} {
			t.Run(fmt.Sprintf("%v, gradient: %t", tC.desc, withGrad), func(t *testing.T) {
				req := require.New(t)

				g := NewGraph()
				xVal := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 2, 3, 4, 5, 6}))
				x := NewMatrix(g, Float64, WithShape(2, 3), WithValue(xVal), WithName("x"))
				c := NewMatrix(g, Float64, WithShape(3, 2), WithInit(Ones()), WithName("c"))
				cost := Must(Sum(tC.f(x, c)))
				if withGrad {
					_, err := Grad(cost, x)
					req.NoError(err)
				}

				vm := NewTapeMachine(g)
				defer vm.Close()
				for i := 0; i < 3; i++ {
					req.NoError(vm.RunAll())
					req.Equal(tC.expected, cost.Value().Data(), "cost of run %d", i)
					req.Equal([]float64{1, 2, 3, 4, 5, 6}, x.Value().Data(), "x after run %d", i)
					vm.Reset()
				}
			})
		}
	}
}

type panickingOp struct{ elemUnaryOp }

func (op panickingOp) Do(...Value) (Value, error) { panic("from an op") }

// Without external devices, a program runs on the goroutine that calls RunAll,
// so the caller can recover from a panic in an op.
func Test_tapeMachineRecoverFromPanic(t *testing.T) {
	if CUDA {
		t.Skip("CUDA builds run instructions on a separate goroutine")
	}
	g := NewGraph()
	x := NewVector(g, Float64, WithShape(2), WithValue(tensor.New(tensor.WithBacking([]float64{1, 2}))))
	Must(ApplyOp(panickingOp{newElemUnaryOp(squareOpType, x)}, x))

	m := NewTapeMachine(g)
	defer m.Close()
	require.PanicsWithValue(t, "from an op", func() { m.RunAll() })
}

func Test_tapeMachineClosureQueueCleared(t *testing.T) {
	g := NewGraph()
	x := NewScalar(g, Float64, WithName("x"), WithValue(3.0))
	y := NewScalar(g, Float64, WithName("y"), WithValue(4.0))
	// z = x * y; dz/dx = y (an input node, which emits an Iop gradient queued into closureQueue)
	z := Must(Mul(x, y))
	_, err := Grad(z, x, y)
	require.NoError(t, err)

	m := NewTapeMachine(g, BindDualValues(x, y))
	defer m.Close()
	for i := 0; i < 2; i++ {
		require.NoError(t, m.RunAll())
		xg, err := x.Grad()
		require.NoError(t, err)
		require.Equal(t, 4.0, xg.Data())
		require.NoError(t, x.boundTo.(*dualValue).SetDeriv(NewF64(0)))
		require.NoError(t, y.boundTo.(*dualValue).SetDeriv(NewF64(0)))
		m.Reset()
	}
}

func BenchmarkTapeMachineSmallGraph(b *testing.B) {
	g := NewGraph()
	x := NewVector(g, Float64, WithShape(4), WithValue(tensor.New(tensor.WithBacking([]float64{1, 2, 3, 4}))))
	Must(Add(Must(Square(x)), x))

	m := NewTapeMachine(g)
	defer m.Close()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.RunAll(); err != nil {
			b.Fatal(err)
		}
		m.Reset()
	}
}
