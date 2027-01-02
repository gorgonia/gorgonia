package gorgonia

import (
	"fmt"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestSumOpGrad(t *testing.T) {
	t.SkipNow()
	assert := assert.New(t)
	// var g *ExprGraph
	var z, sz *Node
	var grads Nodes
	var err error
	var op sumOp

	_, _, _, z = simpleVecEqn()
	sz = Must(Sum(z))
	// t.Logf(" %v  %v %v %v", g, x, y, z)

	diffWRT := sz.diffWRT()
	assert.Equal([]bool{true}, diffWRT)

	op = sz.op.(sumOp)
	grads, err = op.SymDiff(Nodes{z}, sz, onef64)
	assert.Nilf(err, "Got %+v", err)
	assert.Equal(1, len(grads))
	t.Logf("%v", grads[0])
}

func TestSumOpFakeVec(t *testing.T) {
	g := NewGraph()

	xv := tensor.New(tensor.WithBacking([]float64{1, 2}), tensor.WithShape(2, 1))
	yv := tensor.New(tensor.WithBacking([]float64{10, 20}), tensor.WithShape(1, 2))
	x := NewMatrix(g, Float64, WithName("x"), WithShape(2, 1), WithValue(xv))
	y := NewMatrix(g, Float64, WithName("y"), WithShape(1, 2), WithValue(yv))
	sx, _ := Sum(x)
	sy, _ := Sum(y)

	assert.True(t, sx.Shape().Eq(tensor.ScalarShape()))
	assert.True(t, sy.Shape().Eq(tensor.ScalarShape()))

	sx2, _ := Sum(x, 1)
	assert.True(t, sx2.Shape().Eq(tensor.Shape{2}))

	vm := NewTapeMachine(g)
	vm.RunAll()

	assert.Equal(t, 3.0, sx.Value().Data(), "Expected sx to be 3.0")
	assert.Equal(t, 30.0, sy.Value().Data(), "Expected sy to be 30.0")
	assert.Equal(t, []float64{1, 2}, sx2.Value().Data(), "sx2 should be a flat array")
}

func TestSumOpDiff(t *testing.T) {
	defer runtime.GC()
	assert := assert.New(t)
	var g, g2 *ExprGraph
	var x, y, z, a, b, c *Node
	// var x, y, a, b *Node
	var xG, yG, aG, bG Value
	// var xG, aG Value
	// var prog *program
	// var locMap map[*Node]register
	var m *tapeMachine
	var m2 *lispMachine
	var err error

	// Basic Test case: a vector is summed

	g = NewGraph()
	x = NewVector(g, Float64, WithName("x"), WithShape(5), WithInit(RangedFrom(0)))
	y = Must(Sum(x))
	WithName("y")(y)

	Grad(y, x)

	// ioutil.WriteFile("SumOp.dot", []byte(g.ToDot()), 0644)

	m = NewTapeMachine(g)
	defer m.Close()
	if err = m.RunAll(); err != nil {
		t.Error(err)
	}

	g2 = NewGraph()
	a = NewVector(g2, Float64, WithShape(5), WithInit(RangedFrom(0)))
	b = Must(Sum(a))

	m2 = NewLispMachine(g2, WithWatchlist())
	defer m2.Close()
	if err = m2.RunAll(); err != nil {
		t.Error(err)
	}

	if aG, err = a.Grad(); err != nil {
		t.Error(err)
	}

	if xG, err = x.Grad(); err != nil {
		t.Error(err)
	}

	if bG, err = b.Grad(); err != nil {
		t.Error(err)
	}

	if yG, err = y.Grad(); err != nil {
		t.Error(err)
	}

	assert.True(ValueEq(x.Value(), a.Value()))
	assert.True(ValueEq(xG, aG))
	assert.True(ValueEq(y.Value(), b.Value()))
	assert.True(ValueEq(yG, bG))

	// long standing bug: sometimes the derivation will get executed in the machine first
	// for example, the deriv of y is 1, and occasionally, the machine will choose to
	// execute const 1 into register 0
	// It would then fail to bind to y's boundTo, because at that point in time, y is still unknown.

	// assert.Equal(y.Grad(), b.Grad())

	// Slightly more advanced test case: A matrix is summed
	g = NewGraph()
	x = NewMatrix(g, Float64, WithName("x"), WithShape(11, 7), WithInit(RangedFrom(0)))
	y = Must(Sum(x))
	WithName("y")(y)

	Grad(y, x)

	m = NewTapeMachine(g)
	defer m.Close()
	if err = m.RunAll(); err != nil {
		t.Error(err)
	}

	g2 = NewGraph()
	a = NewMatrix(g2, Float64, WithName("x"), WithShape(11, 7), WithInit(RangedFrom(0)))
	b = Must(Sum(a))

	m2 = NewLispMachine(g2)
	defer m2.Close()
	if err = m2.RunAll(); err != nil {
		t.Error(err)
	}

	if aG, err = a.Grad(); err != nil {
		t.Error(err)
	}

	if xG, err = x.Grad(); err != nil {
		t.Error(err)
	}
	if bG, err = b.Grad(); err != nil {
		t.Error(err)
	}

	if yG, err = y.Grad(); err != nil {
		t.Error(err)
	}
	assert.True(ValueEq(x.Value(), a.Value()))
	assert.True(ValueEq(xG, aG))
	assert.True(ValueEq(y.Value(), b.Value()))
	assert.True(ValueEq(yG, bG))

	/* Sum is not the root node */

	g = NewGraph()
	x = NewMatrix(g, Float64, WithName("x"), WithShape(11, 7), WithInit(RangedFrom(0)))
	y = Must(Sum(x))
	z = Must(Add(y, twof64))

	if _, err = Grad(z, x); err != nil {
		t.Fatal(err)
	}

	m = NewTapeMachine(g)
	defer m.Close()
	if err = m.RunAll(); err != nil {
		t.Errorf("%v", m.Prog())
		t.Error(err)
	}

	g2 = NewGraph()
	a = NewMatrix(g2, Float64, WithName("x"), WithShape(11, 7), WithInit(RangedFrom(0)))
	b = Must(Sum(a))
	c = Must(Add(b, twof64))

	m2 = NewLispMachine(g2)
	defer m2.Close()
	if err = m2.RunAll(); err != nil {
		t.Fatalf("%+v", err)
	}

	if aG, err = a.Grad(); err != nil {
		t.Error(err)
	}

	if xG, err = x.Grad(); err != nil {
		t.Error(err)
	}

	if bG, err = b.Grad(); err != nil {
		t.Error(err)
	}

	if yG, err = b.Grad(); err != nil {
		t.Error(err)
	}

	assert.True(ValueEq(x.Value(), a.Value()))
	assert.True(ValueEq(xG, aG))
	assert.True(ValueEq(y.Value(), b.Value()))
	assert.True(ValueEq(yG, bG))
	assert.True(ValueEq(z.Value(), c.Value()))

	runtime.GC()
}

func TestMaxOp(t *testing.T) {
	subTests := []reductionTest{
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{0}, wantShape: []int{2}, wantData: []float32{5, 6}},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{1}, wantShape: []int{3}, wantData: []float32{2, 4, 6}},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{}, wantShape: []int{}, wantData: float32(6)},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{0, 1}, wantShape: []int{}, wantData: float32(6)},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{1, 0}, wantShape: []int{}, wantData: float32(6)},
		//{dt: Float32, inShape: []int{1, 6}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Max, along: []int{1}, wantShape: []int{}, wantData: float32(6)},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{0, 1, 2, 3},
			wantShape: []int{},
			wantData:  float32(16),
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{},
			wantShape: []int{},
			wantData:  float32(16),
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{0},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{9, 10, 11, 12, 13, 14, 15, 16},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{1},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{5, 6, 7, 8, 13, 14, 15, 16},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{2},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{3, 4, 7, 8, 11, 12, 15, 16},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{3},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{2, 4, 6, 8, 10, 12, 14, 16},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{1, 3},
			wantShape: []int{2, 2},
			wantData:  []float32{6, 8, 14, 16},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Max,
			along:     []int{0, 2, 3},
			wantShape: []int{2},
			wantData:  []float32{12, 16},
		},
	}

	for _, subTest := range subTests {
		t.Run(fmt.Sprintf("along %v", subTest.along), func(t *testing.T) {
			testReductionOp(t, subTest)
		})
	}
}

func TestSumOp(t *testing.T) {
	subTests := []reductionTest{
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Sum, along: []int{0}, wantShape: []int{2}, wantData: []float32{9, 12}},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Sum, along: []int{1}, wantShape: []int{3}, wantData: []float32{3, 7, 11}},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Sum, along: []int{}, wantShape: []int{}, wantData: float32(21)},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Sum, along: []int{0, 1}, wantShape: []int{}, wantData: float32(21)},
		{dt: Float32, inShape: []int{3, 2}, inData: []float32{1, 2, 3, 4, 5, 6}, op: Sum, along: []int{1, 0}, wantShape: []int{}, wantData: float32(21)},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{0, 1, 2, 3},
			wantShape: []int{},
			wantData:  float32(136),
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{},
			wantShape: []int{},
			wantData:  float32(136),
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{0},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{10, 12, 14, 16, 18, 20, 22, 24},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{1},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{6, 8, 10, 12, 22, 24, 26, 28},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{2},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{4, 6, 12, 14, 20, 22, 28, 30},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{3},
			wantShape: []int{2, 2, 2},
			wantData:  []float32{3, 7, 11, 15, 19, 23, 27, 31},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{1, 3},
			wantShape: []int{2, 2},
			wantData:  []float32{14, 22, 46, 54},
		},
		{
			dt:        Float32,
			inShape:   []int{2, 2, 2, 2},
			inData:    []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
			op:        Sum,
			along:     []int{0, 2, 3},
			wantShape: []int{2},
			wantData:  []float32{52, 84},
		},
	}

	for _, subTest := range subTests {
		t.Run(fmt.Sprintf("along %v", subTest.along), func(t *testing.T) {
			testReductionOp(t, subTest)
		})
	}
}

type reductionTest struct {
	dt        tensor.Dtype
	inShape   tensor.Shape
	inData    interface{}
	op        func(*Node, ...int) (*Node, error)
	along     []int
	wantShape tensor.Shape
	wantData  interface{}
}

func testReductionOp(t *testing.T, test reductionTest) {
	g := NewGraph()
	Xn := NewTensor(g, test.dt, len(test.inShape), WithShape(test.inShape...))
	got := Must(test.op(Xn, test.along...))

	xT := tensor.New(tensor.WithShape(test.inShape...), tensor.WithBacking(test.inData))
	vm := NewTapeMachine(g)
	defer vm.Close()
	vm.Let(Xn, xT)
	err := vm.RunAll()
	if err != nil {
		t.Fatal(err)
	}
	assert := assert.New(t)
	assert.Equal(test.wantShape, got.Value().Shape(), "shape mismatch")
	assert.Equal(test.wantData, got.Value().Data(), "data mismatch")
}

func TestMaxOpGrad(t *testing.T) {
	subTests := []reductionGradTest{
		{
			dt:           Float64,
			inShape:      tensor.Shape{6},
			inData:       []float64{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{},
			outGradShape: tensor.Shape{1},
			outGrad:      []float64{1},
			wantInGrad:   []float64{0, 0, 0, 0, 0, 1},
		},
		{
			dt:           Float32,
			inShape:      tensor.Shape{6},
			inData:       []float32{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{0},
			outGradShape: tensor.Shape{1},
			outGrad:      []float32{1},
			wantInGrad:   []float32{0, 0, 0, 0, 0, 1},
		},
		{
			dt:           Float32,
			inShape:      tensor.Shape{6},
			inData:       []float32{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{},
			outGradShape: tensor.Shape{1},
			outGrad:      []float32{1},
			wantInGrad:   []float32{0, 0, 0, 0, 0, 1},
		},
		{
			dt:           Float32,
			inShape:      tensor.Shape{3, 2},
			inData:       []float32{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{0},
			outGradShape: tensor.Shape{2},
			outGrad:      []float32{0.2, 0.8},
			wantInGrad:   []float32{0, 0, 0, 0, 0.2, 0.8},
		},
		{
			dt:           Float32,
			inShape:      tensor.Shape{3, 2},
			inData:       []float32{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{1},
			outGradShape: tensor.Shape{3},
			outGrad:      []float32{0.1, 0.3, 0.6},
			wantInGrad:   []float32{0, 0.1, 0, 0.3, 0, 0.6},
		},
		{
			dt:           Float32,
			inShape:      tensor.Shape{3, 2},
			inData:       []float32{1, 2, 3, 4, 5, 6},
			op:           Max,
			along:        []int{0, 1},
			outGradShape: tensor.Shape{1},
			outGrad:      []float32{1},
			wantInGrad:   []float32{0, 0, 0, 0, 0, 1},
		},
		//{
		//	dt:           Float32,
		//	inShape:      tensor.Shape{1, 6},
		//	inData:       []float32{1, 2, 3, 4, 5, 6},
		//	op:           Max,
		//	along:        []int{1},
		//	outGradShape: tensor.Shape{6},
		//	outGrad:      []float32{1},
		//	wantInGrad:   []float32{0, 0, 0, 0, 0, 1},
		//},
	}

	for _, subTest := range subTests {
		t.Run(fmt.Sprintf("%v along %v %v", subTest.inShape, subTest.along, subTest.dt), func(t *testing.T) {
			testReductionOpGrad(t, subTest)
		})
	}
}

type reductionGradTest struct {
	dt           tensor.Dtype
	inShape      tensor.Shape
	inData       interface{}
	op           func(*Node, ...int) (*Node, error)
	along        []int
	outGradShape tensor.Shape
	outGrad      interface{}
	wantInGrad   interface{}
}

func testReductionOpGrad(t *testing.T, test reductionGradTest) {
	assert := assert.New(t)

	var xG Value
	var err error

	// Run op
	g := NewGraph()
	xN := NewTensor(g, test.dt, len(test.inShape), WithShape(test.inShape...))
	y := Must(test.op(xN, test.along...))

	outGrad := NewTensor(g, test.dt, len(test.outGradShape), WithValue(tensor.New(tensor.WithShape(test.outGradShape...), tensor.WithBacking(test.outGrad))))
	if _, err = Backpropagate(Nodes{y}, Nodes{outGrad}, Nodes{xN}); err != nil {
		t.Fatal(err)
	}

	xT := tensor.New(tensor.WithShape(test.inShape...), tensor.WithBacking(test.inData))
	vm := NewTapeMachine(g)
	defer vm.Close()
	vm.Let(xN, xT)
	if err = vm.RunAll(); err != nil {
		t.Fatal(err)
	}

	// Test grad functions
	diffWRT := y.diffWRT()
	assert.Equal([]bool{true}, diffWRT)

	if xG, err = xN.Grad(); err != nil {
		t.Fatal(err)
	}
	assert.Equal(test.inShape, xG.Shape(), "grad shape mismatch")
	assert.Equal(test.wantInGrad, xG.Data(), "grad data mismatch")
}

// TestFollowupOp confirms that an element-wise binary op will work as expected after a sum/max.
// The underlying reduction on the tensor changes the number of dimensions, but the gorgonia node does not.
// We therefore confirm that the resulting nodes actually work.
func TestFollowupOp(t *testing.T) {
	g := NewGraph()
	Xn := NewTensor(g, tensor.Float64, 4, WithShape(2, 2, 2, 2), WithInit(RangedFrom(1)))
	mx := Must(Max(Xn, 1, 2))
	sx := Must(Sum(Xn, 1, 2))
	y := NewTensor(g, tensor.Float64, 2, WithShape(2, 2), WithInit(RangedFrom(1)))

	amx := Must(Add(mx, y))
	asx := Must(Add(sx, y))
	assert.Equal(t, amx.Shape(), tensor.Shape{2, 2})
	assert.Equal(t, asx.Shape(), tensor.Shape{2, 2})
	vm := NewTapeMachine(g)
	defer vm.Close()
	err := vm.RunAll()
	if err != nil {
		t.Error(err)
	}
	assert.Equal(t, []float64{8, 10, 18, 20}, amx.Value().Data(), "data mismatch")
	assert.Equal(t, []float64{17, 22, 51, 56}, asx.Value().Data(), "data mismatch")
}

func TestReductionInferShapeEmpty(t *testing.T) {
	for _, tc := range []struct {
		along    []int
		in, want tensor.Shape
	}{
		{[]int{2, 3}, tensor.Shape{0, 3, 4, 5}, tensor.Shape{0, 3}},
		{[]int{0}, tensor.Shape{2, 0}, tensor.Shape{0}},
		{[]int{0, 1}, tensor.Shape{2, 0}, tensor.ScalarShape()},
	} {
		got, err := reductionInferShape(tc.along, tc.in)
		require.NoError(t, err)
		require.True(t, tc.want.Eq(got), "%v along %v: got %v, want %v", tc.in, tc.along, got, tc.want)
	}
}

// The gradient has the shape of the input, also if that is empty.
func TestReductionGradEmpty(t *testing.T) {
	for name, reduce := range map[string]func(*Node, ...int) (*Node, error){"Sum": Sum, "Max": Max} {
		for _, shape := range []tensor.Shape{{0, 3, 4, 5}, {3, 0, 4, 5}, {2, 3, 4, 5}} {
			g := NewGraph()
			x := NewTensor(g, Float32, 4, WithShape(shape...), WithName("x"))
			y := Must(reduce(x, 2, 3))
			require.True(t, shape[:2].Eq(y.Shape()), "%v of %v has shape %v", name, shape, y.Shape())
			grads, err := Grad(Must(Sum(y)), x)
			require.NoError(t, err, "%v of %v", name, shape)
			require.True(t, shape.Eq(grads[0].Shape()), "the gradient of %v of %v has shape %v", name, shape, grads[0].Shape())
		}
	}
}

func TestCalcBroadcastShape(t *testing.T) {
	for _, tc := range []struct {
		shape tensor.Shape
		along []int
		want  tensor.Shape
	}{
		{tensor.Shape{2, 3}, []int{2, 3}, tensor.Shape{2, 3, 1, 1}},
		{tensor.Shape{0, 3}, []int{2, 3}, tensor.Shape{0, 3, 1, 1}},
		{tensor.Shape{0, 3}, []int{0, 2}, tensor.Shape{1, 0, 1, 3}},
		{tensor.Shape{3, 0, 0}, []int{1}, tensor.Shape{3, 1, 0, 0}},
		{tensor.ScalarShape(), []int{0, 1, 2, 3}, tensor.Shape{1, 1, 1, 1}},
	} {
		n := NewTensor(NewGraph(), Float32, tc.shape.Dims(), WithShape(tc.shape...), WithName("n"))
		got := calcBroadcastShape(n, 4, tc.along)
		require.True(t, tc.want.Eq(got), "%v along %v: got %v, want %v", tc.shape, tc.along, got, tc.want)
	}
}
