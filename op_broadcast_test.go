package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/pkg/errors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

type broadcastFn func(a, b *Node, left, right []byte) (*Node, error)

var broadcastFns = []struct {
	name      string
	ot        ʘBinaryOperatorType
	broadcast broadcastFn
	pointwise func(a, b *Node) (*Node, error)
}{
	{"Add", addOpType, BroadcastAdd, Add},
	{"Sub", subOpType, BroadcastSub, Sub},
	{"HadamardProd", mulOpType, BroadcastHadamardProd, HadamardProd},
	{"HadamardDiv", divOpType, BroadcastHadamardDiv, HadamardDiv},
}

var broadcastShapes = []struct {
	a, b        tensor.Shape
	left, right []byte
}{
	{tensor.Shape{5, 7}, tensor.Shape{5, 1}, nil, []byte{1}},
	{tensor.Shape{5, 7}, tensor.Shape{1, 7}, nil, []byte{0}},
	{tensor.Shape{5, 1}, tensor.Shape{5, 7}, []byte{1}, nil},
	{tensor.Shape{5, 1}, tensor.Shape{1, 7}, []byte{1}, []byte{0}},
	{tensor.Shape{5, 7}, tensor.Shape{1, 1}, nil, []byte{0, 1}},
	{tensor.Shape{5, 7}, tensor.Shape{5}, nil, []byte{1}},
	{tensor.Shape{7}, tensor.Shape{5, 7}, []byte{0}, nil},
	{tensor.Shape{5}, tensor.Shape{1}, nil, []byte{0}},
	{tensor.Shape{1, 1}, tensor.Shape{1, 1}, nil, []byte{0}},
	{tensor.Shape{3, 4, 5}, tensor.Shape{3, 1, 5}, nil, []byte{1}},
	{tensor.Shape{3, 1, 5}, tensor.Shape{1, 4, 1}, []byte{1}, []byte{0, 2}},
	{tensor.Shape{4, 5}, tensor.Shape{3, 4, 5}, []byte{0}, nil},
	{tensor.Shape{2, 3, 4, 5}, tensor.Shape{1, 3, 1, 1}, nil, []byte{0, 2, 3}},
	{tensor.Shape{2, 1, 4, 1}, tensor.Shape{1, 3, 1, 5}, []byte{1, 3}, []byte{0, 2}},
	{tensor.Shape{2, 3, 2, 4, 5}, tensor.Shape{2, 1, 2, 4, 5}, nil, []byte{1}},
}

// repeated is the broadcast that makes copies of the repeated elements.
func repeated(pointwise func(a, b *Node) (*Node, error)) broadcastFn {
	return func(a, b *Node, left, right []byte) (*Node, error) {
		x, y, err := Broadcast(a, b, NewBroadcastPattern(left, right))
		if err != nil {
			return nil, err
		}
		return pointwise(x, y)
	}
}

func broadcastValue(dt tensor.Dtype, r *rand.Rand, shape tensor.Shape) *tensor.Dense {
	retVal := tensor.New(tensor.Of(dt), tensor.WithShape(shape.Clone()...))
	for i := 0; i < retVal.DataSize(); i++ {
		v := 0.5 + 2*r.Float64()
		if dt == Float32 {
			retVal.Set(i, float32(v))
		} else {
			retVal.Set(i, v)
		}
	}
	return retVal
}

func floats(v Value) []float64 {
	switch d := v.Data().(type) {
	case []float64:
		return d
	case float64:
		return []float64{d}
	case float32:
		return []float64{float64(d)}
	case []float32:
		retVal := make([]float64, len(d))
		for i := range d {
			retVal[i] = float64(d[i])
		}
		return retVal
	}
	return nil
}

// runBroadcast returns the result of fn, and the gradients of the sum of its squares. The tape machine runs twice, as it reuses memory then.
func runBroadcast(fn broadcastFn, machine string, a, b *tensor.Dense, left, right []byte) (retVal [3]Value, err error) {
	g := NewGraph()
	x := NewTensor(g, a.Dtype(), a.Dims(), WithShape(a.Shape()...), WithName("x"), WithValue(a.Clone()))
	y := NewTensor(g, b.Dtype(), b.Dims(), WithShape(b.Shape()...), WithName("y"), WithValue(b.Clone()))
	z, err := fn(x, y, left, right)
	if err != nil {
		return retVal, err
	}
	var out Value
	Read(z, &out)
	cost, err := Sum(Must(Square(z)))
	if err != nil {
		return retVal, err
	}
	var vm VM
	runs := 2
	if machine == "lisp" {
		runs = 1
		vm = NewLispMachine(g)
	} else {
		if _, err = Grad(cost, x, y); err != nil {
			return retVal, err
		}
		vm = NewTapeMachine(g, BindDualValues(x, y))
	}
	defer vm.Close()
	for i := 0; i < runs; i++ {
		for _, n := range (Nodes{x, y}) {
			if dv, ok := n.boundTo.(*dualValue); ok && dv.d != nil {
				ZeroValue(dv.d)
			}
		}
		if err = vm.RunAll(); err != nil {
			return retVal, err
		}
		vm.Reset()
	}
	retVal[0] = out
	if retVal[1], err = x.Grad(); err != nil {
		return retVal, err
	}
	retVal[2], err = y.Grad()
	return retVal, err
}

func TestBroadcastBinOp(t *testing.T) {
	if CUDA {
		t.Skip("broadcastOp isn't used with CUDA")
	}
	r := rand.New(rand.NewSource(1))
	for _, fn := range broadcastFns {
		for _, s := range broadcastShapes {
			for _, dt := range []tensor.Dtype{Float32, Float64} {
				a, b := broadcastValue(dt, r, s.a), broadcastValue(dt, r, s.b)
				want, err := runBroadcast(repeated(fn.pointwise), "tape", a, b, s.left, s.right)
				require.NoError(t, err)
				for _, machine := range []string{"tape", "lisp"} {
					name := fmt.Sprintf("%s of %v %v and %v, %s machine", fn.name, dt, s.a, s.b, machine)
					got, err := runBroadcast(fn.broadcast, machine, a, b, s.left, s.right)
					require.NoError(t, err, name)
					assert.Equal(t, want[0].Data(), got[0].Data(), name)
					for i, in := range []*tensor.Dense{a, b} {
						assert.InDeltaSlice(t, floats(want[1+i]), floats(got[1+i]), 1e-3, "gradient %d of %s", i, name)
						assert.Equal(t, in.DataSize(), got[1+i].Shape().TotalSize(), name)
					}
				}
			}
		}
	}
}

// No copies are made for these operations, and the others still work with them.
func TestBroadcastBinOpGraph(t *testing.T) {
	if CUDA {
		t.Skip("broadcastOp isn't used with CUDA")
	}
	count := func(z *Node) (ops, repeats int) {
		for _, n := range z.g.AllNodes() {
			switch n.op.(type) {
			case broadcastOp:
				ops++
			case *repeatOp, repeatOp:
				repeats++
			}
		}
		return
	}
	for _, dt := range []tensor.Dtype{Float32, Float64, Int} {
		g := NewGraph()
		x, y := NewMatrix(g, dt, WithShape(3, 4)), NewMatrix(g, dt, WithShape(3, 1))
		ops, repeats := count(Must(BroadcastAdd(x, y, nil, []byte{1})))
		if dt == Int {
			assert.Equal(t, 0, ops)
			assert.Equal(t, 1, repeats)
			continue
		}
		assert.Equal(t, 1, ops)
		assert.Equal(t, 0, repeats)
	}

	// Nothing to repeat
	g := NewGraph()
	x := NewMatrix(g, Float32, WithShape(3, 4))
	ops, _ := count(Must(BroadcastAdd(x, x, nil, nil)))
	assert.Equal(t, 0, ops)

	// A scalar
	x, y := NodeFromAny(g, tensor.New(tensor.WithBacking([]float32{1, 2, 3})), WithName("a")), NewScalar(g, Float32, WithName("s"), WithValue(float32(10)))
	z := Must(BroadcastSub(x, y, nil, []byte{0}))
	vm := NewTapeMachine(g.SubgraphRoots(z))
	defer vm.Close()
	require.NoError(t, vm.RunAll())
	assert.Equal(t, []float32{-9, -8, -7}, z.Value().Data())
}

func TestBroadcastBinOpEager(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, fn := range broadcastFns {
		a, b := broadcastValue(Float32, r, tensor.Shape{3, 4}), broadcastValue(Float32, r, tensor.Shape{3, 1})
		want, err := runBroadcast(repeated(fn.pointwise), "tape", a, b, nil, []byte{1})
		require.NoError(t, err)

		vm := NewEagerMachine()
		x, y := NodeFromAny(vm.Graph(), a, WithName("x")), NodeFromAny(vm.Graph(), b, WithName("y"))
		z, err := fn.broadcast(x, y, nil, []byte{1})
		require.NoError(t, err)
		assert.Equal(t, want[0].Data(), z.Value().Data(), fn.name)
		vm.Close()
	}
}

func TestBroadcastOpErrors(t *testing.T) {
	op := broadcastOp{ot: addOpType, pattern: NewBroadcastPattern(nil, []byte{1}), shapeA: tensor.Shape{3, 4}, shapeB: tensor.Shape{3, 1}}
	for _, shapes := range [][2]tensor.Shape{
		{{3, 4}, {3, 4}}, {{3, 4}, {2, 1}}, {{3, 4}, {4}}, {{1, 4}, {3, 1}}, {{3, 4, 5}, {3, 1, 5}},
	} {
		_, err := op.InferShape(shapes[0], shapes[1])
		assert.Error(t, err, "%v", shapes)
		_, err = op.Do(tensor.New(tensor.Of(Float32), tensor.WithShape(shapes[0]...)), tensor.New(tensor.Of(Float32), tensor.WithShape(shapes[1]...)))
		assert.Error(t, err, "%v", shapes)
	}
	_, err := op.InferShape(tensor.Shape{3, 4})
	assert.Error(t, err)

	g := NewGraph()
	x, y := NewMatrix(g, Float32, WithShape(3, 4)), NewMatrix(g, Float32, WithShape(3, 1))
	_, err = BroadcastAdd(x, y, nil, []byte{2})
	assert.Error(t, err)

	// different ops have different hashes
	seen := map[uint32]string{}
	for _, op := range []broadcastOp{
		op,
		{ot: subOpType, pattern: op.pattern, shapeA: op.shapeA, shapeB: op.shapeB},
		{ot: addOpType, pattern: NewBroadcastPattern([]byte{1}, nil), shapeA: op.shapeA, shapeB: op.shapeB},
		{ot: addOpType, pattern: NewBroadcastPattern(nil, []byte{0}), shapeA: op.shapeA, shapeB: op.shapeB},
		{ot: addOpType, pattern: op.pattern, shapeA: tensor.Shape{3, 5}, shapeB: op.shapeB},
		{ot: addOpType, pattern: op.pattern, shapeA: op.shapeA, shapeB: tensor.Shape{4, 1}},
	} {
		name := fmt.Sprintf("%v %v %v", op, op.shapeA, op.shapeB)
		assert.Empty(t, seen[op.Hashcode()], name)
		seen[op.Hashcode()] = name
	}
}

// The inputs can be views and in column-major order, and the result can be written to memory with other elements.
func TestBroadcastOpLayouts(t *testing.T) {
	a := tensor.New(tensor.WithShape(4, 6), tensor.WithBacking(tensor.Range(Float64, 0, 24)))
	view, err := a.Slice(tensor.S(1, 3), tensor.S(2, 5))
	require.NoError(t, err)
	col := tensor.New(tensor.Of(Float64), tensor.WithShape(2, 3), tensor.AsFortran(nil))
	require.NoError(t, tensor.Copy(col, view))
	row := tensor.New(tensor.WithShape(1, 3), tensor.WithBacking([]float64{100, 200, 300}))
	op := broadcastOp{ot: addOpType, pattern: NewBroadcastPattern(nil, []byte{0}), shapeA: tensor.Shape{2, 3}, shapeB: tensor.Shape{1, 3}}
	for _, in := range []Value{view, col} {
		out := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float64{1, 2, 3, 4, 5, 6}))
		got, err := op.UsePreallocDo(out, in, row)
		require.NoError(t, err)
		assert.Equal(t, []float64{108, 209, 310, 114, 215, 316}, got.Data())
	}
}

// The values can have a shape, a mask or a representation that is different from the usual one of their nodes.
func TestBroadcastBinOpValues(t *testing.T) {
	if CUDA {
		t.Skip("broadcastOp isn't used with CUDA")
	}
	r := rand.New(rand.NewSource(1))
	masked := func(shape ...int) *tensor.Dense {
		v := broadcastValue(Float64, r, shape)
		v.ResetMask(false)
		v.Mask()[1] = true
		return v
	}
	dense := func(shape ...int) *tensor.Dense { return broadcastValue(Float64, r, shape) }
	sparse := tensor.CSRFromCoord(tensor.Shape{2, 3}, []int{0, 1}, []int{1, 2}, []float64{5, 7})
	for _, tc := range []struct {
		name           string
		shapeA, shapeB tensor.Shape
		a, b           tensor.Tensor
		left, right    []byte
	}{
		{"vector for a row", tensor.Shape{2, 3}, tensor.Shape{1, 3}, dense(2, 3), dense(3), nil, []byte{0}},
		{"vector for a column", tensor.Shape{3, 1}, tensor.Shape{3, 4}, dense(3), dense(3, 4), []byte{1}, nil},
		{"vector that is not repeated", tensor.Shape{3, 1}, tensor.Shape{1, 1}, dense(3), dense(1, 1), nil, []byte{0}},
		{"mask", tensor.Shape{2, 3}, tensor.Shape{2, 1}, masked(2, 3), dense(2, 1), nil, []byte{1}},
		{"repeated mask", tensor.Shape{2, 3}, tensor.Shape{2, 1}, dense(2, 3), masked(2, 1), nil, []byte{1}},
		{"sparse", tensor.Shape{1, 3}, tensor.Shape{2, 3}, dense(1, 3), sparse, []byte{0}, nil},
	} {
		for _, fn := range broadcastFns {
			run := func(fn broadcastFn, grad bool) (retVal [2]*tensor.Dense, grads [2]Value) {
				g := NewGraph()
				x, y := NewMatrix(g, Float64, WithShape(tc.shapeA...), WithName("x")), NewMatrix(g, Float64, WithShape(tc.shapeB...), WithName("y"))
				z := Must(fn(x, y, tc.left, tc.right))
				opts := []VMOpt{}
				var err error
				if grad {
					_, err = Grad(Must(Sum(Must(Square(z)))), x, y)
					require.NoError(t, err)
					opts = append(opts, BindDualValues(x, y))
				}
				var out Value
				Read(z, &out)
				vm := NewTapeMachine(g, opts...)
				defer vm.Close()
				// The second run is without a mask, which must not be left from the first one.
				for i := range retVal {
					a, b := tc.a.Clone().(tensor.Tensor), tc.b.Clone().(tensor.Tensor)
					if i == 1 {
						for _, v := range []tensor.Tensor{a, b} {
							if d, ok := v.(*tensor.Dense); ok {
								d.SetMask(nil)
							}
						}
					}
					require.NoError(t, Let(x, a))
					require.NoError(t, Let(y, b))
					out = nil // Read keeps the mask of an earlier value
					require.NoError(t, vm.RunAll(), tc.name)
					retVal[i] = out.(*tensor.Dense).Clone().(*tensor.Dense)
					vm.Reset()
					if grad { // another run would add to the gradients
						break
					}
				}
				if grad {
					grads[0], err = x.Grad()
					require.NoError(t, err)
					grads[1], err = y.Grad()
					require.NoError(t, err)
				}
				return
			}
			name := fn.name + ": " + tc.name
			want, _ := run(repeated(fn.pointwise), false)
			got, _ := run(fn.broadcast, false)
			equalUnmasked(t, want[0], got[0], name)
			assert.Equal(t, want[0].IsMasked(), got[0].IsMasked(), name)
			assert.Equal(t, want[0].Mask(), got[0].Mask(), name)
			assert.False(t, got[1].IsMasked(), name)

			// the op alone, to memory that has been used
			op, _, _, ok := newBroadcastOp(fn.ot, NewMatrix(NewGraph(), Float64, WithShape(tc.shapeA...)), NewMatrix(NewGraph(), Float64, WithShape(tc.shapeB...)), NewBroadcastPattern(tc.left, tc.right))
			require.True(t, ok)
			out := masked(want[0].Shape()...)
			v, err := op.UsePreallocDo(out, tc.a, tc.b)
			require.NoError(t, err)
			equalUnmasked(t, want[0], v.(*tensor.Dense), name)
			assert.Equal(t, want[0].IsMasked(), v.(*tensor.Dense).IsMasked(), name)
			v, err = op.Do(tc.a, tc.b)
			require.NoError(t, err)
			equalUnmasked(t, want[0], v.(*tensor.Dense), name)

			if tc.name[:4] == "vect" {
				// The old way can't always do this, so it gets values with the full shape.
				fullA, fullB := tc.a.Clone().(*tensor.Dense), tc.b.Clone().(*tensor.Dense)
				require.NoError(t, fullA.Reshape(tc.shapeA...))
				require.NoError(t, fullB.Reshape(tc.shapeB...))
				want, err := runBroadcast(repeated(fn.pointwise), "lisp", fullA, fullB, tc.left, tc.right)
				require.NoError(t, err)
				wantGrads := want[1:]
				_, gotGrads := run(fn.broadcast, true)
				for i := range wantGrads {
					assert.InDeltaSlice(t, wantGrads[i].Data(), gotGrads[i].Data(), 1e-9, name)
				}

				g := NewGraph()
				x, y := NewMatrix(g, Float64, WithShape(tc.shapeA...), WithName("x")), NewMatrix(g, Float64, WithShape(tc.shapeB...), WithName("y"))
				require.NoError(t, Let(x, tc.a.Clone()))
				require.NoError(t, Let(y, tc.b.Clone()))
				Must(Sum(Must(Square(Must(fn.broadcast(x, y, tc.left, tc.right))))))
				vm := NewLispMachine(g)
				require.NoError(t, vm.RunAll(), name)
				for i, n := range (Nodes{x, y}) {
					grad, err := n.Grad()
					require.NoError(t, err)
					assert.InDeltaSlice(t, wantGrads[i].Data(), grad.Data(), 1e-9, name)
					assert.Equal(t, n.Value().Shape(), grad.Shape(), name)
				}
				vm.Close()
			}
		}
	}
}

func equalUnmasked(t *testing.T, want, got *tensor.Dense, name string) {
	t.Helper()
	require.True(t, want.Shape().Eq(got.Shape()), name)
	for i, v := range want.Float64s() {
		if !want.IsMasked() || !want.Mask()[i] {
			require.Equal(t, v, got.Float64s()[i], name)
		}
	}
}

// The log of a softmax times weights that are repeated is as exact as with weights of the same shape.
func TestBroadcastLogSoftmax(t *testing.T) {
	for _, swap := range []bool{false, true} {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2), tensor.WithBacking([]float32{0, 200})), WithName("x"))
		w := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1), tensor.WithBacking([]float32{2})), WithName("w"))
		var prod *Node
		if sm := Must(SoftMax(x)); swap {
			prod = Must(BroadcastHadamardProd(w, sm, []byte{1}, nil))
		} else {
			prod = Must(BroadcastHadamardProd(sm, w, nil, []byte{1}))
		}
		z := Must(Log(prod))
		_, err := Grad(Must(Sum(z)), x, w)
		require.NoError(t, err)
		vm := NewTapeMachine(g, BindDualValues(x, w))
		require.NoError(t, vm.RunAll())
		assert.InDeltaSlice(t, []float32{-200 + math.Ln2, math.Ln2}, z.Value().Data(), 1e-4)
		grad, err := x.Grad()
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{1, -1}, grad.Data(), 1e-4)
		vm.Close()
	}
}

// A node of shape (1) or (1, 1) can have a scalar as its value.
func TestBroadcastBinOpScalarValue(t *testing.T) {
	if CUDA {
		t.Skip("broadcastOp isn't used with CUDA")
	}
	for _, fn := range broadcastFns {
		for _, tc := range []struct {
			shape, one tensor.Shape
			axes       []byte
		}{{tensor.Shape{5}, tensor.Shape{1}, []byte{0}}, {tensor.Shape{2, 3}, tensor.Shape{1, 1}, []byte{0, 1}}} {
			a := broadcastValue(Float64, rand.New(rand.NewSource(1)), tc.shape)
			want, err := runBroadcast(repeated(fn.pointwise), "tape", a, tensor.New(tensor.WithShape(tc.one...), tensor.WithBacking([]float64{3})), nil, tc.axes)
			require.NoError(t, err)
			for _, machine := range []string{"tape", "lisp"} {
				g := NewGraph()
				x := NodeFromAny(g, a.Clone(), WithName("x"))
				y := NewTensor(g, Float64, len(tc.one), WithShape(tc.one...), WithName("y"))
				require.NoError(t, Let(y, 3.0))
				z := Must(fn.broadcast(x, y, nil, tc.axes))
				Must(Sum(Must(Square(z))))
				var vm VM = NewTapeMachine(g)
				if machine == "lisp" {
					vm = NewLispMachine(g)
				}
				require.NoError(t, vm.RunAll(), "%s of %v, %s machine", fn.name, tc.shape, machine)
				assert.Equal(t, want[0].Data(), z.Value().Data())
				if machine == "lisp" {
					grad, err := y.Grad()
					require.NoError(t, err)
					assert.InDeltaSlice(t, floats(want[2]), floats(grad), 1e-9)
				}
				vm.Close()
			}
		}
	}
}

// The gradient of the output can be a scalar, or a vector for the shape (n, 1).
func TestBroadcastBinOpOutputGradient(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, fn := range broadcastFns {
		for _, tc := range []struct {
			shapeA, shapeB tensor.Shape
			axes           []byte
			grad           interface{}
		}{
			{tensor.Shape{3, 4}, tensor.Shape{3, 1}, []byte{1}, 2.0},
			{tensor.Shape{3, 1}, tensor.Shape{1, 1}, []byte{0}, tensor.New(tensor.WithBacking([]float64{1, 2, 3}))},
		} {
			_, scalar := tc.grad.(float64)
			if scalar && (fn.ot == addOpType || fn.ot == subOpType) {
				continue // the sum of a scalar doesn't have the right shape
			}
			a, b := broadcastValue(Float64, r, tc.shapeA), broadcastValue(Float64, r, tc.shapeB)
			var want Nodes
			for _, f := range []broadcastFn{repeated(fn.pointwise), fn.broadcast} {
				g := NewGraph()
				x, y := NodeFromAny(g, a, WithName("x")), NodeFromAny(g, b, WithName("y"))
				z := Must(f(x, y, nil, tc.axes))
				grads, err := Backpropagate(Nodes{z}, Nodes{NodeFromAny(g, tc.grad, WithName("grad"))}, Nodes{x, y})
				require.NoError(t, err, "%s, scalar: %v", fn.name, scalar)
				vm := NewTapeMachine(g)
				require.NoError(t, vm.RunAll())
				if want == nil {
					want = grads
				}
				for i := range grads {
					assert.InDeltaSlice(t, want[i].Value().Data(), grads[i].Value().Data(), 1e-9, "%s, scalar: %v", fn.name, scalar)
				}
				vm.Close()
			}
		}
	}
}

// The log of a product with a softmax doesn't change the operand of which the elements are repeated, because it can be used elsewhere.
func TestBroadcastLogRepeatedOperand(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	softmaxOf := func(g *ExprGraph, name string, shape ...int) *Node {
		return Must(SoftMax(NodeFromAny(g, broadcastValue(Float64, r, shape), WithName(name))))
	}
	for _, tc := range []struct {
		name     string
		repeated func(g *ExprGraph) *Node // of shape (1, 3)
		other    func(g *ExprGraph) *Node // of shape (2, 3)
	}{
		{
			"softmax",
			func(g *ExprGraph) *Node { return softmaxOf(g, "x", 1, 3) },
			func(g *ExprGraph) *Node {
				return NodeFromAny(g, broadcastValue(Float64, r, tensor.Shape{2, 3}), WithName("w"))
			},
		},
		{
			"two softmaxes",
			func(g *ExprGraph) *Node { return softmaxOf(g, "x", 1, 3) },
			func(g *ExprGraph) *Node { return softmaxOf(g, "y", 2, 3) },
		},
		{
			"1 + w",
			func(g *ExprGraph) *Node {
				return Must(Add(NodeFromAny(g, broadcastValue(Float64, r, tensor.Shape{1, 3}), WithName("w")), g.AddNode(onef64)))
			},
			func(g *ExprGraph) *Node { return softmaxOf(g, "x", 2, 3) },
		},
	} {
		for _, left := range []bool{false, true} {
			g := NewGraph()
			rep, other := tc.repeated(g), tc.other(g)
			var prod *Node
			if left {
				prod = Must(BroadcastHadamardProd(rep, other, []byte{0}, nil))
			} else {
				prod = Must(BroadcastHadamardProd(other, rep, nil, []byte{0}))
			}
			var before, after, got Value
			run := func(roots ...*Node) {
				vm := NewTapeMachine(g.SubgraphRoots(roots...))
				defer vm.Close()
				require.NoError(t, vm.RunAll(), "%s, left: %v", tc.name, left)
			}
			run(Read(rep, &before), Read(prod, &got))
			// The next run reads the same values again, so these must be copies.
			unchanged, want := append([]float64(nil), floats(before)...), append([]float64(nil), floats(got)...)
			for i := range want {
				want[i] = math.Log(want[i])
			}
			z := Must(Log(prod))
			run(Read(rep, &after), z)
			assert.Equal(t, unchanged, after.Data(), "%s, left: %v", tc.name, left)
			assert.InDeltaSlice(t, want, z.Value().Data(), 1e-9, "%s, left: %v", tc.name, left)
		}
	}
}

// Every range of elements is the same as in a simple loop, for all ways in which dimensions can be repeated and merged.
func TestBroadcastRanges(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 50000; i++ {
		d := 1 + r.Intn(5)
		shape, shapeA, shapeB := make(tensor.Shape, d), make(tensor.Shape, d), make(tensor.Shape, d)
		for j := range shape {
			shape[j] = 1 + r.Intn(4)
			if r.Intn(12) == 0 {
				shape[j] = 1 + r.Intn(90)
			}
			shapeA[j], shapeB[j] = shape[j], shape[j]
			switch r.Intn(4) {
			case 0:
				shapeA[j] = 1
			case 1:
				shapeB[j] = 1
			}
		}
		if err := checkBroadcast(r, shape, shapeA, shapeB); err != nil {
			t.Fatal(err)
		}
	}
}

func checkBroadcast(r *rand.Rand, shape, shapeA, shapeB tensor.Shape) error {
	size := shape.TotalSize()
	a, b, want := make([]float32, shapeA.TotalSize()), make([]float32, shapeB.TotalSize()), make([]float32, size)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	for i := range b {
		b[i] = float32(r.NormFloat64())
	}
	for i := range want {
		atA, atB, stepA, stepB, rest := 0, 0, 1, 1, i
		for j := len(shape) - 1; j >= 0; j-- {
			at := rest % shape[j]
			rest /= shape[j]
			if shapeA[j] > 1 {
				atA += at * stepA
			}
			if shapeB[j] > 1 {
				atB += at * stepB
			}
			stepA, stepB = stepA*shapeA[j], stepB*shapeB[j]
		}
		want[i] = a[atA] - b[atB]
	}
	out := make([]float32, size)
	dims := broadcastDims(shapeA, shapeB)
	from := r.Intn(size)
	to := from + 1 + r.Intn(size-from)
	for _, part := range [][2]int{{0, size}, {from, to}} {
		for i := range out {
			out[i] = float32(math.Inf(1))
		}
		broadcastRange(simd.Binary, simd.Sub, out, a, b, dims, part[0], part[1])
		for i, got := range out {
			inside := i >= part[0] && i < part[1]
			if inside && got != want[i] || !inside && !math.IsInf(float64(got), 1) {
				return errors.Errorf("elements %v of %v - %v: element %d is %v instead of %v", part, shapeA, shapeB, i, got, want[i])
			}
		}
	}
	return nil
}

// Large tensors are split between goroutines.
func TestBroadcastParallel(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, s := range [][3]tensor.Shape{
		{{3, 70001}, {3, 1}, {3, 70001}},
		{{70001, 3}, {70001, 3}, {1, 3}},
		{{300, 700}, {300, 1}, {1, 700}},
		{{70001, 3}, {70001, 1}, {70001, 3}},
	} {
		a, b := broadcastValue(Float32, r, s[1]), broadcastValue(Float32, r, s[2])
		out, want := make([]float32, s[0].TotalSize()), make([]float32, s[0].TotalSize())
		broadcastRange(simd.BinaryGeneric[float32], simd.Div, want, a.Float32s(), b.Float32s(), broadcastDims(s[1], s[2]), 0, len(want))
		broadcast(simd.Binary, simd.Div, maxProcs(0), out, a.Float32s(), b.Float32s(), s[1], s[2])
		assert.Equal(t, want, out)
		broadcast(simd.Binary, simd.Div, maxProcs(1), out, a.Float32s(), b.Float32s(), s[1], s[2])
		assert.Equal(t, want, out)
	}
}

func BenchmarkBroadcast(b *testing.B) {
	for _, s := range [][2]tensor.Shape{
		{{256, 1024}, {1, 1024}}, {{256, 1024}, {256, 1}}, {{16384, 16}, {1, 16}}, {{16384, 16}, {16384, 1}}, {{8, 32}, {8, 1}},
	} {
		right := []byte{0}
		if s[1][1] == 1 {
			right = []byte{1}
		}
		b.Run(fmt.Sprintf("%v+%v", s[0], s[1]), func(b *testing.B) {
			r := rand.New(rand.NewSource(1))
			g := NewGraph()
			x := NodeFromAny(g, broadcastValue(Float32, r, s[0]), WithName("x"))
			y := NodeFromAny(g, broadcastValue(Float32, r, s[1]), WithName("y"))
			Must(BroadcastAdd(x, y, nil, right))
			vm := NewTapeMachine(g)
			defer vm.Close()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := vm.RunAll(); err != nil {
					b.Fatal(err)
				}
				vm.Reset()
			}
		})
	}
}

// foreignEngine has memory that Go can't access, like that of a GPU. It really can, so that a test which does it anyway fails, but doesn't crash.
type foreignEngine struct{ tensor.StdEng }

type foreignMemory []float32

func (m foreignMemory) Uintptr() uintptr { return uintptr(unsafe.Pointer(&m[0])) }
func (m foreignMemory) MemSize() uintptr { return uintptr(4 * len(m)) }

func (foreignEngine) AllocAccessible() bool { return false }
func (foreignEngine) Alloc(size int64) (tensor.Memory, error) {
	return make(foreignMemory, (size+3)/4), nil
}

// foreignTensor returns a float32 tensor that Go can't access, with the engine that a machine gives to values.
func foreignTensor(shape ...int) *tensor.Dense {
	t := tensor.New(tensor.WithEngine(foreignEngine{}), tensor.WithShape(shape...), tensor.Of(tensor.Float32))
	setEngine(t, StandardEngine{})
	return t
}

func TestBroadcastInaccessibleMemory(t *testing.T) {
	x := tensor.New(tensor.WithShape(4, 8), tensor.Of(tensor.Float32))
	row := tensor.New(tensor.WithShape(1, 8), tensor.Of(tensor.Float32))
	foreign := foreignTensor(4, 8)
	require.False(t, foreign.IsNativelyAccessible())
	rows, err := foreignTensor(6, 8).Slice(tensor.S(1, 5))
	require.NoError(t, err)
	cols, err := foreignTensor(4, 9).Slice(nil, tensor.S(1, 9))
	require.NoError(t, err)
	vector, err := foreignTensor(8, 2).Slice(nil, tensor.S(0)) // it needs another shape
	require.NoError(t, err)

	add := broadcastOp{ot: addOpType, pattern: NewBroadcastPattern(nil, []byte{0}), shapeA: tensor.Shape{4, 8}, shapeB: tensor.Shape{1, 8}}
	for name, inputs := range map[string][]Value{
		"left": {foreign, row}, "right": {x, foreignTensor(1, 8)}, "rows": {rows, row}, "columns": {cols, row}, "vector": {x, vector},
	} {
		_, err := add.Do(inputs...)
		require.Error(t, err, name)
		require.Contains(t, err.Error(), "Go can't access", name)
	}
	_, err = add.UsePreallocDo(foreign, x, row)
	require.Error(t, err)
	_, err = add.Do(x, row)
	require.NoError(t, err)
}

type countingAddEngine struct {
	StandardEngine
	adds *int
}

func (e countingAddEngine) Add(a, b tensor.Tensor, opts ...tensor.FuncOpt) (tensor.Tensor, error) {
	*e.adds++
	return e.StandardEngine.Add(a, b, opts...)
}

func TestBroadcastCustomEngineAndSerial(t *testing.T) {
	if CUDA {
		t.Skip("broadcastOp isn't used with CUDA")
	}
	// Custom tensor engines must not be bypassed by broadcastOp.
	adds := 0
	eng := countingAddEngine{adds: &adds}
	a := tensor.New(tensor.WithShape(3, 4), tensor.WithBacking(tensor.Range(Float32, 0, 12)), tensor.WithEngine(eng))
	b := tensor.New(tensor.WithShape(1, 4), tensor.WithBacking([]float32{10, 20, 30, 40}), tensor.WithEngine(eng))
	op := broadcastOp{ot: addOpType, pattern: NewBroadcastPattern(nil, []byte{0}), shapeA: tensor.Shape{3, 4}, shapeB: tensor.Shape{1, 4}}
	out, err := op.Do(a, b)
	require.NoError(t, err)
	require.Equal(t, 1, adds)
	require.Equal(t, []float32{10, 21, 32, 43, 14, 25, 36, 47, 18, 29, 40, 51}, out.Data())

	// WithSerialOps must produce exact parity with parallel BroadcastAdd.
	run := func(serial bool) []float32 {
		var opts []VMOpt
		opts = append(opts, EvalMode())
		if serial {
			opts = append(opts, WithSerialOps())
		}
		m := NewEagerMachine(opts...)
		defer m.Close()
		var got []float32
		require.NoError(t, m.NoGrad(func() error {
			xa := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(512, 512), tensor.WithBacking(tensor.Range(Float32, 0, 512*512))))
			xb := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 512), tensor.WithBacking(tensor.Range(Float32, 1, 513))))
			y, err := BroadcastAdd(xa, xb, nil, []byte{0})
			if err != nil {
				return err
			}
			got = append([]float32(nil), y.Value().(*tensor.Dense).Float32s()...)
			Release(y)
			return nil
		}))
		return got
	}
	require.Equal(t, run(false), run(true))
}
