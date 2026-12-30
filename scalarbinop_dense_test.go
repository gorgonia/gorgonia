package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// A node made from a *tensor.Dense without dimensions has a scalar type, so
// operations on it use scalarBinOp, but its value is still the *tensor.Dense
// and not a boxed Scalar like *F64.

func denseScalar(t *testing.T, dt tensor.Dtype, backing interface{}) tensor.Tensor {
	t.Helper()
	return tensor.New(tensor.Of(dt), tensor.WithShape(), tensor.WithBacking(backing))
}

func runScalarBinOp(t *testing.T, op ʘBinaryOperatorType, retSame bool, a, b tensor.Tensor) Value {
	t.Helper()
	g := NewGraph()
	na := NodeFromAny(g, a, WithName("a"))
	nb := NodeFromAny(g, b, WithName("b"))

	var ret *Node
	var err error
	switch op {
	case ltOpType:
		ret, err = Lt(na, nb, retSame)
	case gtOpType:
		ret, err = Gt(na, nb, retSame)
	case addOpType:
		ret, err = Add(na, nb)
	default:
		t.Fatalf("unsupported op %v in test helper", op)
	}
	require.NoError(t, err)

	m := NewTapeMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())

	return ret.Value()
}

// asDenseScalar checks that got is a *tensor.Dense without dimensions, and
// returns the value in it.
func asDenseScalar(t *testing.T, got Value) interface{} {
	t.Helper()
	d, ok := got.(*tensor.Dense)
	require.True(t, ok, "expected *tensor.Dense, got %T", got)
	require.True(t, d.IsScalar(), "expected 0-d Dense, got shape %v", d.Shape())
	return d.ScalarValue()
}

func TestScalarBinOp_DenseLt_Float32(t *testing.T) {
	tests := []struct {
		name     string
		a, b     float32
		expected bool
	}{
		{"true", 1, 2, true},
		{"false", 2, 1, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a := denseScalar(t, tensor.Float32, []float32{tc.a})
			b := denseScalar(t, tensor.Float32, []float32{tc.b})

			got := runScalarBinOp(t, ltOpType, false, a, b)
			assert.Equal(t, tc.expected, asDenseScalar(t, got))
		})
	}
}

func TestScalarBinOp_DenseGt_Float32(t *testing.T) {
	tests := []struct {
		name     string
		a, b     float32
		expected bool
	}{
		{"true", 2, 1, true},
		{"false", 1, 2, false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a := denseScalar(t, tensor.Float32, []float32{tc.a})
			b := denseScalar(t, tensor.Float32, []float32{tc.b})

			got := runScalarBinOp(t, gtOpType, false, a, b)
			assert.Equal(t, tc.expected, asDenseScalar(t, got))
		})
	}
}

func TestScalarBinOp_DenseAdd_Float32(t *testing.T) {
	a := denseScalar(t, tensor.Float32, []float32{1.5})
	b := denseScalar(t, tensor.Float32, []float32{2.5})

	got := runScalarBinOp(t, addOpType, false, a, b)
	assert.Equal(t, float32(4.0), asDenseScalar(t, got))
}

func TestScalarBinOp_DenseAdd_Int32(t *testing.T) {
	a := denseScalar(t, tensor.Int32, []int32{3})
	b := denseScalar(t, tensor.Int32, []int32{4})

	got := runScalarBinOp(t, addOpType, false, a, b)
	assert.Equal(t, int32(7), asDenseScalar(t, got))
}

// With retSame, a comparison gives 1 or 0 in the dtype of its operands.
func TestScalarBinOp_DenseLt_RetSame(t *testing.T) {
	a := denseScalar(t, tensor.Float32, []float32{1})
	b := denseScalar(t, tensor.Float32, []float32{2})

	got := runScalarBinOp(t, ltOpType, true, a, b)
	assert.Equal(t, float32(1.0), asDenseScalar(t, got))

	a = denseScalar(t, tensor.Float32, []float32{2})
	b = denseScalar(t, tensor.Float32, []float32{1})

	got = runScalarBinOp(t, ltOpType, true, a, b)
	assert.Equal(t, float32(0.0), asDenseScalar(t, got))
}

// scalarBinOp doesn't handle uint32, which has to be an error and not a panic.
func TestScalarBinOp_DenseUint32_CleanError(t *testing.T) {
	a := denseScalar(t, tensor.Uint32, []uint32{1})
	b := denseScalar(t, tensor.Uint32, []uint32{2})

	g := NewGraph()
	na := NodeFromAny(g, a, WithName("a"))
	nb := NodeFromAny(g, b, WithName("b"))

	_, err := Lt(na, nb, false)
	require.NoError(t, err)

	m := NewTapeMachine(g)
	defer m.Close()

	assert.NotPanics(t, func() {
		err = m.RunAll()
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Unhandled Scalar Type")
}

func TestScalarBinOp_BoxedInBoxedOut(t *testing.T) {
	g := NewGraph()
	na := NodeFromAny(g, NewF32(1), WithName("a"))
	nb := NodeFromAny(g, NewF32(2), WithName("b"))

	ret, err := Lt(na, nb, false)
	require.NoError(t, err)

	m := NewTapeMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())

	bv, ok := ret.Value().(*B)
	require.True(t, ok, "expected *B (boxed Scalar), got %T", ret.Value())
	assert.True(t, bool(*bv))
}

func TestScalarBinOp_DenseIntDivByZero(t *testing.T) {
	a := denseScalar(t, tensor.Int32, []int32{5})
	b := denseScalar(t, tensor.Int32, []int32{0})

	g := NewGraph()
	na := NodeFromAny(g, a, WithName("a"))
	nb := NodeFromAny(g, b, WithName("b"))
	_, err := Div(na, nb)
	require.NoError(t, err)

	m := NewTapeMachine(g)
	defer m.Close()
	assert.NotPanics(t, func() {
		err = m.RunAll()
	})
	require.Error(t, err)
}
