package gorgonia

import (
	"testing"

	"github.com/pkg/errors"
	"github.com/stretchr/testify/require"
)

// brokenDevice executes everything on the CPU, and fails when it's waited for.
type brokenDevice struct{ err error }

func (d *brokenDevice) do(*Node, []Value, bool) (Value, error) { return nil, nil }
func (d *brokenDevice) sync() error                            { return d.err }
func (d *brokenDevice) move(v Value) (Value, error)            { return v, nil }
func (d *brokenDevice) recycle()                               {}

func TestEagerDevice_errors(t *testing.T) {
	d := &brokenDevice{}
	m := NewEagerMachine(WithNaNWatch())
	m.device = d
	x := NewVector(m.Graph(), Float64, WithShape(3), WithInit(Ones()), RequiresGrad())
	y, err := Square(x)
	require.NoError(t, err)

	d.err = errors.New("broken")
	_, err = Square(x) // the elements are needed for the CPU
	require.ErrorIs(t, errors.Cause(err), d.err)
	_, err = Reshape(x, []int{3, 1}) // and here only to look for NaN
	require.ErrorIs(t, errors.Cause(err), d.err)
	require.Error(t, m.Backward(Must(Sum(NewVector(NewEagerMachine().Graph(), Float64, WithShape(3), WithInit(Ones()))))))
	require.PanicsWithError(t, "broken", func() { y.Value() }) // it can't return an error
}
