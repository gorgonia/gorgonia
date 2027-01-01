package gorgonia

import (
	"testing"

	"github.com/pkg/errors"
	"github.com/stretchr/testify/require"
)

// brokenDevice executes everything on the CPU, and fails when it's waited for.
type brokenDevice struct {
	err      error
	closeErr error
	resets   int
	closes   int
}

func (d *brokenDevice) do(*Node, []Value, bool) (Value, error) { return nil, nil }
func (d *brokenDevice) sync() error                            { return d.err }
func (d *brokenDevice) lastErr() error                         { return d.err }
func (d *brokenDevice) move(v Value) (Value, error)            { return v, nil }
func (d *brokenDevice) recycle()                               {}
func (d *brokenDevice) reset()                                 { d.resets++ }
func (d *brokenDevice) close() error                           { d.closes++; return d.closeErr }

func TestEagerDevice_errors(t *testing.T) {
	require.NoError(t, NewEagerMachine().Sync())

	d := &brokenDevice{}
	m := NewEagerMachine(WithNaNWatch())
	m.device = d
	x := NewVector(m.Graph(), Float64, WithShape(3), WithInit(Ones()), RequiresGrad())
	y, err := Square(x)
	require.NoError(t, err)
	require.NoError(t, m.Sync())

	d.err = errors.New("broken")
	require.ErrorIs(t, m.Sync(), d.err)
	_, err = Square(x) // the elements are needed for the CPU
	require.ErrorIs(t, errors.Cause(err), d.err)
	_, err = Reshape(x, []int{3, 1}) // and here only to look for NaN
	require.ErrorIs(t, errors.Cause(err), d.err)
	var readVal Value
	require.PanicsWithError(t, "broken", func() { Read(y, &readVal) }) // Read syncs before exposing the value
	require.Nil(t, readVal)
	_, err = x.Grad() // Grad returns the device error instead of panicking
	require.ErrorIs(t, err, d.err)
	require.Error(t, m.Backward(Must(Sum(NewVector(NewEagerMachine().Graph(), Float64, WithShape(3), WithInit(Ones()))))))
	require.PanicsWithError(t, "broken", func() { y.Value() }) // Value can't return an error
	c := m.Graph().AddNode(NewConstant(float32(2)))
	require.NotPanics(t, func() { require.Equal(t, float32(2), c.Value().Data()) }) // constants don't wait on the device

	m.Reset()
	require.Equal(t, 1, d.resets)

	d.closeErr = errors.New("close failed")
	require.ErrorIs(t, m.Close(), d.closeErr)
	require.Equal(t, 1, d.closes)
}
