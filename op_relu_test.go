package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestRectifyOp(t *testing.T) {
	t.Run("float32 forward and backward", func(t *testing.T) {
		m := NewEagerMachine()
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{-2, -0.5, 0, 0.5, 1, 3})), RequiresGrad())
		y, err := Rectify(x)
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0, 0, 0.5, 1, 3}, y.Value().(*tensor.Dense).Float32s())

		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6})))
		loss := Must(Sum(Must(HadamardProd(y, w))))
		require.NoError(t, m.Backward(loss))
		grad, err := x.Grad()
		require.NoError(t, err)
		// Canonical >= 0 derivative: x == 0 passes gradient through.
		assert.Equal(t, []float32{0, 0, 3, 4, 5, 6}, grad.(*tensor.Dense).Float32s())
	})

	t.Run("float64 forward and backward", func(t *testing.T) {
		m := NewEagerMachine()
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{-1, 0, 2, -3})), RequiresGrad())
		y, err := Rectify(x)
		require.NoError(t, err)
		assert.Equal(t, []float64{0, 0, 2, 0}, y.Value().(*tensor.Dense).Float64s())

		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{10, 20, 30, 40})))
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, w))))))
		grad, err := x.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float64{0, 20, 30, 0}, grad.(*tensor.Dense).Float64s())
	})

	t.Run("scalar float32 and float64", func(t *testing.T) {
		m := NewEagerMachine()
		pos := NewScalar(m.Graph(), Float32, WithValue(float32(2.5)), RequiresGrad())
		neg := NewScalar(m.Graph(), Float64, WithValue(float64(-1.5)), RequiresGrad())

		yp, err := Rectify(pos)
		require.NoError(t, err)
		assert.Equal(t, float32(2.5), yp.Value().Data())

		yn, err := Rectify(neg)
		require.NoError(t, err)
		assert.Equal(t, float64(0), yn.Value().Data())

		require.NoError(t, m.Backward(yp))
		gp, err := pos.Grad()
		require.NoError(t, err)
		assert.Equal(t, float32(1), gp.Data())
	})

	t.Run("tape machine forward and backward", func(t *testing.T) {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithShape(4), tensor.WithBacking([]float32{-1, 0, 2, 3})), WithName("x"))
		y := Must(Rectify(x))
		loss := Must(Sum(y))
		_, err := Grad(loss, x)
		require.NoError(t, err)

		vm := NewTapeMachine(g)
		defer vm.Close()
		require.NoError(t, vm.RunAll())
		assert.Equal(t, []float32{0, 0, 2, 3}, y.Value().(*tensor.Dense).Float32s())
		gx, err := x.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 1, 1}, gx.(*tensor.Dense).Float32s())
	})
}

func TestGroupedConv2d_PointwiseFastPath(t *testing.T) {
	// Verify 1x1 stride=1 pad=0 fast path matches explicit matrix multiply
	// both with and without bias, and with groups > 1.
	for _, withBias := range []bool{false, true} {
		for _, groups := range []int{1, 2} {
			m := NewEagerMachine()
			imData := make([]float32, 1*4*3*3)
			for i := range imData {
				imData[i] = float32(i+1) * 0.1
			}
			wData := make([]float32, 6*(4/groups)*1*1)
			for i := range wData {
				wData[i] = float32(i%5-2) * 0.25
			}
			im := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 4, 3, 3), tensor.WithBacking(imData)), RequiresGrad())
			w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(6, 4/groups, 1, 1), tensor.WithBacking(wData)), RequiresGrad())
			var bias *Node
			if withBias {
				bias = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(6), tensor.WithBacking([]float32{1, -1, 0.5, 2, -0.5, 3})), RequiresGrad())
			}

			y, err := GroupedConv2d(im, w, bias, []int{0, 0}, []int{1, 1}, nil, groups)
			require.NoError(t, err)

			// Reference computation
			got := y.Value().(*tensor.Dense).Float32s()
			gic, goc := 4/groups, 6/groups
			for g := 0; g < groups; g++ {
				for o := 0; o < goc; o++ {
					oc := g*goc + o
					for p := 0; p < 9; p++ {
						var want float32
						if withBias {
							want = bias.Value().(*tensor.Dense).Float32s()[oc]
						}
						for ic := 0; ic < gic; ic++ {
							want += wData[oc*gic+ic] * imData[(g*gic+ic)*9+p]
						}
						assert.InDelta(t, want, got[oc*9+p], 1e-5)
					}
				}
			}

			require.NoError(t, m.Backward(Must(Sum(y))))
			gw, err := w.Grad()
			require.NoError(t, err)
			assert.Equal(t, w.Shape(), gw.Shape())
		}
	}
}

func TestEagerRelease(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 4), tensor.WithBacking([]float32{-1, 2, -3, 4, 5, -6, 7, -8})))

	// Outside NoGrad, Release must be a no-op.
	outside, err := Rectify(x)
	require.NoError(t, err)
	Release(outside)
	require.NotNil(t, outside.Value())

	// Inside NoGrad, Release returns the backing slice to m.free so the next op
	// of the same shape reuses it directly.
	require.NoError(t, m.NoGrad(func() error {
		a, err := Rectify(x)
		require.NoError(t, err)
		firstBuf := a.Value().(*tensor.Dense).Float32s()
		Release(a)
		assert.Nil(t, a.Value())

		b, err := Rectify(x)
		require.NoError(t, err)
		secondBuf := b.Value().(*tensor.Dense).Float32s()
		assert.Equal(t, &firstBuf[0], &secondBuf[0], "expected NoGrad op to reuse released buffer")
		assert.Equal(t, []float32{0, 2, 0, 4, 5, 0, 7, 0}, secondBuf)

		// Releasing b and running a slightly smaller shape must reuse the same bucketed slice.
		Release(b)
		smallX := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{-1, 2, -3, 4, 5, -6})))
		c, err := Rectify(smallX)
		require.NoError(t, err)
		thirdBuf := c.Value().(*tensor.Dense).Float32s()
		assert.Equal(t, &firstBuf[0], &thirdBuf[0], "expected slightly smaller shape to reuse bucketed buffer")
		assert.Equal(t, []float32{0, 2, 0, 4, 5, 0}, thirdBuf)
		return nil
	}))
}
