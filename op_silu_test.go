package gorgonia

import (
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestSiLUOp(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.Float32, tensor.Float64} {
		t.Run(dt.String(), func(t *testing.T) {
			m := NewEagerMachine()
			g := m.Graph()
			vals := []float64{-10, -2.5, -0.5, 0, 0.5, 2.5, 10, 0.123}
			var in *tensor.Dense
			if dt == tensor.Float32 {
				b := make([]float32, len(vals))
				for i, v := range vals {
					b[i] = float32(v)
				}
				in = tensor.New(tensor.WithShape(2, 4), tensor.WithBacking(b))
			} else {
				in = tensor.New(tensor.WithShape(2, 4), tensor.WithBacking(append([]float64(nil), vals...)))
			}

			x := NewTensor(g, dt, 2, WithShape(2, 4), WithValue(in), RequiresGrad())
			y, err := SiLU(x)
			require.NoError(t, err)
			require.Equal(t, tensor.Shape{2, 4}, y.Shape())

			got := y.Value().(*tensor.Dense)
			for i, v := range vals {
				want := v / (1.0 + math.Exp(-v))
				var actual float64
				if dt == tensor.Float32 {
					actual = float64(got.Float32s()[i])
				} else {
					actual = got.Float64s()[i]
				}
				require.InDelta(t, want, actual, 1e-6)
			}

			// Verify autodiff via SymDiff
			loss, err := Sum(y)
			require.NoError(t, err)
			grads, err := m.Grad(loss, x)
			require.NoError(t, err)
			gOut := grads[0].Value().(*tensor.Dense)
			for i, v := range vals {
				s := 1.0 / (1.0 + math.Exp(-v))
				wantGrad := s * (1.0 + v*(1.0-s))
				var actual float64
				if dt == tensor.Float32 {
					actual = float64(gOut.Float32s()[i])
				} else {
					actual = gOut.Float64s()[i]
				}
				require.InDelta(t, wantGrad, actual, 1e-5)
			}
		})
	}
}
