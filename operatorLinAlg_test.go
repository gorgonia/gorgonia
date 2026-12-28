package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestOuterProd_symbolicGrad(t *testing.T) {
	for _, tc := range []struct {
		name         string
		a, b         []float64
		gradA, gradB []float64
	}{
		// cost = Σ(a⊗b)² = Σa² × Σb², so the gradients are 2a×Σb² and 2b×Σa²
		{"different lengths", []float64{1, 2, 3}, []float64{4, 5}, []float64{82, 164, 246}, []float64{112, 140}},
		{"same length", []float64{1, 2}, []float64{3, 4}, []float64{50, 100}, []float64{30, 40}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := NewGraph()
			a := NodeFromAny(g, tensor.New(tensor.WithBacking(tc.a)), WithName("a"))
			b := NodeFromAny(g, tensor.New(tensor.WithBacking(tc.b)), WithName("b"))
			cost := Must(Sum(Must(Square(Must(OuterProd(a, b))))))
			_, err := Grad(cost, a, b)
			require.NoError(t, err)

			m := NewTapeMachine(g, BindDualValues(a, b))
			defer m.Close()
			require.NoError(t, m.RunAll())

			gradA, err := a.Grad()
			require.NoError(t, err)
			gradB, err := b.Grad()
			require.NoError(t, err)
			assert.InDeltaSlice(t, tc.gradA, gradA.Data(), 1e-9)
			assert.InDeltaSlice(t, tc.gradB, gradB.Data(), 1e-9)
		})
	}
}
