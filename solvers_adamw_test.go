package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// The expected values were computed with:
//
//	p = torch.tensor([1., -2., 3.], dtype=torch.float64, requires_grad=True)
//	q = torch.tensor([[.5, -.25]], dtype=torch.float64, requires_grad=True)
//	o = torch.optim.AdamW([p, q], lr=0.1, weight_decay=0.05)
//	for i in range(5):
//	    o.zero_grad(); ((p**2).sum()*(i+1) + (q**3).sum()).backward(); o.step()
func TestAdamW_matchesPyTorch(t *testing.T) {
	wantP := []float64{0.48698574741541595, -1.4660693805064022, 2.4426165529041866}
	wantQ := []float64{0.05409774787858511, -0.7199741490341135}

	for _, dt := range []tensor.Dtype{Float64, Float32} {
		values := func(vs ...float64) interface{} {
			if dt == Float64 {
				return vs
			}
			f32s := make([]float32, len(vs))
			for i, v := range vs {
				f32s[i] = float32(v)
			}
			return f32s
		}
		m := NewEagerMachine()
		g := m.Graph()
		p := NodeFromAny(g, tensor.New(tensor.WithShape(3), tensor.WithBacking(values(1, -2, 3))), RequiresGrad())
		q := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2), tensor.WithBacking(values(.5, -.25))), RequiresGrad())
		s := NewAdamW(WithLearnRate(0.1), WithWeightDecay(0.05))
		for i := 0; i < 5; i++ {
			c := NewConstant(float64(i + 1))
			if dt == Float32 {
				c = NewConstant(float32(i + 1))
			}
			loss := Must(Add(Must(Mul(Must(Sum(Must(Square(p)))), c)), Must(Sum(Must(Cube(q))))))
			require.NoError(t, m.Backward(loss))
			require.NoError(t, s.Step(Nodes{p, q}.toValueGrads()))
		}
		assert.InDeltaSlice(t, wantP, p.Value().Data(), 1e-6, "%v", dt)
		assert.InDeltaSlice(t, wantQ, q.Value().Data(), 1e-6, "%v", dt)
	}
}

func (ns Nodes) toValueGrads() []ValueGrad { return NodesToValueGrads(ns) }
