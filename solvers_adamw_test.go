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
			require.NoError(t, s.Step(NodesToValueGrads(Nodes{p, q})))
		}
		assert.InDeltaSlice(t, wantP, p.Value().Data(), 1e-6, "%v", dt)
		assert.InDeltaSlice(t, wantQ, q.Value().Data(), 1e-6, "%v", dt)
	}
}

// The expected values were computed with the program above and:
//
//	for w in (p, q): w.grad = ((w.grad + 0.3*w.detach().sign() + 0.2*w.detach()) / 4).clamp(-1.5, 1.5)
func TestAdamW_options(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()
	p := NodeFromAny(g, tensor.New(tensor.WithBacking([]float64{1, -2, 3})), RequiresGrad())
	q := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2), tensor.WithBacking([]float64{.5, -.25})), RequiresGrad())
	s := NewAdamW(WithLearnRate(0.1), WithWeightDecay(0.05), WithL1Reg(0.3), WithL2Reg(0.2), WithBatchSize(4), WithClip(1.5))
	for i := 0; i < 5; i++ {
		loss := Must(Add(Must(Mul(Must(Sum(Must(Square(p)))), NewConstant(float64(i+1)))), Must(Sum(Must(Cube(q))))))
		require.NoError(t, m.Backward(loss))
		require.NoError(t, s.Step(NodesToValueGrads(Nodes{p, q})))
	}
	assert.InDeltaSlice(t, []float64{0.48401183742406967, -1.4545330898138988, 2.430721325103292}, p.Value().Data(), 1e-6)
	assert.InDeltaSlice(t, []float64{0.02108151587462484, 0.07356112680845468}, q.Value().Data(), 1e-6)
}

func TestAdamW_errorChangesNothing(t *testing.T) {
	m := NewEagerMachine()
	valid := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float64{1, 2})), RequiresGrad())
	require.NoError(t, m.Backward(Must(Sum(Must(Square(valid))))))
	invalid := NodeFromAny(m.Graph(), tensor.New(tensor.WithBacking([]float64{1, 2, 3})), WithName("no gradient"))

	s := NewAdamW()
	require.Error(t, s.Step([]ValueGrad{valid, invalid}))
	grad, err := valid.Grad()
	require.NoError(t, err)
	assert.Equal(t, []float64{1, 2}, valid.Value().Data())
	assert.Equal(t, []float64{2, 4}, grad.Data())
	assert.Equal(t, 0, s.iter)
}
