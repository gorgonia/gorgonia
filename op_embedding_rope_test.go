package gorgonia

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestEmbedding_ForwardAndGrad(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, dtype := range []tensor.Dtype{tensor.Float32, tensor.Float64} {
		t.Run(dtype.String(), func(t *testing.T) {
			const vocab, dim = 11, 6
			m := NewEagerMachine()

			var wTensor *tensor.Dense
			if dtype == tensor.Float32 {
				data := make([]float32, vocab*dim)
				for i := range data {
					data[i] = float32(rng.NormFloat64())
				}
				wTensor = tensor.New(tensor.WithShape(vocab, dim), tensor.WithBacking(data))
			} else {
				data := make([]float64, vocab*dim)
				for i := range data {
					data[i] = rng.NormFloat64()
				}
				wTensor = tensor.New(tensor.WithShape(vocab, dim), tensor.WithBacking(data))
			}

			// Include repeated indices to verify scatter-add accumulation.
			idxData := []int{2, 0, 2, 10, 5, 2}
			idxTensor := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking(idxData))

			w := NodeFromAny(m.Graph(), wTensor, RequiresGrad())
			idx := NodeFromAny(m.Graph(), idxTensor)

			y, err := Embedding(w, idx)
			require.NoError(t, err)
			require.True(t, y.Shape().Eq(tensor.Shape{2, 3, dim}))

			// Verify forward values.
			var ctTensor *tensor.Dense
			if dtype == tensor.Float32 {
				wVals := wTensor.Float32s()
				yVals := y.Value().(*tensor.Dense).Float32s()
				for i, id := range idxData {
					require.Equal(t, wVals[id*dim:(id+1)*dim], yVals[i*dim:(i+1)*dim])
				}
				ct := make([]float32, len(idxData)*dim)
				for i := range ct {
					ct[i] = float32(rng.NormFloat64())
				}
				ctTensor = tensor.New(tensor.WithShape(2, 3, dim), tensor.WithBacking(ct))
			} else {
				wVals := wTensor.Float64s()
				yVals := y.Value().(*tensor.Dense).Float64s()
				for i, id := range idxData {
					require.Equal(t, wVals[id*dim:(id+1)*dim], yVals[i*dim:(i+1)*dim])
				}
				ct := make([]float64, len(idxData)*dim)
				for i := range ct {
					ct[i] = rng.NormFloat64()
				}
				ctTensor = tensor.New(tensor.WithShape(2, 3, dim), tensor.WithBacking(ct))
			}

			ctNode := NodeFromAny(m.Graph(), ctTensor)
			loss := Must(Sum(Must(HadamardProd(y, ctNode))))
			require.NoError(t, m.Backward(loss))

			gVal, err := w.Grad()
			require.NoError(t, err)
			gDense := gVal.(*tensor.Dense)
			require.True(t, gDense.Shape().Eq(tensor.Shape{vocab, dim}))

			// Verify scatter-add gradients analytically.
			if dtype == tensor.Float32 {
				want := make([]float32, vocab*dim)
				ct := ctTensor.Float32s()
				for i, id := range idxData {
					for j := 0; j < dim; j++ {
						want[id*dim+j] += ct[i*dim+j]
					}
				}
				got := gDense.Float32s()
				for i := range want {
					require.InDelta(t, want[i], got[i], 1e-5)
				}
			} else {
				want := make([]float64, vocab*dim)
				ct := ctTensor.Float64s()
				for i, id := range idxData {
					for j := 0; j < dim; j++ {
						want[id*dim+j] += ct[i*dim+j]
					}
				}
				got := gDense.Float64s()
				for i := range want {
					require.InDelta(t, want[i], got[i], 1e-12)
				}
			}
		})
	}

	// Out-of-bounds index returns an error.
	m := NewEagerMachine()
	w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4, 3), tensor.Of(tensor.Float32)))
	bad := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{0, 4})))
	_, err := Embedding(w, bad)
	require.Error(t, err)

	neg := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{-1, 1})))
	_, err = Embedding(w, neg)
	require.Error(t, err)
}

func TestRoPE_ForwardAndGradCheck(t *testing.T) {
	rng := rand.New(rand.NewSource(19))
	for _, shape := range []tensor.Shape{{5, 8}, {2, 5, 8}, {2, 3, 5, 8}} {
		t.Run(fmt.Sprint(shape), func(t *testing.T) {
			seqLen := shape[len(shape)-2]
			headDim := shape[len(shape)-1]
			half := headDim / 2

			xData := make([]float64, shape.TotalSize())
			for i := range xData {
				xData[i] = rng.NormFloat64()
			}
			cosData := make([]float64, seqLen*half)
			sinData := make([]float64, seqLen*half)
			for pos := 0; pos < seqLen; pos++ {
				for p := 0; p < half; p++ {
					ang := float64(pos+1) / math.Pow(10000.0, float64(2*p)/float64(headDim))
					cosData[pos*half+p] = math.Cos(ang)
					sinData[pos*half+p] = math.Sin(ang)
				}
			}
			ctData := make([]float64, shape.TotalSize())
			for i := range ctData {
				ctData[i] = rng.NormFloat64()
			}

			eval := func(xVals []float64) (float64, []float64) {
				m := NewEagerMachine()
				x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(shape...), tensor.WithBacking(append([]float64(nil), xVals...))), RequiresGrad())
				c := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(seqLen, half), tensor.WithBacking(cosData)))
				s := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(seqLen, half), tensor.WithBacking(sinData)))
				y, err := RoPE(x, c, s)
				require.NoError(t, err)
				ct := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(shape...), tensor.WithBacking(ctData)))
				loss := Must(Sum(Must(HadamardProd(y, ct))))
				require.NoError(t, m.Backward(loss))
				g, err := x.Grad()
				require.NoError(t, err)
				return loss.Value().Data().(float64), g.(*tensor.Dense).Float64s()
			}

			_, analytic := eval(xData)
			const eps = 1e-6
			for i := range xData {
				orig := xData[i]
				xData[i] = orig + eps
				lp, _ := eval(xData)
				xData[i] = orig - eps
				lm, _ := eval(xData)
				xData[i] = orig
				num := (lp - lm) / (2 * eps)
				require.InDelta(t, num, analytic[i], 1e-6, "idx %d", i)
			}
		})
	}
}

func TestCrossEntropyIgnore(t *testing.T) {
	rng := rand.New(rand.NewSource(31))
	const n, c = 6, 9
	logitsData := make([]float64, n*c)
	for i := range logitsData {
		logitsData[i] = rng.NormFloat64()
	}
	targets := []int{2, -100, 7, -100, 0, 4}

	for _, smoothing := range []float64{0, 0.1} {
		t.Run("gradcheck", func(t *testing.T) {
			eval := func(lVals []float64) (float64, []float64) {
				m := NewEagerMachine()
				logits := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(n, c), tensor.WithBacking(append([]float64(nil), lVals...))), RequiresGrad())
				tgt := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(n), tensor.WithBacking(targets)))
				loss, err := CrossEntropyIgnore(logits, tgt, smoothing, -100)
				require.NoError(t, err)
				require.NoError(t, m.Backward(loss))
				g, err := logits.Grad()
				require.NoError(t, err)
				return loss.Value().Data().(float64), g.(*tensor.Dense).Float64s()
			}

			loss, analytic := eval(logitsData)
			require.Greater(t, loss, 0.0)
			// Ignored rows must have zero gradient.
			for _, row := range []int{1, 3} {
				for j := 0; j < c; j++ {
					require.Zero(t, analytic[row*c+j])
				}
			}

			// Finite-difference check on all entries.
			const eps = 1e-6
			for i := range logitsData {
				orig := logitsData[i]
				logitsData[i] = orig + eps
				lp, _ := eval(logitsData)
				logitsData[i] = orig - eps
				lm, _ := eval(logitsData)
				logitsData[i] = orig
				require.InDelta(t, (lp-lm)/(2*eps), analytic[i], 1e-6, "idx %d", i)
			}
		})
	}

	// All-ignored batch yields 0 loss and all-zero gradients.
	m := NewEagerMachine()
	logits := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3, 5), tensor.WithBacking(make([]float32, 15))), RequiresGrad())
	tgt := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3), tensor.WithBacking([]int{-1, -1, -1})))
	loss, err := CrossEntropyIgnore(logits, tgt, 0.1, -1)
	require.NoError(t, err)
	require.Zero(t, loss.Value().Data().(float32))
	require.NoError(t, m.Backward(loss))
	g, err := logits.Grad()
	require.NoError(t, err)
	for _, v := range g.(*tensor.Dense).Float32s() {
		require.Zero(t, v)
	}
}

func TestClipGradNormAndAdamWLearnRate(t *testing.T) {
	m := NewEagerMachine()
	w1 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{3, 4, 0})), RequiresGrad())
	w2 := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{0, 12})), RequiresGrad())

	// loss = 0.5 * (sum(w1^2) + sum(w2^2)) => grad(w1) = [3,4,0], grad(w2) = [0,12], global L2 norm = 13.
	loss := Must(Mul(NewConstant(float32(0.5)), Must(Add(Must(Sum(Must(Square(w1)))), Must(Sum(Must(Square(w2))))))))
	require.NoError(t, m.Backward(loss))

	norm, err := ClipGradNorm(NodesToValueGrads(Nodes{w1, w2}), 2.6)
	require.NoError(t, err)
	require.InDelta(t, 13.0, norm, 1e-5)

	g1, _ := w1.Grad()
	g2, _ := w2.Grad()
	scale := float32(2.6 / (13.0 + 1e-6))
	require.InDelta(t, 3*scale, g1.(*tensor.Dense).Float32s()[0], 1e-5)
	require.InDelta(t, 4*scale, g1.(*tensor.Dense).Float32s()[1], 1e-5)
	require.InDelta(t, 12*scale, g2.(*tensor.Dense).Float32s()[1], 1e-5)

	// Repeated/tied parameter is counted and scaled once.
	m2 := NewEagerMachine()
	wt := NodeFromAny(m2.Graph(), tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{3, 4})), RequiresGrad())
	require.NoError(t, m2.Backward(Must(Mul(NewConstant(float32(0.5)), Must(Sum(Must(Square(wt))))))))
	dupNorm, err := ClipGradNorm(NodesToValueGrads(Nodes{wt, wt}), 1.0)
	require.NoError(t, err)
	require.InDelta(t, 5.0, dupNorm, 1e-5)
	gt, _ := wt.Grad()
	s2 := float32(1.0 / (5.0 + 1e-6))
	require.InDelta(t, 3*s2, gt.(*tensor.Dense).Float32s()[0], 1e-5)
	require.InDelta(t, 4*s2, gt.(*tensor.Dense).Float32s()[1], 1e-5)

	// Invalid maxNorm returns an error.
	_, err = ClipGradNorm(NodesToValueGrads(Nodes{w1}), 0)
	require.Error(t, err)
	_, err = ClipGradNorm(NodesToValueGrads(Nodes{w1}), -1)
	require.Error(t, err)

	// AdamW SetLearnRate / LearnRate.
	opt := NewAdamW(WithLearnRate(0.01))
	require.Equal(t, 0.01, opt.LearnRate())
	opt.SetLearnRate(0.002)
	require.Equal(t, 0.002, opt.LearnRate())
}
