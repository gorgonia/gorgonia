package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"gorgonia.org/tensor"
)

func TestDepthwiseConv2dBHWCParity(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	cases := []struct {
		n, h, w, c int
		kh, kw     int
		pad, str   []int
		bias       bool
	}{
		{1, 16, 16, 96, 7, 7, []int{3, 3}, []int{1, 1}, true},
		{2, 9, 11, 37, 5, 3, []int{2, 1}, []int{1, 1}, true},
		{1, 12, 10, 19, 3, 3, []int{1, 1}, []int{2, 2}, false},
		{1, 7, 7, 3, 7, 7, []int{3, 3}, []int{1, 1}, true},
		{1, 5, 5, 1, 3, 3, []int{0, 0}, []int{1, 1}, false},
	}

	m := NewEagerMachine(EvalMode())
	for _, tc := range cases {
		xData := make([]float32, tc.n*tc.h*tc.w*tc.c)
		for i := range xData {
			xData[i] = rng.Float32()*2 - 1
		}
		wData := make([]float32, tc.c*tc.kh*tc.kw)
		for i := range wData {
			wData[i] = rng.Float32()*2 - 1
		}
		var bNode *Node
		if tc.bias {
			bData := make([]float32, tc.c)
			for i := range bData {
				bData[i] = rng.Float32()*2 - 1
			}
			bNode = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c), tensor.WithBacking(bData)))
		}
		xT := tensor.New(tensor.WithShape(tc.n, tc.h, tc.w, tc.c), tensor.WithBacking(xData))
		wNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(tc.c, 1, tc.kh, tc.kw), tensor.WithBacking(wData)))

		var refOut, gotOut []float32
		err := m.NoGrad(func() error {
			x := NodeFromAny(m.Graph(), xT)
			bchw, err := Transpose(x, 0, 3, 1, 2)
			if err != nil {
				return err
			}
			conv, err := GroupedConv2d(bchw, wNode, bNode, tc.pad, tc.str, nil, tc.c)
			if err != nil {
				return err
			}
			Release(bchw)
			bhwc, err := Transpose(conv, 0, 2, 3, 1)
			if err != nil {
				return err
			}
			Release(conv)
			refOut = append([]float32(nil), bhwc.Value().(*tensor.Dense).Float32s()...)
			Release(bhwc)

			// Run twice so second run exercises EagerMachine pooled prealloc path.
			for iter := 0; iter < 2; iter++ {
				got, err := DepthwiseConv2dBHWC(x, wNode, bNode, tc.pad, tc.str)
				if err != nil {
					return err
				}
				gotOut = append([]float32(nil), got.Value().(*tensor.Dense).Float32s()...)
				Release(got)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("case %+v: %v", tc, err)
		}
		if len(gotOut) != len(refOut) {
			t.Fatalf("case %+v: len mismatch %d vs %d", tc, len(gotOut), len(refOut))
		}
		for i := range refOut {
			if diff := math.Abs(float64(gotOut[i] - refOut[i])); diff > 1e-4 {
				t.Fatalf("case %+v idx %d: want %g got %g (diff %g)", tc, i, refOut[i], gotOut[i], diff)
			}
		}
	}
}

func TestQWeightsScaleOutput(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	outDim, inDim, seq := 24, 32, 17
	wData := make([]float32, outDim*inDim)
	bData := make([]float32, outDim)
	sData := make([]float32, outDim)
	xData := make([]float32, seq*inDim)
	for i := range wData {
		wData[i] = rng.Float32()*2 - 1
	}
	for i := range bData {
		bData[i] = rng.Float32()*2 - 1
	}
	for i := range sData {
		// Mix positive, negative, and tiny layer-scale values.
		sData[i] = (rng.Float32()*2 - 1) * 0.1
	}
	for i := range xData {
		xData[i] = rng.Float32()*2 - 1
	}

	wT := tensor.New(tensor.WithShape(outDim, inDim), tensor.WithBacking(wData))
	bT := tensor.New(tensor.WithShape(outDim), tensor.WithBacking(bData))
	sT := tensor.New(tensor.WithShape(outDim, 1, 1), tensor.WithBacking(sData))

	qwRef, err := PackQWeights(wT, bT)
	if err != nil {
		t.Fatal(err)
	}
	qwScaled, err := PackQWeights(wT, bT)
	if err != nil {
		t.Fatal(err)
	}
	if err := qwScaled.ScaleOutput(sT); err != nil {
		t.Fatal(err)
	}

	m := NewEagerMachine(EvalMode())
	err = m.NoGrad(func() error {
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(seq, inDim), tensor.WithBacking(xData)))
		yRef, err := QLinear(x, qwRef, false)
		if err != nil {
			return err
		}
		yGot, err := QLinear(x, qwScaled, false)
		if err != nil {
			return err
		}
		r := yRef.Value().(*tensor.Dense).Float32s()
		g := yGot.Value().(*tensor.Dense).Float32s()
		for row := 0; row < seq; row++ {
			for col := 0; col < outDim; col++ {
				want := r[row*outDim+col] * sData[col]
				got := g[row*outDim+col]
				if math.Abs(float64(got-want)) > 1e-5 {
					t.Fatalf("(%d,%d): want %g got %g", row, col, want, got)
				}
			}
		}
		Release(yRef, yGot)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestEagerReleaseAliasAndEvalStochasticDepth(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	xT := tensor.New(tensor.WithShape(1, 8, 8, 16), tensor.WithBacking(make([]float32, 1*8*8*16)))
	for i := range xT.Float32s() {
		xT.Float32s()[i] = float32(i) * 0.1
	}

	err := m.NoGrad(func() error {
		x := NodeFromAny(m.Graph(), xT)
		y, err := GELU(x)
		if err != nil {
			return err
		}
		yPtr := denseBasePtr(y.Value())
		// Alias via Reshape + Eval-mode StochasticDepth.
		flat, err := Reshape(y, tensor.Shape{64, 16})
		if err != nil {
			return err
		}
		sd, err := StochasticDepth(y, 0.2)
		if err != nil {
			return err
		}
		if denseBasePtr(sd.Value()) != yPtr {
			t.Fatalf("expected zero-copy alias from eval NoGrad StochasticDepth")
		}
		// Release aliases first, then original node — buffer MUST return to freeF32.
		Release(flat)
		Release(sd)
		if len(m.freeF32) != 0 {
			t.Fatalf("buffer recycled prematurely while y still live")
		}
		Release(y)
		if len(m.freeF32) == 0 {
			t.Fatalf("expected owned buffer to be recycled after all aliases released")
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
