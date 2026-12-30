package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func fillRandF32(rng *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * scale
	}
	return out
}

func assertRelClose(t testing.TB, name string, want, got []float32, maxRel float64) {
	t.Helper()
	require.Len(t, got, len(want), "%s length mismatch", name)
	var diffSq, normSq float64
	for i := range want {
		d := float64(want[i]) - float64(got[i])
		diffSq += d * d
		normSq += float64(want[i]) * float64(want[i])
	}
	rel := math.Sqrt(diffSq) / (math.Sqrt(normSq) + 1e-12)
	if rel > maxRel {
		t.Fatalf("%s: rel_err=%.4e > %.4e", name, rel, maxRel)
	}
}

func TestQConv2dParity(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	cases := []struct {
		name     string
		n, ic    int
		h, w     int
		oc       int
		kh, kw   int
		pad      []int
		stride   []int
		dilation []int
		bias     bool
		relu     bool
	}{
		{"pointwise_1x1_nobias", 1, 32, 16, 18, 64, 1, 1, []int{0, 0}, []int{1, 1}, nil, false, false},
		{"pointwise_1x1_relu_batch2", 2, 64, 13, 17, 128, 1, 1, []int{0, 0}, []int{1, 1}, nil, true, true},
		{"conv3x3_pad1_s1", 1, 19, 25, 29, 37, 3, 3, []int{1, 1}, []int{1, 1}, nil, true, false},
		{"conv3x3_pad1_s2_relu", 2, 24, 33, 35, 48, 3, 3, []int{1, 1}, []int{2, 2}, nil, true, true},
		{"conv3x3_dil2", 1, 16, 20, 22, 24, 3, 3, []int{2, 2}, []int{1, 1}, []int{2, 2}, true, false},
		{"conv3x3_large_k", 1, 128, 11, 13, 40, 3, 3, []int{1, 1}, []int{1, 1}, nil, true, true},
		{"conv3x3_over_kc_4608", 1, 520, 5, 5, 24, 3, 3, []int{1, 1}, []int{1, 1}, nil, true, true}, // K=4680 > kc=4608
		{"conv7x7_s2_stem", 1, 3, 64, 64, 64, 7, 7, []int{3, 3}, []int{2, 2}, nil, true, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			imT := tensor.New(tensor.WithShape(tc.n, tc.ic, tc.h, tc.w), tensor.WithBacking(fillRandF32(rng, tc.n*tc.ic*tc.h*tc.w, 1.5)))
			wT := tensor.New(tensor.WithShape(tc.oc, tc.ic, tc.kh, tc.kw), tensor.WithBacking(fillRandF32(rng, tc.oc*tc.ic*tc.kh*tc.kw, 0.5)))
			var bT *tensor.Dense
			if tc.bias {
				bT = tensor.New(tensor.WithShape(tc.oc), tensor.WithBacking(fillRandF32(rng, tc.oc, 0.25)))
			}

			qw, err := PackQWeights(wT, bT)
			require.NoError(t, err)

			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				imN := NodeFromAny(m.Graph(), imT)
				wN := NodeFromAny(m.Graph(), wT)
				var bN *Node
				if bT != nil {
					bN = NodeFromAny(m.Graph(), bT)
				}

				var refN *Node
				if tc.relu {
					refN, err = GroupedConv2dReLU(imN, wN, bN, tc.pad, tc.stride, tc.dilation, 1)
				} else {
					refN, err = GroupedConv2d(imN, wN, bN, tc.pad, tc.stride, tc.dilation, 1)
				}
				if err != nil {
					return err
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)

				qN, err := QConv2d(imN, qw, tc.pad, tc.stride, tc.dilation, tc.relu)
				if err != nil {
					return err
				}
				require.True(t, refN.Shape().Eq(qN.Shape()))
				got = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))

			assertRelClose(t, tc.name, want, got, 2e-2)
		})
	}
}

func TestQLinearParity(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	cases := []struct {
		name         string
		seq, in, out int
		bias         bool
		relu         bool
		zeroInput    bool
	}{
		{"small_no_relu", 17, 63, 45, true, false, false},
		{"detr_ff1_relu", 100, 256, 2048, true, true, false},
		{"detr_ff2_large_k", 100, 2048, 256, true, false, false},
		{"linear_over_kc_4608", 16, 4700, 32, true, true, false}, // K=4700 > kc=4608
		{"nobias_relu", 33, 128, 96, false, true, false},
		{"zero_input", 16, 64, 32, true, true, true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var xData []float32
			if tc.zeroInput {
				xData = make([]float32, tc.seq*tc.in)
			} else {
				xData = fillRandF32(rng, tc.seq*tc.in, 1.5)
			}
			xT := tensor.New(tensor.WithShape(tc.seq, tc.in), tensor.WithBacking(xData))
			wT := tensor.New(tensor.WithShape(tc.out, tc.in), tensor.WithBacking(fillRandF32(rng, tc.out*tc.in, 0.5)))
			var bT *tensor.Dense
			if tc.bias {
				bT = tensor.New(tensor.WithShape(tc.out), tensor.WithBacking(fillRandF32(rng, tc.out, 0.3)))
			}

			qw, err := PackQWeights(wT, bT)
			require.NoError(t, err)

			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				xN := NodeFromAny(m.Graph(), xT)
				wN := NodeFromAny(m.Graph(), wT)
				var bN *Node
				if bT != nil {
					bN = NodeFromAny(m.Graph(), bT)
				}
				refN, err := Linear(xN, wN, bN)
				if err != nil {
					return err
				}
				if tc.relu {
					refN, err = Rectify(refN)
					if err != nil {
						return err
					}
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)

				qN, err := QLinear(xN, qw, tc.relu)
				if err != nil {
					return err
				}
				require.True(t, refN.Shape().Eq(qN.Shape()))
				got = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))

			tol := 2e-2
			if tc.zeroInput {
				tol = 1e-6
			}
			assertRelClose(t, tc.name, want, got, tol)
		})
	}
}

func TestQConv2dAddReLUParity(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	cases := []struct {
		name        string
		n, ic, h, w int
		oc, kh, kw  int
		pad, stride []int
	}{
		{"pointwise_bottleneck", 1, 64, 25, 29, 256, 1, 1, []int{0, 0}, []int{1, 1}},
		{"pointwise_unaligned", 2, 19, 13, 17, 37, 1, 1, []int{0, 0}, []int{1, 1}},
		{"conv3x3_large_k", 1, 128, 11, 13, 40, 3, 3, []int{1, 1}, []int{1, 1}},
		{"conv3x3_over_kc_4608", 1, 520, 5, 5, 24, 3, 3, []int{1, 1}, []int{1, 1}}, // K=4680 > kc=4608
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			imT := tensor.New(tensor.WithShape(tc.n, tc.ic, tc.h, tc.w), tensor.WithBacking(fillRandF32(rng, tc.n*tc.ic*tc.h*tc.w, 1.2)))
			wT := tensor.New(tensor.WithShape(tc.oc, tc.ic, tc.kh, tc.kw), tensor.WithBacking(fillRandF32(rng, tc.oc*tc.ic*tc.kh*tc.kw, 0.4)))
			bT := tensor.New(tensor.WithShape(tc.oc), tensor.WithBacking(fillRandF32(rng, tc.oc, 0.2)))
			oh := (tc.h+2*tc.pad[0]-(tc.kh-1)-1)/tc.stride[0] + 1
			ow := (tc.w+2*tc.pad[1]-(tc.kw-1)-1)/tc.stride[1] + 1
			resT := tensor.New(tensor.WithShape(tc.n, tc.oc, oh, ow), tensor.WithBacking(fillRandF32(rng, tc.n*tc.oc*oh*ow, 1.0)))

			qw, err := PackQWeights(wT, bT)
			require.NoError(t, err)

			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				imN := NodeFromAny(m.Graph(), imT)
				wN := NodeFromAny(m.Graph(), wT)
				bN := NodeFromAny(m.Graph(), bT)
				resN := NodeFromAny(m.Graph(), resT)

				cN, err := GroupedConv2d(imN, wN, bN, tc.pad, tc.stride, nil, 1)
				if err != nil {
					return err
				}
				refN, err := AddReLU(cN, resN)
				if err != nil {
					return err
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)

				qN, err := QConv2dAddReLU(imN, resN, qw, tc.pad, tc.stride, nil)
				if err != nil {
					return err
				}
				got = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))
			assertRelClose(t, tc.name, want, got, 2e-2)
		})
	}
}

func TestQMultiHeadAttentionParity(t *testing.T) {
	rng := rand.New(rand.NewSource(77))
	cases := []struct {
		name      string
		sq, sk, d int
		nHeads    int
		packed    bool
	}{
		{"self_packed_detr_enc", 197, 197, 256, 8, true},
		{"self_packed_unaligned", 37, 37, 64, 4, true},
		{"cross_detr_dec", 100, 197, 256, 8, false},
		{"self_packed_tiled_l2", 400, 400, 128, 2, true},
		{"cross_tiled_l2", 400, 400, 64, 2, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			scale := float32(1.0 / math.Sqrt(float64(tc.d/tc.nHeads)))
			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				vT := tensor.New(tensor.WithShape(tc.sk, tc.d), tensor.WithBacking(fillRandF32(rng, tc.sk*tc.d, 1.0)))
				vN := NodeFromAny(m.Graph(), vT)
				if tc.packed {
					qkT := tensor.New(tensor.WithShape(tc.sq, 2*tc.d), tensor.WithBacking(fillRandF32(rng, tc.sq*2*tc.d, 1.0)))
					qkN := NodeFromAny(m.Graph(), qkT)
					refN, err := MultiHeadAttentionPackedQK(qkN, vN, tc.nHeads, scale)
					if err != nil {
						return err
					}
					want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
					qN, err := QMultiHeadAttentionPackedQK(qkN, vN, tc.nHeads, scale)
					if err != nil {
						return err
					}
					got = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
					return nil
				}
				qT := tensor.New(tensor.WithShape(tc.sq, tc.d), tensor.WithBacking(fillRandF32(rng, tc.sq*tc.d, 1.0)))
				kT := tensor.New(tensor.WithShape(tc.sk, tc.d), tensor.WithBacking(fillRandF32(rng, tc.sk*tc.d, 1.0)))
				qN, kN := NodeFromAny(m.Graph(), qT), NodeFromAny(m.Graph(), kT)
				refN, err := MultiHeadAttention(qN, kN, vN, tc.nHeads, scale)
				if err != nil {
					return err
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
				qOut, err := QMultiHeadAttention(qN, kN, vN, tc.nHeads, scale)
				if err != nil {
					return err
				}
				got = append([]float32(nil), qOut.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))
			assertRelClose(t, tc.name, want, got, 2e-2)
		})
	}
}

func TestQOpsUniqueHashInTapeMachine(t *testing.T) {
	g := NewGraph()
	x := NewTensor(g, Float32, 2, WithShape(4, 8), WithName("x"), WithValue(
		tensor.New(tensor.WithShape(4, 8), tensor.WithBacking(fillRandF32(rand.New(rand.NewSource(1)), 32, 1.0))),
	))
	w1 := tensor.New(tensor.WithShape(6, 8), tensor.WithBacking(fillRandF32(rand.New(rand.NewSource(2)), 48, 0.5)))
	w2 := tensor.New(tensor.WithShape(6, 8), tensor.WithBacking(fillRandF32(rand.New(rand.NewSource(3)), 48, 0.5)))
	qw1, err := PackQWeights(w1, nil)
	require.NoError(t, err)
	qw2, err := PackQWeights(w2, nil)
	require.NoError(t, err)

	y1, err := QLinear(x, qw1, false)
	require.NoError(t, err)
	y2, err := QLinear(x, qw2, false)
	require.NoError(t, err)
	require.NotEqual(t, y1.ID(), y2.ID(), "ExprGraph must not deduplicate distinct QWeights")

	vm := NewTapeMachine(g)
	defer vm.Close()
	require.NoError(t, vm.RunAll())
	v1 := y1.Value().(*tensor.Dense).Float32s()
	v2 := y2.Value().(*tensor.Dense).Float32s()
	diff := 0.0
	for i := range v1 {
		diff += math.Abs(float64(v1[i] - v2[i]))
	}
	require.Greater(t, diff, 1e-2, "distinct QLinear weights produced identical outputs")
}

func TestQConv2dDilatedOneRowStripsAndEdgeWidths(t *testing.T) {
	origMax := qConvMaxColsBytes
	qConvMaxColsBytes = 1 // force 1-row strips
	defer func() { qConvMaxColsBytes = origMax }()

	rng := rand.New(rand.NewSource(55))
	cases := []struct {
		name             string
		ic, h, w, oc     int
		kh, kw           int
		pad, stride, dil []int
	}{
		{"dil2_pad2_short_last_strip", 8, 10, 12, 16, 3, 3, []int{2, 2}, []int{1, 1}, []int{2, 2}},
		{"tiny_width_large_pad", 4, 5, 1, 8, 7, 7, []int{3, 3}, []int{1, 1}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			imT := tensor.New(tensor.WithShape(1, tc.ic, tc.h, tc.w), tensor.WithBacking(fillRandF32(rng, tc.ic*tc.h*tc.w, 1.0)))
			wT := tensor.New(tensor.WithShape(tc.oc, tc.ic, tc.kh, tc.kw), tensor.WithBacking(fillRandF32(rng, tc.oc*tc.ic*tc.kh*tc.kw, 0.5)))
			qw, err := PackQWeights(wT, nil)
			require.NoError(t, err)

			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				imN := NodeFromAny(m.Graph(), imT)
				wN := NodeFromAny(m.Graph(), wT)
				refN, err := GroupedConv2d(imN, wN, nil, tc.pad, tc.stride, tc.dil, 1)
				if err != nil {
					return err
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
				qN, err := QConv2d(imN, qw, tc.pad, tc.stride, tc.dil, false)
				if err != nil {
					return err
				}
				got = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))
			assertRelClose(t, tc.name, want, got, 2e-2)
		})
	}
}

func TestPackQWeightsValidationAndTransposed(t *testing.T) {
	// Transposed weight layout must match materialized row-major.
	rng := rand.New(rand.NewSource(7))
	orig := tensor.New(tensor.WithShape(8, 12), tensor.WithBacking(fillRandF32(rng, 96, 1.0)))
	transposed := orig.Clone().(*tensor.Dense)
	require.NoError(t, transposed.T()) // lazy transpose -> shape (12, 8)
	mat := transposed.Clone().(*tensor.Dense)
	require.NoError(t, mat.Transpose())

	qwLazy, err := PackQWeights(transposed, nil)
	require.NoError(t, err)
	qwMat, err := PackQWeights(mat, nil)
	require.NoError(t, err)

	m := NewEagerMachine(EvalMode())
	xT := tensor.New(tensor.WithShape(5, 8), tensor.WithBacking(fillRandF32(rng, 40, 1.0)))
	require.NoError(t, m.NoGrad(func() error {
		xN := NodeFromAny(m.Graph(), xT)
		yLazy, err := QLinear(xN, qwLazy, false)
		require.NoError(t, err)
		yMat, err := QLinear(xN, qwMat, false)
		require.NoError(t, err)
		require.Equal(t, yMat.Value().(*tensor.Dense).Float32s(), yLazy.Value().(*tensor.Dense).Float32s())
		return nil
	}))

	// Non-finite weights / biases must be rejected.
	nanW := tensor.New(tensor.WithShape(4, 4), tensor.WithBacking([]float32{1, float32(math.NaN()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}))
	_, err = PackQWeights(nanW, nil)
	require.Error(t, err)

	// Float64 inputs must return error at op construction, not panic at execution.
	m64 := NewEagerMachine(EvalMode())
	x64 := NodeFromAny(m64.Graph(), tensor.New(tensor.WithShape(5, 8), tensor.WithBacking(make([]float64, 40))))
	_, err = QLinear(x64, qwMat, false)
	require.Error(t, err)

	// Kernel larger than padded input must return an error (no truncated-to-zero division).
	w3x3, err := PackQWeights(tensor.New(tensor.WithShape(4, 3, 3, 3), tensor.WithBacking(make([]float32, 4*3*9))), nil)
	require.NoError(t, err)
	smallIm := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 3, 2, 2), tensor.WithBacking(make([]float32, 12))))
	_, err = QConv2d(smallIm, w3x3, []int{0, 0}, []int{2, 2}, nil, false)
	require.Error(t, err)
}

func TestQMultiHeadAttentionPeakedDistribution(t *testing.T) {
	// Construct a peaked attention pattern (one large logit + 999 small logits)
	// where quantizing softmax weights would drop half the probability mass.
	sq, sk, d, nHeads := 4, 1000, 32, 1
	qData := make([]float32, sq*d)
	kData := make([]float32, sk*d)
	vData := make([]float32, sk*d)
	for r := 0; r < sq; r++ {
		qData[r*d] = 1.0
	}
	// Token 0 gets logit ~6.9 (weight ~0.5), tokens 1..999 get logit 0 (weight ~0.0005 each).
	kData[0] = float32(math.Log(999.0) * math.Sqrt(float64(d)))
	vData[0] = 0.0
	for r := 1; r < sk; r++ {
		vData[r*d] = 10.0 // tail carries half the output value (expected ~5.0)
	}
	scale := float32(1.0 / math.Sqrt(float64(d)))

	m := NewEagerMachine(EvalMode())
	var want, got []float32
	require.NoError(t, m.NoGrad(func() error {
		qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, d), tensor.WithBacking(qData)))
		kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(kData)))
		vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(vData)))
		refN, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
		require.NoError(t, err)
		want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
		qOut, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
		require.NoError(t, err)
		got = append([]float32(nil), qOut.Value().(*tensor.Dense).Float32s()...)
		return nil
	}))
	assertRelClose(t, "peaked_attention", want, got, 1e-2)
}

func TestQMultiHeadAttentionTiledEdgeCases(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	sq, sk, d, nHeads := 400, 400, 64, 2
	scale := float32(1.0 / math.Sqrt(float64(d/nHeads)))

	t.Run("zero_k_tiled", func(t *testing.T) {
		qData := fillRandF32(rng, sq*d, 1.0)
		kData := make([]float32, sk*d)
		vData := fillRandF32(rng, sk*d, 1.0)
		m := NewEagerMachine(EvalMode())
		var want, got []float32
		require.NoError(t, m.NoGrad(func() error {
			qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, d), tensor.WithBacking(qData)))
			kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(kData)))
			vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(vData)))
			refN, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
			qOut, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			got = append([]float32(nil), qOut.Value().(*tensor.Dense).Float32s()...)
			return nil
		}))
		assertRelClose(t, "zero_k_tiled", want, got, 2e-2)
	})

	for _, tc := range []struct {
		name   string
		vScale float32
	}{
		{"small_v_scale", 1e-6},
		{"large_v_scale", 1e4},
		{"zero_v", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			qData := fillRandF32(rng, sq*d, 1.0)
			kData := fillRandF32(rng, sk*d, 1.0)
			vData := fillRandF32(rng, sk*d, tc.vScale)
			m := NewEagerMachine(EvalMode())
			var want, got []float32
			require.NoError(t, m.NoGrad(func() error {
				qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, d), tensor.WithBacking(qData)))
				kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(kData)))
				vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(vData)))
				refN, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
				if err != nil {
					return err
				}
				want = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
				qOut, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
				if err != nil {
					return err
				}
				got = append([]float32(nil), qOut.Value().(*tensor.Dense).Float32s()...)
				return nil
			}))
			tol := 2e-2
			if tc.vScale == 0 {
				tol = 1e-6
			}
			assertRelClose(t, tc.name, want, got, tol)
		})
	}

	t.Run("nan_v_fallback_tiled", func(t *testing.T) {
		qData := fillRandF32(rng, sq*d, 1.0)
		kData := fillRandF32(rng, sk*d, 1.0)
		vData := fillRandF32(rng, sk*d, 1.0)
		vData[0] = float32(math.NaN())
		m := NewEagerMachine(EvalMode())
		require.NoError(t, m.NoGrad(func() error {
			qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, d), tensor.WithBacking(qData)))
			kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(kData)))
			vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, d), tensor.WithBacking(vData)))
			qOut, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			got := qOut.Value().(*tensor.Dense).Float32s()
			require.True(t, math.IsNaN(float64(got[0])), "expected NaN propagation in head 0")
			require.False(t, math.IsNaN(float64(got[d/nHeads])), "head 1 must remain finite")
			return nil
		}))
	})
}

func TestQOpsNaNPropagationAcross65536(t *testing.T) {
	for _, n := range []int{1024, 70000} {
		src := make([]float32, n)
		for i := range src {
			src[i] = 1.0
		}
		src[n-1] = float32(math.NaN())
		dst := make([]int8, n)
		sc := quantizeParallel(0, dst, src)
		require.True(t, math.IsNaN(float64(sc)), "quantizeParallel(n=%d) dropped NaN: scale=%v", n, sc)
	}
}

func TestMaxPool2DNoGradVsGradParity(t *testing.T) {
	rng := rand.New(rand.NewSource(88))
	inData := fillRandF32(rng, 2*4*15*17, 2.0)
	inT1 := tensor.New(tensor.WithShape(2, 4, 15, 17), tensor.WithBacking(append([]float32(nil), inData...)))
	inT2 := tensor.New(tensor.WithShape(2, 4, 15, 17), tensor.WithBacking(append([]float32(nil), inData...)))

	m := NewEagerMachine()
	yGrad, err := MaxPool2D(NodeFromAny(m.Graph(), inT1), tensor.Shape{3, 3}, []int{1, 1}, []int{2, 2})
	require.NoError(t, err)
	want := append([]float32(nil), yGrad.Value().(*tensor.Dense).Float32s()...)

	var got []float32
	require.NoError(t, m.NoGrad(func() error {
		yNoGrad, err := MaxPool2D(NodeFromAny(m.Graph(), inT2), tensor.Shape{3, 3}, []int{1, 1}, []int{2, 2})
		if err != nil {
			return err
		}
		got = append([]float32(nil), yNoGrad.Value().(*tensor.Dense).Float32s()...)
		return nil
	}))
	require.Equal(t, want, got)
}

func TestFP16AttnVScaleAndTmpU16Pool(t *testing.T) {
	// Normal range [4, 512) and zero keep unit scale.
	for _, v := range []float32{0, 4, 16, 511.5} {
		inSc, outSc, ok := fp16AttnVScale(v)
		require.True(t, ok, "v=%v", v)
		require.Equal(t, float32(1), inSc)
		require.Equal(t, float32(1), outSc)
	}

	// Small and large finite values scale cleanly into [16, 32) with exact inverse.
	for _, v := range []float32{1e-8, 1e-4, 1.0, 1e4, 1e5} {
		inSc, outSc, ok := fp16AttnVScale(v)
		require.True(t, ok, "v=%v", v)
		scaled := v * inSc
		require.GreaterOrEqual(t, scaled, float32(16))
		require.Less(t, scaled, float32(32))
		require.InDelta(t, 1.0, float64(inSc)*float64(outSc), 1e-6)
	}

	// Non-finite and extreme-exponent values fall back to FP32.
	for _, v := range []float32{
		float32(math.NaN()),
		float32(math.Inf(1)),
		float32(math.Inf(-1)),
		1e-37,
		1e38,
	} {
		_, _, ok := fp16AttnVScale(v)
		require.False(t, ok, "expected fallback for v=%v", v)
	}

	// Exercise u16 scratch pool miss + reuse.
	b1, idx1 := borrowQTmpU16(200)
	require.Len(t, *b1, 200)
	require.GreaterOrEqual(t, cap(*b1), 256)
	(*b1)[0] = 0x3c00
	qTmpU16Pools[idx1].Put(b1)

	b2, idx2 := borrowQTmpU16(180)
	require.Equal(t, idx1, idx2)
	require.Len(t, *b2, 180)
	qTmpU16Pools[idx2].Put(b2)
}

func TestQGroupedConv2d(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	mk := func(shape ...int) *tensor.Dense {
		n := 1
		for _, d := range shape {
			n *= d
		}
		buf := make([]float32, n)
		for i := range buf {
			buf[i] = (rng.Float32()*2 - 1) * 0.5
		}
		return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(buf))
	}

	// Validation for groups < 1, bad shapes/divisibility/NaN/bias, negative-scale ReLU guard, and groups == 1 equivalence.
	_, err := PackQGroupedWeights(mk(8, 8, 3, 3), mk(8), 0)
	require.Error(t, err)
	_, err = PackQGroupedWeights(mk(8, 8, 3, 3), mk(8), -2)
	require.Error(t, err)
	_, err = PackQGroupedWeights(mk(30, 8, 3, 3), mk(30), 4) // oc not divisible by groups
	require.Error(t, err)
	_, err = PackQGroupedWeights(mk(8, 8, 3), mk(8), 2) // non-4D weights
	require.Error(t, err)
	_, err = PackQGroupedWeights(mk(8, 8, 3, 3), mk(4), 2) // wrong bias length
	require.Error(t, err)
	nanW := mk(8, 4, 3, 3)
	nanW.Float32s()[0] = float32(math.NaN())
	_, err = PackQGroupedWeights(nanW, mk(8), 2)
	require.Error(t, err)

	// Negative per-channel output scale must reject fused ReLU and AddReLU.
	{
		qwNeg, err := PackQGroupedWeights(mk(16, 4, 3, 3), mk(16), 2)
		require.NoError(t, err)
		negScale := tensor.New(tensor.WithShape(16), tensor.WithBacking([]float32{-1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}))
		qwNeg, err = qwNeg.WithOutputScale(negScale)
		require.NoError(t, err)
		mNeg := NewEagerMachine(EvalMode())
		gNeg := mNeg.Graph()
		imNeg := NodeFromAny(gNeg, mk(1, 8, 6, 6))
		resNeg := NodeFromAny(gNeg, mk(1, 16, 6, 6))
		_, err = QConv2d(imNeg, qwNeg, []int{1, 1}, []int{1, 1}, nil, true)
		require.Error(t, err)
		_, err = QConv2dAddReLU(imNeg, resNeg, qwNeg, []int{1, 1}, []int{1, 1}, nil)
		require.Error(t, err)
	}

	w1, b1 := mk(16, 8, 3, 3), mk(16)
	qw1a, err := PackQWeights(w1, b1)
	require.NoError(t, err)
	qw1b, err := PackQGroupedWeights(w1, b1, 1)
	require.NoError(t, err)
	im1 := mk(1, 8, 6, 6)
	m1 := NewEagerMachine(EvalMode())
	g1 := m1.Graph()
	y1a, err := QConv2d(NodeFromAny(g1, im1), qw1a, []int{1, 1}, []int{1, 1}, nil, false)
	require.NoError(t, err)
	y1b, err := QConv2d(NodeFromAny(g1, im1), qw1b, []int{1, 1}, []int{1, 1}, nil, false)
	require.NoError(t, err)
	require.Equal(t, y1a.Value().(*tensor.Dense).Float32s(), y1b.Value().(*tensor.Dense).Float32s())

	for _, tc := range []struct {
		name         string
		n, ic, oc, g int
		h, w, kh, kw int
		pad, stride  []int
		relu         bool
		addRes       bool
		scaleOut     bool
		forceStrips  bool
	}{
		{"g4_3x3", 1, 64, 64, 4, 8, 32, 3, 3, []int{1, 1}, []int{1, 1}, false, false, false, false},
		{"g8_5x5_relu", 2, 128, 128, 8, 6, 16, 5, 5, []int{2, 2}, []int{1, 1}, true, false, false, false},
		{"g4_3x3_add_relu", 1, 32, 32, 4, 8, 16, 3, 3, []int{1, 1}, []int{1, 1}, true, true, false, false},
		{"g4_3x3_scale", 1, 32, 32, 4, 6, 12, 3, 3, []int{1, 1}, []int{1, 1}, false, false, true, false},
		{"g4_3x3_strips", 1, 32, 32, 4, 12, 16, 3, 3, []int{1, 1}, []int{1, 1}, false, true, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.forceStrips {
				old := qConvMaxColsBytes
				qConvMaxColsBytes = 4096
				defer func() { qConvMaxColsBytes = old }()
			}
			im := mk(tc.n, tc.ic, tc.h, tc.w)
			wt := mk(tc.oc, tc.ic/tc.g, tc.kh, tc.kw)
			bi := mk(tc.oc)

			m := NewEagerMachine(EvalMode())
			g := m.Graph()
			var ref *Node
			var res *tensor.Dense
			var err error
			if tc.addRes {
				res = mk(tc.n, tc.oc, tc.h, tc.w)
				c, cErr := GroupedConv2d(NodeFromAny(g, im), NodeFromAny(g, wt), NodeFromAny(g, bi), tc.pad, tc.stride, nil, tc.g)
				require.NoError(t, cErr)
				ref, err = AddReLU(c, NodeFromAny(g, res))
			} else if tc.relu {
				ref, err = GroupedConv2dReLU(NodeFromAny(g, im), NodeFromAny(g, wt), NodeFromAny(g, bi), tc.pad, tc.stride, nil, tc.g)
			} else {
				ref, err = GroupedConv2d(NodeFromAny(g, im), NodeFromAny(g, wt), NodeFromAny(g, bi), tc.pad, tc.stride, nil, tc.g)
			}
			require.NoError(t, err)
			want := ref.Value().(*tensor.Dense).Clone().(*tensor.Dense)

			qw, err := PackQGroupedWeights(wt, bi, tc.g)
			require.NoError(t, err)
			if tc.scaleOut {
				sc := mk(tc.oc)
				qw, err = qw.WithOutputScale(sc)
				require.NoError(t, err)
				// Scale want per output channel to match.
				wData := want.Float32s()
				scData := sc.Float32s()
				plane := tc.h * tc.w
				for biIdx := 0; biIdx < tc.n; biIdx++ {
					for o := 0; o < tc.oc; o++ {
						base := (biIdx*tc.oc + o) * plane
						for p := 0; p < plane; p++ {
							wData[base+p] *= scData[o]
						}
					}
				}
			}

			var gotNode *Node
			if tc.addRes {
				gotNode, err = QConv2dAddReLU(NodeFromAny(g, im), NodeFromAny(g, res), qw, tc.pad, tc.stride, nil)
			} else {
				gotNode, err = QConv2d(NodeFromAny(g, im), qw, tc.pad, tc.stride, nil, tc.relu)
			}
			require.NoError(t, err)
			got := gotNode.Value().(*tensor.Dense)
			require.Equal(t, want.Shape(), got.Shape())

			wSlice, gSlice := want.Float32s(), got.Float32s()
			var diffSq, normSq float64
			for i := range wSlice {
				d := float64(wSlice[i] - gSlice[i])
				diffSq += d * d
				normSq += float64(wSlice[i]) * float64(wSlice[i])
			}
			relErr := math.Sqrt(diffSq) / (math.Sqrt(normSq) + 1e-12)
			require.Less(t, relErr, 0.025, "grouped QConv2d relative error too high: %v", relErr)
		})
	}
}
