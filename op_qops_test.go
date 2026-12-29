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

func assertRelClose(t *testing.T, name string, want, got []float32, maxRel float64) {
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
		{"conv3x3_large_k_over_kc", 1, 128, 11, 13, 40, 3, 3, []int{1, 1}, []int{1, 1}, nil, true, true}, // K=1152 > kc=1024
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
		{"detr_ff2_large_k", 100, 2048, 256, true, false, false}, // K=2048 > kc=1024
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
		name           string
		n, ic, h, w    int
		oc, kh, kw     int
		pad, stride    []int
	}{
		{"pointwise_bottleneck", 1, 64, 25, 29, 256, 1, 1, []int{0, 0}, []int{1, 1}},
		{"pointwise_unaligned", 2, 19, 13, 17, 37, 1, 1, []int{0, 0}, []int{1, 1}},
		{"conv3x3_large_k", 1, 128, 11, 13, 40, 3, 3, []int{1, 1}, []int{1, 1}}, // K=1152 > kc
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
		name           string
		sq, sk, d      int
		nHeads         int
		packed         bool
	}{
		{"self_packed_detr_enc", 197, 197, 256, 8, true},
		{"self_packed_unaligned", 37, 37, 64, 4, true},
		{"cross_detr_dec", 100, 197, 256, 8, false},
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
