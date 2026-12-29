package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestMultiHeadAttention(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	nHeads := 4
	headDim := 8
	dModel := nHeads * headDim
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	mkF32 := func(rows, cols int) []float32 {
		s := make([]float32, rows*cols)
		for i := range s {
			s[i] = (rng.Float32()*2 - 1) * 0.5
		}
		return s
	}
	mkF64 := func(rows, cols int) []float64 {
		s := make([]float64, rows*cols)
		for i := range s {
			s[i] = (rng.Float64()*2 - 1) * 0.5
		}
		return s
	}

	referenceMHA := func(m *EagerMachine, q, k, v *Node, sq, sk int) *Node {
		reshapeHeads := func(n *Node, s int) *Node {
			r := Must(Reshape(n, tensor.Shape{s, nHeads, headDim}))
			return Must(Transpose(r, 1, 0, 2))
		}
		qh := reshapeHeads(q, sq)
		kh := reshapeHeads(k, sk)
		vh := reshapeHeads(v, sk)
		var sc *Node
		if q.Dtype() == Float64 {
			sc = NewScalar(m.Graph(), Float64, WithValue(float64(scale)))
		} else {
			sc = NewScalar(m.Graph(), Float32, WithValue(scale))
		}
		qs := Must(Mul(qh, sc))
		scores := Must(BatchedMatMul(qs, kh, false, true))
		attn := Must(SoftMax(scores, 2))
		ctx := Must(BatchedMatMul(attn, vh))
		tr := Must(Transpose(ctx, 1, 0, 2))
		return Must(Reshape(tr, tensor.Shape{sq, dModel}))
	}

	t.Run("float32 separate Q K V forward and backward", func(t *testing.T) {
		sq, sk := 11, 19
		qData, kData, vData, wData := mkF32(sq, dModel), mkF32(sk, dModel), mkF32(sk, dModel), mkF32(sq, dModel)

		// Reference forward + backward
		mRef := NewEagerMachine()
		qRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(append([]float32(nil), qData...))), RequiresGrad())
		kRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(append([]float32(nil), kData...))), RequiresGrad())
		vRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(append([]float32(nil), vData...))), RequiresGrad())
		wRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(append([]float32(nil), wData...))))
		outRef := referenceMHA(mRef, qRef, kRef, vRef, sq, sk)
		require.NoError(t, mRef.Backward(Must(Sum(Must(HadamardProd(outRef, wRef))))))

		// MultiHeadAttention forward + backward
		m := NewEagerMachine()
		q := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)), RequiresGrad())
		k := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)), RequiresGrad())
		v := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vData)), RequiresGrad())
		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(wData)))
		gotNode, err := MultiHeadAttention(q, k, v, nHeads, scale)
		require.NoError(t, err)
		assert.Equal(t, tensor.Shape{sq, dModel}, gotNode.Shape())
		assert.InDeltaSlice(t, outRef.Value().(*tensor.Dense).Float32s(), gotNode.Value().(*tensor.Dense).Float32s(), 1e-5)

		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(gotNode, w))))))
		for _, pair := range [][2]*Node{{qRef, q}, {kRef, k}, {vRef, v}} {
			wantG, err := pair[0].Grad()
			require.NoError(t, err)
			gotG, err := pair[1].Grad()
			require.NoError(t, err)
			assert.InDeltaSlice(t, wantG.(*tensor.Dense).Float32s(), gotG.(*tensor.Dense).Float32s(), 1e-4)
		}
	})

	t.Run("float32 packed QK self-attention forward and backward", func(t *testing.T) {
		s := 17
		qData, kData, vData, wData := mkF32(s, dModel), mkF32(s, dModel), mkF32(s, dModel), mkF32(s, dModel)
		qkData := make([]float32, s*2*dModel)
		for r := 0; r < s; r++ {
			copy(qkData[r*2*dModel:r*2*dModel+dModel], qData[r*dModel:(r+1)*dModel])
			copy(qkData[r*2*dModel+dModel:(r+1)*2*dModel], kData[r*dModel:(r+1)*dModel])
		}

		mRef := NewEagerMachine()
		qRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(qData)), RequiresGrad())
		kRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(kData)), RequiresGrad())
		vRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(append([]float32(nil), vData...))), RequiresGrad())
		wRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(append([]float32(nil), wData...))))
		outRef := referenceMHA(mRef, qRef, kRef, vRef, s, s)
		require.NoError(t, mRef.Backward(Must(Sum(Must(HadamardProd(outRef, wRef))))))

		m := NewEagerMachine()
		qk := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, 2*dModel), tensor.WithBacking(qkData)), RequiresGrad())
		v := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(vData)), RequiresGrad())
		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(wData)))
		gotNode, err := MultiHeadAttentionPackedQK(qk, v, nHeads, scale)
		require.NoError(t, err)
		assert.Equal(t, tensor.Shape{s, dModel}, gotNode.Shape())
		assert.InDeltaSlice(t, outRef.Value().(*tensor.Dense).Float32s(), gotNode.Value().(*tensor.Dense).Float32s(), 1e-5)

		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(gotNode, w))))))
		wantQ, _ := qRef.Grad()
		wantK, _ := kRef.Grad()
		wantV, _ := vRef.Grad()
		gotQK, err := qk.Grad()
		require.NoError(t, err)
		gotV, err := v.Grad()
		require.NoError(t, err)

		wantQK := make([]float32, s*2*dModel)
		wQ, wK := wantQ.(*tensor.Dense).Float32s(), wantK.(*tensor.Dense).Float32s()
		for r := 0; r < s; r++ {
			copy(wantQK[r*2*dModel:r*2*dModel+dModel], wQ[r*dModel:(r+1)*dModel])
			copy(wantQK[r*2*dModel+dModel:(r+1)*2*dModel], wK[r*dModel:(r+1)*dModel])
		}
		assert.InDeltaSlice(t, wantQK, gotQK.(*tensor.Dense).Float32s(), 1e-4)
		assert.InDeltaSlice(t, wantV.(*tensor.Dense).Float32s(), gotV.(*tensor.Dense).Float32s(), 1e-4)
	})

	t.Run("float64 separate Q K V and packed QK", func(t *testing.T) {
		sq, sk := 9, 13
		qData, kData, vData := mkF64(sq, dModel), mkF64(sk, dModel), mkF64(sk, dModel)
		m := NewEagerMachine(EvalMode())
		q := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)))
		k := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)))
		v := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vData)))

		want := referenceMHA(m, q, k, v, sq, sk).Value().(*tensor.Dense).Float64s()
		gotNode, err := MultiHeadAttention(q, k, v, nHeads, scale)
		require.NoError(t, err)
		assert.Equal(t, tensor.Shape{sq, dModel}, gotNode.Shape())
		assert.InDeltaSlice(t, want, gotNode.Value().(*tensor.Dense).Float64s(), 1e-10)

		// Packed QK float64
		s := 11
		qs, ks, vs := mkF64(s, dModel), mkF64(s, dModel), mkF64(s, dModel)
		qks := make([]float64, s*2*dModel)
		for r := 0; r < s; r++ {
			copy(qks[r*2*dModel:r*2*dModel+dModel], qs[r*dModel:(r+1)*dModel])
			copy(qks[r*2*dModel+dModel:(r+1)*2*dModel], ks[r*dModel:(r+1)*dModel])
		}
		qn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(qs)))
		kn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(ks)))
		vn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, dModel), tensor.WithBacking(vs)))
		qkn := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(s, 2*dModel), tensor.WithBacking(qks)))

		wantPacked := referenceMHA(m, qn, kn, vn, s, s).Value().(*tensor.Dense).Float64s()
		gotPacked, err := MultiHeadAttentionPackedQK(qkn, vn, nHeads, scale)
		require.NoError(t, err)
		assert.Equal(t, tensor.Shape{s, dModel}, gotPacked.Shape())
		assert.InDeltaSlice(t, wantPacked, gotPacked.Value().(*tensor.Dense).Float64s(), 1e-10)
	})
}
