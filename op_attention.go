package gorgonia

import (
	"fmt"
	"hash"
	"math"
	"sync"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// MultiHeadAttention computes scaled dot-product multi-head attention directly
// on 2D [Sq, D] / [Sk, D] / [Sk, D] tensors without intermediate head
// transposes or score tensor allocations:
//
//	out_h = SoftMax(scale * Q_h @ K_h^T) @ V_h
//
// Each head runs end-to-end in parallel across [0, nHeads) and writes directly
// into its column slice of the [Sq, D] output.
func MultiHeadAttention(q, k, v *Node, nHeads int, scale float32) (*Node, error) {
	if nHeads < 1 {
		return nil, errors.Errorf("MultiHeadAttention: nHeads must be >= 1, got %d", nHeads)
	}
	return ApplyOp(mhaOp{nHeads: nHeads, scale: scale, serial: isSerialNode(q)}, q, k, v)
}

// MultiHeadAttentionPackedQK is like MultiHeadAttention when Q and K are packed
// side-by-side in a single [S, 2*D] matrix (e.g. from a fused Q+K linear
// projection) and V has shape [S, D].
func MultiHeadAttentionPackedQK(qk, v *Node, nHeads int, scale float32) (*Node, error) {
	if nHeads < 1 {
		return nil, errors.Errorf("MultiHeadAttentionPackedQK: nHeads must be >= 1, got %d", nHeads)
	}
	return ApplyOp(mhaOp{nHeads: nHeads, scale: scale, packedQK: true, serial: isSerialNode(qk)}, qk, v)
}

type mhaOp struct {
	maxProcs

	nHeads   int
	scale    float32
	packedQK bool
	serial   bool
}

func (op mhaOp) Arity() int {
	if op.packedQK {
		return 2
	}
	return 3
}

func (op mhaOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	t := makeTensorType(2, a)
	if op.packedQK {
		return hm.NewFnType(t, t, t)
	}
	return hm.NewFnType(t, t, t, t)
}

func (op mhaOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if op.packedQK {
		qk, v := s[0], s[1]
		if qk.Dims() != 2 || v.Dims() != 2 {
			return nil, errors.Errorf("MultiHeadAttentionPackedQK expects 2D inputs. Got %v and %v", qk, v)
		}
		if qk[0] != v[0] || qk[1] != 2*v[1] {
			return nil, errors.Errorf("MultiHeadAttentionPackedQK shape mismatch: qk=%v v=%v", qk, v)
		}
		if v[1]%op.nHeads != 0 {
			return nil, errors.Errorf("MultiHeadAttentionPackedQK: embed dim %d not divisible by nHeads %d", v[1], op.nHeads)
		}
		return tensor.Shape{qk[0], v[1]}, nil
	}
	q, k, v := s[0], s[1], s[2]
	if q.Dims() != 2 || k.Dims() != 2 || v.Dims() != 2 {
		return nil, errors.Errorf("MultiHeadAttention expects 2D inputs. Got %v, %v, %v", q, k, v)
	}
	if k[0] != v[0] || q[1] != k[1] || q[1] != v[1] {
		return nil, errors.Errorf("MultiHeadAttention shape mismatch: q=%v k=%v v=%v", q, k, v)
	}
	if q[1]%op.nHeads != 0 {
		return nil, errors.Errorf("MultiHeadAttention: embed dim %d not divisible by nHeads %d", q[1], op.nHeads)
	}
	return tensor.Shape{q[0], q[1]}, nil
}

func (op mhaOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op mhaOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op mhaOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) { mhaForward(op, out, in) },
		func(out []float64, in []*tensor.Dense) { mhaForward(op, out, in) })
}

func (op mhaOp) ownsResult()           {}
func (op mhaOp) ReturnsPtr() bool      { return false }
func (op mhaOp) CallsExtern() bool     { return false }
func (op mhaOp) OverwritesInput() int  { return -1 }
func (op mhaOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op mhaOp) Hashcode() uint32      { return simpleHash(op) }
func (op mhaOp) String() string {
	return fmt.Sprintf("MultiHeadAttention{heads=%d, scale=%g, packedQK=%t}", op.nHeads, op.scale, op.packedQK)
}

func (op mhaOp) DiffWRT(inputs int) []bool {
	if op.packedQK {
		return []bool{true, true}[:inputs]
	}
	return []bool{true, true, true}[:inputs]
}

func (op mhaOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}

	var q, k, v *Node
	var sq, sk, dModel int
	var err error
	if op.packedQK {
		sq = inputs[0].Shape()[0]
		sk = sq
		dModel = inputs[1].Shape()[1]
		if q, err = Slice(inputs[0], nil, S(0, dModel)); err != nil {
			return nil, err
		}
		if k, err = Slice(inputs[0], nil, S(dModel, 2*dModel)); err != nil {
			return nil, err
		}
		v = inputs[1]
	} else {
		q, k, v = inputs[0], inputs[1], inputs[2]
		sq, dModel = q.Shape()[0], q.Shape()[1]
		sk = k.Shape()[0]
	}

	headDim := dModel / op.nHeads

	toHeads := func(n *Node, s int) (*Node, error) {
		r, err := Reshape(n, tensor.Shape{s, op.nHeads, headDim})
		if err != nil {
			return nil, err
		}
		return Transpose(r, 1, 0, 2)
	}
	fromHeads := func(n *Node, s int) (*Node, error) {
		tr, err := Transpose(n, 1, 0, 2)
		if err != nil {
			return nil, err
		}
		return Reshape(tr, tensor.Shape{s, dModel})
	}

	qh, err := toHeads(q, sq)
	if err != nil {
		return nil, err
	}
	kh, err := toHeads(k, sk)
	if err != nil {
		return nil, err
	}
	vh, err := toHeads(v, sk)
	if err != nil {
		return nil, err
	}
	dOutH, err := toHeads(grad, sq)
	if err != nil {
		return nil, err
	}

	var scaleNode *Node
	if q.Dtype() == Float64 {
		scaleNode = NewScalar(q.g, Float64, WithValue(float64(op.scale)))
	} else {
		scaleNode = NewScalar(q.g, Float32, WithValue(op.scale))
	}

	qScaled, err := Mul(qh, scaleNode)
	if err != nil {
		return nil, err
	}
	scores, err := BatchedMatMul(qScaled, kh, false, true)
	if err != nil {
		return nil, err
	}
	attn, err := SoftMax(scores, 2)
	if err != nil {
		return nil, err
	}

	// dV = attn^T @ dOut
	dVH, err := BatchedMatMul(attn, dOutH, true, false)
	if err != nil {
		return nil, err
	}
	dV, err := fromHeads(dVH, sk)
	if err != nil {
		return nil, err
	}

	// dAttn = dOut @ V^T; dScores = SoftMaxBackward(scores, attn, dAttn)
	dAttn, err := BatchedMatMul(dOutH, vh, false, true)
	if err != nil {
		return nil, err
	}
	dScores, err := ApplyOp(&softmaxDiffOp{&softmaxOp{axis: 2}}, scores, attn, dAttn)
	if err != nil {
		return nil, err
	}

	// dQ = scale * (dScores @ K), dK = scale * (dScores^T @ Q)
	dQHUnscaled, err := BatchedMatMul(dScores, kh, false, false)
	if err != nil {
		return nil, err
	}
	dQH, err := Mul(dQHUnscaled, scaleNode)
	if err != nil {
		return nil, err
	}
	dQ, err := fromHeads(dQH, sq)
	if err != nil {
		return nil, err
	}

	dKHUnscaled, err := BatchedMatMul(dScores, qh, true, false)
	if err != nil {
		return nil, err
	}
	dKH, err := Mul(dKHUnscaled, scaleNode)
	if err != nil {
		return nil, err
	}
	dK, err := fromHeads(dKH, sk)
	if err != nil {
		return nil, err
	}

	if op.packedQK {
		dQK, err := Concat(1, dQ, dK)
		if err != nil {
			return nil, err
		}
		return Nodes{dQK, dV}, nil
	}
	return Nodes{dQ, dK, dV}, nil
}

var (
	mhaScoresF32Pool sync.Pool
	mhaScoresF64Pool sync.Pool
)

func borrowMHAScores[T float](n int) *[]T {
	switch any(T(0)).(type) {
	case float32:
		if p, ok := mhaScoresF32Pool.Get().(*[]float32); ok && cap(*p) >= n {
			*p = (*p)[:n]
			return any(p).(*[]T)
		}
		b := make([]float32, n)
		return any(&b).(*[]T)
	default:
		if p, ok := mhaScoresF64Pool.Get().(*[]float64); ok && cap(*p) >= n {
			*p = (*p)[:n]
			return any(p).(*[]T)
		}
		b := make([]float64, n)
		return any(&b).(*[]T)
	}
}

func returnMHAScores[T float](buf *[]T) {
	switch p := any(buf).(type) {
	case *[]float32:
		mhaScoresF32Pool.Put(p)
	case *[]float64:
		mhaScoresF64Pool.Put(p)
	}
}

func softmaxRowF64(row []float64) {
	if len(row) == 0 {
		return
	}
	maxVal := row[0]
	for _, v := range row[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	var sum float64
	for i, v := range row {
		e := math.Exp(v - maxVal)
		row[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range row {
		row[i] *= inv
	}
}

func mhaForward[T float](op mhaOp, out []T, in []*tensor.Dense) {
	var q, k, v []T
	var sq, sk, dModel, strideQ, strideK, kBase int
	if op.packedQK {
		qk := elemsOf[T](in[0])
		v = elemsOf[T](in[1])
		sq = in[0].Shape()[0]
		sk = sq
		dModel = in[1].Shape()[1]
		q = qk
		k = qk
		strideQ = 2 * dModel
		strideK = 2 * dModel
		kBase = dModel
	} else {
		q = elemsOf[T](in[0])
		k = elemsOf[T](in[1])
		v = elemsOf[T](in[2])
		sq = in[0].Shape()[0]
		sk = in[1].Shape()[0]
		dModel = in[0].Shape()[1]
		strideQ = dModel
		strideK = dModel
	}

	headDim := dModel / op.nHeads
	scale := T(op.scale)

	inner := op.inEach(op.nHeads)
	op.loops(op.serial).parallelFor(op.nHeads, 1, func(from, to int) {
		scoresBuf := borrowMHAScores[T](sq * sk)
		scores := *scoresBuf
		for h := from; h < to; h++ {
			off := h * headDim
			// 1. scores = scale * Q_h @ K_h^T  ([sq, headDim] @ [sk, headDim]^T -> [sq, sk])
			gemmStridedAll(inner, false, true, sq, sk, headDim, scale, q[off:], strideQ, k[kBase+off:], strideK, 0, scores, sk)

			// 2. Row-wise in-place SoftMax on scores [sq, sk]
			if s32, ok := any(scores).([]float32); ok {
				for r := 0; r < sq; r++ {
					row := s32[r*sk : (r+1)*sk]
					simd.SoftmaxRow(row, row)
				}
			} else {
				s64 := any(scores).([]float64)
				for r := 0; r < sq; r++ {
					softmaxRowF64(s64[r*sk : (r+1)*sk])
				}
			}

			// 3. out_h = scores @ V_h  ([sq, sk] @ [sk, headDim] -> [sq, headDim] with stride dModel)
			gemmStridedAll(inner, false, false, sq, headDim, sk, 1, scores, sk, v[off:], dModel, 0, out[off:], dModel)
		}
		returnMHAScores(scoresBuf)
	})
}
