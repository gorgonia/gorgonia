package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// Embedding gathers rows from weight (shape [vocab, dim]) indexed by integer
// tensor indices (arbitrary shape [...]), returning a tensor of shape [..., dim].
func Embedding(weight, indices *Node) (*Node, error) {
	if weight == nil || indices == nil {
		return nil, errors.New("Embedding: nil weight or indices")
	}
	if indices.Dims() < 1 {
		return nil, errors.New("Embedding: indices must have at least 1 dimension")
	}
	return ApplyOp(embeddingOp{idxDims: indices.Dims(), serial: isSerialNode(weight)}, weight, indices)
}

type embeddingOp struct {
	maxProcs

	idxDims int
	serial  bool
}

func (op embeddingOp) Arity() int { return 2 }

func (op embeddingOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(
		makeTensorType(2, a),
		makeTensorType(op.idxDims, tensor.Int),
		makeTensorType(op.idxDims+1, a),
	)
}

func (op embeddingOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	w, idx := s[0], s[1]
	if w.Dims() != 2 || w[0] <= 0 || w[1] <= 0 {
		return nil, errors.Errorf("Embedding: expected 2D weight with positive dimensions, got %v", w)
	}
	if idx.Dims() < 1 || idx.TotalSize() == 0 {
		return nil, errors.Errorf("Embedding: expected non-empty indices with >= 1 dimension, got %v", idx)
	}
	out := make(tensor.Shape, idx.Dims()+1)
	copy(out, idx)
	out[idx.Dims()] = w[1]
	return out, nil
}

func (op embeddingOp) check(inputs []Value) (weight *tensor.Dense, indices []int, shape tensor.Shape, err error) {
	shape, err = op.InferShape(inputs[0].Shape(), inputs[1].Shape())
	if err != nil {
		return nil, nil, nil, err
	}
	weight, err = rowMajor(inputs[0])
	if err != nil {
		return nil, nil, nil, err
	}
	idxT, err := rowMajor(inputs[1])
	if err != nil {
		return nil, nil, nil, err
	}
	if idxT.Dtype() != tensor.Int {
		return nil, nil, nil, errors.Errorf("Embedding: expected indices of type Int, got %v", idxT.Dtype())
	}
	vocab := weight.Shape()[0]
	indices = idxT.Ints()
	for i, id := range indices {
		if id < 0 || id >= vocab {
			return nil, nil, nil, errors.Errorf("Embedding: index %d at position %d out of range [0, %d)", id, i, vocab)
		}
	}
	return weight, indices, shape, nil
}

func (op embeddingOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op embeddingOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op embeddingOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	weight, indices, shape, err := op.check(inputs)
	if err != nil {
		return nil, err
	}
	dt := weight.Dtype()
	out, ok := prealloc.(*tensor.Dense)
	if !ok || out.Dtype() != dt || !out.Shape().Eq(shape) || out.RequiresIterator() || !out.DataOrder().IsRowMajor() {
		return nil, errors.Errorf("Cannot write the result of %v, which is a %v of shape %v, to the given value", op, dt, shape)
	}
	d := weight.Shape()[1]
	switch dt {
	case tensor.Float32:
		embeddingGather(op.loops(op.serial), out.Float32s(), weight.Float32s(), indices, d)
	case tensor.Float64:
		embeddingGather(op.loops(op.serial), out.Float64s(), weight.Float64s(), indices, d)
	default:
		return nil, errors.Errorf(nyiFail, op, dt)
	}
	return out, nil
}

func (op embeddingOp) ownsResult()           {}
func (op embeddingOp) ReturnsPtr() bool      { return false }
func (op embeddingOp) CallsExtern() bool     { return false }
func (op embeddingOp) OverwritesInput() int  { return -1 }
func (op embeddingOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op embeddingOp) Hashcode() uint32      { return simpleHash(op) }
func (op embeddingOp) String() string        { return fmt.Sprintf("Embedding{idxDims=%d}", op.idxDims) }
func (op embeddingOp) DiffWRT(inputs int) []bool {
	return []bool{true, false}
}

func (op embeddingOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	weight, indices := inputs[0], inputs[1]
	ret := make(Nodes, 2)
	if !weight.isEager() || weight.requiresGrad {
		wSh := weight.Shape()
		diffOp := embeddingDiffOp{
			vocab:   wSh[0],
			dim:     wSh[1],
			idxDims: op.idxDims,
		}
		var err error
		if ret[0], err = ApplyOp(diffOp, grad, indices); err != nil {
			return nil, err
		}
	}
	return ret, nil
}

type embeddingDiffOp struct {
	vocab   int
	dim     int
	idxDims int
}

func (op embeddingDiffOp) Arity() int { return 2 }

func (op embeddingDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(
		makeTensorType(op.idxDims+1, a),
		makeTensorType(op.idxDims, tensor.Int),
		makeTensorType(2, a),
	)
}

func (op embeddingDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	gradSh, idxSh := s[0], s[1]
	if idxSh.Dims() < 1 || gradSh.Dims() != idxSh.Dims()+1 || gradSh[idxSh.Dims()] != op.dim || !gradSh[:idxSh.Dims()].Eq(idxSh) {
		return nil, errors.Errorf("EmbeddingDiff: incompatible grad %v and indices %v (dim=%d)", gradSh, idxSh, op.dim)
	}
	return tensor.Shape{op.vocab, op.dim}, nil
}

func (op embeddingDiffOp) Do(inputs ...Value) (Value, error) { return doAlloc(op, inputs) }

func (op embeddingDiffOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	shape, err := op.InferShape(inputs[0].Shape(), inputs[1].Shape())
	if err != nil {
		return nil, err
	}
	gradT, err := rowMajor(inputs[0])
	if err != nil {
		return nil, err
	}
	idxT, err := rowMajor(inputs[1])
	if err != nil {
		return nil, err
	}
	if idxT.Dtype() != tensor.Int {
		return nil, errors.Errorf("EmbeddingDiff: expected indices of type Int, got %v", idxT.Dtype())
	}
	indices := idxT.Ints()
	for i, id := range indices {
		if id < 0 || id >= op.vocab {
			return nil, errors.Errorf("EmbeddingDiff: index %d at position %d out of range [0, %d)", id, i, op.vocab)
		}
	}
	dt := gradT.Dtype()
	out, ok := prealloc.(*tensor.Dense)
	if !ok || out.Dtype() != dt || !out.Shape().Eq(shape) || out.RequiresIterator() || !out.DataOrder().IsRowMajor() {
		return nil, errors.Errorf("Cannot write the result of %v, which is a %v of shape %v, to the given value", op, dt, shape)
	}
	switch dt {
	case tensor.Float32:
		embeddingScatterAdd(out.Float32s(), gradT.Float32s(), indices, op.dim)
	case tensor.Float64:
		embeddingScatterAdd(out.Float64s(), gradT.Float64s(), indices, op.dim)
	default:
		return nil, errors.Errorf(nyiFail, op, dt)
	}
	return out, nil
}

func (op embeddingDiffOp) ownsResult()           {}
func (op embeddingDiffOp) ReturnsPtr() bool      { return false }
func (op embeddingDiffOp) CallsExtern() bool     { return false }
func (op embeddingDiffOp) OverwritesInput() int  { return -1 }
func (op embeddingDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op embeddingDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op embeddingDiffOp) String() string {
	return fmt.Sprintf("EmbeddingDiff{vocab=%d, dim=%d, idxDims=%d}", op.vocab, op.dim, op.idxDims)
}
func (op embeddingDiffOp) DiffWRT(inputs int) []bool                  { return make([]bool, inputs) }
func (op embeddingDiffOp) SymDiff(_ Nodes, _, _ *Node) (Nodes, error) { return nil, nyi("SymDiff", op) }

func embeddingGather[T float](p maxProcs, out, weight []T, indices []int, d int) {
	p.parallelFor(len(indices), grainOf(d), func(from, to int) {
		for i := from; i < to; i++ {
			id := indices[i]
			copy(out[i*d:(i+1)*d], weight[id*d:(id+1)*d])
		}
	})
}

func embeddingScatterAdd[T float](out, grad []T, indices []int, d int) {
	clear(out)
	for i, id := range indices {
		dst := out[id*d : (id+1)*d]
		src := grad[i*d : (i+1)*d]
		for j := 0; j < d; j++ {
			dst[j] += src[j]
		}
	}
}
