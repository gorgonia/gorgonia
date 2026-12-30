package gorgonia

import (
	"fmt"
	"hash"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/simd"
	"gorgonia.org/tensor"
)

// broadcastBinOp applies the operation to a and b, of which the axes in the patterns are repeated. pointwise is the function for operands
// of the same shape.
func broadcastBinOp(ot ʘBinaryOperatorType, pointwise func(a, b *Node) (*Node, error), a, b *Node, leftPattern, rightPattern []byte) (*Node, error) {
	pattern := NewBroadcastPattern(leftPattern, rightPattern)
	if op, shapeA, shapeB, ok := newBroadcastOp(ot, a, b, pattern); ok {
		var err error
		if a, err = reshapeTo(a, shapeA); err != nil {
			return nil, err
		}
		if b, err = reshapeTo(b, shapeB); err != nil {
			return nil, err
		}
		return ApplyOp(op, a, b)
	}
	a2, b2, err := Broadcast(a, b, pattern)
	if err != nil {
		return nil, err
	}
	return pointwise(a2, b2)
}

func reshapeTo(n *Node, shape tensor.Shape) (*Node, error) {
	// Shape.Eq is not enough, as it is true for (2) and (2, 1)
	if n.Shape().Dims() == shape.Dims() && n.Shape().Eq(shape) {
		return n, nil
	}
	return Reshape(n, shape)
}

// broadcastOp is an arithmetic operation on tensors with the same number of dimensions. The axes in the pattern have a size of 1 in one
// of them, of which the elements are repeated. That happens without making copies.
type broadcastOp struct {
	maxProcs

	ot             ʘBinaryOperatorType
	pattern        BroadcastPattern
	shapeA, shapeB tensor.Shape
	serial         bool
}

var broadcastOps = map[ʘBinaryOperatorType]simd.BinaryOp{
	addOpType: simd.Add,
	subOpType: simd.Sub,
	mulOpType: simd.Mul,
	divOpType: simd.Div,
}

// newBroadcastOp returns the op for a and b, and the shapes that they need. It reports false if there is no such op.
func newBroadcastOp(ot ʘBinaryOperatorType, a, b *Node, pattern BroadcastPattern) (op broadcastOp, shapeA, shapeB tensor.Shape, ok bool) {
	if _, ok = broadcastOps[ot]; !ok || CUDA || pattern == 0 {
		return op, nil, nil, false
	}
	if dt := a.Dtype(); dt != b.Dtype() || dt != Float32 && dt != Float64 {
		return op, nil, nil, false
	}
	shapeOf := func(n, other *Node, axes []int) tensor.Shape {
		d := other.Shape().Dims()
		for _, axis := range axes {
			if axis >= d {
				return nil
			}
		}
		if len(axes) == 0 {
			return n.Shape().Clone()
		}
		return calcBroadcastShape(n, d, axes)
	}
	on := pattern.on()
	shapeA, shapeB = shapeOf(a, b, on[0]), shapeOf(b, a, on[1])
	op = broadcastOp{ot: ot, pattern: pattern, shapeA: shapeA, shapeB: shapeB, serial: isSerialNode(a)}
	if shapeA.Dims() == 0 || shapeA.TotalSize() != a.Shape().TotalSize() || shapeB.TotalSize() != b.Shape().TotalSize() {
		return op, nil, nil, false
	}
	_, err := op.InferShape(shapeA, shapeB)
	return op, shapeA, shapeB, err == nil
}

func (op broadcastOp) Arity() int { return 2 }

func (op broadcastOp) Type() hm.Type {
	t := makeTensorType(op.shapeA.Dims(), hm.TypeVariable('a'))
	return hm.NewFnType(t, t, t)
}

func (op broadcastOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	a, b := s[0], s[1]
	if d := op.shapeA.Dims(); a.Dims() != d || b.Dims() != d {
		return nil, errors.Errorf("%v expects two tensors with %d dimensions. Got shapes %v and %v", op, d, a, b)
	}
	shape := a.Clone()
	for i := range shape {
		left, right := i < bcAllowableAxes && op.pattern.bc(true, byte(i)), i < bcAllowableAxes && op.pattern.bc(false, byte(i))
		switch {
		case left && !right && a[i] == 1:
			shape[i] = b[i]
		case right && !left && b[i] == 1:
		case !left && !right && a[i] == b[i]:
		default:
			return nil, errors.Errorf("%v doesn't work with shapes %v and %v", op, a, b)
		}
	}
	return shape, nil
}

func (op broadcastOp) Do(inputs ...Value) (Value, error) {
	inputs, _, err := op.operands(inputs)
	if err != nil {
		return nil, err
	}
	return doAlloc(op, inputs)
}

func (op broadcastOp) WithMaxProcs(n int) Op { op.maxProcs = newMaxProcs(n); return op }

func (op broadcastOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	inputs, dense, err := op.operands(inputs)
	if err != nil {
		return nil, err
	}
	if t, ok := prealloc.(*tensor.Dense); ok && t.IsMasked() {
		t.SetMask(nil) // it is from an earlier use of the memory
	}
	if t, ok := prealloc.(tensor.Tensor); ok {
		if !isStandardEngine(t.Engine()) {
			dense = false
		} else if dense && !t.IsNativelyAccessible() {
			return nil, errors.Errorf("Cannot write the result of %v to memory that Go can't access", op)
		}
	}
	if !dense {
		return op.repeat(prealloc, inputs)
	}
	return doKernel(op, prealloc, inputs,
		func(out []float32, in []*tensor.Dense) {
			broadcast(simd.Binary, broadcastOps[op.ot], op.loops(op.serial), out, in[0].Float32s(), in[1].Float32s(), in[0].Shape(), in[1].Shape())
		},
		func(out []float64, in []*tensor.Dense) {
			broadcast(simd.BinaryGeneric[float64], broadcastOps[op.ot], op.loops(op.serial), out, in[0].Float64s(), in[1].Float64s(), in[0].Shape(), in[1].Shape())
		})
}

// operands returns the inputs with the shapes that the op expects. The value of a node with shape (1, n) or (n, 1) can have shape (n), and that of
// a node with one element can be a scalar. It reports whether all are dense tensors without a mask on a standard CPU engine.
func (op broadcastOp) operands(inputs []Value) (retVal []Value, dense bool, err error) {
	if err = checkArity(op, len(inputs)); err != nil {
		return nil, false, err
	}
	retVal, dense = make([]Value, len(inputs)), true
	for i, shape := range []tensor.Shape{op.shapeA, op.shapeB} {
		v := inputs[i]
		if t, ok := v.(tensor.Tensor); ok {
			if !isStandardEngine(t.Engine()) {
				dense = false
			} else if !t.IsNativelyAccessible() {
				return nil, false, errors.Errorf("Cannot perform %v: Go can't access the memory of input %d", op, i)
			}
		}
		one := v.Shape().TotalSize() == 1 && shape.TotalSize() == 1
		if v.Shape().Dims() != shape.Dims() && (one || v.Shape().Eq(shape)) {
			if v, err = (reshapeOp{from: v.Shape(), to: shape}).Do(v); err != nil {
				return nil, false, errors.Wrapf(err, "Cannot perform %v", op)
			}
		}
		if t, ok := v.(*tensor.Dense); !ok || t.IsMasked() {
			dense = false
		}
		retVal[i] = v
	}
	return retVal, dense, nil
}

// repeat does the operation for tensors that are sparse or have a mask. It makes copies of the repeated elements.
func (op broadcastOp) repeat(prealloc Value, inputs []Value) (Value, error) {
	shapeA, shapeB := inputs[0].Shape(), inputs[1].Shape()
	shape, err := op.InferShape(shapeA, shapeB)
	if err != nil {
		return nil, err
	}
	for i, axes := range op.pattern.on() {
		if len(axes) == 0 {
			continue
		}
		t, ok := inputs[i].(tensor.Tensor)
		if !ok {
			return nil, errors.Errorf(nyiTypeFail, op, inputs[i])
		}
		if sparse, ok := t.(*tensor.CS); ok {
			t = sparse.Dense()
		}
		for _, axis := range axes {
			if t, err = tensor.Repeat(t, axis, shape[axis]); err != nil {
				return nil, errors.Wrapf(err, "Cannot perform %v", op)
			}
		}
		inputs[i] = t
	}
	return newEBOByType(op.ot, TypeOf(inputs[0]), TypeOf(inputs[1])).UsePreallocDo(prealloc, inputs...)
}

func (op broadcastOp) ownsResult()           {}
func (op broadcastOp) ReturnsPtr() bool      { return false }
func (op broadcastOp) CallsExtern() bool     { return false }
func (op broadcastOp) OverwritesInput() int  { return -1 }
func (op broadcastOp) WriteHash(h hash.Hash) { fmt.Fprintf(h, "%v,%v,%v", op, op.shapeA, op.shapeB) }
func (op broadcastOp) Hashcode() uint32      { return simpleHash(op) }
func (op broadcastOp) String() string {
	on := op.pattern.on()
	return fmt.Sprintf("Broadcast{%v, left=%v, right=%v}", op.ot, on[0], on[1])
}

func (op broadcastOp) DiffWRT(inputs int) []bool { return []bool{true, true} }

func (op broadcastOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	a, b := inputs[0], inputs[1]
	on := op.pattern.on()
	if s := grad.Shape(); !grad.IsScalar() && s.Dims() != output.Shape().Dims() && s.Eq(output.Shape()) {
		var err error
		if grad, err = Reshape(grad, output.Shape().Clone()); err != nil {
			return nil, errors.Wrap(err, operationError)
		}
	}
	// with returns grad op n, which has the same axes to repeat as in op
	with := func(ot ʘBinaryOperatorType, pointwise func(a, b *Node) (*Node, error), grad, n *Node, axes []int) (*Node, error) {
		if grad.IsScalar() {
			_, n, err := Broadcast(output, n, rightPattern(axes))
			if err != nil {
				return nil, err
			}
			return pointwise(grad, n)
		}
		return ApplyOp(broadcastOp{ot: ot, pattern: rightPattern(axes), shapeA: output.Shape().Clone(), shapeB: n.Shape().Clone(), serial: op.serial}, grad, n)
	}
	needA := !output.isEager() || a.requiresGrad
	needB := !output.isEager() || b.requiresGrad
	var da, db *Node
	var err error
	switch op.ot {
	case addOpType:
		if needA {
			da = grad
		}
		if needB {
			db = grad
		}
	case subOpType:
		if needA {
			da = grad
		}
		if needB {
			db, err = Neg(grad)
		}
	case mulOpType:
		if needA {
			da, err = with(mulOpType, HadamardProd, grad, b, on[1])
		}
		if err == nil && needB {
			db, err = with(mulOpType, HadamardProd, grad, a, on[0])
		}
	case divOpType:
		if needA || needB {
			if da, err = with(divOpType, HadamardDiv, grad, b, on[1]); err != nil {
				break
			}
			// d(a/b)/db = -(a/b)/b
			if needB {
				if db, err = HadamardProd(da, output); err == nil {
					db, err = Neg(db)
				}
			}
			if !needA {
				da = nil
			}
		}
	}
	if err != nil {
		return nil, errors.Wrapf(err, autodiffFail, op)
	}
	retVal := Nodes{da, db}
	for i, n := range inputs {
		if retVal[i] == nil || len(on[i]) == 0 {
			continue
		}
		if retVal[i], err = Sum(retVal[i], on[i]...); err != nil {
			return nil, errors.Wrap(err, operationError)
		}
		if retVal[i], err = Reshape(retVal[i], n.Shape().Clone()); err != nil {
			return nil, errors.Wrap(err, operationError)
		}
	}
	for _, n := range retVal {
		if n != nil {
			n.setGroup(gradClust)
		}
	}
	return retVal, nil
}

func (op broadcastOp) DoDiff(ctx ExecutionContext, inputs Nodes, output *Node) error {
	if err := checkArity(op, len(inputs)); err != nil {
		return err
	}
	adv, bdv, zdv := getDV3(inputs[0], inputs[1], output)
	on := op.pattern.on()
	with := func(ot ʘBinaryOperatorType, grad, v Value, shape tensor.Shape, axes []int) (Value, error) {
		return broadcastOp{ot: ot, pattern: rightPattern(axes), shapeA: output.Shape(), shapeB: shape, serial: op.serial, maxProcs: op.maxProcs}.Do(grad, v)
	}
	da, db := zdv.d, zdv.d
	var err error
	switch op.ot {
	case mulOpType:
		if da, err = with(mulOpType, zdv.d, bdv.Value, op.shapeB, on[1]); err == nil {
			db, err = with(mulOpType, zdv.d, adv.Value, op.shapeA, on[0])
		}
	case divOpType:
		if da, err = with(divOpType, zdv.d, bdv.Value, op.shapeB, on[1]); err == nil {
			db, err = with(mulOpType, da, zdv.Value, output.Shape(), nil)
		}
	}
	if err != nil {
		return errors.Wrapf(err, autodiffFail, op)
	}
	if op.ot == subOpType || op.ot == divOpType {
		if db, err = tensor.Neg(db.(tensor.Tensor)); err != nil {
			return errors.Wrapf(err, autodiffFail, op)
		}
	}
	for i, d := range []Value{da, db} {
		dv := []*dualValue{adv, bdv}[i]
		if len(on[i]) > 0 {
			sum, err := tensor.Sum(d.(tensor.Tensor), on[i]...)
			if err != nil {
				return errors.Wrap(err, operationError)
			}
			if err = sum.Reshape(dv.Value.Shape().Clone()...); err != nil {
				return errors.Wrap(err, operationError)
			}
			d = sum
		} else if shape := dv.Value.Shape(); d.Shape().Dims() != shape.Dims() {
			if d, err = (reshapeOp{from: d.Shape(), to: shape.Clone()}).Do(d); err != nil {
				return errors.Wrapf(err, autodiffFail, op)
			}
		}
		if err := addDeriv(dv, d); err != nil {
			return err
		}
	}
	return nil
}

// rightPattern is the pattern that repeats the axes of the right operand.
func rightPattern(axes []int) (retVal BroadcastPattern) {
	for _, axis := range axes {
		retVal |= 1 << axis
	}
	return retVal
}

const (
	// The number of elements that are worth a goroutine. Reading and writing the memory takes most of the time for the simple operations,
	// which doesn't get faster with more processors before there is a lot of it.
	broadcastGrain    = 131072
	broadcastDivGrain = 32768

	// The number of elements for one call of a loop. It can't be interrupted, for example by the garbage collector.
	broadcastBlock = 65536
)

type binaryLoop[T float] func(op simd.BinaryOp, out []T, n int, a, b simd.Operand[T])

// broadcast sets out to a op b. The shapes have the same number of dimensions. Those with a size of 1 are repeated.
func broadcast[T float](loop binaryLoop[T], op simd.BinaryOp, p maxProcs, out, a, b []T, shapeA, shapeB tensor.Shape) {
	if len(out) == 0 {
		return
	}
	grain := broadcastGrain
	if op == simd.Div {
		grain = broadcastDivGrain
	}
	dims := broadcastDims(shapeA, shapeB)
	p.parallelFor(len(out), grain, func(from, to int) { broadcastRange(loop, op, out, a, b, dims, from, to) })
}

// broadcastDim is a dimension of the result of a broadcast. a and b are how far a step along it moves in the operands.
type broadcastDim struct{ n, a, b int }

// broadcastDims returns the dimensions with more than one element, from the last to the first one. Those that can be one are merged. There
// is at least one, and the steps of the first one can only be 0 and 1.
func broadcastDims(shapeA, shapeB tensor.Shape) []broadcastDim {
	dims := make([]broadcastDim, 0, len(shapeA)+1)
	sizeA, sizeB := 1, 1
	for i := len(shapeA) - 1; i >= 0; i-- {
		d := broadcastDim{n: maxInt(shapeA[i], shapeB[i])}
		if d.n == 1 {
			continue
		}
		if shapeA[i] > 1 {
			d.a = sizeA
		}
		if shapeB[i] > 1 {
			d.b = sizeB
		}
		sizeA, sizeB = sizeA*shapeA[i], sizeB*shapeB[i]
		if k := len(dims) - 1; k >= 0 && d.a == dims[k].n*dims[k].a && d.b == dims[k].n*dims[k].b {
			dims[k].n *= d.n
			continue
		}
		dims = append(dims, d)
	}
	if len(dims) == 0 {
		dims = append(dims, broadcastDim{n: 1})
	}
	return dims
}

// broadcastRange computes the elements [from, to) of out.
func broadcastRange[T float](loop binaryLoop[T], op simd.BinaryOp, out, a, b []T, dims []broadcastDim, from, to int) {
	// The first dimension is a row, and the next one is how the rows of a call follow each other.
	row, outer := dims[0], append(dims[1:len(dims):len(dims)], broadcastDim{n: 1})
	at, atA, atB := make([]int, len(outer)), 0, 0
	for i, rest := 0, from/row.n; i < len(outer); i++ {
		d := outer[i]
		at[i] = rest % d.n
		rest /= d.n
		atA, atB = atA+at[i]*d.a, atB+at[i]*d.b
	}
	for skip := from % row.n; from < to; {
		n := minInt(minInt(row.n-skip, to-from), broadcastBlock)
		rows := 1
		if n == row.n {
			rows = minInt(minInt(outer[0].n-at[0], (to-from)/n), broadcastBlock/n)
		}
		loop(op, out[from:from+rows*n], n,
			simd.Operand[T]{X: a[atA+skip*row.a:], Next: outer[0].a, Number: row.a == 0},
			simd.Operand[T]{X: b[atB+skip*row.b:], Next: outer[0].b, Number: row.b == 0})
		from += rows * n
		if skip += n; skip < row.n {
			continue
		}
		skip = 0
		for i, d := range outer {
			at[i] += rows
			atA, atB = atA+rows*d.a, atB+rows*d.b
			if at[i] < d.n {
				break
			}
			at[i], rows = 0, 1
			atA, atB = atA-d.n*d.a, atB-d.n*d.b
		}
	}
}
