package gorgonia

import (
	"fmt"
	"hash"
	"math"
	"sort"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

type sparsemaxOp struct {
	axis int
}

func newSparsemaxOp(axes ...int) *sparsemaxOp {
	axis := -1
	if len(axes) > 0 {
		axis = axes[0]
	}

	sparsemaxop := &sparsemaxOp{
		axis: axis,
	}

	return sparsemaxop
}

// Sparsemax -  implements the sparsemax operation described here: http://proceedings.mlr.press/v48/martins16.pdf
func Sparsemax(x *Node, axes ...int) (*Node, error) {
	op := newSparsemaxOp(axes...)

	return ApplyOp(op, x)
}

func (op *sparsemaxOp) Arity() int {
	return 1
}

func (op *sparsemaxOp) ReturnsPtr() bool { return false }

func (op *sparsemaxOp) CallsExtern() bool { return false }

func (op *sparsemaxOp) WriteHash(h hash.Hash) {
	fmt.Fprint(h, op.String())
}

func (op *sparsemaxOp) Hashcode() uint32 { return simpleHash(op) }

func (op *sparsemaxOp) String() string {
	return fmt.Sprintf("Sparsemax{axis=%d}()", op.axis)
}

func (op *sparsemaxOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s := inputs[0].(tensor.Shape)
	if err := op.checkAxis(s); err != nil {
		return nil, err
	}
	return s.Clone(), nil
}

func (op *sparsemaxOp) checkAxis(s tensor.Shape) error {
	if op.axis < -1 || op.axis >= s.Dims() || s.Dims() == 0 {
		return errors.Errorf("Sparsemax: axis %d is out of range for shape %v", op.axis, s)
	}
	return nil
}

func (op *sparsemaxOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a)
}

func (op *sparsemaxOp) OverwritesInput() int { return -1 }

func (op *sparsemaxOp) checkInput(inputs ...Value) (tensor.Tensor, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}

	var in tensor.Tensor
	var ok bool

	if in, ok = inputs[0].(tensor.Tensor); !ok {
		return nil, errors.Errorf("Expected input to be a tensor, got %T", inputs[0])
	}

	return in, nil
}

func (op *sparsemaxOp) Do(inputs ...Value) (Value, error) {
	inputTensor, err := op.checkInput(inputs...)
	if err != nil {
		return nil, fmt.Errorf("Can't check Sparsemax input: %w", err)
	}

	if err := op.checkAxis(inputTensor.Shape()); err != nil {
		return nil, err
	}
	dims, engine := inputTensor.Dims(), inputTensor.Engine()

	// The loops are for the last axis, so another one swaps places with it
	var swapped []int
	if op.axis != -1 && op.axis != dims-1 {
		swapped = make([]int, dims)
		for i := range swapped {
			swapped[i] = i
		}
		swapped[op.axis], swapped[dims-1] = dims-1, op.axis

		inputTensor, err = tensor.Transpose(inputTensor, swapped...)
		if err != nil {
			return nil, fmt.Errorf("error tranposing the input tensor: %w", err)
		}
	}

	if inputTensor, err = rowMajor(inputTensor); err != nil {
		return nil, err
	}
	var output interface{}

	switch inputTensor.Dtype() {
	case tensor.Float64:
		output, err = op.float64sparseMax(inputTensor)
		if err != nil {
			return nil, err
		}
	case tensor.Float32:
		output, err = op.float32sparseMax(inputTensor)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("invalid input type for Sparsemax, expected float64 or float32, got: %v", inputTensor.Dtype())
	}

	retVal := tensor.New(tensor.Of(inputTensor.Dtype()), tensor.WithShape(inputTensor.Shape().Clone()...), tensor.WithEngine(engine), tensor.WithBacking(output))
	if swapped != nil {
		return tensor.Transpose(retVal, swapped...)
	}
	return retVal, nil
}

// FIXME: go2 generics
func (op *sparsemaxOp) float32sparseMax(inputTensor tensor.Tensor) (interface{}, error) {
	inputData := inputTensor.Data().([]float32)
	dims := inputTensor.Dims()
	it := 0

	to := inputTensor.Shape()[dims-1]
	from := tensor.Shape(inputTensor.Shape()[0 : dims-1]).TotalSize()
	if from == 0 {
		from = 1
	}

	maxValues := make([]float32, from)

	for i := 0; i < from; i++ {
		maxValue := float32(-math.MaxFloat32)

		for j := 0; j < to; j++ {
			if inputData[it] > maxValue {
				maxValue = inputData[it]
			}

			it++
		}

		maxValues[i] = maxValue
	}

	// this is math trick for numerical stability
	stableInput := make([]float32, len(inputData))
	it = 0

	for i := 0; i < from; i++ {
		for j := 0; j < to; j++ {
			stableInput[it] = inputData[it] - maxValues[i]
			it++
		}
	}

	sortedData := make([]float32, len(inputData))
	copy(sortedData, stableInput)

	it = 0
	for i := 0; i < from; i++ {
		start := it
		it += to

		sort.Slice(sortedData[start:it], func(i, j int) bool {
			return sortedData[start:it][i] > sortedData[start:it][j]
		})
	}

	thresholds := make([]float32, from)
	it = 0

	for i := 0; i < from; i++ {
		cumSum := float32(0.0)
		prevCum := float32(0.0)
		maxIndex := 0

		for j := 0; j < to; j++ {
			k := 1 + float32(j+1)*sortedData[it]

			prevCum += sortedData[it]

			if k > prevCum {
				maxIndex = j + 1

				cumSum += sortedData[it]
			}

			it++
		}

		thresholds[i] = (cumSum - 1) / float32(maxIndex)
	}

	output := make([]float32, len(stableInput))
	it = 0

	for i := 0; i < from; i++ {
		for j := 0; j < to; j++ {
			vF := stableInput[it]

			if vF-thresholds[i] > 0 {
				output[it] = vF - thresholds[i]
			}

			it++
		}
	}

	return output, nil
}

func (op *sparsemaxOp) float64sparseMax(inputTensor tensor.Tensor) (interface{}, error) {
	inputData := inputTensor.Data().([]float64)
	dims := inputTensor.Dims()
	it := 0

	to := inputTensor.Shape()[dims-1]
	from := tensor.Shape(inputTensor.Shape()[0 : dims-1]).TotalSize()
	if from == 0 {
		from = 1
	}

	maxValues := make([]float64, from)

	for i := 0; i < from; i++ {
		maxValue := -math.MaxFloat64

		for j := 0; j < to; j++ {
			if inputData[it] > maxValue {
				maxValue = inputData[it]
			}

			it++
		}

		maxValues[i] = maxValue
	}

	// this is math trick for numerical stability
	stableInput := make([]float64, len(inputData))
	it = 0

	for i := 0; i < from; i++ {
		for j := 0; j < to; j++ {
			stableInput[it] = inputData[it] - maxValues[i]
			it++
		}
	}

	sortedData := make([]float64, len(inputData))
	copy(sortedData, stableInput)

	it = 0
	for i := 0; i < from; i++ {
		start := it
		it += to

		sort.Slice(sortedData[start:it], func(i, j int) bool {
			return sortedData[start:it][i] > sortedData[start:it][j]
		})
	}

	thresholds := make([]float64, from)
	it = 0

	for i := 0; i < from; i++ {
		cumSum := 0.0
		prevCum := 0.0
		maxIndex := 0

		for j := 0; j < to; j++ {
			k := 1 + float64(j+1)*sortedData[it]

			prevCum += sortedData[it]

			if k > prevCum {
				maxIndex = j + 1

				cumSum += sortedData[it]
			}

			it++
		}

		thresholds[i] = (cumSum - 1) / float64(maxIndex)
	}

	output := make([]float64, len(stableInput))
	it = 0

	for i := 0; i < from; i++ {
		for j := 0; j < to; j++ {
			vF := stableInput[it]

			if vF-thresholds[i] > 0 {
				output[it] = vF - thresholds[i]
			}

			it++
		}
	}

	return output, nil
}

// DoDiff calculates the diff and sets its value to the output node. Implementation for ADOp interface.
func (op *sparsemaxOp) DoDiff(ctx ExecutionContext, inputs Nodes, output *Node) error {
	if err := checkArity(op, len(inputs)); err != nil {
		return err
	}
	xdv, ydv := getDV(inputs[0], output)
	return addDerivOf(xdv, &sparsemaxDiffOp{axis: op.axis}, ydv.Value, ydv.d)
}

// SymDiff applies the diff op. Implementation for SDOp interface.
func (op *sparsemaxOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	err := checkArity(op, len(inputs))
	if err != nil {
		return nil, err
	}

	t := output

	diffOp := &sparsemaxDiffOp{axis: op.axis}
	nodes := make(Nodes, 1)

	nodes[0], err = ApplyOp(diffOp, t, grad)

	return nodes, err
}

// DiffWRT is an implementation for the SDOp interface
func (op *sparsemaxOp) DiffWRT(inputs int) []bool {
	if inputs != 1 {
		panic(fmt.Sprintf("sparsemax operator only supports one input, got %d instead", inputs))
	}

	return []bool{true}
}

type sparsemaxDiffOp struct {
	axis int
}

func (op *sparsemaxDiffOp) Arity() int {
	return 2
}

func (op *sparsemaxDiffOp) ReturnsPtr() bool { return false }

func (op *sparsemaxDiffOp) CallsExtern() bool { return false }

func (op *sparsemaxDiffOp) WriteHash(h hash.Hash) {
	fmt.Fprint(h, op.String())
}

func (op *sparsemaxDiffOp) Hashcode() uint32 { return simpleHash(op) }

func (op *sparsemaxDiffOp) String() string {
	return fmt.Sprintf("SparsemaxDiff{axis=%d}()", op.axis)
}

func (op *sparsemaxDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s := inputs[0].(tensor.Shape).Clone()

	return s, nil
}

func (op *sparsemaxDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}

func (op *sparsemaxDiffOp) OverwritesInput() int { return -1 }

func (op *sparsemaxDiffOp) checkInput(inputs ...Value) (*tensor.Dense, *tensor.Dense, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, nil, err
	}

	var (
		in *tensor.Dense

		gradient *tensor.Dense
		ok       bool
	)

	switch t := inputs[0].(type) {
	case *dualValue:
		if in, ok = t.Value.(*tensor.Dense); !ok {
			return nil, nil, errors.Errorf("input should be a tensor.Tensor, got %T", inputs[0])
		}
	case *tensor.Dense:
		in = t
	default:
		return nil, nil, errors.Errorf("input type is not supported, got %T", inputs[0])
	}

	switch t := inputs[1].(type) {
	case *dualValue:
		if gradient, ok = t.Value.(*tensor.Dense); !ok {
			return nil, nil, errors.Errorf("gradient should be a tensor, got %T", inputs[1])
		}
	case *tensor.Dense:
		gradient = t
	default:
		return nil, nil, errors.Errorf("gradient type is not supported, got %T", inputs[1])
	}

	return in, gradient, nil
}

// Do returns the derivative of the input. The first input is the result of Sparsemax. Where that is 0 the derivative is 0 too, and the mean of
// the others is subtracted from them.
func (op *sparsemaxDiffOp) Do(inputs ...Value) (Value, error) {
	y, grad, err := op.checkInput(inputs...)
	if err != nil {
		return nil, fmt.Errorf("Can't check SparsemaxDiff input: %w", err)
	}

	shape := y.Shape()
	if !shape.Eq(grad.Shape()) || y.Dtype() != grad.Dtype() {
		return nil, errors.Errorf("SparsemaxDiff: the result and its gradient have to be alike. Got %v of %v and %v of %v", y.Shape(), y.Dtype(), grad.Shape(), grad.Dtype())
	}
	axis := op.axis
	if axis == -1 {
		axis = len(shape) - 1
	}
	if axis < 0 || axis >= len(shape) {
		return nil, errors.Errorf("SparsemaxDiff: axis %d is out of range for shape %v", op.axis, shape)
	}
	if y, err = rowMajor(y); err != nil {
		return nil, err
	}
	if grad, err = rowMajor(grad); err != nil {
		return nil, err
	}

	retVal := tensor.New(tensor.Of(y.Dtype()), tensor.WithShape(shape.Clone()...), tensor.WithEngine(y.Engine()))
	stride := tensor.Shape(shape[axis+1:]).TotalSize()
	switch y.Dtype() {
	case Float64:
		sparsemaxBackward(retVal.Float64s(), y.Float64s(), grad.Float64s(), shape[axis], stride)
	case Float32:
		sparsemaxBackward(retVal.Float32s(), y.Float32s(), grad.Float32s(), shape[axis], stride)
	default:
		return nil, errors.Errorf(nyiTypeFail, "SparsemaxDiff", y.Dtype())
	}
	return retVal, nil
}

// sparsemaxBackward does the work of sparsemaxDiffOp, for groups of n elements that are stride apart.
func sparsemaxBackward[T float](out, y, grad []T, n, stride int) {
	for i := range y {
		if i/stride%n != 0 {
			continue // not the first of its group
		}
		var sum, count T
		for j := i; j < i+n*stride; j += stride {
			if y[j] != 0 {
				sum += grad[j]
				count++
			}
		}
		for j := i; j < i+n*stride; j += stride {
			if y[j] != 0 {
				out[j] = grad[j] - sum/count
			}
		}
	}
}

// ensure it complies with the Op interface
var (
	_ Op = &sparsemaxDiffOp{}

	_ Op   = &sparsemaxOp{}
	_ SDOp = &sparsemaxOp{}
	_ ADOp = &sparsemaxOp{}
)
