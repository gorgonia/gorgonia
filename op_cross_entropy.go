package gorgonia

import (
	"fmt"
	"hash"
	"math"

	"github.com/chewxy/hm"
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// CrossEntropy returns the mean cross entropy between the softmax of logits, a matrix of shape (samples, classes), and
// targets, a vector of type Int with the class of each sample.
//
// With label smoothing, the target distribution is a mixture of the given class (1 - smoothing) and all classes evenly (smoothing).
func CrossEntropy(logits, targets *Node, smoothing float64) (*Node, error) {
	if smoothing < 0 || smoothing > 1 {
		return nil, errors.Errorf("Expected a label smoothing in [0, 1]. Got %v", smoothing)
	}
	return ApplyOp(crossEntropyOp{smoothing: smoothing}, logits, targets)
}

// CrossEntropyIgnore returns the mean cross entropy between the softmax of logits
// (shape [samples, classes]) and targets (shape [samples], dtype Int), ignoring
// samples whose target equals ignoreIndex. Ignored samples contribute 0 to both
// loss and gradient, and the mean is taken over the non-ignored samples (or 0 if
// all samples are ignored).
func CrossEntropyIgnore(logits, targets *Node, smoothing float64, ignoreIndex int) (*Node, error) {
	if smoothing < 0 || smoothing > 1 {
		return nil, errors.Errorf("Expected a label smoothing in [0, 1]. Got %v", smoothing)
	}
	return ApplyOp(crossEntropyOp{smoothing: smoothing, hasIgnore: true, ignoreIndex: ignoreIndex}, logits, targets)
}

type crossEntropyOp struct {
	smoothing   float64
	hasIgnore   bool
	ignoreIndex int
}

func (op crossEntropyOp) Arity() int { return 2 }

func (op crossEntropyOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(makeTensorType(2, a), makeTensorType(1, tensor.Int), a)
}

func (op crossEntropyOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	if s[0].Dims() != 2 || s[1].Dims() != 1 || s[0][0] != s[1][0] || s[0].TotalSize() == 0 {
		return nil, errors.Errorf("Expected logits of shape (samples, classes) and a class for each sample. Got shapes %v and %v", s[0], s[1])
	}
	return tensor.ScalarShape(), nil
}

// check returns the operands, after checking that the classes exist.
func (op crossEntropyOp) check(inputs []Value) (logits *tensor.Dense, targets []int, err error) {
	if _, err = op.InferShape(inputs[0].Shape(), inputs[1].Shape()); err != nil {
		return nil, nil, err
	}
	if logits, err = rowMajor(inputs[0]); err != nil {
		return nil, nil, err
	}
	t, err := rowMajor(inputs[1])
	if err != nil {
		return nil, nil, err
	}
	if t.Dtype() != tensor.Int {
		return nil, nil, errors.Errorf("Expected targets of type Int. Got %v", t.Dtype())
	}
	targets = t.Ints()
	for i, c := range targets {
		if op.hasIgnore && c == op.ignoreIndex {
			continue
		}
		if c < 0 || c >= logits.Shape()[1] {
			return nil, nil, errors.Errorf("The target of sample %d is class %d, but there are %d classes", i, c, logits.Shape()[1])
		}
	}
	return logits, targets, nil
}

func (op crossEntropyOp) Do(inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	logits, targets, err := op.check(inputs)
	if err != nil {
		return nil, err
	}
	switch logits.Dtype() {
	case tensor.Float32:
		return NewF32(float32(crossEntropy(op, logits.Float32s(), targets))), nil
	case tensor.Float64:
		return NewF64(crossEntropy(op, logits.Float64s(), targets)), nil
	}
	return nil, errors.Errorf(nyiFail, op, logits.Dtype())
}

func (op crossEntropyOp) ReturnsPtr() bool      { return false }
func (op crossEntropyOp) CallsExtern() bool     { return false }
func (op crossEntropyOp) OverwritesInput() int  { return -1 }
func (op crossEntropyOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op crossEntropyOp) Hashcode() uint32      { return simpleHash(op) }
func (op crossEntropyOp) String() string {
	if op.hasIgnore {
		return fmt.Sprintf("CrossEntropy{smoothing=%v, ignore=%d}", op.smoothing, op.ignoreIndex)
	}
	return fmt.Sprintf("CrossEntropy{smoothing=%v}", op.smoothing)
}
func (op crossEntropyOp) DiffWRT(inputs int) []bool { return []bool{true, false} }

func (op crossEntropyOp) SymDiff(inputs Nodes, output, grad *Node) (Nodes, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	d, err := ApplyOp(crossEntropyDiffOp{op}, inputs[0], inputs[1], grad)
	return Nodes{d, nil}, err
}

// crossEntropyDiffOp computes the gradient of the logits from the logits, the targets and the gradient of the loss.
type crossEntropyDiffOp struct{ of crossEntropyOp }

func (op crossEntropyDiffOp) Arity() int { return 3 }

func (op crossEntropyDiffOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(makeTensorType(2, a), makeTensorType(1, tensor.Int), a, makeTensorType(2, a))
}

func (op crossEntropyDiffOp) InferShape(inputs ...DimSizer) (tensor.Shape, error) {
	s, err := shapesOf(op, inputs)
	if err != nil {
		return nil, err
	}
	return s[0].Clone(), nil
}

func (op crossEntropyDiffOp) Do(inputs ...Value) (Value, error) {
	if err := checkArity(op, len(inputs)); err != nil {
		return nil, err
	}
	logits, targets, err := op.of.check(inputs)
	if err != nil {
		return nil, err
	}
	out := tensor.New(tensor.Of(logits.Dtype()), tensor.WithShape(logits.Shape().Clone()...))
	switch grad := inputs[2].Data().(type) {
	case float32:
		crossEntropyDiff(op.of, out.Float32s(), logits.Float32s(), targets, float64(grad))
	case float64:
		crossEntropyDiff(op.of, out.Float64s(), logits.Float64s(), targets, grad)
	default:
		return nil, errors.Errorf("Expected the gradient of the loss to be a scalar. Got %T", grad)
	}
	return out, nil
}

func (op crossEntropyDiffOp) ReturnsPtr() bool      { return false }
func (op crossEntropyDiffOp) CallsExtern() bool     { return false }
func (op crossEntropyDiffOp) OverwritesInput() int  { return -1 }
func (op crossEntropyDiffOp) WriteHash(h hash.Hash) { fmt.Fprint(h, op.String()) }
func (op crossEntropyDiffOp) Hashcode() uint32      { return simpleHash(op) }
func (op crossEntropyDiffOp) String() string        { return fmt.Sprintf("%vDiff", op.of) }

// maxAndLogSum returns the largest element, and log Σexp(x - max).
func maxAndLogSum[T float](row []T) (max, logSum float64) {
	max = math.Inf(-1)
	for _, v := range row {
		max = math.Max(max, float64(v))
	}
	var sum float64
	for _, v := range row {
		sum += math.Exp(float64(v) - max)
	}
	return max, math.Log(sum)
}

func crossEntropy[T float](op crossEntropyOp, logits []T, targets []int) (loss float64) {
	c := len(logits) / len(targets)
	active := 0
	for i, target := range targets {
		if op.hasIgnore && target == op.ignoreIndex {
			continue
		}
		active++
		row := chunk(logits, i, c)
		max, logSum := maxAndLogSum(row)
		loss -= (1 - op.smoothing) * (float64(row[target]) - max - logSum)
		if op.smoothing > 0 {
			var sum float64
			for _, v := range row {
				sum += float64(v) - max - logSum
			}
			loss -= op.smoothing * sum / float64(c)
		}
	}
	if active == 0 {
		return 0
	}
	return loss / float64(active)
}

func crossEntropyDiff[T float](op crossEntropyOp, out, logits []T, targets []int, grad float64) {
	n := len(targets)
	c := len(logits) / n
	active := 0
	for _, target := range targets {
		if !op.hasIgnore || target != op.ignoreIndex {
			active++
		}
	}
	if active == 0 {
		clear(out)
		return
	}
	scale := grad / float64(active)
	for i, target := range targets {
		dst := chunk(out, i, c)
		if op.hasIgnore && target == op.ignoreIndex {
			clear(dst)
			continue
		}
		row := chunk(logits, i, c)
		max, logSum := maxAndLogSum(row)
		for j, v := range row {
			p := math.Exp(float64(v) - max - logSum)
			if j == target {
				p -= 1 - op.smoothing
			}
			dst[j] = T(scale * (p - op.smoothing/float64(c)))
		}
	}
}
