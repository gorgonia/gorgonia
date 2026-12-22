package gorgonia

import (
	"sort"

	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

var _ VM = &EagerMachine{}

// EagerMachine is a define-by-run VM, in the style of PyTorch.
//
// Operations applied to nodes that belong to the machine's graph are executed immediately, so the result of any
// operation can be inspected with .Value() right away, and ordinary Go control flow (if, for, recursion) can depend on it.
//
//	m := NewEagerMachine()
//	g := m.Graph()
//	w := NewMatrix(g, Float64, WithShape(2, 2), WithInit(GlorotN(1)), RequiresGrad())
//	for _, batch := range batches {
//		x := NodeFromAny(g, batch)
//		loss := Must(Sum(Must(Mul(x, w)))) // already computed
//		m.Backward(loss)                   // w.Grad() is now populated
//		solver.Step([]ValueGrad{w})        // updates w, and zeroes its gradient
//	}
//
// Differences from the other VMs:
//   - The graph doesn't retain nodes. The history of a computation is only kept alive by its results, and is garbage
//     collected along with them. As a corollary, methods that enumerate the nodes of a graph (AllNodes, ByName, ToDot...) find nothing.
//   - Every application of an operation creates a new node. Two nodes with the same name are still two different nodes.
//   - Only nodes created with RequiresGrad() (and whatever was computed from them) are differentiated.
//   - The numerical stabilization rewrites (see UseStabilization) are not applied, because they would replace nodes that
//     have already been computed, and which the user may still be holding. Use Log1p, Expm1, Softplus etc. explicitly.
//   - Execution is on the CPU only.
//
// Backward and Grad use the values that the nodes hold at the time they are called. Do not modify a value (e.g. with a Solver or Let)
// between computing a result and differentiating it.
//
// An EagerMachine, and the nodes of its graph, must not be used by multiple goroutines at the same time.
type EagerMachine struct {
	g      *ExprGraph
	engine tensor.Engine

	noGrad   bool // when true, operations are executed but not recorded
	evalMode bool
	watchNaN bool
	watchInf bool
}

// NewEagerMachine creates a VM that executes operations as they are applied. Nodes have to be created in the graph returned by Graph().
//
// The supported options are EvalMode, WithNaNWatch, WithInfWatch and WithEngine.
func NewEagerMachine(opts ...VMOpt) *EagerMachine {
	m := &EagerMachine{g: NewGraph()}
	m.g.eager = m
	for _, opt := range opts {
		opt(m)
	}
	return m
}

// RequiresGrad is a node construction option that marks an input node as something to compute the gradient of.
// It only has an effect on nodes in the graph of an *EagerMachine.
func RequiresGrad() NodeConsOpt {
	return func(n *Node) { n.requiresGrad = true }
}

// Graph returns the graph in which nodes have to be created in order to be executed by this machine.
func (m *EagerMachine) Graph() *ExprGraph { return m.g }

// RunAll is a no-op: by the time it can be called, everything has already been executed. It exists to satisfy the VM interface.
func (m *EagerMachine) RunAll() error { return nil }

// Reset is a no-op: there is no program to rewind. It exists to satisfy the VM interface.
func (m *EagerMachine) Reset() {}

// Close is a no-op: the machine holds no external resources. It exists to satisfy the VM interface.
func (m *EagerMachine) Close() error { return nil }

// SetEvalMode switches evaluation mode on or off. In evaluation mode, operations that behave differently
// during training (e.g. Dropout) are executed in their non-training form.
//
// It has no bearing on whether operations are recorded for differentiation. Use NoGrad for that.
//
// Note that BatchNorm() creates its running statistics anew every time it is called. To carry them from training over to evaluation, keep the
// *BatchNormOp that it returned, and use ApplyOp with it. Call its SetTraining(true) method to go back to training.
func (m *EagerMachine) SetEvalMode(eval bool) { m.evalMode = eval }

// NoGrad runs fn without recording the operations executed in it. The results can't be differentiated, and
// intermediate values can be garbage collected immediately. It returns the error that fn returned.
func (m *EagerMachine) NoGrad(fn func() error) error {
	defer func(saved bool) { m.noGrad = saved }(m.noGrad)
	m.noGrad = true
	return fn()
}

// Backward computes the gradient of a scalar with regards to every input created with RequiresGrad() that it was computed from.
//
// The gradients are available with the .Grad() method of those inputs, and they accumulate: calling Backward again without clearing them
// adds to what is already there. Solvers clear the gradients they've used; otherwise, use ZeroGrad.
func (m *EagerMachine) Backward(loss *Node) error {
	return m.NoGrad(func() error {
		grads, err := m.backprop(loss, nil)
		if err != nil {
			return err
		}
		for n, grad := range grads {
			if !n.isArg() {
				continue
			}
			if err = accumulateGrad(n, grad.Value()); err != nil {
				return errors.Wrapf(err, "Failed to accumulate the gradient of %v", n)
			}
		}
		return nil
	})
}

// Grad returns the gradients of a scalar with regards to the given nodes, without touching what their .Grad() methods return.
//
// Unless called within NoGrad, computing the gradients is itself recorded, so they can be used in further
// computation and be differentiated again.
func (m *EagerMachine) Grad(cost *Node, wrt ...*Node) (Nodes, error) {
	grads, err := m.backprop(cost, wrt)
	if err != nil {
		return nil, err
	}

	retVal := make(Nodes, len(wrt))
	for i, n := range wrt {
		grad, ok := grads[n]
		if !ok {
			return nil, errors.Errorf("%v was not computed from %v (or is not marked with RequiresGrad)", cost, n)
		}
		retVal[i] = grad
	}
	return retVal, nil
}

// ZeroGrad zeroes the accumulated gradients of the given nodes.
func (m *EagerMachine) ZeroGrad(nodes ...*Node) {
	for _, n := range nodes {
		if dv, ok := n.boundTo.(*dualValue); ok && dv.d != nil {
			dv.d = ZeroValue(dv.d)
		}
	}
}

// exec executes the op of a freshly created node, and records how it was made if it's going to be needed for differentiation.
func (m *EagerMachine) exec(n *Node) error {
	inputs := make([]Value, len(n.children))
	for i, child := range n.children {
		if inputs[i] = child.Value(); inputs[i] == nil {
			return errors.Errorf("Cannot execute %v: input %d (%v) has no value", n.op, i, child)
		}
		if m.engine != nil {
			setEngine(inputs[i], m.engine)
		}
	}

	if op, ok := n.op.(readOp); ok {
		*op.into = inputs[0]
		return nil
	}

	// Ops are created in training mode. They're deliberately not told so again, because that makes BatchNormOp clear its state.
	if op, ok := n.op.(TrainModeOp); ok && m.evalMode {
		if err := op.SetTraining(false); err != nil {
			return errors.Wrapf(err, "Failed to set %v to evaluation mode", n.op)
		}
	}

	v, err := n.op.Do(inputs...)
	if err != nil {
		return errors.Wrapf(err, execFail, n.op, n)
	}
	if v == nil {
		return errors.Errorf("Executing %v yielded no value", n.op)
	}
	if m.engine != nil {
		setEngine(v, m.engine)
	}
	if m.watchNaN && hasNaN(v, CPU) {
		return errors.Errorf("NaN found in the result of %v", n)
	}
	if m.watchInf && hasInf(v, CPU) {
		return errors.Errorf("Inf found in the result of %v", n)
	}
	n.boundTo = v

	n.requiresGrad = !m.noGrad && n.dependsOnGrad()
	if !n.requiresGrad {
		n.children = nil // nothing will ever walk through this node, so let go of the history
	}
	return nil
}

// backprop differentiates output, by walking backwards through the operations that led to it.
// The gradients of the inputs and of the nodes in wrt are returned.
func (m *EagerMachine) backprop(output *Node, wrt Nodes) (map[*Node]*Node, error) {
	if output.g != m.g {
		return nil, errors.Errorf("%v does not belong to the graph of this machine", output)
	}
	if !output.IsScalar() {
		return nil, errors.Errorf("Expected a scalar to differentiate. Got %v with shape %v instead", output, output.Shape())
	}
	if !output.requiresGrad {
		return nil, errors.Errorf("Nothing to differentiate: %v was not computed from any node marked with RequiresGrad, or was computed within NoGrad", output)
	}

	var seed *Node
	switch dt := output.Dtype(); dt {
	case Float64:
		seed = onef64
	case Float32:
		seed = onef32
	default:
		return nil, errors.Errorf("Cannot differentiate %v: unsupported dtype %v", output, dt)
	}

	keep := wrt.mapSet()
	grads := map[*Node]*Node{output: m.g.AddNode(seed)}
	for _, n := range recordedHistory(output) {
		grad, ok := grads[n]
		if !ok || n.isArg() {
			continue
		}

		op, ok := n.op.(SDOp)
		if !ok {
			return nil, errors.Errorf("%v is not differentiable", n.op)
		}
		childGrads, err := op.SymDiff(n.children, n, grad)
		if err != nil {
			return nil, errors.Wrapf(err, autodiffFail, n.op)
		}

		diffs := n.diffWRT()
		for i, child := range n.children {
			if !child.requiresGrad || i >= len(diffs) || !diffs[i] {
				continue
			}
			if i >= len(childGrads) || childGrads[i] == nil {
				return nil, errors.Errorf("%v yielded no gradient for its input %d", n.op, i)
			}
			if sum, ok := grads[child]; ok {
				if grads[child], err = Add(sum, childGrads[i]); err != nil {
					return nil, errors.Wrapf(err, "Failed to sum the gradients of %v", child)
				}
				continue
			}
			grads[child] = childGrads[i]
		}

		if !keep.Contains(n) {
			delete(grads, n) // allows the memory to be reclaimed while still going through the rest
		}
	}
	return grads, nil
}

// recordedHistory returns the nodes that require gradients which n was computed from (including n), latest first.
func recordedHistory(n *Node) Nodes {
	seen := map[*Node]struct{}{n: {}}
	history := Nodes{n}
	for i := 0; i < len(history); i++ {
		for _, child := range history[i].children {
			if _, ok := seen[child]; ok || !child.requiresGrad {
				continue
			}
			seen[child] = struct{}{}
			history = append(history, child)
		}
	}

	// IDs are handed out sequentially, and a node can only be created after its children have been.
	sort.Slice(history, func(i, j int) bool { return history[i].id > history[j].id })
	return history
}

// accumulateGrad adds grad to the gradient that is bound to n. It never holds on to grad itself, as it may be shared.
func accumulateGrad(n *Node, grad Value) (err error) {
	dv, ok := n.boundTo.(*dualValue)
	if !ok {
		dv = &dualValue{Value: n.boundTo}
		n.boundTo = dv
	}

	if dv.d == nil {
		if grad, err = CloneValue(grad); err != nil {
			return errors.Wrap(err, cloneFail)
		}
		return dv.SetDeriv(grad)
	}

	add := newEBOByType(addOpType, TypeOf(dv.d), TypeOf(grad))
	sum, err := add.UnsafeDo(dv.d, grad)
	if err != nil {
		return errors.Wrapf(err, unsafeDoFail, add)
	}
	return dv.SetDeriv(sum)
}

// addEagerNode makes n part of the graph of an *EagerMachine, without the graph holding a reference to it.
//
// Unlike in other graphs, equal nodes are not merged: the values of the inputs may have changed
// since the last time the same expression was seen.
func (g *ExprGraph) addEagerNode(n *Node) *Node {
	if n.g == g && n.id >= 0 {
		return n
	}
	if n.isConstant() {
		// constants may be shared between graphs
		n = n.clone()
		n.g = g
	}
	n.id = int64(g.counter)
	g.counter++
	return n
}

// mustExecEager executes nodes that are created by functions which have no way of returning an error.
func mustExecEager(n *Node) {
	if !n.isEager() {
		return
	}
	if err := n.g.eager.exec(n); err != nil {
		panic(err)
	}
}

func (n *Node) isEager() bool { return n.g != nil && n.g.eager != nil }

// dependsOnGrad returns true if gradients should flow through n to any of its children.
func (n *Node) dependsOnGrad() bool {
	var any bool
	for _, child := range n.children {
		any = any || child.requiresGrad
	}
	if !any {
		return false
	}
	if _, ok := n.op.(SDOp); !ok {
		return true // it can't be differentiated, but backprop should say so instead of silently leaving gradients out
	}

	for i, d := range n.diffWRT() {
		if d && i < len(n.children) && n.children[i].requiresGrad {
			return true
		}
	}
	return false
}
