package gorgonia

import (
	"math/bits"
	"sort"
	"unsafe"

	"github.com/chewxy/hm"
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
//   - Execution is on the CPU, unless the machine was created with NewMetalMachine.
//
// Backward and Grad use the values that the nodes hold at the time they are called. Do not modify a value (e.g. with a Solver or Let)
// between computing a result and differentiating it.
//
// An EagerMachine, and the nodes of its graph, must not be used by multiple goroutines at the same time.
type EagerMachine struct {
	g      *ExprGraph
	engine tensor.Engine
	device eagerDevice // nil for the CPU

	noGrad    bool // when true, operations are executed but not recorded
	evalMode  bool
	serialOps bool
	maxProcs  int
	watchNaN  bool
	watchInf  bool

	types map[eagerTypeKey]hm.Type // cache of inferred types

	// Backward's intermediate results are never seen by the user, so their memory is reused by the next call to Backward.
	inBackward bool
	free       map[eagerBufKey][]Value // available for reuse in Backward
	used       []Value                 // handed out during the current call to Backward

	// Released NoGrad buffers are pooled by power-of-2 capacity bucket so
	// varying input shapes (e.g. different image aspect ratios) share the
	// same bounded scratch memory instead of accumulating per-shape pools.
	// Full original capacities travel on each *Node (n.origBuf) so unreleased
	// intermediates are collected immediately with their nodes instead of being
	// pinned by machine-level maps.
	// owned tracks backing pointers allocated by this machine during the
	// active NoGrad scope so Release never recycles caller-owned inputs or
	// weights, and aliasCount tracks shared view pointers so Release never
	// recycles a slice still referenced by a sibling view node.
	freeF32     map[int][][]float32
	freeF64     map[int][][]float64
	owned       map[uintptr]struct{}
	aliasCount  map[uintptr]int
	hasReleased bool
}

// NewEagerMachine creates a VM that executes operations as they are applied. Nodes have to be created in the graph returned by Graph().
//
// The supported options are EvalMode, WithSerialOps, WithMaxProcs, WithNaNWatch, WithInfWatch and WithEngine.
func NewEagerMachine(opts ...VMOpt) *EagerMachine {
	m := &EagerMachine{g: NewGraph(), types: make(map[eagerTypeKey]hm.Type)}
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

// Reset releases the memory that the machine holds on to in order to speed up the next call to Backward or NoGrad. Calling it is never required.
func (m *EagerMachine) Reset() {
	m.free = nil
	m.freeF32 = nil
	m.freeF64 = nil
	m.owned = nil
	m.aliasCount = nil
	m.hasReleased = false
	if m.device != nil {
		m.device.reset()
	}
}

// Close releases pooled memory and any device resources held by the machine.
func (m *EagerMachine) Close() error {
	m.free = nil
	m.freeF32 = nil
	m.freeF64 = nil
	m.owned = nil
	m.aliasCount = nil
	m.hasReleased = false
	if m.device != nil {
		return m.device.close()
	}
	return nil
}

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
	defer func(saved bool) {
		m.noGrad = saved
		if !saved && !m.inBackward {
			// Clear per-scope tracking maps on outermost NoGrad exit so
			// owned and aliasCount do not grow across repeated inference calls.
			m.owned = nil
			m.aliasCount = nil
		}
	}(m.noGrad)
	m.noGrad = true
	return fn()
}

// Backward computes the gradient of a scalar with regards to every input created with RequiresGrad() that it was computed from.
//
// The gradients are available with the .Grad() method of those inputs, and they accumulate: calling Backward again without clearing them
// adds to what is already there. Solvers clear the gradients they've used; otherwise, use ZeroGrad.
func (m *EagerMachine) Backward(loss *Node) error {
	m.inBackward = true
	defer m.recycle()

	return m.NoGrad(func() error {
		grads, err := m.backprop(loss, nil)
		if err != nil {
			return err
		}
		synced := false
		acc, hasGPUAcc := m.device.(gradAccumulator)
		for n, grad := range grads {
			if !n.isArg() {
				continue
			}
			gv := grad.value()
			if hasGPUAcc {
				dv, ok := n.boundTo.(*dualValue)
				var dst Value
				if ok {
					dst = dv.d
				}
				if newD, err := acc.accumulateGrad(dst, gv); err != nil {
					return errors.Wrapf(err, "Failed to accumulate the gradient of %v", n)
				} else if newD != nil {
					if !ok {
						dv = &dualValue{Value: n.boundTo}
						n.boundTo = dv
					}
					if err = dv.SetDeriv(newD); err != nil {
						return errors.Wrapf(err, "Failed to accumulate the gradient of %v", n)
					}
					continue
				}
			}
			if !synced {
				if err = m.Sync(); err != nil {
					return err
				}
				synced = true
			}
			if err = accumulateGrad(n, gv); err != nil {
				return errors.Wrapf(err, "Failed to accumulate the gradient of %v", n)
			}
		}
		if m.device != nil {
			return m.device.lastErr()
		}
		return nil
	})
}

// Grad returns the gradients of a scalar with regards to the given nodes, without touching what their .Grad() methods return.
//
// Unless called within NoGrad, computing the gradients is itself recorded, so they can be used in further
// computation and be differentiated again.
func (m *EagerMachine) Grad(cost *Node, wrt ...*Node) (Nodes, error) {
	if len(wrt) == 0 {
		return nil, errors.Errorf("Expected at least one node to differentiate %v with regards to", cost)
	}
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
	acc, hasGPUAcc := m.device.(gradAccumulator)
	for _, n := range nodes {
		if dv, ok := n.boundTo.(*dualValue); ok && dv.d != nil {
			if hasGPUAcc && acc.zeroGrad(dv.d) {
				continue
			}
			dv.d = ZeroValue(dv.d)
		}
	}
}

// apply creates a node that is the result of applying op to children, and executes it.
// It's the counterpart of what ApplyOp does for other graphs, without the parts that only matter if nodes are kept and compared.
func (m *EagerMachine) apply(op Op, children Nodes) (*Node, error) {
	if err := checkArity(op, len(children)); err != nil {
		return nil, err
	}
	t, err := m.inferType(op, children)
	if err != nil {
		return nil, errors.Wrapf(err, "Type inference error. Op: %v. Children: %#Y, OpType:%v", op, children, op.Type())
	}

	ds := children.dimSizers()
	s, err := op.InferShape(ds...)
	returnDimSizers(ds)
	if err != nil {
		return nil, errors.Wrapf(err, "Failed to infer shape. Op: %v", op)
	}

	n := borrowNode()
	n.dataOn = CPU
	n.id = -1
	n.t = t
	n.op = op
	n.g = m.g
	if n.IsScalar() {
		n.shape = scalarShape
	} else {
		n.shape = s.Clone()
	}
	// the node outlives this call as part of the history, so it must not share the caller's slice
	n.children = make(Nodes, len(children))
	for i, child := range children {
		n.children[i] = m.g.addEagerNode(child)
	}
	m.g.addEagerNode(n)
	incrNN()

	if err = m.exec(n); err != nil {
		return nil, err
	}
	return n, nil
}

// eagerTypeKey holds everything that the type of the result of an operation depends on.
type eagerTypeKey struct {
	op      interface{} // an Op if all of it matters. Otherwise a value that identifies the kind of Op, which makes use of a, b and c
	a, b, c int
	args    [3]hm.Type
}

type eagerOpKind byte

const (
	eagerSizeOp eagerOpKind = iota
	eagerReshapeOp
	eagerRepeatOp
	eagerSumOp
	eagerQLinearOp
	eagerQConv2dOp
	eagerQMHAOp
	eagerRMSNormOp
	eagerLayerNormOp
	eagerGELUOp
	eagerSiLUOp
	eagerReLUOp
	eagerAddReLUOp
	eagerDWConvBHWCOp
	eagerLinearOp
	eagerMHAOp
	eagerBroadcastOp
)

// inferType is a cached inferNodeType. The same few combinations of operations and types come up over and over again
// in a training loop, and inference is expensive compared to executing an operation on small values.
func (m *EagerMachine) inferType(op Op, children Nodes) (hm.Type, error) {
	var key eagerTypeKey
	if len(children) > len(key.args) {
		return inferNodeType(op, children...)
	}
	for i, child := range children {
		key.args[i] = child.t
	}

	// Only ops of which it is known what their type depends on can be cached. That excludes ops from outside of this package.
	switch o := op.(type) {
	case elemBinOp, elemUnaryOp, linAlgBinOp:
		key.op = op
	case sizeOp:
		key.op, key.a = eagerSizeOp, o.d
	case reshapeOp:
		key.op, key.a, key.b = eagerReshapeOp, o.from.Dims(), o.to.Dims()
	case *repeatOp:
		key.op, key.a = eagerRepeatOp, o.inputShape.Dims()
	case sumOp:
		var axes int // a bitmap
		for _, axis := range o.along {
			if axis < 0 || axis >= 32 {
				return inferNodeType(op, children...)
			}
			axes |= 1 << uint(axis)
		}
		key.op, key.a, key.b, key.c = eagerSumOp, o.d, len(o.along), axes
	case qLinearOp:
		key.op = eagerQLinearOp
	case qConv2dOp:
		key.op = eagerQConv2dOp
		if o.hasRes {
			key.a = 1
		}
	case qMHAOp:
		key.op, key.a = eagerQMHAOp, o.Arity()
	case rmsNormOp:
		key.op, key.a = eagerRMSNormOp, o.d
	case layerNormOp:
		key.op, key.a = eagerLayerNormOp, o.d
	case geluOp:
		key.op = eagerGELUOp
	case siluOp:
		key.op = eagerSiLUOp
	case reluOp:
		key.op = eagerReLUOp
	case addReluOp:
		key.op = eagerAddReLUOp
	case dwConv2dBHWCOp:
		key.op, key.a = eagerDWConvBHWCOp, o.Arity()
	case linearOp:
		key.op, key.a, key.b = eagerLinearOp, o.d, o.Arity()
	case mhaOp:
		key.op, key.a = eagerMHAOp, o.Arity()
	case broadcastOp:
		key.op, key.a = eagerBroadcastOp, o.shapeA.Dims()
	default:
		return inferNodeType(op, children...)
	}

	if t, ok := m.types[key]; ok {
		return t, nil
	}
	t, err := inferNodeType(op, children...)
	if err != nil {
		return nil, err
	}
	switch t.(type) {
	case TensorType, tensor.Dtype: // these are values, so they can be shared between nodes
		m.types[key] = t
	}
	return t, nil
}

// exec executes the op of a freshly created node, and records how it was made if it's going to be needed for differentiation.
func (m *EagerMachine) exec(n *Node) error {
	inputs := make([]Value, len(n.children))
	for i, child := range n.children {
		if inputs[i] = child.value(); inputs[i] == nil {
			return errors.Errorf("Cannot execute %v: input %d (%v) has no value", n.op, i, child)
		}
		if m.engine != nil {
			setEngine(inputs[i], m.engine)
		}
	}

	if op, ok := n.op.(readOp); ok {
		if err := m.Sync(); err != nil {
			return err
		}
		*op.into = inputs[0]
		return nil
	}

	// Ops are created in training mode. They're deliberately not told so again, because that makes BatchNormOp clear its state.
	if op, ok := n.op.(TrainModeOp); ok && m.evalMode {
		if err := op.SetTraining(false); err != nil {
			return errors.Wrapf(err, "Failed to set %v to evaluation mode", n.op)
		}
	}
	if mp, ok := n.op.(*maxPoolOp); ok {
		mp.noMask = m.noGrad
	}

	var v Value
	var err error
	if sd, ok := n.op.(*stochasticDepthOp); ok && !sd.training && m.noGrad {
		// In NoGrad evaluation mode, StochasticDepth is an exact identity;
		// shallow-clone the tensor header so data is aliased zero-copy without
		// sharing mutable shape/stride metadata, tracked by aliasCount.
		if t, ok := inputs[0].(*tensor.Dense); ok {
			v = t.ShallowClone()
		} else {
			v = inputs[0]
		}
	} else if m.device != nil {
		v, err = m.doOnDevice(n, inputs)
	} else {
		v, err = m.do(n, inputs)
	}
	if err != nil {
		return errors.Wrapf(err, execFail, n.op, n)
	}
	if v == nil {
		return errors.Errorf("Executing %v yielded no value", n.op)
	}
	if m.engine != nil {
		setEngine(v, m.engine)
	}
	if m.device != nil && (m.watchNaN || m.watchInf) {
		if err = m.device.sync(); err != nil {
			return errors.Wrapf(err, execFail, n.op, n)
		}
	}
	if m.watchNaN && hasNaN(v, CPU) {
		return errors.Errorf("NaN found in the result of %v", n)
	}
	if m.watchInf && hasInf(v, CPU) {
		return errors.Errorf("Inf found in the result of %v", n)
	}
	n.boundTo = v

	if outStart, _ := denseByteRange(v); outStart != 0 {
		aliased := false
		for i, in := range inputs {
			inStart, inEnd := denseByteRange(in)
			if inStart == 0 {
				continue
			}
			if inStart == outStart {
				aliased = true
				if n.origBuf == nil && i < len(n.children) && n.children[i] != nil {
					// Preserve full backing capacity on zero-copy views so releasing
					// the parent before the view does not shrink the pooled slice.
					n.origBuf = n.children[i].origBuf
				}
				if m.aliasCount == nil {
					m.aliasCount = make(map[uintptr]int)
				}
				m.aliasCount[outStart]++
				break
			}
			if outStart > inStart && outStart < inEnd {
				// Offset view into input (e.g. Slice at non-zero offset): disown
				// the parent buffer so Release cannot recycle it while this view lives.
				aliased = true
				delete(m.owned, inStart)
				break
			}
		}
		if !aliased && m.noGrad && !m.inBackward && !n.isArg() {
			if m.owned == nil {
				m.owned = make(map[uintptr]struct{})
			}
			m.owned[outStart] = struct{}{}
		}
	}

	n.requiresGrad = !m.noGrad && n.dependsOnGrad()
	if !n.requiresGrad {
		n.children = nil // nothing will ever walk through this node, so let go of the history
	}
	return nil
}

// eagerBufKey identifies interchangeable buffers.
type eagerBufKey struct {
	dt   tensor.Dtype
	dims int
	size [4]int
}

const maxReleasedPerBucket = 4

func sizeBucket(n int) int {
	if n <= 1 {
		return 0
	}
	return bits.Len(uint(n - 1))
}

// Release returns the backing tensors of dead intermediate nodes to their
// EagerMachine's reuse pool during NoGrad inference. It is a no-op for nodes
// not belonging to an EagerMachine, outside NoGrad, or requiring gradients.
func Release(nodes ...*Node) {
	for _, n := range nodes {
		if n != nil && n.g != nil && n.g.eager != nil {
			n.g.eager.Release(n)
		}
	}
}

func denseBasePtr(v Value) uintptr {
	start, _ := denseByteRange(v)
	return start
}

func denseByteRange(v Value) (start, end uintptr) {
	t, ok := v.(*tensor.Dense)
	if !ok {
		return 0, 0
	}
	switch t.Dtype() {
	case tensor.Float32:
		if s := t.Float32s(); len(s) > 0 {
			p := uintptr(unsafe.Pointer(&s[0]))
			return p, p + uintptr(len(s))*4
		}
	case tensor.Float64:
		if s := t.Float64s(); len(s) > 0 {
			p := uintptr(unsafe.Pointer(&s[0]))
			return p, p + uintptr(len(s))*8
		}
	}
	return 0, 0
}

// Release returns the backing slices of dead intermediate nodes to the
// machine's capacity-bucketed reuse pool during NoGrad inference so subsequent
// ops (even with slightly different shapes) reuse their memory without
// allocating or unboundedly growing RSS. Nodes that require gradients, scalars,
// non-contiguous views, aliased views still referenced by sibling nodes, or
// nil nodes are detached without recycling their backing slice.
// Callers must not read a released node's value afterward.
func (m *EagerMachine) Release(nodes ...*Node) {
	if !m.noGrad || m.inBackward {
		return
	}
	for _, n := range nodes {
		if n == nil || n.requiresGrad || n.isArg() || n.IsScalar() {
			continue
		}
		t, ok := n.boundTo.(*tensor.Dense)
		if !ok || t.Shape().Dims() > 4 || t.RequiresIterator() || !t.DataOrder().IsRowMajor() || !t.DataOrder().IsContiguous() {
			continue
		}
		ptr := denseBasePtr(t)
		if ptr == 0 {
			continue
		}
		if m.aliasCount[ptr] > 0 {
			m.aliasCount[ptr]--
			if m.aliasCount[ptr] == 0 {
				delete(m.aliasCount, ptr)
			}
			n.boundTo = nil
			continue
		}
		if _, ok := m.owned[ptr]; !ok {
			// Buffer was not allocated by this machine in the active NoGrad
			// scope (e.g. caller input, weight, or pre-NoGrad tensor).
			n.boundTo = nil
			continue
		}
		delete(m.owned, ptr)
		orig := n.origBuf
		n.origBuf = nil
		if m.giveBack(t, orig) {
			m.hasReleased = true
			n.boundTo = nil
		}
	}
}

// giveBack returns the backing memory of t (restoring full capacity from orig
// when it matches t's base pointer) to the NoGrad reuse pool.
func (m *EagerMachine) giveBack(t *tensor.Dense, orig any) bool {
	if t == nil {
		return false
	}
	switch t.Dtype() {
	case tensor.Float32:
		s := t.Float32s()
		if len(s) == 0 {
			return false
		}
		if o, ok := orig.([]float32); ok && len(o) > 0 && &o[0] == &s[0] && cap(o) > cap(s) {
			s = o
		}
		b := sizeBucket(cap(s))
		if m.freeF32 == nil {
			m.freeF32 = make(map[int][][]float32)
		}
		if len(m.freeF32[b]) < maxReleasedPerBucket {
			m.freeF32[b] = append(m.freeF32[b], s[:cap(s)])
		}
		return true
	case tensor.Float64:
		s := t.Float64s()
		if len(s) == 0 {
			return false
		}
		if o, ok := orig.([]float64); ok && len(o) > 0 && &o[0] == &s[0] && cap(o) > cap(s) {
			s = o
		}
		b := sizeBucket(cap(s))
		if m.freeF64 == nil {
			m.freeF64 = make(map[int][][]float64)
		}
		if len(m.freeF64[b]) < maxReleasedPerBucket {
			m.freeF64[b] = append(m.freeF64[b], s[:cap(s)])
		}
		return true
	}
	return false
}

// maxPow2PreallocElems caps power-of-2 capacity rounding for NoGrad buffer
// allocations (active once the machine has seen at least one Release) so
// varying medium/small shapes reuse pooled buffers without inflating RSS on
// giant feature maps or non-releasing callers.
const maxPow2PreallocElems = 1 << 22 // 16 MB for float32, 32 MB for float64

func (m *EagerMachine) borrowOrAllocNoGrad(dt tensor.Dtype, shape tensor.Shape) (Value, any) {
	need := shape.TotalSize()
	if need <= 0 {
		return nil, nil
	}
	b := sizeBucket(need)
	switch dt {
	case tensor.Float32:
		if len(m.freeF32) > 0 {
			for k := b; k <= b+1; k++ {
				list := m.freeF32[k]
				for i := len(list) - 1; i >= 0; i-- {
					if cap(list[i]) >= need {
						orig := list[i]
						list[i] = list[len(list)-1]
						list[len(list)-1] = nil
						m.freeF32[k] = list[:len(list)-1]
						var origAny any
						if cap(orig) > need {
							origAny = orig[:cap(orig)]
						}
						return tensor.New(tensor.WithShape(shape.Clone()...), tensor.WithBacking(orig[:need])), origAny
					}
				}
			}
		}
		if !m.hasReleased || need > maxPow2PreallocElems {
			return nil, nil
		}
		capN := 1 << b
		if capN < need {
			capN = need
		}
		orig := make([]float32, need, capN)
		var origAny any
		if capN > need {
			origAny = orig[:capN]
		}
		return tensor.New(tensor.WithShape(shape.Clone()...), tensor.WithBacking(orig)), origAny
	case tensor.Float64:
		if len(m.freeF64) > 0 {
			for k := b; k <= b+1; k++ {
				list := m.freeF64[k]
				for i := len(list) - 1; i >= 0; i-- {
					if cap(list[i]) >= need {
						orig := list[i]
						list[i] = list[len(list)-1]
						list[len(list)-1] = nil
						m.freeF64[k] = list[:len(list)-1]
						var origAny any
						if cap(orig) > need {
							origAny = orig[:cap(orig)]
						}
						return tensor.New(tensor.WithShape(shape.Clone()...), tensor.WithBacking(orig[:need])), origAny
					}
				}
			}
		}
		if !m.hasReleased || need > maxPow2PreallocElems {
			return nil, nil
		}
		capN := 1 << b
		if capN < need {
			capN = need
		}
		orig := make([]float64, need, capN)
		var origAny any
		if capN > need {
			origAny = orig[:capN]
		}
		return tensor.New(tensor.WithShape(shape.Clone()...), tensor.WithBacking(orig)), origAny
	}
	return nil, nil
}

// OwnsResultOp is implemented by external UsePreallocDoer ops that always write
// their result into prealloc (never returning an input alias), enabling
// EagerMachine's NoGrad and Backward buffer reuse pools and the tape machine's
// WithMemoryReuse for custom ops.
//
// UsePreallocDo has to overwrite everything in prealloc, whatever it contained,
// and must return an error if prealloc's shape or dtype does not match the
// result so the VM can fall back to Do.
// The op must not hold on to prealloc, to its inputs, or to the result of Do or
// UsePreallocDo, because their memory is used again for other results, also in
// later runs.
type OwnsResultOp interface {
	UsePreallocDoer
	OwnsResult() bool
}

// do executes the op of n, reusing memory from m.free (in Backward) or from
// released NoGrad capacity buckets when available.
func (m *EagerMachine) do(n *Node, inputs []Value) (Value, error) {
	nodeOp := limitOp(n.op, m.maxProcs)
	if (!m.inBackward && !m.noGrad) || n.IsScalar() || n.shape.Dims() > 4 {
		return nodeOp.Do(inputs...)
	}

	// Only ops that are known to always write their result to memory of its own are eligible.
	// Others may return (a view of) an input, which would then be overwritten while still in use.
	var op UsePreallocDoer
	switch o := nodeOp.(type) {
	case elemBinOp:
		op = o
	case linAlgBinOp:
		if o.āBinaryOperator != matMulOperator && o.āBinaryOperator != batchedMatMulOperator {
			return nodeOp.Do(inputs...)
		}
		op = o
	case *softmaxOp:
		op = o
	case ownsResult:
		op = o
	case OwnsResultOp:
		if !o.OwnsResult() {
			return nodeOp.Do(inputs...)
		}
		op = o
	default:
		return nodeOp.Do(inputs...)
	}

	var buf Value
	var orig any
	if m.inBackward {
		key := eagerBufKey{dt: n.Dtype(), dims: n.shape.Dims()}
		copy(key.size[:], n.shape)
		if bufs := m.free[key]; len(bufs) > 0 {
			buf = bufs[len(bufs)-1]
			m.free[key] = bufs[:len(bufs)-1]
		}
	} else {
		buf, orig = m.borrowOrAllocNoGrad(n.Dtype(), n.shape)
	}

	var v Value
	var err error
	if buf != nil {
		if v, err = op.UsePreallocDo(buf, inputs...); err != nil {
			v, err = nodeOp.Do(inputs...)
		}
		if !m.inBackward {
			if err == nil && denseBasePtr(v) == denseBasePtr(buf) {
				n.origBuf = orig
			} else if d, ok := buf.(*tensor.Dense); ok {
				m.giveBack(d, orig)
			}
		}
	} else {
		v, err = nodeOp.Do(inputs...)
	}
	if err != nil {
		return nil, err
	}
	if m.inBackward {
		if t, ok := v.(*tensor.Dense); ok && t.Dtype() == n.Dtype() && t.Shape().Eq(n.shape) {
			m.used = append(m.used, v)
		}
	}
	return v, nil
}

// recycle marks the end of Backward. What was used by it becomes available to the next one, and what wasn't is let go of.
func (m *EagerMachine) recycle() {
	m.inBackward = false
	if m.device != nil {
		m.device.recycle()
	}
	m.free = make(map[eagerBufKey][]Value, len(m.free))
	for i, v := range m.used {
		shape := v.Shape()
		key := eagerBufKey{dt: v.Dtype(), dims: shape.Dims()}
		copy(key.size[:], shape)
		m.free[key] = append(m.free[key], v)
		m.used[i] = nil
	}
	m.used = m.used[:0]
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
	br, _ := m.device.(backwardRecycler)
	tryFreeGrad := func(g *Node) {
		if br == nil || g == nil || g.boundTo == nil {
			return
		}
		start, end, ok := br.trackedBackwardRange(g.boundTo)
		if !ok {
			return
		}
		for _, live := range grads {
			if live == nil || live.boundTo == nil {
				continue
			}
			lStart, lEnd := denseByteRange(live.boundTo)
			if lStart != 0 && lStart < end && start < lEnd {
				return
			}
		}
		br.freeBackward(g.boundTo)
	}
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

		var replaced []*Node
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
				replaced = append(replaced, sum, childGrads[i])
				continue
			}
			grads[child] = childGrads[i]
		}

		if !keep.Contains(n) {
			delete(grads, n) // allows the memory to be reclaimed while still going through the rest
			tryFreeGrad(grad)
		}
		for _, old := range replaced {
			tryFreeGrad(old)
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
