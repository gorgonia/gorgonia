package gorgonia

import (
	"gorgonia.org/tensor"
)

// WithMemoryReuse is an option for *tapeMachine only. It reduces the memory that is needed to run a graph, by letting go of
// intermediate results as soon as nothing in the program needs them any more, and by reusing their memory.
//
// By default the results of all the nodes remain available after running the program. With this option, Value() returns nil
// for the nodes whose results were let go of. These are always kept:
//   - inputs and constants
//   - scalars, such as the cost
//   - results that no other operation uses
//   - the gradients of the inputs
//   - the nodes in keep
//
// To get any other result, either pass its node in, or use Read(), which makes a copy. With BindDualValues(), gradients are only
// bound to the inputs and to the nodes in keep, unless specific nodes were passed to it.
//
// The machine holds on to the reused memory between runs. Close() releases it.
//
// The option has no effect on programs that use a GPU or a batched BLAS, nor in combination with WithPointerWatch.
func WithMemoryReuse(keep ...*Node) VMOpt {
	f := func(m VM) {
		switch v := m.(type) {
		case *tapeMachine:
			v.reuseMem = true
			v.keepNodes = append(v.keepNodes, keep...)
		default:
			panic(nyi("WithMemoryReuse", v))
		}
	}
	return f
}

// NewResultDoer is an op whose result never shares memory with its inputs. Any op can implement it, to take part in
// WithMemoryReuse.
//
// UsePreallocDo has to overwrite everything in prealloc, whatever it contained. The op must not hold on to prealloc, to its
// inputs, or to the result of Do or UsePreallocDo, because their memory is used again for other results, also in later runs.
type NewResultDoer interface {
	UsePreallocDoer

	// ResultIsNew does nothing. It only marks the op.
	ResultIsNew()
}

// bufKey identifies interchangeable memory
type bufKey struct {
	dt   tensor.Dtype
	size int
}

// memRelease describes a register that isn't used any more
type memRelease struct {
	reg     int
	nodes   Nodes
	recycle bool // nothing else can be using the memory, so it can be used for another result
}

// memOffer describes the result of an instruction that is able to write to existing memory
type memOffer struct {
	reg   int
	key   bufKey
	shape tensor.Shape // nil if the instruction can't
}

// memReuse lets go of the results of a program while it is running, and hands out their memory to later instructions.
type memReuse struct {
	releases [][]memRelease // by instruction, what is unused once it has been executed
	offers   []memOffer     // by instruction

	free   map[bufKey][]interface{} // backing slices
	unused map[bufKey]int           // the number of slices in free that the current run didn't need so far

	onRecycle func(backing interface{}) // for testing
}

// aliasing describes what an op may do with the memory of its inputs
type aliasing byte

const (
	aliasUnknown aliasing = iota // it may hold on to its inputs or to its result
	aliasInputs                  // the result may share the memory of an input, but the op doesn't hold on to any
	aliasNone                    // the result is always in memory of its own
)

func aliasingOf(op Op) aliasing {
	switch op.(type) {
	case elemBinOp, elemUnaryOp, linAlgBinOp, NewResultDoer:
		return aliasNone
	case reshapeOp, transposeOp, repeatOp, *repeatOp, sumOp, *sumOp, maxOp, *maxOp, sizeOp, *sliceOp, sliceIncrOp:
		return aliasInputs
	}
	return aliasUnknown
}

// canReuse returns true if the op overwrites everything in the memory passed to UsePreallocDo, whatever it contained.
func canReuse(op Op) bool {
	switch o := op.(type) {
	case elemBinOp, elemUnaryOp, NewResultDoer:
		return true
	case linAlgBinOp:
		return o.āBinaryOperator == matMulOperator || o.āBinaryOperator == matVecMulOperator
	}
	return false
}

// newMemReuse works out when the results of the program that m runs can be let go of. It returns nil if they can't.
func newMemReuse(m *tapeMachine) *memReuse {
	if m.b != nil || m.watchPointer() {
		return nil // batched operations read their inputs at some later point
	}

	instrs := m.p.instructions
	for _, instr := range instrs {
		for _, r := range append(instr.reads(), instr.writes()) {
			if r.device != CPU {
				return nil
			}
		}
	}

	// registers that may share memory end up in the same group
	group := make([]int, m.p.cpulocs)
	for i := range group {
		group[i] = i
	}
	find := func(r int) int {
		for group[r] != r {
			r = group[r]
		}
		return r
	}

	lastRead := make([]int, m.p.cpulocs)
	lastWrite := make([]int, m.p.cpulocs)
	writers := make([]int, m.p.cpulocs)
	private := make([]bool, m.p.cpulocs) // only registers of the program can refer to the memory
	for i := range lastRead {
		lastRead[i] = -1
		private[i] = true
	}

	for i, instr := range instrs {
		if _, ok := instr.(free); ok {
			continue
		}
		for _, r := range instr.reads() {
			lastRead[r.id] = i
		}
		w := instr.writes().id
		if w < 0 {
			continue
		}
		lastWrite[w] = i

		switch in := instr.(type) {
		case alloc:
		case *execOp:
			writers[w]++
			kind := aliasingOf(in.op)
			if kind == aliasUnknown {
				private[w] = false
			}
			if kind != aliasNone {
				for _, r := range in.readFrom {
					if kind == aliasUnknown {
						private[r.id] = false
					}
					group[find(r.id)] = find(w)
				}
			}
		default:
			private[w] = false
		}
	}

	nodes := make([]Nodes, m.p.cpulocs)
	kept := make([]bool, m.p.cpulocs)
	for n, r := range m.locMap {
		if r.id < 0 || n.isStmt {
			continue
		}
		nodes[r.id] = append(nodes[r.id], n)
		if m.keepsResult(n) {
			kept[r.id] = true
		}
	}

	shared := make([]bool, m.p.cpulocs) // by group
	lastUse := make([]int, m.p.cpulocs) // by group
	for r := range group {
		// writing to a register more than once is what assigning to a node with Set() does
		kept[r] = kept[r] || lastRead[r] < lastWrite[r] || writers[r] != 1
		g := find(r)
		shared[g] = shared[g] || kept[r] || !private[r]
		if lastRead[r] > lastUse[g] {
			lastUse[g] = lastRead[r]
		}
	}

	retVal := &memReuse{
		releases: make([][]memRelease, len(instrs)),
		offers:   make([]memOffer, len(instrs)),
		free:     make(map[bufKey][]interface{}),
		unused:   make(map[bufKey]int),
	}
	recycled := make(map[int]bool)
	for r := range group {
		if kept[r] {
			continue
		}
		g := find(r)
		// one register of the group is enough to recycle the memory, provided that it outlives the others.
		// If the memory of its value isn't the result's own (for example if it was copied by a reshape), it's still correct.
		recycle := !shared[g] && lastRead[r] == lastUse[g] && !recycled[g]
		if recycle {
			recycled[g] = true
		}
		retVal.releases[lastRead[r]] = append(retVal.releases[lastRead[r]], memRelease{r, nodes[r], recycle})
	}

	offered := make(map[int]bool)
	for i, instr := range instrs {
		w := instr.writes().id
		if w < 0 || writers[w] != 1 || offered[w] {
			continue
		}
		n := m.nodeFromInstr(instr)
		if n == nil || n.op == nil || !canReuse(n.op) || n.shape.TotalSize() <= 1 {
			continue
		}
		dt, err := dtypeOf(n.t)
		if err != nil || (dt != tensor.Float64 && dt != tensor.Float32) {
			continue
		}
		offered[w] = true
		retVal.offers[i] = memOffer{reg: w, key: bufKey{dt, n.shape.TotalSize()}, shape: n.shape}
	}
	return retVal
}

// keepsResult returns true if the result of the node has to remain available after running the program
func (m *tapeMachine) keepsResult(n *Node) bool {
	if n.isInput() || n.isConstant() || n.IsScalar() || m.keepNodes.Contains(n) || m.watchNodes.Contains(n) {
		return true
	}
	if m.bindDV() && m.bindNodesDV.Contains(n) {
		return true
	}
	for _, src := range n.derivOf {
		if src.isInput() || m.keepNodes.Contains(src) || (m.bindDV() && m.bindNodesDV.Contains(src)) {
			return true
		}
	}
	return false
}

// before has to be called before executing the instruction at pc
func (r *memReuse) before(m *tapeMachine, pc int) {
	if pc == 0 {
		for k, bufs := range r.free {
			r.unused[k] = len(bufs)
		}
	} else {
		r.release(m, pc-1)
	}

	o := r.offers[pc]
	bufs := r.free[o.key]
	if o.shape == nil || len(bufs) == 0 || m.cpumem[o.reg] != nil {
		return
	}
	last := len(bufs) - 1
	v := tensor.New(tensor.WithShape(o.shape.Clone()...), tensor.WithBacking(bufs[last]))
	bufs[last] = nil
	r.free[o.key] = bufs[:last]
	if last < r.unused[o.key] {
		r.unused[o.key] = last
	}
	setEngine(v, m.Engine)
	m.cpumem[o.reg] = v
}

// after has to be called once all the instructions have been executed
func (r *memReuse) after(m *tapeMachine) {
	if len(r.releases) == 0 {
		return
	}
	r.release(m, len(r.releases)-1)

	// let go of what turned out to be superfluous. Otherwise it would pile up with every run
	for k, n := range r.unused {
		bufs := r.free[k]
		copy(bufs, bufs[n:])
		for i := len(bufs) - n; i < len(bufs); i++ {
			bufs[i] = nil
		}
		r.free[k] = bufs[:len(bufs)-n]
		delete(r.unused, k)
	}
}

// release lets go of the results that aren't used by any instruction after pc
func (r *memReuse) release(m *tapeMachine, pc int) {
	for _, rel := range r.releases[pc] {
		v := m.cpumem[rel.reg]
		if v == nil {
			continue
		}
		m.cpumem[rel.reg] = nil
		if !m.trace() { // the nodes have copies when tracing
			for _, n := range rel.nodes {
				n.boundTo = nil
			}
		}

		if t, ok := v.(*tensor.Dense); rel.recycle && ok && !t.IsView() && t.IsNativelyAccessible() {
			backing := t.Data()
			var size int
			switch b := backing.(type) {
			case []float64:
				size = len(b)
			case []float32:
				size = len(b)
			}
			if size <= 1 {
				continue
			}
			if r.onRecycle != nil {
				r.onRecycle(backing)
			}
			k := bufKey{t.Dtype(), size}
			r.free[k] = append(r.free[k], backing)
		}
	}
}
