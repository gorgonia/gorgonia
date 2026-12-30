package gorgonia

import (
	"reflect"
	"sort"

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

// WithResultReuse is an option for *tapeMachine only. It enables WithMemoryReuse and lets a run write to the memory of the
// previous run's results for the nodes passed to WithMemoryReuse (inputs, constants, scalars, watched nodes, input gradients,
// and unlisted results are unaffected). To keep a result across runs—or before feeding it back into an input via Let—copy it.
func WithResultReuse() VMOpt {
	f := func(m VM) {
		switch v := m.(type) {
		case *tapeMachine:
			v.reuseMem = true
			v.reuseResults = true
		default:
			panic(nyi("WithResultReuse", v))
		}
	}
	return f
}

// memBlock is memory that holds one result after the other
type memBlock struct {
	dt   tensor.Dtype
	size int           // number of elements
	uses []memUse      // in order. They don't overlap
	data reflect.Value // a slice. It is allocated when it's first used
}

// memUse is the first and the last instruction that uses a result
type memUse struct{ from, until int }

// memRelease describes a register that isn't used any more
type memRelease struct {
	reg   int
	nodes Nodes
}

// memOffer describes where an instruction can write its result to
type memOffer struct {
	reg   int
	shape tensor.Shape
	dt    tensor.Dtype
	use   memUse
	block *memBlock     // nil if the instruction has to find memory by itself
	value *tensor.Dense // on the memory of the block. Ops only get copies of it, because they could change its shape
}

// memReuse lets go of the results of a program while it is running, and gives instructions the memory of earlier results.
type memReuse struct {
	releases [][]memRelease // by instruction, what is unused once it has been executed
	offers   []memOffer     // by instruction
	blocks   []*memBlock

	onRecycle func(backing interface{}) // for testing
	ends      [][]int                   // by instruction, the ones of which nothing uses the result any more. Also for testing
}

// aliasing describes what an op may do with the memory of its inputs
type aliasing byte

const (
	aliasUnknown aliasing = iota // it may hold on to its inputs or to its result
	aliasInputs                  // the result may share the memory of an input, but the op doesn't hold on to any
	aliasNone                    // the result is always in memory of its own
)

func aliasingOf(op Op) aliasing {
	if hasOwnResult(op) {
		return aliasNone
	}
	switch op.(type) {
	case elemBinOp, elemUnaryOp, linAlgBinOp, sumOp, *sumOp, maxOp, *maxOp, sizeOp:
		return aliasNone
	case reshapeOp, transposeOp, repeatOp, *repeatOp, *sliceOp, sliceIncrOp:
		return aliasInputs
	}
	return aliasUnknown
}

// hasOwnResult returns true for the ops that are marked as overwriting everything in the memory passed to UsePreallocDo, and
// as never sharing memory between their result and their inputs.
func hasOwnResult(op Op) bool {
	switch o := op.(type) {
	case ownsResult:
		return true
	case OwnsResultOp:
		return o.OwnsResult()
	}
	return false
}

// canReuse returns true if the op writes a result of the type to the memory passed to UsePreallocDo, and overwrites everything
// that it contained.
func canReuse(op Op, dt tensor.Dtype) bool {
	if dt != tensor.Float64 && dt != tensor.Float32 {
		// The transposeOp allocates the results of other types
		_, isTranspose := op.(transposeOp)
		return isPlain(dt) && hasOwnResult(op) && !isTranspose
	}
	if hasOwnResult(op) {
		return true
	}
	switch o := op.(type) {
	case elemBinOp, elemUnaryOp:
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
	result := make([]bool, m.p.cpulocs) // kept, but only until the next run
	for n, r := range m.locMap {
		if r.id < 0 || n.isStmt {
			continue
		}
		nodes[r.id] = append(nodes[r.id], n)
		switch {
		case m.keepsResult(n):
			kept[r.id] = true
		case m.keepNodes.Contains(n):
			kept[r.id] = kept[r.id] || !m.reuseResults
			result[r.id] = true
		}
	}

	shared := make([]bool, m.p.cpulocs) // by group
	lastUse := make([]int, m.p.cpulocs) // by group
	for r := range group {
		// writing to a register more than once is what assigning to a node with Set() does
		kept[r] = kept[r] || writers[r] != 1 || (lastRead[r] < lastWrite[r] && !result[r])
		g := find(r)
		shared[g] = shared[g] || kept[r] || !private[r]
		if lastRead[r] > lastUse[g] {
			lastUse[g] = lastRead[r]
		}
		if result[r] {
			lastUse[g] = len(instrs)
		}
	}

	retVal := &memReuse{
		releases: make([][]memRelease, len(instrs)),
		offers:   make([]memOffer, len(instrs)),
		ends:     make([][]int, len(instrs)+1),
	}
	for r := range group {
		if !kept[r] && !result[r] {
			retVal.releases[lastRead[r]] = append(retVal.releases[lastRead[r]], memRelease{r, nodes[r]})
		}
	}

	offered := make([]bool, m.p.cpulocs)
	var planned []int
	for i, instr := range instrs {
		// The memory has to be there for the first instruction that writes to the register. If that's an alloc, it would
		// otherwise make some.
		switch instr.(type) {
		case alloc:
		case *execOp:
			if CUDA {
				continue // that build only passes on memory if there was an alloc
			}
		default:
			continue
		}
		w := instr.writes().id
		if w < 0 || offered[w] || writers[w] != 1 || shared[find(w)] {
			continue
		}
		n := m.nodeFromInstr(instr)
		if n == nil || n.op == nil || n.shape.TotalSize() <= 1 {
			continue
		}
		dt, err := dtypeOf(n.t)
		if err != nil || !canReuse(n.op, dt) {
			continue
		}
		offered[w] = true
		until := lastUse[find(w)]
		retVal.offers[i] = memOffer{reg: w, shape: n.shape, dt: dt, use: memUse{i, until}}
		retVal.ends[until] = append(retVal.ends[until], i)
		planned = append(planned, i)
	}

	// The largest results come first. Otherwise a small one that is needed for long could take the memory of large ones.
	sort.SliceStable(planned, func(i, j int) bool {
		return retVal.offers[planned[i]].shape.TotalSize() > retVal.offers[planned[j]].shape.TotalSize()
	})
	for _, i := range planned {
		o := &retVal.offers[i]
		o.block = retVal.block(o.dt, o.shape.TotalSize(), o.use)
	}
	return retVal
}

// isPlain returns true if the values of the type don't contain pointers
func isPlain(dt tensor.Dtype) bool {
	return dt.Kind() >= reflect.Bool && dt.Kind() <= reflect.Complex128
}

// block returns memory for a result that nothing else uses at the same time. Earlier calls must not have been for smaller ones.
func (r *memReuse) block(dt tensor.Dtype, size int, use memUse) *memBlock {
	// The smallest one, which is still large enough. If there are several, the one that was used last before is the most
	// likely to be in a cache.
	var best *memBlock
	var bestAt, bestBefore int
	for _, b := range r.blocks {
		if b.dt != dt || (best != nil && b.size > best.size) {
			continue
		}
		at := sort.Search(len(b.uses), func(i int) bool { return b.uses[i].from >= use.from })
		if at < len(b.uses) && b.uses[at].from <= use.until {
			continue
		}
		before := -1
		if at > 0 {
			before = b.uses[at-1].until
		}
		if before >= use.from {
			continue
		}
		if best == nil || b.size < best.size || before > bestBefore {
			best, bestAt, bestBefore = b, at, before
		}
	}
	if best == nil {
		best = &memBlock{dt: dt, size: size}
		r.blocks = append(r.blocks, best)
	}
	best.uses = append(best.uses, memUse{})
	copy(best.uses[bestAt+1:], best.uses[bestAt:])
	best.uses[bestAt] = use
	return best
}

// keepsResult returns true if the result of the node has to remain available after running the program, for another reason than
// that it is one of the nodes passed to WithMemoryReuse
func (m *tapeMachine) keepsResult(n *Node) bool {
	if n.isInput() || n.isConstant() || n.IsScalar() || m.watchNodes.Contains(n) {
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
	if pc > 0 {
		r.release(m, pc-1)
	}
	o := &r.offers[pc]
	if o.block == nil || m.cpumem[o.reg] != nil {
		return
	}
	if o.value == nil {
		b, n := o.block, o.shape.TotalSize()
		if !b.data.IsValid() {
			b.data = reflect.MakeSlice(reflect.SliceOf(b.dt.Type), b.size, b.size)
		}
		o.value = tensor.New(tensor.WithShape(o.shape.Clone()...), tensor.WithBacking(b.data.Slice3(0, n, n).Interface()))
		setEngine(o.value, m.Engine)
	}
	m.cpumem[o.reg] = o.value.ShallowClone()
}

// after has to be called once all the instructions have been executed
func (r *memReuse) after(m *tapeMachine) {
	if len(r.releases) > 0 {
		r.release(m, len(r.releases)-1)
	}
}

// release lets go of the results that aren't used by any instruction after pc
func (r *memReuse) release(m *tapeMachine, pc int) {
	for _, rel := range r.releases[pc] {
		if m.cpumem[rel.reg] == nil {
			continue
		}
		m.cpumem[rel.reg] = nil
		if !m.trace() { // the nodes have copies when tracing
			for _, n := range rel.nodes {
				n.boundTo = nil
			}
		}
	}
	if r.onRecycle != nil {
		for _, i := range r.ends[pc] {
			if v := r.offers[i].value; v != nil {
				r.onRecycle(v.Data())
			}
		}
	}
}

// close lets go of the memory. Another run would allocate it again
func (r *memReuse) close() {
	for _, b := range r.blocks {
		b.data = reflect.Value{}
	}
	for i := range r.offers {
		r.offers[i].value = nil
	}
}
