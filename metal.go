//go:build darwin && metal

package gorgonia

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/pkg/errors"
	"gorgonia.org/gorgonia/internal/metal"
	"gorgonia.org/tensor"
)

// NewMetalMachine creates an EagerMachine that uses the GPU of a Mac. It needs the build tag metal.
//
// Operations are executed asynchronously, in order. Value and Grad of a node wait for them. Operations that have no implementation for the GPU,
// and those on other types than float32, are executed on the CPU, which shares its memory with the GPU. Use ToDevice for the weights of a model.
func NewMetalMachine(opts ...VMOpt) (*EagerMachine, error) {
	d, err := metal.Open()
	if err != nil {
		return nil, err
	}
	m := NewEagerMachine(opts...)
	m.device = &metalDevice{Device: d, onCPU: make(map[string]int)}
	return m, nil
}

type metalDevice struct {
	*metal.Device
	used    [][]float32     // results of the current call to Backward
	usedIdx map[uintptr]int // pointer -> index in used for O(1) immediate release during Backward
	onCPU   map[string]int  // how often each type of op was executed by the CPU instead
}

func (d *metalDevice) sync() error    { return d.Sync() }
func (d *metalDevice) lastErr() error { return d.Device.Err() }

func (d *metalDevice) reset() {
	d.recycle()
	_ = d.Device.Reset()
}

func (d *metalDevice) close() error {
	d.recycle()
	return d.Device.Close()
}

func (d *metalDevice) recycle() {
	for i, a := range d.used {
		if a != nil {
			d.Free(a)
			d.used[i] = nil
		}
	}
	d.used = d.used[:0]
	clear(d.usedIdx)
}

func (d *metalDevice) trackBackward(a []float32) {
	if len(a) == 0 {
		return
	}
	if d.usedIdx == nil {
		d.usedIdx = make(map[uintptr]int)
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(a)))
	d.usedIdx[p] = len(d.used)
	d.used = append(d.used, a)
}

func (d *metalDevice) trackedBackwardRange(v Value) (start, end uintptr, ok bool) {
	t, isDense := v.(*tensor.Dense)
	if !isDense || t.Dtype() != tensor.Float32 || t.Size() == 0 {
		return 0, 0, false
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(t.Float32s())))
	idx, found := d.usedIdx[p]
	if !found || d.used[idx] == nil {
		return 0, 0, false
	}
	return p, p + uintptr(len(d.used[idx]))*4, true
}

func (d *metalDevice) freeBackward(v Value) {
	t, ok := v.(*tensor.Dense)
	if !ok || t.Dtype() != tensor.Float32 || t.Size() == 0 {
		return
	}
	p := uintptr(unsafe.Pointer(unsafe.SliceData(t.Float32s())))
	idx, ok := d.usedIdx[p]
	if !ok {
		return
	}
	delete(d.usedIdx, p)
	if a := d.used[idx]; a != nil {
		d.Free(a)
		d.used[idx] = nil
	}
}

func (d *metalDevice) move(v Value) (Value, error) {
	t, ok := v.(*tensor.Dense)
	if !ok || t.Dtype() != tensor.Float32 {
		return v, nil
	}
	t, err := rowMajor(t)
	if err != nil || d.Has(t.Float32s()) {
		return t, err
	}
	a, err := d.Alloc(t.Size(), true)
	if err != nil {
		return nil, err
	}
	copy(a, t.Float32s())
	return tensor.New(tensor.WithShape(t.Shape().Clone()...), tensor.WithBacking(a)), nil
}

func (d *metalDevice) do(n *Node, inputs []Value, inBackward bool) (Value, error) {
	switch op := n.op.(type) {
	case crossEntropyOp:
		v, ok, err := d.crossEntropy(op, inputs)
		if err != nil || ok {
			return v, err
		}
		d.onCPU[fmt.Sprintf("%T", n.op)]++
		return nil, nil
	case crossEntropyDiffOp:
		v, ok, err := d.crossEntropyDiff(op, inputs, inBackward)
		if err != nil || ok {
			return v, err
		}
		d.onCPU[fmt.Sprintf("%T", n.op)]++
		return nil, nil
	case embeddingOp:
		v, ok, err := d.embedding(op, inputs, inBackward)
		if err != nil || ok {
			return v, err
		}
		d.onCPU[fmt.Sprintf("%T", n.op)]++
		return nil, nil
	case embeddingDiffOp:
		v, ok, err := d.embeddingDiff(op, inputs, inBackward)
		if err != nil || ok {
			return v, err
		}
		d.onCPU[fmt.Sprintf("%T", n.op)]++
		return nil, nil
	}
	k := metalKernel{d: d.Device, shape: n.shape}
	defer k.freeTemporary()
	if !k.accept(inputs) || !k.run(n.op) {
		if k.err == nil {
			d.onCPU[fmt.Sprintf("%T", n.op)]++
		}
		return nil, k.err
	}
	if k.err != nil {
		return nil, k.err
	}
	if inBackward {
		d.trackBackward(k.out)
	}
	return tensor.New(tensor.WithShape(n.shape.Clone()...), tensor.WithBacking(k.out)), nil
}

func (d *metalDevice) crossEntropyInputs(op crossEntropyOp, inputs []Value) (logitsBuf, targetsBuf []float32, n, c, active int, temp [][]float32, ok bool, err error) {
	if len(inputs) < 2 {
		return
	}
	lt, okL := inputs[0].(*tensor.Dense)
	tt, okT := inputs[1].(*tensor.Dense)
	if !okL || !okT || lt.Dtype() != tensor.Float32 || tt.Dtype() != tensor.Int {
		return
	}
	if lt.Shape().Dims() != 2 || tt.Shape().Dims() != 1 || lt.Shape()[0] != tt.Shape()[0] || lt.Size() == 0 {
		return
	}
	if lt.RequiresIterator() || !lt.DataOrder().IsRowMajor() || !lt.DataOrder().IsContiguous() || tt.RequiresIterator() {
		return
	}
	n, c = lt.Shape()[0], lt.Shape()[1]
	targets := tt.Ints()
	tBits := make([]float32, n)
	for i, cls := range targets {
		if op.hasIgnore && cls == op.ignoreIndex {
			tBits[i] = math.Float32frombits(0xFFFFFFFF)
			continue
		}
		if cls < 0 || cls >= c {
			return nil, nil, 0, 0, 0, nil, false, errors.Errorf("The target of sample %d is class %d, but there are %d classes", i, cls, c)
		}
		tBits[i] = math.Float32frombits(uint32(cls))
		active++
	}

	logitsBuf = lt.Float32s()
	if !d.Has(logitsBuf) {
		b, aerr := d.Alloc(len(logitsBuf), true)
		if aerr != nil {
			return nil, nil, 0, 0, 0, nil, false, aerr
		}
		copy(b, logitsBuf)
		logitsBuf = b
		temp = append(temp, b)
	}
	targetsBuf, err = d.Alloc(n, true)
	if err != nil {
		for _, t := range temp {
			d.Free(t)
		}
		return nil, nil, 0, 0, 0, nil, false, err
	}
	copy(targetsBuf, tBits)
	temp = append(temp, targetsBuf)
	return logitsBuf, targetsBuf, n, c, active, temp, true, nil
}

func (d *metalDevice) crossEntropy(op crossEntropyOp, inputs []Value) (Value, bool, error) {
	logitsBuf, targetsBuf, n, c, active, temp, ok, err := d.crossEntropyInputs(op, inputs)
	if err != nil || !ok {
		return nil, false, err
	}
	defer func() {
		for _, t := range temp {
			d.Free(t)
		}
	}()
	if active == 0 {
		return NewF32(0), true, nil
	}
	rowLosses, err := d.Alloc(n, false)
	if err != nil {
		return nil, false, err
	}
	defer d.Free(rowLosses)

	var p metal.Params
	p.U[0] = uint32(c)
	p.F[0] = float32(op.smoothing)
	d.RunRows("cross_entropy", p, n, logitsBuf, targetsBuf, rowLosses)
	if err := d.Sync(); err != nil {
		return nil, false, err
	}
	var sum float64
	for _, v := range rowLosses {
		sum += float64(v)
	}
	return NewF32(float32(sum / float64(active))), true, nil
}

func (d *metalDevice) crossEntropyDiff(op crossEntropyDiffOp, inputs []Value, inBackward bool) (Value, bool, error) {
	if len(inputs) != 3 {
		return nil, false, nil
	}
	gradVal, okG := inputs[2].Data().(float32)
	if !okG {
		return nil, false, nil
	}
	logitsBuf, targetsBuf, n, c, active, temp, ok, err := d.crossEntropyInputs(op.of, inputs)
	if err != nil || !ok {
		return nil, false, err
	}
	defer func() {
		for _, t := range temp {
			d.Free(t)
		}
	}()
	out, err := d.Alloc(n*c, false)
	if err != nil {
		return nil, false, err
	}
	if active == 0 {
		d.Run("zero_buf", metal.Params{}, n*c, 1, 1, out)
	} else {
		var p metal.Params
		p.U[0] = uint32(c)
		p.F[0] = float32(float64(gradVal) / float64(active))
		p.F[1] = float32(op.of.smoothing)
		d.RunRows("cross_entropy_diff", p, n, logitsBuf, targetsBuf, out)
	}
	if err := d.Device.Err(); err != nil {
		d.Free(out)
		return nil, false, err
	}
	if inBackward {
		d.trackBackward(out)
	}
	return tensor.New(tensor.WithShape(n, c), tensor.WithBacking(out)), true, nil
}

func (d *metalDevice) embedding(op embeddingOp, inputs []Value, inBackward bool) (Value, bool, error) {
	if len(inputs) != 2 {
		return nil, false, nil
	}
	wt, okW := inputs[0].(*tensor.Dense)
	it, okI := inputs[1].(*tensor.Dense)
	if !okW || !okI || wt.Dtype() != tensor.Float32 || it.Dtype() != tensor.Int {
		return nil, false, nil
	}
	if wt.Shape().Dims() != 2 || wt.Size() == 0 || it.Shape().Dims() < 1 || it.Size() == 0 {
		return nil, false, nil
	}
	if wt.RequiresIterator() || !wt.DataOrder().IsRowMajor() || !wt.DataOrder().IsContiguous() || it.RequiresIterator() || !it.DataOrder().IsRowMajor() || !it.DataOrder().IsContiguous() {
		return nil, false, nil
	}
	vocab, dim := wt.Shape()[0], wt.Shape()[1]
	indices := it.Ints()
	n := len(indices)
	idxBits := make([]float32, n)
	for i, id := range indices {
		if id < 0 || id >= vocab {
			return nil, false, errors.Errorf("Embedding: index %d at position %d out of range [0, %d)", id, i, vocab)
		}
		idxBits[i] = math.Float32frombits(uint32(id))
	}

	var temp [][]float32
	defer func() {
		for _, t := range temp {
			d.Free(t)
		}
	}()
	wBuf := wt.Float32s()
	if !d.Has(wBuf) {
		b, err := d.Alloc(len(wBuf), true)
		if err != nil {
			return nil, false, err
		}
		copy(b, wBuf)
		wBuf = b
		temp = append(temp, b)
	}
	idxBuf, err := d.Alloc(n, true)
	if err != nil {
		return nil, false, err
	}
	copy(idxBuf, idxBits)
	temp = append(temp, idxBuf)

	out, err := d.Alloc(n*dim, false)
	if err != nil {
		return nil, false, err
	}
	var p metal.Params
	p.U[0] = uint32(dim)
	d.Run("embedding_gather", p, dim, n, 1, wBuf, idxBuf, out)
	if err := d.Device.Err(); err != nil {
		d.Free(out)
		return nil, false, err
	}
	if inBackward {
		d.trackBackward(out)
	}
	outShape := make(tensor.Shape, it.Shape().Dims()+1)
	copy(outShape, it.Shape())
	outShape[it.Shape().Dims()] = dim
	return tensor.New(tensor.WithShape(outShape...), tensor.WithBacking(out)), true, nil
}

func (d *metalDevice) embeddingDiff(op embeddingDiffOp, inputs []Value, inBackward bool) (Value, bool, error) {
	if len(inputs) != 2 {
		return nil, false, nil
	}
	gt, okG := inputs[0].(*tensor.Dense)
	it, okI := inputs[1].(*tensor.Dense)
	if !okG || !okI || gt.Dtype() != tensor.Float32 || it.Dtype() != tensor.Int {
		return nil, false, nil
	}
	if gt.Size() == 0 || it.Size() == 0 || gt.Shape().Dims() != it.Shape().Dims()+1 || gt.Shape()[it.Shape().Dims()] != op.dim || !gt.Shape()[:it.Shape().Dims()].Eq(it.Shape()) {
		return nil, false, nil
	}
	if gt.RequiresIterator() || !gt.DataOrder().IsRowMajor() || !gt.DataOrder().IsContiguous() || it.RequiresIterator() || !it.DataOrder().IsRowMajor() || !it.DataOrder().IsContiguous() {
		return nil, false, nil
	}
	indices := it.Ints()
	n := len(indices)

	// Build compact CSR of unique token IDs -> positions in grad.
	tokToGroup := make(map[int]int, minInt(n, op.vocab))
	uniqToks := make([]int, 0, minInt(n, op.vocab))
	counts := make([]int, 0, minInt(n, op.vocab))
	for i, id := range indices {
		if id < 0 || id >= op.vocab {
			return nil, false, errors.Errorf("EmbeddingDiff: index %d at position %d out of range [0, %d)", id, i, op.vocab)
		}
		if g, ok := tokToGroup[id]; ok {
			counts[g]++
		} else {
			tokToGroup[id] = len(uniqToks)
			uniqToks = append(uniqToks, id)
			counts = append(counts, 1)
		}
	}
	u := len(uniqToks)
	csrLen := 2*u + 1 + n
	csrBits := make([]float32, csrLen)
	offsets := make([]int, u+1)
	for g := 0; g < u; g++ {
		csrBits[g] = math.Float32frombits(uint32(uniqToks[g]))
		offsets[g+1] = offsets[g] + counts[g]
		csrBits[u+g] = math.Float32frombits(uint32(offsets[g]))
	}
	csrBits[2*u] = math.Float32frombits(uint32(offsets[u]))
	cursor := make([]int, u)
	copy(cursor, offsets[:u])
	posBase := 2*u + 1
	for i, id := range indices {
		g := tokToGroup[id]
		csrBits[posBase+cursor[g]] = math.Float32frombits(uint32(i))
		cursor[g]++
	}

	var temp [][]float32
	defer func() {
		for _, t := range temp {
			d.Free(t)
		}
	}()
	gBuf := gt.Float32s()
	if !d.Has(gBuf) {
		b, err := d.Alloc(len(gBuf), true)
		if err != nil {
			return nil, false, err
		}
		copy(b, gBuf)
		gBuf = b
		temp = append(temp, b)
	}
	csrBuf, err := d.Alloc(csrLen, true)
	if err != nil {
		return nil, false, err
	}
	copy(csrBuf, csrBits)
	temp = append(temp, csrBuf)

	out, err := d.Alloc(op.vocab*op.dim, false)
	if err != nil {
		return nil, false, err
	}
	d.Run("zero_buf", metal.Params{}, op.vocab*op.dim, 1, 1, out)
	var p metal.Params
	p.U[0], p.U[1] = uint32(op.dim), uint32(u)
	d.Run("embedding_diff_csr", p, op.dim, u, 1, gBuf, csrBuf, out)
	if err := d.Device.Err(); err != nil {
		d.Free(out)
		return nil, false, err
	}
	if inBackward {
		d.trackBackward(out)
	}
	return tensor.New(tensor.WithShape(op.vocab, op.dim), tensor.WithBacking(out)), true, nil
}

func (d *metalDevice) clipGradNorm(grads []*tensor.Dense, maxNorm float64) (float64, bool, error) {
	type item struct {
		buf    []float32
		groups int
		off    int
	}
	items := make([]item, 0, len(grads))
	totalPartials := 0
	for _, g := range grads {
		if g.Dtype() != tensor.Float32 || g.RequiresIterator() || !g.DataOrder().IsRowMajor() || !g.DataOrder().IsContiguous() {
			return 0, false, nil
		}
		if g.Size() == 0 {
			continue
		}
		a := g.Float32s()
		if !d.Has(a) {
			return 0, false, nil
		}
		groups := minInt(maxInt((len(a)+1023)/1024, 1), 256)
		items = append(items, item{buf: a, groups: groups, off: totalPartials})
		totalPartials += groups
	}
	if totalPartials == 0 {
		return 0, true, nil
	}
	partials, err := d.Alloc(totalPartials, false)
	if err != nil {
		return 0, false, err
	}
	defer d.Free(partials)

	for _, it := range items {
		var p metal.Params
		p.U[0], p.U[1], p.U[2] = uint32(len(it.buf)), uint32(it.groups), uint32(it.off)
		d.RunRows("sum_sq_partials", p, it.groups, it.buf, partials)
	}
	if err := d.Sync(); err != nil {
		return 0, false, err
	}
	var totalSq float64
	for _, v := range partials {
		totalSq += float64(v)
	}
	totalNorm := math.Sqrt(totalSq)
	if math.IsInf(totalNorm, 0) {
		// Float32 squaring can overflow for large finite gradients (> ~1.8e19).
		// Fall back to the float64 CPU path to compute the exact norm.
		return 0, false, nil
	}
	if totalNorm > maxNorm {
		clipCoef := maxNorm / (totalNorm + 1e-6)
		if clipCoef < 1.0 {
			var p metal.Params
			p.F[0] = float32(clipCoef)
			for _, it := range items {
				d.Run("scale_inplace", p, len(it.buf), 1, 1, it.buf)
			}
			if err := d.Device.Err(); err != nil {
				return 0, false, err
			}
		}
	}
	return totalNorm, true, nil
}

func (d *metalDevice) accumulateGrad(dst, grad Value) (Value, error) {
	gt, ok := grad.(*tensor.Dense)
	if !ok || gt.Dtype() != tensor.Float32 || gt.Size() == 0 || gt.RequiresIterator() || !gt.DataOrder().IsRowMajor() || !gt.DataOrder().IsContiguous() {
		return nil, nil
	}
	ga := gt.Float32s()
	if !d.Has(ga) {
		return nil, nil
	}
	var p metal.Params
	if dst == nil {
		out, err := d.Alloc(len(ga), false)
		if err != nil {
			return nil, err
		}
		d.Run("copy_buf", p, len(ga), 1, 1, ga, out)
		return tensor.New(tensor.WithShape(gt.Shape().Clone()...), tensor.WithBacking(out)), nil
	}
	dt, ok := dst.(*tensor.Dense)
	if !ok || dt.Dtype() != tensor.Float32 || dt.Size() != gt.Size() || dt.RequiresIterator() || !dt.DataOrder().IsRowMajor() || !dt.DataOrder().IsContiguous() {
		return nil, nil
	}
	da := dt.Float32s()
	if !d.Has(da) {
		return nil, nil
	}
	d.Run("add_inplace", p, len(da), 1, 1, da, ga)
	return dt, nil
}

func (d *metalDevice) zeroGrad(v Value) bool {
	t, ok := v.(*tensor.Dense)
	if !ok || t.Dtype() != tensor.Float32 || t.Size() == 0 || t.RequiresIterator() || !t.DataOrder().IsRowMajor() || !t.DataOrder().IsContiguous() {
		return false
	}
	a := t.Float32s()
	if !d.Has(a) {
		return false
	}
	d.Run("zero_buf", metal.Params{}, len(a), 1, 1, a)
	return true
}

func (d *metalDevice) adamwStep(a *AdamW, w, g, m, v *tensor.Dense) (bool, error) {
	if w.Dtype() != tensor.Float32 || w.Size() == 0 {
		return false, nil
	}
	wa, ga, ma, va := w.Float32s(), g.Float32s(), m.Float32s(), v.Float32s()
	if !d.Has(wa) || !d.Has(ma) || !d.Has(va) {
		return false, nil
	}
	var flags uint32
	if a.useL1Reg {
		flags |= 1
	}
	if a.useL2Reg {
		flags |= 2
	}
	if a.batch > 1 {
		flags |= 4
	}
	if a.useClip && a.clip > 0 {
		flags |= 8
	}

	gBuf := ga
	var uploaded []float32
	if d.Has(ga) {
		flags |= 16 // zero gradient on GPU
	} else {
		var err error
		uploaded, err = d.Alloc(len(ga), true)
		if err != nil {
			return false, err
		}
		copy(uploaded, ga)
		gBuf = uploaded
		defer d.Free(uploaded)
	}

	t := float64(a.iter)
	var p metal.Params
	p.U[0] = flags
	p.F = [12]float32{
		float32(1 - a.η*a.λ),
		float32(a.β1),
		float32(1 - a.β1),
		float32(a.β2),
		float32(1 - a.β2),
		float32(a.η / (1 - math.Pow(a.β1, t))),
		float32(1 / math.Sqrt(1-math.Pow(a.β2, t))),
		float32(a.ɛ),
		float32(a.l1reg),
		float32(a.l2reg),
		float32(1 / a.batch),
		float32(a.clip),
	}
	d.Run("adamw_step", p, len(wa), 1, 1, wa, gBuf, ma, va)
	if uploaded != nil {
		clear(ga)
	}
	return true, nil
}

// metalKernel is the execution of a single op.
type metalKernel struct {
	d         *metal.Device
	in        []*tensor.Dense // nil for scalars
	scalars   []float32
	a         [][]float32 // the elements of the inputs, once they're needed
	shape     tensor.Shape
	out       []float32
	temporary [][]float32
	err       error
}

// accept returns whether the types and layouts of the inputs and the result are supported.
func (k *metalKernel) accept(inputs []Value) bool {
	if k.shape.IsScalar() || k.shape.TotalSize() == 0 {
		return false
	}
	k.in, k.scalars, k.a = make([]*tensor.Dense, len(inputs)), make([]float32, len(inputs)), make([][]float32, len(inputs))
	hasTensor := false
	for i, v := range inputs {
		switch v := v.(type) {
		case *tensor.Dense:
			if v.Dtype() != tensor.Float32 || v.Size() == 0 || v.RequiresIterator() || !v.DataOrder().IsRowMajor() || !v.DataOrder().IsContiguous() {
				return false
			}
			k.in[i] = v
			hasTensor = true
		case *F32:
			k.scalars[i] = float32(*v)
		case *I: // the number of repetitions, which is in the shape of the result too
		default:
			return false
		}
	}
	return hasTensor
}

func (k *metalKernel) alloc(n int) []float32 {
	a, err := k.d.Alloc(n, false)
	if err != nil {
		k.err = err
	}
	return a
}

// temp returns memory that is only used by this op.
func (k *metalKernel) temp(n int) []float32 {
	a := k.alloc(n)
	k.temporary = append(k.temporary, a)
	return a
}

// upload copies elements to memory that is only used by this op.
func (k *metalKernel) upload(a []float32) []float32 {
	b, err := k.d.Alloc(len(a), true)
	if err != nil {
		k.err = err
		return nil
	}
	copy(b, a)
	k.temporary = append(k.temporary, b)
	return b
}

// freeTemporary makes the memory available for the next ops. The GPU executes them later than this one.
func (k *metalKernel) freeTemporary() {
	for _, a := range k.temporary {
		if a != nil {
			k.d.Free(a)
		}
	}
}

// start prepares the memory of the inputs and the result.
func (k *metalKernel) start() bool {
	for i, t := range k.in {
		if t == nil {
			continue
		}
		if k.a[i] = t.Float32s(); !k.d.Has(k.a[i]) {
			k.a[i] = k.upload(k.a[i])
		}
	}
	k.out = k.alloc(k.shape.TotalSize())
	return k.err == nil
}

// run queues an op. It returns false if the op isn't supported, or if there was an error.
func (k *metalKernel) run(op Op) bool {
	if _, isBin := op.(elemBinOp); !isBin && (len(k.in) == 0 || k.in[0] == nil) {
		return false
	}
	size := k.shape.TotalSize()
	last := k.shape[k.shape.Dims()-1]
	var p metal.Params

	switch op := op.(type) {
	case elemBinOp:
		if !op.isArith() && !op.retSame {
			return false
		}
		name, ok := metalBinaryOps[op.binOpType()]
		if !ok || len(k.in) != 2 {
			return false
		}
		switch {
		case k.in[0] != nil && k.in[1] != nil:
			if !k.in[0].Shape().Eq(k.in[1].Shape()) || !k.start() {
				return false
			}
			k.d.Run(name, p, size, 1, 1, k.a[0], k.a[1], k.out)
		case k.in[0] != nil:
			if !k.start() {
				return false
			}
			p.F[0] = k.scalars[1]
			k.d.Run(name+"_scalar", p, size, 1, 1, k.a[0], k.out)
		case k.in[1] != nil:
			if !k.start() {
				return false
			}
			p.F[0] = k.scalars[0]
			k.d.Run(name+"_scalar_left", p, size, 1, 1, k.a[1], k.out)
		default:
			return false
		}

	case elemUnaryOp:
		name, ok := metalUnaryOps[op.unaryOpType()]
		if !ok || !k.start() {
			return false
		}
		k.d.Run(name, p, size, 1, 1, k.a[0], k.out)

	case geluOp:
		if !k.start() {
			return false
		}
		k.d.Run("gelu", p, size, 1, 1, k.a[0], k.out)

	case geluDiffOp:
		if !k.start() {
			return false
		}
		k.d.Run("gelu_diff", p, size, 1, 1, k.a[0], k.a[1], k.out)

	case siluOp:
		if !k.start() {
			return false
		}
		k.d.Run("silu", p, size, 1, 1, k.a[0], k.out)

	case siluDiffOp:
		if !k.start() {
			return false
		}
		k.d.Run("silu_diff", p, size, 1, 1, k.a[0], k.a[1], k.out)

	case broadcastOp:
		return k.broadcast(op)

	case *sliceOp:
		return k.sliceCopy(op)

	case sliceIncrOp:
		return k.sliceIncr(op)

	case ropeOp:
		return k.rope(op)

	case *stochasticDepthOp:
		if !k.start() {
			return false
		}
		op.sample(k.shape[0])
		return k.scaleSamples(op.scales)

	case stochasticDepthDiffOp:
		if len(op.of.scales) != k.shape[0] || !k.start() {
			return false
		}
		return k.scaleSamples(op.of.scales)

	case transposeOp:
		d := len(op.pattern)
		from := k.in[0].Shape()
		if d < 2 || d > 4 || from.Dims() != d || k.shape.Dims() != d || !k.start() {
			return false
		}
		var strides [4]int
		for i, s := d-1, 1; i >= 0; i-- {
			strides[i] = s
			s *= from[i]
		}
		pad := 4 - d
		for i := 0; i < pad; i++ {
			p.U[i], p.U[4+i] = 0, 1
		}
		for i, axis := range op.pattern {
			p.U[pad+i], p.U[4+pad+i] = uint32(strides[axis]), uint32(k.shape[i])
		}
		k.d.Run("transpose", p, size, 1, 1, k.a[0], k.out)

	case *repeatOp:
		from := k.in[0].Shape()
		if from.Dims() != k.shape.Dims() || op.along >= from.Dims() || k.shape[op.along]%from[op.along] != 0 || !k.start() {
			return false
		}
		outer, inner := around(from, op.along)
		p.U = [20]uint32{uint32(inner), uint32(from[op.along]), uint32(k.shape[op.along] / from[op.along])}
		k.d.Run("repeat", p, inner, k.shape[op.along], outer, k.a[0], k.out)

	case sumOp:
		return k.sum(op.along)

	case layerNormOp:
		if !k.start() {
			return false
		}
		p.U[0], p.F[0] = uint32(last), float32(op.epsilon)
		k.d.RunRows("layer_norm", p, size/last, k.a[0], k.a[1], k.a[2], k.out)

	case layerNormDiffOp:
		if !k.start() {
			return false
		}
		c := k.in[0].Shape()[op.d-1]
		rows := k.in[0].Size() / c
		p.U[0], p.F[0] = uint32(c), float32(op.epsilon)
		switch op.wrt {
		case 0:
			k.d.RunRows("layer_norm_diff", p, rows, k.a[0], k.a[1], k.a[2], k.out)
		case 1:
			t := k.temp(rows * c)
			if k.err != nil {
				return false
			}
			k.d.RunRows("layer_norm_diff_scale", p, rows, k.a[0], k.a[1], t)
			k.sumRows(t, k.out, rows)
		default:
			k.sumRows(k.a[0], k.out, rows)
		}

	case rmsNormOp:
		if !k.start() {
			return false
		}
		p.U[0], p.F[0] = uint32(last), float32(op.epsilon)
		k.d.RunRows("rms_norm", p, size/last, k.a[0], k.a[1], k.out)

	case rmsNormDiffOp:
		if !k.start() {
			return false
		}
		c := k.in[0].Shape()[op.d-1]
		rows := k.in[0].Size() / c
		p.U[0], p.F[0] = uint32(c), float32(op.epsilon)
		switch op.wrt {
		case 0:
			k.d.RunRows("rms_norm_diff", p, rows, k.a[0], k.a[1], k.a[2], k.out)
		case 1:
			t := k.temp(rows * c)
			if k.err != nil {
				return false
			}
			k.d.RunRows("rms_norm_diff_scale", p, rows, k.a[0], k.a[1], t)
			k.sumRows(t, k.out, rows)
		default:
			return false
		}

	case dwConv2dBHWCOp:
		if len(k.in) < 2 || k.in[0] == nil || k.in[1] == nil || (op.hasBias && (len(k.in) < 3 || k.in[2] == nil)) {
			return false
		}
		xSh, fSh := k.in[0].Shape(), k.in[1].Shape()
		if xSh.Dims() != 4 || fSh.Dims() != 4 || k.shape.Dims() != 4 || !k.start() {
			return false
		}
		var hasBias uint32
		bias := k.a[1]
		if op.hasBias {
			hasBias = 1
			bias = k.a[2]
		}
		p.U = [20]uint32{
			uint32(xSh[0]), uint32(xSh[1]), uint32(xSh[2]), uint32(xSh[3]),
			uint32(k.shape[1]), uint32(k.shape[2]),
			uint32(fSh[2]), uint32(fSh[3]),
			uint32(op.pad[0]), uint32(op.pad[1]),
			uint32(op.stride[0]), uint32(op.stride[1]),
			hasBias,
		}
		consts := metal.Constants{uint32(fSh[2]), uint32(fSh[3]), uint32(op.stride[0]), uint32(op.stride[1])}
		k.d.RunFor("dwconv_bhwc", consts, p, size, k.a[0], k.a[1], bias, k.out)

	case dwConv2dBHWCDiffOp:
		return k.dwConvBHWCDiff(op)

	case linearOp:
		if !k.start() {
			return false
		}
		k.d.Gemm(false, true, size/last, last, k.in[1].Shape()[1], k.a[0], k.a[1], 0, k.out)
		if op.bias {
			p.U[0] = uint32(last)
			k.d.Run("add_row", p, last, size/last, 1, k.out, k.a[2])
		}

	case linearDiffOp:
		if !k.start() {
			return false
		}
		no := k.in[0].Shape()[op.d-1]
		n := k.in[0].Size() / no
		switch op.wrt {
		case 0:
			k.d.Gemm(false, false, n, size/n, no, k.a[0], k.a[1], 0, k.out)
		case 1:
			k.d.Gemm(true, false, no, size/no, n, k.a[0], k.a[1], 0, k.out)
		default:
			k.sumRows(k.a[0], k.out, n)
		}

	case conv2dOp:
		if !k.start() {
			return false
		}
		c := op.sizes(k.in[0].Shape(), k.in[1].Shape())
		if c.patches() {
			return k.convPatches(c)
		}
		if c.useIm2Col() {
			return k.convIm2Col(c)
		}
		bias := k.a[1] // not used without a bias, but there has to be a buffer
		if op.bias {
			bias = k.a[2]
		}
		k.d.RunFor("conv", c.metalConstants(), c.metalParams(1), size, k.a[0], k.a[1], bias, k.out)

	case conv2dDiffOp:
		return k.convDiff(op)

	case linAlgBinOp:
		return k.linAlg(op)

	case *softmaxOp:
		return k.softmax(op)

	case *softmaxDiffOp:
		return k.softmaxDiff(op)

	default:
		return false
	}
	return k.err == nil
}

func (k *metalKernel) broadcast(op broadcastOp) bool {
	if len(k.in) != 2 || k.in[0] == nil || k.in[1] == nil {
		return false
	}
	if k.in[0].IsMasked() || k.in[1].IsMasked() {
		return false
	}
	var opCode uint32
	switch op.ot {
	case addOpType:
		opCode = 0
	case subOpType:
		opCode = 1
	case mulOpType:
		opCode = 2
	case divOpType:
		opCode = 3
	default:
		return false
	}
	if k.in[0].Size() != op.shapeA.TotalSize() || k.in[1].Size() != op.shapeB.TotalSize() {
		return false
	}
	dims := broadcastDims(op.shapeA, op.shapeB)
	if len(dims) == 0 || len(dims) > 6 {
		return false
	}
	prod := 1
	for _, d := range dims {
		prod *= d.n
	}
	if prod != k.shape.TotalSize() || !k.start() {
		return false
	}
	var p metal.Params
	p.U[0], p.U[1] = opCode, uint32(len(dims))
	for i, d := range dims {
		p.U[2+i] = uint32(d.n)
		p.U[8+i] = uint32(d.a)
		p.U[14+i] = uint32(d.b)
	}
	k.d.Run("broadcast_binop", p, len(k.out), 1, 1, k.a[0], k.a[1], k.out)
	return k.err == nil
}

func sliceBounds(op *sliceOp, inShape tensor.Shape) (outer, inner, inAxis, outAxis, start, step int, ok bool) {
	if op.along < 0 || op.along >= inShape.Dims() {
		return
	}
	inAxis = inShape[op.along]
	if op.all() {
		start, step, outAxis = 0, 1, inAxis
	} else {
		start = op.Start()
		end := op.End()
		step = op.Step()
		if step == 0 {
			step = 1
		}
		if start < 0 || end < 0 || step < 1 || start >= end || end > inAxis {
			return
		}
		outAxis = (end - start + step - 1) / step
	}
	if outAxis <= 0 {
		return
	}
	outer, inner = around(inShape, op.along)
	return outer, inner, inAxis, outAxis, start, step, true
}

func (k *metalKernel) sliceCopy(op *sliceOp) bool {
	if len(k.in) != 1 || k.in[0] == nil || k.in[0].IsMasked() {
		return false
	}
	outer, inner, inAxis, outAxis, start, step, ok := sliceBounds(op, k.in[0].Shape())
	if !ok || outer*outAxis*inner != k.shape.TotalSize() || !k.start() {
		return false
	}
	var p metal.Params
	p.U[0], p.U[1], p.U[2], p.U[3], p.U[4] = uint32(inner), uint32(inAxis), uint32(outAxis), uint32(start), uint32(step)
	k.d.Run("slice_copy", p, inner, outAxis, outer, k.a[0], k.out)
	return k.err == nil
}

func (k *metalKernel) sliceIncr(op sliceIncrOp) bool {
	if len(k.in) != 2 || k.in[0] == nil || k.in[1] == nil || !k.shape.Eq(k.in[0].Shape()) {
		return false
	}
	outer, inner, inAxis, outAxis, start, step, ok := sliceBounds(op.sliceOp, k.in[0].Shape())
	if !ok || outer*outAxis*inner != k.in[1].Size() {
		return false
	}
	incr := k.in[1].Float32s()
	if !k.d.Has(incr) {
		incr = k.upload(incr)
		if k.err != nil {
			return false
		}
	}
	k.out = k.alloc(k.shape.TotalSize())
	if k.err != nil {
		return false
	}
	k.d.Run("zero_buf", metal.Params{}, len(k.out), 1, 1, k.out)
	var p metal.Params
	p.U[0], p.U[1], p.U[2], p.U[3], p.U[4] = uint32(inner), uint32(inAxis), uint32(outAxis), uint32(start), uint32(step)
	k.d.Run("slice_scatter", p, inner, outAxis, outer, incr, k.out)
	return k.err == nil
}

func (k *metalKernel) rope(op ropeOp) bool {
	if len(k.in) != 3 || k.in[0] == nil || k.in[1] == nil || k.in[2] == nil {
		return false
	}
	xSh := k.in[0].Shape()
	if xSh.Dims() < 2 {
		return false
	}
	seqLen, headDim := xSh[xSh.Dims()-2], xSh[xSh.Dims()-1]
	if headDim <= 0 || headDim%2 != 0 {
		return false
	}
	half := headDim / 2
	wantCS := tensor.Shape{seqLen, half}
	if !k.in[1].Shape().Eq(wantCS) || !k.in[2].Shape().Eq(wantCS) || !k.start() {
		return false
	}
	outer := xSh.TotalSize() / (seqLen * headDim)
	var p metal.Params
	p.U[0], p.U[1] = uint32(half), uint32(seqLen)
	if op.inverse {
		p.U[2] = 1
	}
	k.d.Run("rope", p, half, seqLen, outer, k.a[0], k.a[1], k.a[2], k.out)
	return k.err == nil
}

func (k *metalKernel) softmax(op *softmaxOp) bool {
	s := k.in[0].Shape()
	dims := s.Dims()
	axis := dims - 1
	if s.IsColVec() || (s.IsVector() && !s.IsRowVec()) {
		axis = 0
	}
	if op.axis != -1 {
		axis = op.axis
		if axis < 0 {
			axis += dims
		}
	}
	if axis < 0 || axis >= dims || !k.start() {
		return false
	}
	outer, inner := around(s, axis)
	var p metal.Params
	if inner == 1 {
		p.U[0] = uint32(s[axis])
		name := "softmax"
		if op.isLog {
			name = "log_softmax"
		}
		k.d.RunRows(name, p, outer, k.a[0], k.out)
		return k.err == nil
	}
	p.U[0], p.U[1] = uint32(inner), uint32(s[axis])
	if op.isLog {
		p.U[2] = 1
	}
	k.d.Run("softmax_axis", p, inner, outer, 1, k.a[0], k.out)
	return k.err == nil
}

func (k *metalKernel) softmaxDiff(op *softmaxDiffOp) bool {
	if len(k.in) != 3 || k.in[1] == nil || k.in[2] == nil {
		return false
	}
	s := k.in[1].Shape()
	dims := s.Dims()
	axis := op.axis
	if axis < 0 {
		axis += dims
	}
	if axis < 0 || axis >= dims || !s.Eq(k.in[2].Shape()) || !k.start() {
		return false
	}
	outer, inner := around(s, axis)
	var p metal.Params
	if inner == 1 {
		p.U[0] = uint32(s[axis])
		name := "softmax_diff"
		if op.isLog {
			name = "log_softmax_diff"
		}
		k.d.RunRows(name, p, outer, k.a[1], k.a[2], k.out)
		return k.err == nil
	}
	p.U[0], p.U[1] = uint32(inner), uint32(s[axis])
	if op.isLog {
		p.U[2] = 1
	}
	k.d.Run("softmax_diff_axis", p, inner, outer, 1, k.a[1], k.a[2], k.out)
	return k.err == nil
}

func (k *metalKernel) linAlg(op linAlgBinOp) bool {
	if len(k.in) != 2 || k.in[0] == nil || k.in[1] == nil {
		return false
	}
	aShape, bShape := k.in[0].Shape(), k.in[1].Shape()
	switch op.āBinaryOperator {
	case matMulOperator:
		if aShape.Dims() != 2 || bShape.Dims() != 2 || k.shape.Dims() != 2 {
			return false
		}
		ma, ka := aShape[0], aShape[1]
		if op.transA {
			ma, ka = ka, ma
		}
		kb, nb := bShape[0], bShape[1]
		if op.transB {
			kb, nb = nb, kb
		}
		if ka != kb || k.shape[0] != ma || k.shape[1] != nb || !k.start() {
			return false
		}
		k.d.Gemm(op.transA, op.transB, ma, nb, ka, k.a[0], k.a[1], 0, k.out)
		return k.err == nil

	case matVecMulOperator:
		if aShape.Dims() != 2 || bShape.Dims() != 1 || k.shape.Dims() != 1 {
			return false
		}
		rows, cols := aShape[0], aShape[1]
		if op.transA {
			rows, cols = cols, rows
		}
		if rows != k.shape[0] || cols != bShape[0] || !k.start() {
			return false
		}
		k.d.Gemm(op.transA, false, rows, 1, cols, k.a[0], k.a[1], 0, k.out)
		return k.err == nil

	case outerProdOperator:
		if k.shape.Dims() != 2 || k.shape[0] != aShape.TotalSize() || k.shape[1] != bShape.TotalSize() || !k.start() {
			return false
		}
		k.d.Gemm(false, false, k.shape[0], k.shape[1], 1, k.a[0], k.a[1], 0, k.out)
		return k.err == nil

	case batchedMatMulOperator:
		dims := k.shape.Dims()
		if dims < 3 || aShape.Dims() != dims || bShape.Dims() != dims {
			return false
		}
		outer := k.shape[:dims-2]
		if !aShape[:dims-2].Eq(outer) || !bShape[:dims-2].Eq(outer) {
			return false
		}
		ma, ka := aShape[dims-2], aShape[dims-1]
		if op.transA {
			ma, ka = ka, ma
		}
		kb, nb := bShape[dims-2], bShape[dims-1]
		if op.transB {
			kb, nb = nb, kb
		}
		if ka != kb || k.shape[dims-2] != ma || k.shape[dims-1] != nb || !k.start() {
			return false
		}
		batch := tensor.ProdInts(outer)
		k.d.GemmBatched(batch, op.transA, op.transB, ma, nb, ka, k.a[0], k.a[1], 0, k.out)
		return k.err == nil
	}
	return false
}

var metalBinaryOps = map[ʘBinaryOperatorType]string{
	addOpType: "add",
	subOpType: "sub",
	mulOpType: "mul",
	divOpType: "div",
	powOpType: "pow_op",
	ltOpType:  "lt",
	gtOpType:  "gt",
	lteOpType: "lte",
	gteOpType: "gte",
	eqOpType:  "eq",
	neOpType:  "ne",
}

var metalUnaryOps = map[ʘUnaryOperatorType]string{
	absOpType:         "unary_abs",
	signOpType:        "unary_sign",
	ceilOpType:        "unary_ceil",
	floorOpType:       "unary_floor",
	sinOpType:         "unary_sin",
	cosOpType:         "unary_cos",
	expOpType:         "unary_exp",
	lnOpType:          "unary_ln",
	log2OpType:        "unary_log2",
	negOpType:         "unary_neg",
	squareOpType:      "unary_square",
	sqrtOpType:        "unary_sqrt",
	inverseOpType:     "unary_inv",
	inverseSqrtOpType: "unary_inv_sqrt",
	cubeOpType:        "unary_cube",
	tanhOpType:        "unary_tanh",
	sigmoidOpType:     "unary_sigmoid",
	log1pOpType:       "unary_log1p",
	expm1OpType:       "unary_expm1",
	softplusOpType:    "unary_softplus",
}

// around returns the number of elements before and after an axis.
func around(s tensor.Shape, axis int) (outer, inner int) {
	return tensor.ProdInts(s[:axis]), tensor.ProdInts(s[axis+1:])
}

func (k *metalKernel) scaleSamples(scales []float64) bool {
	s := make([]float32, len(scales))
	for i, v := range scales {
		s[i] = float32(v)
	}
	buf := k.upload(s)
	if k.err != nil {
		return false
	}
	size := len(k.out) / len(s)
	k.d.Run("scale_samples", metal.Params{U: [20]uint32{uint32(size)}}, size, len(s), 1, k.a[0], buf, k.out)
	return true
}

// sumRows queues the sum of n rows. It's done in two steps, so that enough threads can work on it.
func (k *metalKernel) sumRows(a, out []float32, n int) {
	c := len(out)
	parts := minInt(n/32, 128)
	if parts > 1 {
		t := k.temp(parts * c)
		if k.err != nil {
			return
		}
		k.d.Run("sum_rows", metal.Params{U: [20]uint32{uint32(c), uint32(n), uint32(parts)}}, c, parts, 1, a, t)
		a, n = t, parts
	}
	k.d.Run("sum_rows", metal.Params{U: [20]uint32{uint32(c), uint32(n), 1}}, c, 1, 1, a, out)
}

// sumAxis queues the sum along the middle one of three axes.
func (k *metalKernel) sumAxis(a, out []float32, outer, n, inner int) {
	if outer == 1 {
		k.sumRows(a, out, n)
		return
	}
	k.d.Run("sum_axis", metal.Params{U: [20]uint32{uint32(inner), uint32(n)}}, inner, outer, 1, a, out)
}

func (k *metalKernel) sum(along []int) bool {
	s := k.in[0].Shape().Clone()
	if len(along) == 0 || !k.start() {
		return false
	}
	a := k.a[0]
	keep := s[:0:0]
	remove := make(map[int]bool)
	for _, axis := range along {
		remove[axis] = true
	}
	for axis, left := s.Dims()-1, len(remove); axis >= 0; axis-- {
		if !remove[axis] {
			continue
		}
		outer, inner := around(s, axis)
		left--
		out := k.out
		if left > 0 {
			out = k.temp(outer * inner)
		}
		if k.err != nil {
			return false
		}
		k.sumAxis(a, out, outer, s[axis], inner)
		a = out
		s = append(append(keep, s[:axis]...), s[axis+1:]...)
	}
	return true
}

func (c convSizes) metalParams(parts int) (p metal.Params) {
	hasBias := 0
	if c.bias {
		hasBias = 1
	}
	for i, v := range []int{c.n, c.ic, c.h, c.w, c.oc, c.oh, c.ow, c.kh, c.kw, c.groups, c.pad[0], c.pad[1], c.stride[0], c.stride[1],
		c.dilation[0], c.dilation[1], hasBias, parts} {
		p.U[i] = uint32(v)
	}
	return p
}

func (c convSizes) metalConstants() metal.Constants {
	k := metal.Constants{uint32(c.kh), uint32(c.kw), uint32(c.stride[0]), uint32(c.stride[1])}
	if c.depthwise() && c.oc == c.ic {
		k[4] = 1
	}
	return k
}

func (k *metalKernel) convDiff(op conv2dDiffOp) bool {
	if !k.start() {
		return false
	}
	if op.wrt == 2 { // the bias
		s := k.in[0].Shape()
		t := k.temp(s[0] * s[1])
		if k.err != nil {
			return false
		}
		k.sumAxis(k.a[0], t, s[0]*s[1], s[2]*s[3], 1)
		k.sumRows(t, k.out, s[0])
		return k.err == nil
	}

	im, filter := tensor.Shape(op.shape[:]), k.in[0].Shape()
	if op.wrt == 1 {
		im, filter = filter, im
	}
	c := op.sizes(im, filter)
	if c.patches() {
		return k.convPatchesDiff(c, op.wrt)
	}
	if c.useIm2Col() {
		return k.convIm2ColDiff(c, op.wrt)
	}
	if op.wrt == 0 {
		k.d.RunFor("conv_diff_image", c.metalConstants(), c.metalParams(1), len(k.out), k.a[0], k.a[1], k.out)
		return true
	}
	// Small filters have few elements to compute in parallel, so the sum is cut into parts
	size := len(k.out)
	parts := maxInt(1, minInt(c.n*c.oh/8, 1<<22/size))
	out := k.out
	if parts > 1 {
		out = k.temp(parts * size)
	}
	if k.err != nil {
		return false
	}
	k.d.RunFor("conv_diff_filter", c.metalConstants(), c.metalParams(parts), parts*size, k.a[0], k.a[1], out)
	if parts > 1 {
		k.sumRows(out, k.out, parts)
	}
	return k.err == nil
}

// patches returns whether the convolution is a product of matrices: the patches of the image don't overlap, and have no gaps between them.
func (c convSizes) patches() bool {
	return c.groups == 1 && c.pad == [2]int{0, 0} && c.dilation == [2]int{1, 1} && c.stride == [2]int{c.kh, c.kw}
}

// im2colChunkElems caps temporary im2col scratch per batch chunk (~64 MB of float32).
// Single samples requiring up to im2colSingleMaxElems (~256 MB) still use im2col.
const (
	im2colChunkElems     = 16 << 20
	im2colSingleMaxElems = 64 << 20
)

// useIm2Col reports whether a general groups==1 convolution should run via
// chunked im2col + MPS GEMM instead of the scalar direct kernel.
func (c convSizes) useIm2Col() bool {
	if c.groups != 1 {
		return false
	}
	kDim := c.ic * c.kh * c.kw
	if kDim < 16 && c.oc < 16 {
		return false
	}
	perSample := int64(c.oh) * int64(c.ow) * int64(kDim)
	return perSample > 0 && perSample <= im2colSingleMaxElems
}

func (c convSizes) im2ColChunkSize() int {
	perSample := int64(c.oh) * int64(c.ow) * int64(c.ic*c.kh*c.kw)
	chunkN := int(im2colChunkElems / perSample)
	if chunkN < 1 {
		chunkN = 1
	}
	if chunkN > c.n {
		chunkN = c.n
	}
	return chunkN
}

func (k *metalKernel) convIm2Col(c convSizes) bool {
	chunkN := c.im2ColChunkSize()
	kDim := c.ic * c.kh * c.kw
	area := c.oh * c.ow
	maxM := chunkN * area
	cols, rows := k.temp(maxM*kDim), k.temp(maxM*c.oc)
	if k.err != nil {
		return false
	}
	inSample := c.ic * c.h * c.w
	outSample := c.oc * area
	consts := c.metalConstants()
	for bi := 0; bi < c.n; bi += chunkN {
		cn := minInt(chunkN, c.n-bi)
		sub := c
		sub.n = cn
		m := cn * area
		imSlice := k.a[0][bi*inSample : (bi+cn)*inSample]
		outSlice := k.out[bi*outSample : (bi+cn)*outSample]
		cBuf := cols[:m*kDim]
		rBuf := rows[:m*c.oc]

		k.d.RunFor("im2col", consts, sub.metalParams(1), m*kDim, imSlice, cBuf)
		k.d.Gemm(false, true, m, c.oc, kDim, cBuf, k.a[1], 0, rBuf)
		if c.bias {
			k.d.Run("add_row", metal.Params{U: [20]uint32{uint32(c.oc)}}, c.oc, m, 1, rBuf, k.a[2])
		}
		k.d.Run("transpose", metal.Params{U: [20]uint32{uint32(area * c.oc), 1, uint32(c.ow * c.oc), uint32(c.oc),
			uint32(cn), uint32(c.oc), uint32(c.oh), uint32(c.ow)}}, m*c.oc, 1, 1, rBuf, outSlice)
	}
	return k.err == nil
}

func (k *metalKernel) convIm2ColDiff(c convSizes, wrt int) bool {
	chunkN := c.im2ColChunkSize()
	kDim := c.ic * c.kh * c.kw
	area := c.oh * c.ow
	maxM := chunkN * area
	cols, rows := k.temp(maxM*kDim), k.temp(maxM*c.oc)
	if k.err != nil {
		return false
	}
	inSample := c.ic * c.h * c.w
	gradSample := c.oc * area
	consts := c.metalConstants()
	for bi := 0; bi < c.n; bi += chunkN {
		cn := minInt(chunkN, c.n-bi)
		sub := c
		sub.n = cn
		m := cn * area
		gradSlice := k.a[1][bi*gradSample : (bi+cn)*gradSample]
		cBuf := cols[:m*kDim]
		rBuf := rows[:m*c.oc]

		k.d.Run("transpose", metal.Params{U: [20]uint32{uint32(area * c.oc), uint32(c.ow), 1, uint32(area),
			uint32(cn), uint32(c.oh), uint32(c.ow), uint32(c.oc)}}, m*c.oc, 1, 1, gradSlice, rBuf)
		if wrt == 0 {
			outSlice := k.out[bi*inSample : (bi+cn)*inSample]
			k.d.Gemm(false, false, m, kDim, c.oc, rBuf, k.a[0], 0, cBuf)
			k.d.RunFor("col2im", consts, sub.metalParams(1), len(outSlice), cBuf, outSlice)
		} else {
			imSlice := k.a[0][bi*inSample : (bi+cn)*inSample]
			k.d.RunFor("im2col", consts, sub.metalParams(1), m*kDim, imSlice, cBuf)
			var beta float32
			if bi > 0 {
				beta = 1.0
			}
			k.d.Gemm(true, false, c.oc, kDim, m, rBuf, cBuf, beta, k.out)
		}
	}
	return k.err == nil
}

func (k *metalKernel) dwConvBHWCDiff(op dwConv2dBHWCDiffOp) bool {
	if !k.start() {
		return false
	}
	switch op.wrt {
	case 2: // bias [C] from grad [N, oH, oW, C]
		gSh := k.in[0].Shape()
		if gSh.Dims() != 4 {
			return false
		}
		k.sumRows(k.a[0], k.out, gSh[0]*gSh[1]*gSh[2])
		return k.err == nil

	case 0: // input [N, H, W, C] from grad [N, oH, oW, C] and filter [C, 1, kH, kW]
		gSh, fSh := k.in[0].Shape(), k.in[1].Shape()
		if gSh.Dims() != 4 || fSh.Dims() != 4 {
			return false
		}
		var p metal.Params
		p.U = [20]uint32{
			uint32(op.shape[0]), uint32(op.shape[1]), uint32(op.shape[2]), uint32(op.shape[3]),
			uint32(gSh[1]), uint32(gSh[2]),
			uint32(fSh[2]), uint32(fSh[3]),
			uint32(op.pad[0]), uint32(op.pad[1]),
			uint32(op.stride[0]), uint32(op.stride[1]),
		}
		consts := metal.Constants{uint32(fSh[2]), uint32(fSh[3]), uint32(op.stride[0]), uint32(op.stride[1])}
		k.d.RunFor("dwconv_bhwc_diff_input", consts, p, len(k.out), k.a[0], k.a[1], k.out)
		return k.err == nil

	case 1: // filter [C, 1, kH, kW] from x [N, H, W, C] and grad [N, oH, oW, C]
		xSh, gSh := k.in[0].Shape(), k.in[1].Shape()
		if xSh.Dims() != 4 || gSh.Dims() != 4 {
			return false
		}
		size := len(k.out)
		parts := maxInt(1, minInt(xSh[0]*gSh[1]/4, 1<<20/maxInt(1, size)))
		out := k.out
		if parts > 1 {
			out = k.temp(parts * size)
			if k.err != nil {
				return false
			}
		}
		var p metal.Params
		p.U = [20]uint32{
			uint32(xSh[0]), uint32(xSh[1]), uint32(xSh[2]), uint32(xSh[3]),
			uint32(gSh[1]), uint32(gSh[2]),
			uint32(op.shape[2]), uint32(op.shape[3]),
			uint32(op.pad[0]), uint32(op.pad[1]),
			uint32(op.stride[0]), uint32(op.stride[1]),
			0, uint32(parts),
		}
		consts := metal.Constants{uint32(op.shape[2]), uint32(op.shape[3]), uint32(op.stride[0]), uint32(op.stride[1])}
		k.d.RunFor("dwconv_bhwc_diff_filter", consts, p, parts*size, k.a[0], k.a[1], out)
		if parts > 1 {
			k.sumRows(out, k.out, parts)
		}
		return k.err == nil
	}
	return false
}

// convPatches multiplies the patches (rows of ic·kh·kw elements) with the filter, which yields rows of oc elements.
func (k *metalKernel) convPatches(c convSizes) bool {
	n, size := c.n*c.oh*c.ow, c.ic*c.kh*c.kw
	patches, rows := k.temp(n*size), k.temp(n*c.oc)
	if k.err != nil {
		return false
	}
	k.d.RunFor("image_to_patches", c.metalConstants(), c.metalParams(1), n*size, k.a[0], patches)
	k.d.Gemm(false, true, n, c.oc, size, patches, k.a[1], 0, rows)
	if c.bias {
		k.d.Run("add_row", metal.Params{U: [20]uint32{uint32(c.oc)}}, c.oc, n, 1, rows, k.a[2])
	}
	area := c.oh * c.ow // from (n, oh·ow, oc) to (n, oc, oh, ow)
	k.d.Run("transpose", metal.Params{U: [20]uint32{uint32(area * c.oc), 1, uint32(c.ow * c.oc), uint32(c.oc),
		uint32(c.n), uint32(c.oc), uint32(c.oh), uint32(c.ow)}}, n*c.oc, 1, 1, rows, k.out)
	return true
}

// convPatchesDiff computes the gradient of the image (wrt 0) or the filter from the other one, and the gradient of the result.
func (k *metalKernel) convPatchesDiff(c convSizes, wrt int) bool {
	n, size := c.n*c.oh*c.ow, c.ic*c.kh*c.kw
	patches, rows := k.temp(n*size), k.temp(n*c.oc)
	if k.err != nil {
		return false
	}
	area := c.oh * c.ow // from (n, oc, oh, ow) to (n, oh, ow, oc)
	k.d.Run("transpose", metal.Params{U: [20]uint32{uint32(area * c.oc), uint32(c.ow), 1, uint32(area),
		uint32(c.n), uint32(c.oh), uint32(c.ow), uint32(c.oc)}}, n*c.oc, 1, 1, k.a[1], rows)
	if wrt == 0 {
		k.d.Gemm(false, false, n, size, c.oc, rows, k.a[0], 0, patches)
		k.d.RunFor("patches_to_image", c.metalConstants(), c.metalParams(1), len(k.out), patches, k.out)
		return true
	}
	k.d.RunFor("image_to_patches", c.metalConstants(), c.metalParams(1), n*size, k.a[0], patches)
	k.d.Gemm(true, false, c.oc, size, n, rows, patches, 0, k.out)
	return true
}

var (
	_ eagerDevice      = &metalDevice{}
	_ gradAccumulator  = &metalDevice{}
	_ adamwDevice      = &metalDevice{}
	_ gradClipper      = &metalDevice{}
	_ backwardRecycler = &metalDevice{}
)

// MetalStats describes what a machine from NewMetalMachine did, to find out why it's slow. It needs the build tag metal.
func MetalStats(m *EagerMachine) (string, error) {
	d, ok := m.device.(*metalDevice)
	if !ok {
		return "", errors.New("Not a machine from NewMetalMachine")
	}
	return fmt.Sprintf("waited %d times, %d MB of buffers, ops on the CPU: %v", d.Syncs, d.Allocated>>20, d.onCPU), nil
}
