package gorgonia

import (
	"github.com/pkg/errors"
	"gorgonia.org/tensor"
)

// eagerDevice executes operations of an EagerMachine somewhere else than on the CPU. It can do so asynchronously.
// The values it returns are in memory that the CPU can access after sync.
type eagerDevice interface {
	// do starts to execute the op of n. It returns nil if it doesn't support the op or its inputs.
	do(n *Node, inputs []Value, inBackward bool) (Value, error)
	// sync waits until all values are computed.
	sync() error
	// lastErr returns any error already recorded by the device without waiting.
	lastErr() error
	// move returns a copy of v in the memory of the device.
	move(v Value) (Value, error)
	// recycle is called at the end of Backward, when nothing uses its intermediate results anymore.
	recycle()
	// reset releases pooled device memory so it can be reclaimed.
	reset()
	// close waits for queued work and releases device resources.
	close() error
}

// gradAccumulator is optionally implemented by an eagerDevice to accumulate and zero parameter gradients on the device.
type gradAccumulator interface {
	accumulateGrad(dst, grad Value) (Value, error)
	zeroGrad(v Value) bool
}

// adamwDevice is optionally implemented by an eagerDevice to run AdamW updates on the device.
type adamwDevice interface {
	eagerDevice
	adamwStep(a *AdamW, w, g, m, v *tensor.Dense) (bool, error)
}

// gradClipper is optionally implemented by an eagerDevice to compute global
// gradient L2 norm and scale gradients in place on the device.
type gradClipper interface {
	eagerDevice
	clipGradNorm(grads []*tensor.Dense, maxNorm float64) (totalNorm float64, handled bool, err error)
}

// backwardRecycler is optionally implemented by an eagerDevice to immediately
// reclaim intermediate backward buffers whose gradient nodes are no longer live.
type backwardRecycler interface {
	trackedBackwardRange(v Value) (start, end uintptr, ok bool)
	freeBackward(v Value)
}

// Sync waits until all queued operations on the machine's device have finished, and returns any error from the device.
// It is a no-op on the CPU.
func (m *EagerMachine) Sync() error {
	if m.device == nil {
		return nil
	}
	return m.device.sync()
}

// ToDevice moves the values of nodes, for instance the weights of a model, to memory that the device of this machine can access.
// Values that aren't there are copied each time that the device needs them. It does nothing if the machine uses the CPU.
//
// The nodes get new values: changes to the old ones have no effect on them.
func (m *EagerMachine) ToDevice(nodes ...*Node) error {
	if m.device == nil {
		return nil
	}
	for _, n := range nodes {
		v, err := m.device.move(n.Value())
		if err != nil {
			return errors.Wrapf(err, "Failed to move the value of %v", n)
		}
		if dv, ok := n.boundTo.(*dualValue); ok {
			dv.Value = v
		} else {
			n.boundTo = v
		}
	}
	return nil
}

// doOnDevice executes the op of n on the device, or on the CPU if the device doesn't support it.
func (m *EagerMachine) doOnDevice(n *Node, inputs []Value) (Value, error) {
	v, err := m.device.do(n, inputs, m.inBackward)
	if v != nil || err != nil {
		return v, err
	}
	if readsElements(n.op, inputs) {
		if err := m.device.sync(); err != nil {
			return nil, err
		}
	}
	return m.do(n, inputs)
}

// readsElements returns whether an op needs the elements of any tensor.
func readsElements(op Op, inputs []Value) bool {
	switch op.(type) {
	case reshapeOp, sizeOp:
		return false
	}
	for _, v := range inputs {
		if _, ok := v.(Scalar); !ok {
			return true
		}
	}
	return false
}

// sync waits for the device that computed n, returning any device error.
func (n *Node) sync() error {
	if n.isEager() && n.g.eager.device != nil {
		return n.g.eager.device.sync()
	}
	return nil
}

// weightGradNoSync returns the node's value and gradient without syncing its device
// when n belongs to an EagerMachine with an AdamW-capable device.
func (n *Node) weightGradNoSync() (weights, grad Value, dev adamwDevice, ok bool, err error) {
	if !n.isEager() {
		return nil, nil, nil, false, nil
	}
	ad, isAdamW := n.g.eager.device.(adamwDevice)
	if !isAdamW {
		return nil, nil, nil, false, nil
	}
	if err := ad.lastErr(); err != nil {
		return nil, nil, ad, true, err
	}
	weights = n.value()
	if dv, hasDV := n.boundTo.(*dualValue); hasDV && dv.d != nil {
		return weights, dv.d, ad, true, nil
	}
	return weights, nil, ad, true, errors.Errorf("No Grad found for %v", n.Name())
}

// wait makes sure that the CPU can access the values of n.
func (n *Node) wait() {
	if err := n.sync(); err != nil {
		panic(err) // Value has no error return
	}
}
