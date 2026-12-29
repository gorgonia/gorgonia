package gorgonia

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// poolWorker holds per-worker wakeup state padded to its own cache line so
// workers do not contend on shared atomics and inactive workers stay parked.
type poolWorker struct {
	gen      atomic.Uint64
	sleeping atomic.Bool
	wake     chan struct{}
	_        [64]byte
}

// workerPool is a zero-allocation persistent worker pool for parallelFor with
// short spin-waiting before parking, avoiding repeated goroutine spawn and OS
// thread park/unpark overhead during consecutive op executions.
type workerPool struct {
	busy atomic.Int32

	// Job fields written while busy == 1 before waking workers 0..workers-2
	// via their per-worker gen atomic, and read only by participating workers
	// before decrementing rem to 0.
	n        int
	size     int
	fn       func(from, to int)
	next     atomic.Int64
	rem      atomic.Int32
	panicVal atomic.Pointer[any]

	waiterSleeping atomic.Bool
	done           chan struct{}
	spinIters      int

	workers []poolWorker
}

var (
	parPoolOnce sync.Once
	parPool     *workerPool
)

func getParPool() *workerPool {
	parPoolOnce.Do(func() {
		nWorkers := runtime.GOMAXPROCS(0) - 1
		if nWorkers < 1 {
			return
		}
		spin := 16000
		if nWorkers <= 3 {
			spin = 6000
		}
		p := &workerPool{
			done:      make(chan struct{}, 1),
			spinIters: spin,
			workers:   make([]poolWorker, nWorkers),
		}
		for i := range p.workers {
			p.workers[i].wake = make(chan struct{}, 1)
			go p.workerLoop(i)
		}
		parPool = p
	})
	return parPool
}

func (p *workerPool) workerLoop(id int) {
	w := &p.workers[id]
	var lastGen uint64
	for {
		g := w.gen.Load()
		if g == lastGen {
			for s := 0; s < p.spinIters; s++ {
				g = w.gen.Load()
				if g != lastGen {
					break
				}
			}
		}
		if g == lastGen {
			w.sleeping.Store(true)
			g = w.gen.Load()
			if g == lastGen {
				<-w.wake
				g = w.gen.Load()
			}
			w.sleeping.Store(false)
			if g == lastGen {
				continue
			}
		}
		lastGen = g
		p.runWorkerChunks()
	}
}

func (p *workerPool) runWorkerChunks() {
	defer func() {
		if r := recover(); r != nil {
			p.panicVal.CompareAndSwap(nil, &r)
		}
		if p.rem.Add(-1) == 0 {
			if p.waiterSleeping.Load() {
				select {
				case p.done <- struct{}{}:
				default:
				}
			}
		}
	}()
	p.runChunks()
}

func (p *workerPool) runChunks() {
	n, size, fn := p.n, p.size, p.fn
	for {
		to := int(p.next.Add(int64(size)))
		from := to - size
		if from >= n {
			return
		}
		if to > n {
			to = n
		}
		fn(from, to)
	}
}

func (p *workerPool) run(workers, n, size int, fn func(from, to int)) bool {
	if p == nil || workers <= 1 {
		return false
	}
	if !p.busy.CompareAndSwap(0, 1) {
		return false
	}
	if maxW := len(p.workers) + 1; workers > maxW {
		workers = maxW
	}
	p.n = n
	p.size = size
	p.fn = fn
	p.next.Store(0)
	p.rem.Store(int32(workers - 1))
	p.panicVal.Store(nil)
	p.waiterSleeping.Store(false)
	select {
	case <-p.done:
	default:
	}

	var workerPanic *any
	defer func() {
		if p.rem.Load() != 0 {
			for s := 0; s < p.spinIters; s++ {
				if p.rem.Load() == 0 {
					break
				}
			}
			if p.rem.Load() != 0 {
				p.waiterSleeping.Store(true)
				for p.rem.Load() != 0 {
					<-p.done
				}
				p.waiterSleeping.Store(false)
			}
		}
		select {
		case <-p.done:
		default:
		}
		workerPanic = p.panicVal.Swap(nil)
		p.fn = nil
		p.busy.Store(0)
		if workerPanic != nil {
			panic(*workerPanic)
		}
	}()

	for i := 0; i < workers-1; i++ {
		w := &p.workers[i]
		w.gen.Add(1)
		if w.sleeping.Load() {
			select {
			case w.wake <- struct{}{}:
			default:
			}
		}
	}

	p.runChunks()
	return true
}
