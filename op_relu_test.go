package gorgonia

import (
	"math"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestRectifyOp(t *testing.T) {
	t.Run("float32 forward and backward", func(t *testing.T) {
		m := NewEagerMachine()
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{-2, -0.5, 0, 0.5, 1, 3})), RequiresGrad())
		y, err := Rectify(x)
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0, 0, 0.5, 1, 3}, y.Value().(*tensor.Dense).Float32s())

		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6})))
		loss := Must(Sum(Must(HadamardProd(y, w))))
		require.NoError(t, m.Backward(loss))
		grad, err := x.Grad()
		require.NoError(t, err)
		// Canonical >= 0 derivative: x == 0 passes gradient through.
		assert.Equal(t, []float32{0, 0, 3, 4, 5, 6}, grad.(*tensor.Dense).Float32s())
	})

	t.Run("float64 forward and backward", func(t *testing.T) {
		m := NewEagerMachine()
		x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{-1, 0, 2, -3})), RequiresGrad())
		y, err := Rectify(x)
		require.NoError(t, err)
		assert.Equal(t, []float64{0, 0, 2, 0}, y.Value().(*tensor.Dense).Float64s())

		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(4), tensor.WithBacking([]float64{10, 20, 30, 40})))
		require.NoError(t, m.Backward(Must(Sum(Must(HadamardProd(y, w))))))
		grad, err := x.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float64{0, 20, 30, 0}, grad.(*tensor.Dense).Float64s())
	})

	t.Run("scalar float32 and float64", func(t *testing.T) {
		m := NewEagerMachine()
		pos := NewScalar(m.Graph(), Float32, WithValue(float32(2.5)), RequiresGrad())
		neg := NewScalar(m.Graph(), Float64, WithValue(float64(-1.5)), RequiresGrad())

		yp, err := Rectify(pos)
		require.NoError(t, err)
		assert.Equal(t, float32(2.5), yp.Value().Data())

		yn, err := Rectify(neg)
		require.NoError(t, err)
		assert.Equal(t, float64(0), yn.Value().Data())

		require.NoError(t, m.Backward(yp))
		gp, err := pos.Grad()
		require.NoError(t, err)
		assert.Equal(t, float32(1), gp.Data())
	})

	t.Run("tape machine forward and backward", func(t *testing.T) {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithShape(4), tensor.WithBacking([]float32{-1, 0, 2, 3})), WithName("x"))
		y := Must(Rectify(x))
		loss := Must(Sum(y))
		_, err := Grad(loss, x)
		require.NoError(t, err)

		vm := NewTapeMachine(g)
		defer vm.Close()
		require.NoError(t, vm.RunAll())
		assert.Equal(t, []float32{0, 0, 2, 3}, y.Value().(*tensor.Dense).Float32s())
		gx, err := x.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 1, 1}, gx.(*tensor.Dense).Float32s())
	})

	t.Run("lisp machine forward and backward", func(t *testing.T) {
		g := NewGraph()
		x := NodeFromAny(g, tensor.New(tensor.WithShape(4), tensor.WithBacking([]float32{-1, 0, 2, 3})), WithName("x"))
		y := Must(Rectify(x))
		Must(Sum(y))

		vm := NewLispMachine(g)
		defer vm.Close()
		require.NoError(t, vm.RunAll())
		assert.Equal(t, []float32{0, 0, 2, 3}, y.Value().(*tensor.Dense).Float32s())
		gx, err := x.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 1, 1}, gx.(*tensor.Dense).Float32s())
	})

	t.Run("second-order gradient", func(t *testing.T) {
		// f(w) = sum(relu(w^2)^2) = sum(w^4); f'(w) = 4w^3; f''(w) = 12w^2 = [12, 48, 108].
		m := NewEagerMachine()
		w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{1, 2, 3})), RequiresGrad())
		sq := Must(HadamardProd(w, w))
		r := Must(Rectify(sq))
		loss := Must(Sum(Must(HadamardProd(r, r))))
		grads, err := m.Grad(loss, w)
		require.NoError(t, err)
		require.NoError(t, m.Backward(Must(Sum(grads[0]))))
		g2, err := w.Grad()
		require.NoError(t, err)
		assert.InDeltaSlice(t, []float32{12, 48, 108}, g2.(*tensor.Dense).Float32s(), 1e-4)
	})
}

func TestGroupedConv2d_PointwiseFastPath(t *testing.T) {
	// Verify 1x1 stride=1 pad=0 fast path matches explicit matrix multiply
	// both with and without bias, and with groups > 1.
	for _, withBias := range []bool{false, true} {
		for _, groups := range []int{1, 2} {
			m := NewEagerMachine()
			imData := make([]float32, 1*4*3*3)
			for i := range imData {
				imData[i] = float32(i+1) * 0.1
			}
			wData := make([]float32, 6*(4/groups)*1*1)
			for i := range wData {
				wData[i] = float32(i%5-2) * 0.25
			}
			im := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, 4, 3, 3), tensor.WithBacking(imData)), RequiresGrad())
			w := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(6, 4/groups, 1, 1), tensor.WithBacking(wData)), RequiresGrad())
			var bias *Node
			if withBias {
				bias = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(6), tensor.WithBacking([]float32{1, -1, 0.5, 2, -0.5, 3})), RequiresGrad())
			}

			y, err := GroupedConv2d(im, w, bias, []int{0, 0}, []int{1, 1}, nil, groups)
			require.NoError(t, err)

			// Reference computation
			got := y.Value().(*tensor.Dense).Float32s()
			gic, goc := 4/groups, 6/groups
			for g := 0; g < groups; g++ {
				for o := 0; o < goc; o++ {
					oc := g*goc + o
					for p := 0; p < 9; p++ {
						var want float32
						if withBias {
							want = bias.Value().(*tensor.Dense).Float32s()[oc]
						}
						for ic := 0; ic < gic; ic++ {
							want += wData[oc*gic+ic] * imData[(g*gic+ic)*9+p]
						}
						assert.InDelta(t, want, got[oc*9+p], 1e-5)
					}
				}
			}

			require.NoError(t, m.Backward(Must(Sum(y))))
			gw, err := w.Grad()
			require.NoError(t, err)
			assert.Equal(t, w.Shape(), gw.Shape())
		}
	}
}

func TestEagerRelease(t *testing.T) {
	m := NewEagerMachine(EvalMode())
	x := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 4), tensor.WithBacking([]float32{-1, 2, -3, 4, 5, -6, 7, -8})))

	// Outside NoGrad, Release must be a no-op.
	outside, err := Rectify(x)
	require.NoError(t, err)
	Release(outside)
	require.NotNil(t, outside.Value())

	// Inside NoGrad, Release returns the backing slice to m.free so the next op
	// of the same shape reuses it directly.
	require.NoError(t, m.NoGrad(func() error {
		a, err := Rectify(x)
		require.NoError(t, err)
		firstBuf := a.Value().(*tensor.Dense).Float32s()
		Release(a)
		assert.Nil(t, a.Value())

		b, err := Rectify(x)
		require.NoError(t, err)
		secondBuf := b.Value().(*tensor.Dense).Float32s()
		assert.Equal(t, &firstBuf[0], &secondBuf[0], "expected NoGrad op to reuse released buffer")
		assert.Equal(t, []float32{0, 2, 0, 4, 5, 0, 7, 0}, secondBuf)

		// Releasing b and running a slightly smaller shape must reuse the same bucketed slice.
		Release(b)
		smallX := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{-1, 2, -3, 4, 5, -6})))
		c, err := Rectify(smallX)
		require.NoError(t, err)
		thirdBuf := c.Value().(*tensor.Dense).Float32s()
		assert.Equal(t, &firstBuf[0], &thirdBuf[0], "expected slightly smaller shape to reuse bucketed buffer")
		assert.Equal(t, []float32{0, 2, 0, 4, 5, 0}, thirdBuf)

		// Aliasing safety: releasing a node that has a live Reshape view must
		// not recycle the shared backing slice and corrupt the sibling view.
		Release(c)
		orig, err := Rectify(x)
		require.NoError(t, err)
		view, err := Reshape(orig, tensor.Shape{4, 2})
		require.NoError(t, err)
		wantView := append([]float32(nil), view.Value().(*tensor.Dense).Float32s()...)
		Release(orig)

		otherX := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 4), tensor.WithBacking([]float32{9, 9, 9, 9, 9, 9, 9, 9})))
		other, err := Rectify(otherX)
		require.NoError(t, err)
		assert.Equal(t, []float32{9, 9, 9, 9, 9, 9, 9, 9}, other.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, wantView, view.Value().(*tensor.Dense).Float32s(), "sibling view must not be overwritten after releasing aliased node")

		// Input safety: releasing a caller-owned NodeFromAny input must not recycle it.
		userData := []float32{1, 2, 3, 4, 5, 6, 7, 8}
		inNode := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 4), tensor.WithBacking(userData)))
		Release(inNode)
		overwrite, err := Rectify(otherX)
		require.NoError(t, err)
		assert.Equal(t, []float32{9, 9, 9, 9, 9, 9, 9, 9}, overwrite.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6, 7, 8}, userData, "caller-owned input slice must not be recycled")
		return nil
	}))

	// Tracking maps must be cleared on outermost NoGrad exit (no unbounded leak).
	assert.Empty(t, m.origF32)
	assert.Empty(t, m.origF64)
	assert.Empty(t, m.owned)
	assert.Empty(t, m.aliasCount)

	// Pre-NoGrad view safety: a view created before NoGrad must not be corrupted
	// if its parent is passed to Release inside NoGrad.
	preOrig, err := Rectify(x)
	require.NoError(t, err)
	preView, err := Reshape(preOrig, tensor.Shape{4, 2})
	require.NoError(t, err)
	wantPre := append([]float32(nil), preView.Value().(*tensor.Dense).Float32s()...)
	require.NoError(t, m.NoGrad(func() error {
		Release(preOrig)
		otherX := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 4), tensor.WithBacking([]float32{7, 7, 7, 7, 7, 7, 7, 7})))
		_, err := Rectify(otherX)
		return err
	}))
	assert.Equal(t, wantPre, preView.Value().(*tensor.Dense).Float32s())
}

func TestAddReLUAndConv2dReLU(t *testing.T) {
	t.Run("AddReLU forward and backward", func(t *testing.T) {
		m := NewEagerMachine()
		a := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 5), tensor.WithBacking([]float32{-3, -1, 0, 1, 2, -5, 4, -2, 0.5, 3})), RequiresGrad())
		b := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 5), tensor.WithBacking([]float32{1, 1, -0.5, 2, -1, 6, -4, 3, -0.5, 1})), RequiresGrad())
		y, err := AddReLU(a, b)
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 0, 0, 3, 1, 1, 0, 1, 0, 4}, y.Value().(*tensor.Dense).Float32s())

		require.NoError(t, m.Backward(Must(Sum(y))))
		ga, err := a.Grad()
		require.NoError(t, err)
		gb, err := b.Grad()
		require.NoError(t, err)
		assert.Equal(t, []float32{0, 1, 0, 1, 1, 1, 1, 1, 1, 1}, ga.(*tensor.Dense).Float32s())
		assert.Equal(t, []float32{0, 1, 0, 1, 1, 1, 1, 1, 1, 1}, gb.(*tensor.Dense).Float32s())
	})

	t.Run("GroupedConv2dReLU matches Conv2d+Rectify forward and backward", func(t *testing.T) {
		cases := []struct {
			name   string
			ic, oc int
			k      int
			groups int
		}{
			{"pointwise_1x1", 3, 4, 1, 1},
			{"standard_3x3", 3, 4, 3, 1},
			{"depthwise_3x3", 4, 4, 3, 4},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				imData := make([]float32, 1*tc.ic*6*6)
				for i := range imData {
					imData[i] = float32(i%7-3) * 0.31
				}
				wData := make([]float32, tc.oc*(tc.ic/tc.groups)*tc.k*tc.k)
				for i := range wData {
					wData[i] = float32(i%5-2) * 0.23
				}
				bData := []float32{-0.5, 0.2, -0.1, 0.4}
				pad := []int{tc.k / 2, tc.k / 2}

				// Separate Conv2d + Rectify
				mRef := NewEagerMachine()
				imRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(1, tc.ic, 6, 6), tensor.WithBacking(append([]float32(nil), imData...))), RequiresGrad())
				wRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(tc.oc, tc.ic/tc.groups, tc.k, tc.k), tensor.WithBacking(append([]float32(nil), wData...))), RequiresGrad())
				bRef := NodeFromAny(mRef.Graph(), tensor.New(tensor.WithShape(tc.oc), tensor.WithBacking(append([]float32(nil), bData...))), RequiresGrad())
				cRef, err := GroupedConv2d(imRef, wRef, bRef, pad, []int{1, 1}, nil, tc.groups)
				require.NoError(t, err)
				want, err := Rectify(cRef)
				require.NoError(t, err)
				require.NoError(t, mRef.Backward(Must(Sum(want))))

				// Fused GroupedConv2dReLU
				mGot := NewEagerMachine()
				imGot := NodeFromAny(mGot.Graph(), tensor.New(tensor.WithShape(1, tc.ic, 6, 6), tensor.WithBacking(imData)), RequiresGrad())
				wGot := NodeFromAny(mGot.Graph(), tensor.New(tensor.WithShape(tc.oc, tc.ic/tc.groups, tc.k, tc.k), tensor.WithBacking(wData)), RequiresGrad())
				bGot := NodeFromAny(mGot.Graph(), tensor.New(tensor.WithShape(tc.oc), tensor.WithBacking(bData)), RequiresGrad())
				got, err := GroupedConv2dReLU(imGot, wGot, bGot, pad, []int{1, 1}, nil, tc.groups)
				require.NoError(t, err)
				require.NoError(t, mGot.Backward(Must(Sum(got))))

				assert.InDeltaSlice(t, want.Value().(*tensor.Dense).Float32s(), got.Value().(*tensor.Dense).Float32s(), 1e-5)
				for _, pair := range [][2]*Node{{imRef, imGot}, {wRef, wGot}, {bRef, bGot}} {
					gWant, err := pair[0].Grad()
					require.NoError(t, err)
					gGot, err := pair[1].Grad()
					require.NoError(t, err)
					assert.InDeltaSlice(t, gWant.(*tensor.Dense).Float32s(), gGot.(*tensor.Dense).Float32s(), 1e-4)
				}
			})
		}
	})
}

func TestWorkerPoolPanicRecovery(t *testing.T) {
	func() {
		defer func() { _ = recover() }()
		parallelFor(100, 1, func(from, to int) {
			if from == 0 {
				panic("simulated caller panic")
			}
		})
	}()
	// Pool must still be usable after a recovered panic.
	var sum atomic.Int64
	parallelFor(200, 10, func(from, to int) {
		for i := from; i < to; i++ {
			sum.Add(1)
		}
	})
	assert.Equal(t, int64(200), sum.Load())
}

func TestParallelForConcurrent(t *testing.T) {
	const (
		callers = 8
		n       = 2000
	)
	var wg sync.WaitGroup
	wg.Add(callers)
	for g := 0; g < callers; g++ {
		grain := 1 + (g * 7)
		go func(gr int) {
			defer wg.Done()
			counts := make([]atomic.Int32, n)
			parallelFor(n, gr, func(from, to int) {
				for i := from; i < to; i++ {
					counts[i].Add(1)
				}
			})
			for i := 0; i < n; i++ {
				if c := counts[i].Load(); c != 1 {
					t.Errorf("grain=%d idx=%d visited %d times, want 1", gr, i, c)
					return
				}
			}
		}(grain)
	}
	wg.Wait()
}

func TestMaxPool2D3x3(t *testing.T) {
	run := func(t *testing.T, f64 bool, pad, stride []int, h, w int) {
		t.Helper()
		m := NewEagerMachine()
		inSize := 2 * 2 * h * w
		var x *Node
		inF64 := make([]float64, inSize)
		for i := range inF64 {
			inF64[i] = float64((i*17)%29-14) * 0.25
		}
		if f64 {
			x = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 2, h, w), tensor.WithBacking(append([]float64(nil), inF64...))), RequiresGrad())
		} else {
			inF32 := make([]float32, inSize)
			for i, v := range inF64 {
				inF32[i] = float32(v)
			}
			x = NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(2, 2, h, w), tensor.WithBacking(inF32)), RequiresGrad())
		}

		y, err := MaxPool2D(x, tensor.Shape{3, 3}, pad, stride)
		require.NoError(t, err)

		oh, ow := y.Shape()[2], y.Shape()[3]
		wantOut := make([]float64, 2*2*oh*ow)
		wantGrad := make([]float64, inSize)
		for n := 0; n < 2; n++ {
			for c := 0; c < 2; c++ {
				inBase := (n*2 + c) * h * w
				outBase := (n*2 + c) * oh * ow
				for oy := 0; oy < oh; oy++ {
					for ox := 0; ox < ow; ox++ {
						best := math.Inf(-1)
						bestIdx := -1
						for ky := 0; ky < 3; ky++ {
							iy := oy*stride[0] - pad[0] + ky
							if iy < 0 || iy >= h {
								continue
							}
							for kx := 0; kx < 3; kx++ {
								ix := ox*stride[1] - pad[1] + kx
								if ix < 0 || ix >= w {
									continue
								}
								idx := iy*w + ix
								if v := inF64[inBase+idx]; v > best {
									best = v
									bestIdx = idx
								}
							}
						}
						if bestIdx >= 0 {
							wantOut[outBase+oy*ow+ox] = best
							wantGrad[inBase+bestIdx] += 1.0
						}
					}
				}
			}
		}

		require.NoError(t, m.Backward(Must(Sum(y))))
		gx, err := x.Grad()
		require.NoError(t, err)
		if f64 {
			assert.InDeltaSlice(t, wantOut, y.Value().(*tensor.Dense).Float64s(), 1e-12)
			assert.InDeltaSlice(t, wantGrad, gx.(*tensor.Dense).Float64s(), 1e-12)
		} else {
			gotOut := y.Value().(*tensor.Dense).Float32s()
			gotGrad := gx.(*tensor.Dense).Float32s()
			for i := range wantOut {
				assert.InDelta(t, wantOut[i], float64(gotOut[i]), 1e-5)
			}
			for i := range wantGrad {
				assert.InDelta(t, wantGrad[i], float64(gotGrad[i]), 1e-5)
			}
		}
	}

	t.Run("f32 stride1 pad1 interior+border", func(t *testing.T) { run(t, false, []int{1, 1}, []int{1, 1}, 6, 7) })
	t.Run("f32 stride2 pad1", func(t *testing.T) { run(t, false, []int{1, 1}, []int{2, 2}, 7, 8) })
	t.Run("f32 asymmetric pad", func(t *testing.T) { run(t, false, []int{1, 0}, []int{1, 1}, 5, 5) })
	t.Run("f64 stride1 pad1", func(t *testing.T) { run(t, true, []int{1, 1}, []int{1, 1}, 6, 7) })
	t.Run("f64 asymmetric pad", func(t *testing.T) { run(t, true, []int{0, 1}, []int{1, 2}, 5, 6) })
}

func TestGroupedConv2dStripTiled(t *testing.T) {
	// ks * oh * ow = (16 * 3 * 3) * (128 * 128) = 2,359,296 > maxColsElems (2<<20 = 2,097,152),
	// exercising multi-strip im2colsStrip and strided GEMM across padded row boundaries.
	const (
		ic, oc = 16, 4
		h, w   = 128, 128
		kh, kw = 3, 3
		pad    = 1
	)
	imData := make([]float32, ic*h*w)
	for i := range imData {
		imData[i] = float32((i*13)%19-9) * 0.05
	}
	wData := make([]float32, oc*ic*kh*kw)
	for i := range wData {
		wData[i] = float32((i*7)%11-5) * 0.05
	}
	bData := []float32{-0.2, 0.3, -0.1, 0.5}

	m := NewEagerMachine(EvalMode())
	im := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(1, ic, h, w), tensor.WithBacking(imData)))
	filt := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(oc, ic, kh, kw), tensor.WithBacking(wData)))
	bias := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(oc), tensor.WithBacking(bData)))

	y, err := GroupedConv2d(im, filt, bias, []int{pad, pad}, []int{1, 1}, nil, 1)
	require.NoError(t, err)
	yRelu, err := GroupedConv2dReLU(im, filt, bias, []int{pad, pad}, []int{1, 1}, nil, 1)
	require.NoError(t, err)

	got := y.Value().(*tensor.Dense).Float32s()
	gotRelu := yRelu.Value().(*tensor.Dense).Float32s()

	// Spot-check top border, strip boundary rows, and bottom border against direct convolution.
	checkRows := []int{0, 1, 112, 113, 114, 115, 126, 127}
	checkCols := []int{0, 1, 63, 126, 127}
	for o := 0; o < oc; o++ {
		for _, oy := range checkRows {
			for _, ox := range checkCols {
				want := bData[o]
				for c := 0; c < ic; c++ {
					for ky := 0; ky < kh; ky++ {
						iy := oy - pad + ky
						if iy < 0 || iy >= h {
							continue
						}
						for kx := 0; kx < kw; kx++ {
							ix := ox - pad + kx
							if ix < 0 || ix >= w {
								continue
							}
							want += wData[((o*ic+c)*kh+ky)*kw+kx] * imData[(c*h+iy)*w+ix]
						}
					}
				}
				idx := (o*h+oy)*w + ox
				assert.InDelta(t, want, got[idx], 1e-4, "conv o=%d y=%d x=%d", o, oy, ox)
				wantR := want
				if wantR < 0 {
					wantR = 0
				}
				assert.InDelta(t, wantR, gotRelu[idx], 1e-4, "convReLU o=%d y=%d x=%d", o, oy, ox)
			}
		}
	}
}
