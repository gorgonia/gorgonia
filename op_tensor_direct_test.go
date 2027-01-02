package gorgonia

import (
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestSliceOp_UsePreallocDo(t *testing.T) {
	x := tensor.New(tensor.WithShape(3, 4, 5), tensor.WithBacking(tensor.Range(Float32, 0, 60)))
	transposed := tensor.New(tensor.WithShape(5, 4, 3), tensor.WithBacking(tensor.Range(Float32, 0, 60)))
	require.NoError(t, transposed.T(2, 1, 0))
	for _, in := range []*tensor.Dense{x, transposed} {
		for along, size := range in.Shape() {
			for _, s := range []tensor.Slice{nil, S(0), S(1), S(1, 3), S(0, size), S(0, size, 2)} {
				op := newSliceOp(s, along, 3)
				t.Run(fmt.Sprintf("%v %v", op, in.Strides()), func(t *testing.T) {
					expected, err := op.Do(in)
					require.NoError(t, err)
					prealloc := tensor.New(tensor.WithShape(expected.Shape().Clone()...), tensor.Of(Float32))
					require.NoError(t, prealloc.Memset(float32(-1)))
					actual, err := op.UsePreallocDo(prealloc, in)
					require.NoError(t, err)
					require.Equal(t, expected.Shape(), actual.Shape())
					require.Equal(t, expected.Data(), actual.Data())
					if in == x {
						require.True(t, actual == Value(prealloc))
					}
				})
			}
		}
	}

	// a single element is a scalar
	v, err := newSliceOp(S(1), 0, 1).UsePreallocDo(NewF32(0), tensor.New(tensor.WithBacking([]float32{1, 2, 3})))
	require.NoError(t, err)
	require.Equal(t, float32(2), v.Data())
}

func TestTransposeOp_direct(t *testing.T) {
	for _, dt := range []tensor.Dtype{Float32, Float64, Int} {
		for _, pattern := range [][]int{{0, 2, 3, 1}, {0, 3, 1, 2}, {0, 1, 3, 2}, {3, 2, 1, 0}} {
			t.Run(fmt.Sprintf("%v %v", dt, pattern), func(t *testing.T) {
				x := tensor.New(tensor.WithShape(2, 3, 4, 5), tensor.WithBacking(tensor.Range(dt, 0, 120)))
				y, err := transposeOp{pattern: pattern, d: 4}.Do(x)
				require.NoError(t, err)
				at := make([]int, 4)
				for i := 0; i < 120; i++ {
					from := []int{i / 60, i / 20 % 3, i / 5 % 4, i % 5}
					for j, p := range pattern {
						at[j] = from[p]
					}
					v, err := y.(*tensor.Dense).At(at...)
					require.NoError(t, err)
					require.Equal(t, i, int(reflect.ValueOf(v).Convert(reflect.TypeOf(0)).Int()))
				}
			})
		}
	}

	// A preallocated buffer with the same element count but wrong shape must not be accepted.
	x := tensor.New(tensor.WithShape(2, 3, 4, 5), tensor.WithBacking(tensor.Range(Float32, 0, 120)))
	wrongShape := tensor.New(tensor.WithShape(2, 3, 4, 5), tensor.Of(Float32))
	y, err := transposeOp{pattern: []int{0, 2, 3, 1}, d: 4}.UsePreallocDo(wrongShape, x)
	require.NoError(t, err)
	require.Equal(t, tensor.Shape{2, 4, 5, 3}, y.Shape())
}

// The elements are the same as those that tensor finds one by one, and the memory is the one that was passed in.
func TestTransposeOp_anyPattern(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	r := rand.New(rand.NewSource(1))
	shapes := []tensor.Shape{{1, 7}, {7, 1}, {150, 170}, {16, 33}, {70, 256}, {1, 40, 32, 16}, {15, 300}, {64, 3}, {20, 50, 40}, {3, 1, 5}, {40, 30, 50}, {1, 1, 1}, {2, 3, 4, 5}, {30, 1, 40, 33}, {2, 3, 1, 4, 5}, {2, 3, 2, 3, 2, 3}}
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		for _, shape := range shapes {
			for i := 0; i < 6; i++ {
				pattern := r.Perm(len(shape))
				if monotonic, incr1 := tensor.IsMonotonicInts(pattern); monotonic && incr1 {
					continue
				}
				op := transposeOp{pattern: pattern, d: len(shape)}
				x := tensor.New(tensor.WithShape(shape...), tensor.WithBacking(tensor.Range(dt, 0, shape.TotalSize())))
				view, err := tensor.T(x, pattern...)
				require.NoError(t, err)
				var want []interface{}
				it := view.Iterator()
				for at, err := it.Start(); err == nil; at, err = it.Next() {
					want = append(want, x.Get(at))
				}

				prealloc := tensor.New(tensor.WithShape(view.Shape().Clone()...), tensor.Of(dt))
				require.NoError(t, prealloc.Memset(reflect.ValueOf(-1).Convert(dt.Type).Interface()))
				y, err := op.UsePreallocDo(prealloc, x)
				require.NoError(t, err)
				require.True(t, y == Value(prealloc), "%v %v", shape, pattern)
				z, err := op.Do(x)
				require.NoError(t, err)
				for j, w := range want {
					require.Equal(t, w, prealloc.Get(j), "%v %v, element %d", shape, pattern, j)
					require.Equal(t, w, z.(*tensor.Dense).Get(j), "%v %v, element %d", shape, pattern, j)
				}
			}
		}
	}
}

// All types without pointers go to the memory that was passed in, also in a machine that reuses it.
func TestTransposeOp_types(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.Bool, tensor.Int, tensor.Int8, tensor.Int16, tensor.Int32, tensor.Int64, tensor.Uint, tensor.Uint8,
		tensor.Uint16, tensor.Uint32, tensor.Uint64, Float32, Float64, tensor.Complex64, tensor.Complex128} {
		t.Run(dt.String(), func(t *testing.T) {
			x := tensor.New(tensor.WithShape(3, 4, 5), tensor.Of(dt))
			for i := 0; i < 60; i++ {
				switch v := reflect.New(dt.Type).Elem(); v.Kind() {
				case reflect.Bool:
					x.Set(i, i%7 < 3)
				case reflect.Complex64, reflect.Complex128:
					v.SetComplex(complex(float64(i), 1))
					x.Set(i, v.Interface())
				default:
					x.Set(i, reflect.ValueOf(i).Convert(dt.Type).Interface())
				}
			}
			check := func(y Value) {
				require.Equal(t, tensor.Shape{5, 3, 4}, y.Shape())
				for i := 0; i < 60; i++ {
					require.Equal(t, x.Get(i), y.(*tensor.Dense).Get(i%5*12+i/5), "element %d", i)
				}
			}
			prealloc := tensor.New(tensor.WithShape(5, 3, 4), tensor.Of(dt))
			y, err := transposeOp{pattern: []int{2, 0, 1}, d: 3}.UsePreallocDo(prealloc, x)
			require.NoError(t, err)
			require.True(t, y == Value(prealloc))
			check(y)

			g := NewGraph()
			n := NodeFromAny(g, x, WithName("x"))
			out := Must(Transpose(Must(Transpose(Must(Transpose(n, 2, 0, 1)), 1, 2, 0)), 2, 0, 1))
			m := NewTapeMachine(g, WithMemoryReuse(out), WithResultReuse())
			defer m.Close()
			for i := 0; i < 3; i++ {
				require.NoError(t, m.RunAll())
				check(out.Value())
				m.Reset()
			}
		})
	}

	for _, shape := range []tensor.Shape{{0, 3}, {3, 0}} {
		for _, dt := range []tensor.Dtype{Float32, tensor.Int64} {
			y, err := transposeOp{pattern: []int{1, 0}, d: 2}.Do(tensor.New(tensor.WithShape(shape...), tensor.Of(dt)))
			require.NoError(t, err)
			require.Equal(t, tensor.Shape{shape[1], shape[0]}, y.Shape())
		}
	}

	// Strings have pointers, which only work in memory of their own
	x := tensor.New(tensor.WithShape(2, 2), tensor.WithBacking([]string{"a", "b", "c", "d"}))
	y, err := transposeOp{pattern: []int{1, 0}, d: 2}.Do(x)
	require.NoError(t, err)
	require.Equal(t, []string{"a", "c", "b", "d"}, y.Data())
}

// Neither result shares memory with the input, not even if it consists of all elements.
func TestSliceOp_ownMemory(t *testing.T) {
	for _, x := range []*tensor.Dense{
		tensor.New(tensor.WithShape(3, 4), tensor.WithBacking(tensor.Range(Float32, 0, 12))),
		tensor.New(tensor.WithShape(3, 4), tensor.WithBacking(tensor.Range(Int, 0, 12))),
	} {
		for _, s := range []tensor.Slice{nil, S(0, 3), S(0, 2), S(1)} {
			op := newSliceOp(s, 0, 2)
			shape, err := op.InferShape(x.Shape())
			require.NoError(t, err)
			for _, prealloc := range []*tensor.Dense{tensor.New(tensor.WithShape(shape...), tensor.Of(x.Dtype())), tensor.New(tensor.WithShape(9, 9), tensor.Of(x.Dtype()))} {
				y, err := op.UsePreallocDo(prealloc, x)
				require.NoError(t, err)
				first := x.Get(0)
				require.NoError(t, y.(*tensor.Dense).Memset(reflect.Zero(x.Dtype().Type).Interface()))
				require.Equal(t, first, x.Get(0))
				require.Equal(t, 1, reflect.ValueOf(x.Get(1)).Convert(reflect.TypeOf(0)).Interface())
			}
		}
	}
}

// Axes that are not sliced don't need an op, except for the last one, whose node is returned
func TestSlice_nil(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(2, 3, 4), tensor.WithBacking(tensor.Range(Float32, 0, 24))), WithName("x"))
	a := Must(Slice(x, nil, nil, S(1, 3)))
	b := Must(Slice(x, S(1), nil, S(2)))
	c := Must(Slice(x, nil))
	require.Len(t, g.AllNodes(), 5)
	m := NewTapeMachine(g, WithMemoryReuse(a, b, c), WithResultReuse())
	defer m.Close()
	m.mem.onRecycle = poison
	for i := 0; i < 3; i++ {
		require.NoError(t, m.RunAll())
		require.Equal(t, []float32{1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22}, a.Value().Data())
		require.Equal(t, tensor.Shape{3}, b.Shape())
		require.Equal(t, []float32{14, 18, 22}, b.Value().Data())
		require.Equal(t, x.Value().Data(), c.Value().Data())
		m.Reset()
	}
}

// The machine gets its memory back if an op can't write to it, because of how its input is laid out.
func TestEagerMachine_otherLayouts(t *testing.T) {
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		for name, layout := range map[string]func(size int) *tensor.Dense{
			"transposed": func(size int) *tensor.Dense {
				x := tensor.New(tensor.WithShape(5, size), tensor.WithBacking(tensor.Range(dt, 0, 5*size)))
				require.NoError(t, x.T(1, 0))
				return x
			},
			"column-major": func(size int) *tensor.Dense {
				return tensor.New(tensor.WithShape(size, 5), tensor.AsFortran(tensor.Range(dt, 0, 5*size)))
			},
		} {
			for op, f := range map[string]func(x *Node) (*Node, error){
				"transpose": func(x *Node) (*Node, error) { return Transpose(x, 1, 0) },
				"slice":     func(x *Node) (*Node, error) { return Slice(x, S(0, 3)) },
			} {
				t.Run(fmt.Sprintf("%v %v %v", dt, name, op), func(t *testing.T) {
					m := NewEagerMachine()
					defer m.Close()
					require.NoError(t, m.NoGrad(func() error {
						first := Must(Transpose(NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(100, 5), tensor.Of(dt))), 1, 0))
						m.Release(first)
						for i := 0; i < 20; i++ {
							size := 100 - i%2*10
							y, err := f(NodeFromAny(m.Graph(), layout(size)))
							require.NoError(t, err)
							at, want := []int{2, 1}, size+2
							if name == "column-major" {
								want = 2*5 + 1
							}
							if op == "transpose" {
								at = []int{1, 2}
							}
							got, err := y.Value().(*tensor.Dense).At(at...)
							require.NoError(t, err)
							require.EqualValues(t, want, got)
							m.Release(y)
							require.Nil(t, y.origBuf)
							seenF32 := make(map[*float32]struct{})
							buffers := 0
							for _, l := range m.freeF32 {
								for _, s := range l {
									if len(s) > 0 {
										_, dup := seenF32[&s[0]]
										require.False(t, dup, "duplicate float32 buffer in pool")
										seenF32[&s[0]] = struct{}{}
									}
								}
								buffers += len(l)
							}
							seenF64 := make(map[*float64]struct{})
							for _, l := range m.freeF64 {
								for _, s := range l {
									if len(s) > 0 {
										_, dup := seenF64[&s[0]]
										require.False(t, dup, "duplicate float64 buffer in pool")
										seenF64[&s[0]] = struct{}{}
									}
								}
								buffers += len(l)
							}
							require.NotZero(t, buffers)
						}
						return nil
					}))
				})
			}
		}
	}
}

type countingEngine struct {
	StandardEngine
	transposes *int
}

func (e countingEngine) Transpose(t tensor.Tensor, expStrides []int) error {
	*e.transposes++
	return e.StandardEngine.Transpose(t, expStrides)
}

// An engine's own Transpose is used, for example because the memory isn't accessible to Go.
func TestTransposeOp_customEngine(t *testing.T) {
	count := 0
	x := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6}), tensor.WithEngine(countingEngine{transposes: &count}))
	op := transposeOp{pattern: []int{1, 0}, d: 2}
	for i, f := range []func() (Value, error){
		func() (Value, error) { return op.Do(x) },
		func() (Value, error) {
			return op.UsePreallocDo(tensor.New(tensor.WithShape(3, 2), tensor.Of(Float32)), x)
		},
	} {
		y, err := f()
		require.NoError(t, err)
		require.Equal(t, []float32{1, 4, 2, 5, 3, 6}, y.Data())
		require.Equal(t, i+1, count)
	}
}

func benchmarkTensorOp(b *testing.B, f func(x *Node) (*Node, error)) {
	g := NewGraph()
	if _, err := f(NodeFromAny(g, tensor.New(tensor.WithShape(1, 64, 64, 64), tensor.Of(Float32)))); err != nil {
		b.Fatal(err)
	}
	m := NewTapeMachine(g)
	defer m.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := m.RunAll(); err != nil {
			b.Fatal(err)
		}
		m.Reset()
	}
}

func BenchmarkSlice(b *testing.B) {
	benchmarkTensorOp(b, func(x *Node) (*Node, error) { return Slice(x, nil, nil, S(8, 56)) })
}

func BenchmarkTranspose(b *testing.B) {
	benchmarkTensorOp(b, func(x *Node) (*Node, error) { return Transpose(x, 0, 2, 3, 1) })
}

// otherMemoryEngine has memory that Go can't access.
type otherMemoryEngine struct{ tensor.StdEng }

func (otherMemoryEngine) AllocAccessible() bool { return false }

// A slice that can't be copied is an error. It used to be a tensor with zeros.
func TestSliceOp_inaccessibleMemory(t *testing.T) {
	masked := tensor.New(tensor.WithShape(4, 8), tensor.WithBacking(tensor.Range(tensor.Float32, 0, 32), make([]bool, 32)))
	colMajor := tensor.New(tensor.WithShape(4, 8), tensor.Of(tensor.Float32), tensor.AsFortran(nil))
	for name, v := range map[string]*tensor.Dense{"masked": masked, "column-major": colMajor} {
		g := NewGraph()
		x := NodeFromAny(g, v, WithName("x"))
		if _, err := Slice(x, nil, S(1, 5)); err != nil {
			t.Fatal(err)
		}
		m := NewTapeMachine(g, WithEngine(otherMemoryEngine{}))
		if err := m.RunAll(); err == nil {
			t.Errorf("%v: expected an error", name)
		}
		m.Close()
	}
}

// There is nothing to copy for a tensor without elements.
func TestSliceOp_inaccessibleEmpty(t *testing.T) {
	x := NewMatrix(NewGraph(), Float32, WithShape(0, 8), WithName("x"))
	y, err := Slice(x, nil, S(1, 5))
	if err != nil {
		t.Fatal(err)
	}
	v, err := y.op.Do(tensor.New(tensor.WithEngine(otherMemoryEngine{}), tensor.WithShape(0, 8), tensor.Of(tensor.Float32)))
	if err != nil {
		t.Fatal(err)
	}
	if !v.Shape().Eq(tensor.Shape{0, 4}) {
		t.Errorf("got shape %v", v.Shape())
	}
}

// failingPreallocOp is an OwnsResultOp whose UsePreallocDo always returns an
// error, exercising EagerMachine.do's fallback and single buffer-return path.
type failingPreallocOp struct{ reluOp }

func (failingPreallocOp) OwnsResult() bool { return true }
func (failingPreallocOp) UsePreallocDo(prealloc Value, inputs ...Value) (Value, error) {
	return nil, errors.New("prealloc rejected")
}

func TestEagerNoGradPreallocErrorNoDoubleReturn(t *testing.T) {
	m := NewEagerMachine(EvalMode(), WithSerialOps())
	defer m.Close()
	g := m.Graph()
	require.NoError(t, m.NoGrad(func() error {
		x := NodeFromAny(g, tensor.New(tensor.WithShape(64), tensor.WithBacking(tensor.Range(Float32, 1, 65))))
		seed, err := SiLU(x)
		if err != nil {
			return err
		}
		Release(seed)

		// Triggers UsePreallocDo error -> Do fallback; borrowed buffer must return once, not twice.
		y, err := ApplyOp(failingPreallocOp{}, x)
		if err != nil {
			return err
		}
		// Two subsequent live nodes must never alias the same backing slice.
		a, err := Add(x, x)
		if err != nil {
			return err
		}
		b, err := HadamardProd(x, x)
		if err != nil {
			return err
		}
		require.NotEqual(t, denseBasePtr(a.Value()), denseBasePtr(b.Value()))
		require.Equal(t, float32(2), a.Value().(*tensor.Dense).Float32s()[0])
		require.Equal(t, float32(1), b.Value().(*tensor.Dense).Float32s()[0])
		Release(y, a, b)
		return nil
	}))
}

func TestStandardEngineColumnMajorTranspose(t *testing.T) {
	for _, dt := range []tensor.Dtype{Float32, Float64} {
		x := tensor.New(tensor.WithShape(3, 4), tensor.AsFortran(tensor.Range(dt, 0, 12)), tensor.WithEngine(StandardEngine{}))
		want := tensor.New(tensor.WithShape(3, 4), tensor.AsFortran(tensor.Range(dt, 0, 12)))
		got, err := tensor.Transpose(x, 1, 0)
		require.NoError(t, err)
		exp, err := tensor.Transpose(want, 1, 0)
		require.NoError(t, err)
		require.Equal(t, exp.Shape(), got.Shape())
		for i := 0; i < 4; i++ {
			for j := 0; j < 3; j++ {
				gv, err := got.At(i, j)
				require.NoError(t, err)
				ev, err := exp.At(i, j)
				require.NoError(t, err)
				require.Equal(t, ev, gv)
			}
		}
	}
}
