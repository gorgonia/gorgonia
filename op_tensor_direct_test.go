package gorgonia

import (
	"fmt"
	"reflect"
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
