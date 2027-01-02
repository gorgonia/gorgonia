package gorgonia

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// Transpose and Reshape give the same result for tensors whose elements are in memory in another order, or have gaps in between.
func TestTransposeReshape_order(t *testing.T) {
	sh := tensor.Shape{2, 3, 4}
	for _, dt := range []tensor.Dtype{Float32, Float64, tensor.Int, tensor.Int8, tensor.Int64, tensor.Uint8, tensor.Uint16, tensor.Bool, tensor.Complex64, tensor.String} {
		// each tensor has the same elements at the same coordinates
		fill := func(x *tensor.Dense) *tensor.Dense {
			for i := 0; i < 24; i++ {
				var v interface{} = i%5 < 2
				if dt == tensor.String {
					v = strings.Repeat("s", i+1)
				} else if dt != tensor.Bool {
					v = tensor.New(tensor.WithShape(1), tensor.WithBacking(tensor.Range(dt, i, i+1))).Get(0)
				}
				require.NoError(t, x.SetAt(v, i/12, i/4%3, i%4))
			}
			return x
		}
		of := func(shape ...int) *tensor.Dense { return tensor.New(tensor.Of(dt), tensor.WithShape(shape...)) }
		plain := fill(of(sh...))

		slice := func(x *tensor.Dense, s ...tensor.Slice) *tensor.Dense {
			v, err := x.Slice(s...)
			require.NoError(t, err)
			return fill(v.(*tensor.Dense))
		}
		transposed := of(4, 2, 3)
		require.NoError(t, transposed.T(1, 2, 0))
		inputs := map[string]*tensor.Dense{
			"column-major":          fill(tensor.New(tensor.Of(dt), tensor.WithShape(sh...), tensor.AsFortran(nil))),
			"transposed":            fill(transposed),
			"slice with gaps":       slice(of(2, 3, 6), nil, nil, tensor.S(1, 5)),
			"slice without gaps":    slice(of(5, 3, 4), tensor.S(2, 4)),
			"slice of column-major": slice(tensor.New(tensor.Of(dt), tensor.WithShape(2, 5, 4), tensor.AsFortran(nil)), nil, tensor.S(1, 4)),
		}
		for name, x := range inputs {
			t.Run(fmt.Sprintf("%v %s", dt, name), func(t *testing.T) {
				for _, op := range []Op{
					transposeOp{pattern: []int{2, 0, 1}, d: 3}, transposeOp{pattern: []int{0, 2, 1}, d: 3},
					reshapeOp{from: sh, to: tensor.Shape{4, 6}}, reshapeOp{from: sh, to: tensor.Shape{24}},
				} {
					want, err := op.Do(plain)
					require.NoError(t, err)
					got, err := op.Do(x)
					require.NoError(t, err)
					require.Equal(t, want.Shape(), got.Shape())
					require.Equal(t, want.Data(), got.Data(), "%v", op)
					require.True(t, got.(*tensor.Dense).DataOrder().IsRowMajor())
				}
				v, err := x.At(1, 2, 3)
				require.NoError(t, err)
				w, err := plain.At(1, 2, 3)
				require.NoError(t, err)
				require.Equal(t, w, v, "the input has changed")
			})
		}
	}

	// the result keeps the engine
	x := tensor.New(tensor.WithShape(2, 3), tensor.AsFortran([]float32{1, 2, 3, 4, 5, 6}), tensor.WithEngine(tensor.Float32Engine{}))
	for _, op := range []Op{transposeOp{pattern: []int{1, 0}, d: 2}, reshapeOp{from: tensor.Shape{2, 3}, to: tensor.Shape{6}}} {
		y, err := op.Do(x)
		require.NoError(t, err)
		require.IsType(t, tensor.Float32Engine{}, y.(*tensor.Dense).Engine())
	}

	// a single row is in both orders
	row := tensor.New(tensor.WithShape(1, 6), tensor.AsFortran([]float32{1, 2, 3, 4, 5, 6}))
	column, err := transposeOp{pattern: []int{1, 0}, d: 2}.Do(row)
	require.NoError(t, err)
	for _, x := range []Value{row, column} {
		y, err := reshapeOp{from: x.Shape(), to: tensor.Shape{2, 3}}.Do(x)
		require.NoError(t, err)
		v, err := y.(*tensor.Dense).At(0, 1)
		require.NoError(t, err)
		require.Equal(t, float32(2), v)
	}
}
