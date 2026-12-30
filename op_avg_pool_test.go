package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// Two pools of the same input that differ only in which side they pad have the same output shape, so nothing but the op's
// hash keeps them from being merged.
func TestAveragePool2D_paddingSideIsHashed(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1, 3, 3), tensor.WithBacking(tensor.Range(tensor.Float32, 0, 9))))
	a, err := AveragePool2D(x, tensor.Shape{2, 2}, []int{1, 0, 1, 1}, []int{2, 2})
	require.NoError(t, err)
	b, err := AveragePool2D(x, tensor.Shape{2, 2}, []int{1, 0, 1, 0}, []int{2, 2})
	require.NoError(t, err)
	require.Equal(t, a.Shape(), b.Shape())
	require.NotEqual(t, a.Hashcode(), b.Hashcode())
}

func TestAvgPoolOp(t *testing.T) {
	testCases := []struct {
		desc           string
		input          tensor.Tensor
		kernelSize     tensor.Shape
		pad            []int
		stride         []int
		expectedOutput interface{}
		expectedShape  tensor.Shape
		expectedCost   interface{}
		PoolFunc       func(*Node, tensor.Shape, []int, []int) (*Node, error)
	}{
		{
			desc: "Example 1",
			input: tensor.New(
				tensor.WithShape(1, 1, 4, 4),
				tensor.WithBacking(tensor.Range(tensor.Float64, 0, 16)),
			),
			kernelSize:     []int{2, 2},
			pad:            []int{0, 0},
			stride:         []int{1, 1},
			expectedOutput: []float64{2.5, 3.5, 4.5, 6.5, 7.5, 8.5, 10.5, 11.5, 12.5},
			expectedShape:  tensor.Shape{1, 1, 3, 3},
			expectedCost:   53.583333333333336,
			PoolFunc:       AveragePool2D,
		},
		{
			desc: "Example 2",
			input: tensor.New(
				tensor.WithShape(1, 1, 4, 4),
				tensor.WithBacking(tensor.Range(tensor.Float32, 0, 16)),
			),
			kernelSize:     []int{2, 2},
			pad:            []int{0, 0},
			stride:         []int{1, 1},
			expectedOutput: []float32{2.5, 3.5, 4.5, 6.5, 7.5, 8.5, 10.5, 11.5, 12.5},
			expectedShape:  tensor.Shape{1, 1, 3, 3},
			expectedCost:   float32(53.583332),
			PoolFunc:       AveragePool2D,
		},
	}

	for _, tcase := range testCases {
		t.Run(tcase.desc, func(t *testing.T) {
			c := require.New(t)

			g := NewGraph()

			input := NewTensor(g, tcase.input.Dtype(), tcase.input.Shape().Dims(), WithName("input"), WithShape(tcase.input.Shape()...), WithValue(tcase.input))

			output, err := tcase.PoolFunc(input, tcase.kernelSize, tcase.pad, tcase.stride)
			c.NoError(err)

			t.Logf("%v output shape: %v", tcase.desc, output.Shape())
			t.Logf("%v input shape: %v", tcase.desc, input.Shape())

			y := NewTensor(g, output.Dtype(), output.Dims(), WithShape(output.Shape()...), WithInit(Ones()))

			cost := Must(Mean(Must(Square(Must(Sub(output, y)))))) // MSE

			_, err = Grad(cost, input)
			c.NoError(err)

			// logger := log.New(os.Stdout, "", 0)

			vm := NewTapeMachine(
				g,
				//WithLogger(logger),
				WithWatchlist(),
				BindDualValues(output),
				TraceExec(),
			)

			c.NoError(vm.RunAll())
			c.NoError(vm.Close())

			t.Logf("%v input:\n%v", tcase.desc, input.Value())
			t.Logf("%v result:\n%v", tcase.desc, output.Value())
			t.Logf("%v cost: %v", tcase.desc, cost.Value())

			c.Equal(tcase.expectedOutput, output.Value().Data())
			c.Equal(tcase.expectedShape, output.Shape())
			c.Equal(tcase.expectedCost, cost.Value().Data())
		})
	}
}

// The sizes, strides and paddings differ in both directions, so that none of them can be mistaken for another.
func TestAveragePool2D_window(t *testing.T) {
	const h, w = 5, 7
	kernel, pad, stride := tensor.Shape{2, 3}, []int{1, 1}, []int{2, 1}
	for _, dt := range []tensor.Dtype{tensor.Float32, tensor.Float64} {
		t.Run(dt.String(), func(t *testing.T) {
			g := NewGraph()
			x := NewTensor(g, dt, 4, WithShape(2, 2, h, w), WithInit(RangedFrom(1)))
			y, err := AveragePool2D(x, kernel, pad, stride)
			require.NoError(t, err)
			require.Equal(t, tensor.Shape{2, 2, 3, 7}, y.Shape())
			// with the cost Σy², the gradient of y is 2y
			grads, err := Grad(Must(Sum(Must(Square(y)))), x)
			require.NoError(t, err)

			m := NewTapeMachine(g)
			defer m.Close()
			require.NoError(t, m.RunAll())

			wantY, wantGrad := make([]float64, 2*2*3*7), make([]float64, 2*2*h*w)
			for i := range wantY {
				image, row, col := i/(3*7), i/7%3*stride[0]-pad[0], i%7*stride[1]-pad[1]
				var window []int
				for r := row; r < row+kernel[0]; r++ {
					for c := col; c < col+kernel[1]; c++ {
						if r >= 0 && r < h && c >= 0 && c < w {
							window = append(window, image*h*w+r*w+c)
						}
					}
				}
				for _, j := range window {
					wantY[i] += float64(j+1) / 6
				}
				for _, j := range window {
					wantGrad[j] += 2 * wantY[i] / 6
				}
			}
			require.InDeltaSlice(t, wantY, y.Value().Data(), 1e-3)
			require.InDeltaSlice(t, wantGrad, grads[0].Value().Data(), 1e-3)
		})
	}
}

func TestAveragePool1D(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1, 1, 6), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6})))
	y, err := AveragePool1D(x, 2, 0, 2)
	require.NoError(t, err)

	m := NewTapeMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, []float32{1.5, 3.5, 5.5}, y.Value().Data())
}

func TestAveragePool2D_transposedAndUnsupportedDtype(t *testing.T) {
	// Transposed input (non-contiguous view) should match a contiguous copy.
	raw := tensor.New(tensor.WithShape(1, 2, 4, 3), tensor.WithBacking(tensor.Range(Float32, 0, 24)))
	view := raw.Clone().(*tensor.Dense)
	require.NoError(t, view.T(0, 1, 3, 2)) // shape (1, 2, 3, 4), non-contiguous
	contig := tensor.New(tensor.WithShape(1, 2, 3, 4), tensor.Of(Float32))
	require.NoError(t, tensor.Copy(contig, view))

	op := newAvgPoolOp(tensor.Shape{1, 2, 3, 4}, tensor.Shape{2, 2}, []int{0, 0}, []int{1, 1})
	want, err := op.Do(contig)
	require.NoError(t, err)
	got, err := op.Do(view)
	require.NoError(t, err)
	require.Equal(t, want.Data(), got.Data())

	// Unsupported dtype (e.g. int32) should return an error instead of silent zeros.
	ints := tensor.New(tensor.WithShape(1, 1, 3, 3), tensor.WithBacking(tensor.Range(Int32, 0, 9)))
	_, err = op.Do(ints)
	require.Error(t, err)

	// EagerMachine error in ApplyOp must not panic on nil retVal.groups.
	em := NewEagerMachine()
	g := em.Graph()
	bad := NodeFromAny(g, ints)
	_, err = AveragePool2D(bad, tensor.Shape{2, 2}, []int{0, 0}, []int{1, 1})
	require.Error(t, err)
}
