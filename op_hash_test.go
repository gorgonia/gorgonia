package gorgonia

import (
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// Ops that only differ in a parameter must not be merged into one if they have the same inputs.
func TestApplyOp_parameters(t *testing.T) {
	norm := func(x *Node) (scale, bias *Node) {
		s := tensor.New(tensor.WithShape(1, 4, 1, 1), tensor.WithBacking([]float64{1, 2, 3, 4}))
		return NodeFromAny(x.g, s, WithName("scale")), NodeFromAny(x.g, s.Clone(), WithName("bias"))
	}
	always := func(f float64) func() float64 { return func() float64 { return f } }
	type build = func(x *Node) (*Node, error)
	groupNorm := func(epsilon float64) build {
		return func(x *Node) (*Node, error) {
			scale, bias := norm(x)
			return GroupNorm(x, scale, bias, 2, 4, epsilon)
		}
	}
	batchNorm := func(momentum, epsilon float64) build {
		return func(x *Node) (*Node, error) {
			scale, bias := norm(x)
			y, _, _, _, err := BatchNorm(x, scale, bias, momentum, epsilon)
			return y, err
		}
	}
	im2col := func(dilation int) build {
		return func(x *Node) (*Node, error) {
			return Im2Col(x, tensor.Shape{3, 3}, tensor.Shape{dilation, dilation}, tensor.Shape{1, 1}, tensor.Shape{dilation, dilation})
		}
	}
	dropout := func(probability float64) build {
		return func(x *Node) (*Node, error) { return ApplyOp(newDropoutOp(probability, always(0.3)), x) }
	}
	for name, ops := range map[string][2]build{
		"SoftMax and LogSoftMax": {func(x *Node) (*Node, error) { return SoftMax(x) }, func(x *Node) (*Node, error) { return LogSoftMax(x) }},
		"probability of Dropout": {dropout(0.5), dropout(0.1)},
		"dilation of Im2Col":     {im2col(1), im2col(2)},
		"epsilon of GroupNorm":   {groupNorm(1e-5), groupNorm(0.5)},
		"epsilon of BatchNorm":   {batchNorm(0.9, 1e-5), batchNorm(0.9, 0.01)},
		"momentum of BatchNorm":  {batchNorm(0.9, 1e-5), batchNorm(0.94, 1e-5)},
	} {
		t.Run(name, func(t *testing.T) {
			run := func(ops ...build) (retVal []interface{}) {
				g := NewGraph()
				backing := tensor.Range(Float64, -48, 48)
				x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 4, 4, 6), tensor.WithBacking(backing)), WithName("x"))
				var ys Nodes
				for _, op := range ops {
					ys = append(ys, Must(op(x)))
				}
				m := NewTapeMachine(g)
				defer m.Close()
				require.NoError(t, m.RunAll())
				for _, y := range ys {
					retVal = append(retVal, y.Value().Data())
				}
				return retVal
			}
			both := run(ops[0], ops[1])
			require.Equal(t, run(ops[0]), both[:1])
			require.Equal(t, run(ops[1]), both[1:])
		})
	}
}

func TestOp_hashesOfParameters(t *testing.T) {
	anchors := []float32{1, 2}
	for name, ops := range map[string][2]Op{
		"momentum of BatchNorm": {&BatchNormOp{momentum: 0.9}, &BatchNormOp{momentum: 0.94}},
		"dilation of col2im":    {col2imOp{im2colOp: im2colOp{dilationH: 1}}, col2imOp{im2colOp: im2colOp{dilationH: 2}}},
		"shape of col2im":       {col2imOp{unpaddedH: 5}, col2imOp{unpaddedH: 6}},
		"reduction of CTCLoss":  {newCTCLossOp(Float64, 1, ReductionSum), newCTCLossOp(Float64, 1, ReductionMean)},
		"masks of YOLO":         {newYoloOp(anchors, []int{0}, 1, 2, 0.5, false), newYoloOp(anchors, []int{1}, 1, 2, 0.5, false)},
		"training of YOLO":      {newYoloOp(anchors, []int{0}, 1, 2, 0.5, false), newYoloOp(anchors, []int{0}, 1, 2, 0.5, true)},
	} {
		require.NotEqual(t, ops[0].Hashcode(), ops[1].Hashcode(), name)
	}
}

// Two nodes that drop elements, or have random values, are independent of each other.
func TestRandomOps_independent(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.Ones(Float64, 1000), WithName("x"))
	for name, nodes := range map[string][2]*Node{
		"Dropout":              {Must(Dropout(x, 0.5)), Must(Dropout(x, 0.5))},
		"uniform and gaussian": {UniformRandomNode(g, Float64, 0, 1, 1000), GaussianRandomNode(g, Float64, 0, 1, 1000)},
		"gaussian":             {GaussianRandomNode(g, Float64, 0, 1, 1000), GaussianRandomNode(g, Float64, 0, 1, 1000)},
	} {
		m := NewTapeMachine(g)
		require.NoError(t, m.RunAll(), name)
		require.NotEqual(t, nodes[0].Value().Data(), nodes[1].Value().Data(), name)
		m.Close()
	}
}

// The gradients of two losses on the same inputs are separate too, also in a program that only calculates one of them.
func TestCTCLoss_reductions(t *testing.T) {
	gradients := func(reductions ...Reduction) (retVal []interface{}) {
		g := NewGraph()
		ints := func(name string, v int, shape ...int) *Node {
			x := tensor.New(tensor.WithShape(shape...), tensor.Of(tensor.Int))
			require.NoError(t, x.Memset(v))
			return NodeFromAny(g, x, WithName(name))
		}
		logProbs := NodeFromAny(g, tensor.New(tensor.WithShape(4, 4, 4), tensor.WithBacking(tensor.Range(Float64, 0, 64))), WithName("logProbs"))
		targets, inputLengths, targetLengths := ints("targets", 2, 4, 4), ints("inputLengths", 4, 4), ints("targetLengths", 2, 4)
		var grads Nodes
		for _, r := range reductions {
			loss := Must(CTCLoss(logProbs, targets, inputLengths, targetLengths, r))
			grad, err := Grad(loss, logProbs)
			require.NoError(t, err)
			grads = append(grads, grad[0])
		}
		y := NewScalar(g, Float64, WithName("y"), WithValue(3.0))
		_, err := Grad(Must(Square(y)), y) // doesn't use the losses
		require.NoError(t, err)
		for _, grad := range grads {
			p, locMap, err := CompileFunction(g, Nodes{logProbs, targets, inputLengths, targetLengths}, Nodes{grad})
			require.NoError(t, err)
			m := NewTapeMachine(g, WithPrecompiled(p, locMap))
			require.NoError(t, m.RunAll())
			retVal = append(retVal, grad.Value().(tensor.Tensor).Clone().(tensor.Tensor).Data())
			m.Close()
		}
		return retVal
	}
	both := gradients(ReductionSum, ReductionMean)
	require.Equal(t, gradients(ReductionSum), both[:1])
	require.Equal(t, gradients(ReductionMean), both[1:])
}

func TestYOLOv3_sharedInput(t *testing.T) {
	run := func(masks ...[]int) (retVal []interface{}) {
		g := NewGraph()
		backing := tensor.Range(Float32, 0, 2*7*3*3)
		for i, x := range backing.([]float32) {
			backing.([]float32)[i] = x / 100
		}
		x := NodeFromAny(g, tensor.New(tensor.WithShape(1, 2*7, 3, 3), tensor.WithBacking(backing)), WithName("x"))
		var ys Nodes
		for _, mask := range masks {
			ys = append(ys, Must(YOLOv3(x, []float32{1, 2, 3, 4, 5, 6}, mask, 96, 2, 0.5)))
		}
		before := x.Value().(tensor.Tensor).Clone()
		m := NewTapeMachine(g)
		defer m.Close()
		require.NoError(t, m.RunAll())
		require.Equal(t, before.(tensor.Tensor).Data(), x.Value().Data())
		for _, y := range ys {
			retVal = append(retVal, y.Value().Data())
		}
		return retVal
	}
	both := run([]int{0, 1}, []int{1, 2})
	require.Equal(t, run([]int{0, 1}), both[:1])
	require.Equal(t, run([]int{1, 2}), both[1:])
}

func TestDropout_twoOnLispMachine(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.Ones(Float64, 4), WithName("x"))
	dropped := func(from float64) *Node {
		i := 0.0
		return Must(ApplyOp(newDropoutOp(0.5, func() float64 { i++; return from - i/10 }), x)) // keeps those below 0.5
	}
	Must(Sum(Must(Add(dropped(0.75), dropped(0.85)))))
	m := NewLispMachine(g)
	defer m.Close()
	require.NoError(t, m.RunAll())
	grad, err := x.Grad()
	require.NoError(t, err)
	require.Equal(t, []float64{0, 0, 2, 4}, grad.Data())
}
