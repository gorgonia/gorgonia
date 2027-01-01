package gorgonia

import (
	"math"
	"strings"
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
	batchNorm := func(epsilon float64) build {
		return func(x *Node) (*Node, error) {
			scale, bias := norm(x)
			y, _, _, _, err := BatchNorm(x, scale, bias, 0.9, epsilon)
			return y, err
		}
	}
	im2col := func(dilation int) build {
		return func(x *Node) (*Node, error) {
			// with this stride, the shape of the result doesn't depend on the dilation
			return Im2Col(x, tensor.Shape{3, 3}, tensor.Shape{1, 1}, tensor.Shape{4, 6}, tensor.Shape{dilation, dilation})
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
		"epsilon of BatchNorm":   {batchNorm(1e-5), batchNorm(0.01)},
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

func TestYOLOv3_masks(t *testing.T) {
	backing := make([]float32, 2*7*3*3)
	for i := range backing {
		backing[i] = float32(i) / 100
	}
	input := tensor.New(tensor.WithShape(1, 2*7, 3, 3), tensor.WithBacking(backing))
	run := func(anchors []float32, masks ...int) interface{} {
		y, err := newYoloOp(anchors, masks, 96, 2, 0.5, false).Do(input)
		require.NoError(t, err)
		return y.Data()
	}
	require.Equal(t, run([]float32{3, 4, 5, 6}, 0, 1), run([]float32{1, 2, 3, 4, 5, 6}, 1, 2))
	require.Equal(t, run([]float32{5, 6, 1, 2}, 0, 1), run([]float32{1, 2, 3, 4, 5, 6}, 2, 0))
	for _, mask := range []int{-1, 3} {
		_, err := newYoloOp([]float32{1, 2, 3, 4, 5, 6}, []int{0, mask}, 96, 2, 0.5, false).Do(input)
		require.Error(t, err)
	}
}

// Each BatchNorm has statistics of its own, also if they have the same parameters and the same input.
func TestBatchNorm_twoOnOneInput(t *testing.T) {
	g := NewGraph()
	x := NodeFromAny(g, tensor.New(tensor.WithShape(2, 1), tensor.WithBacking([]float64{1, 3})), WithName("x"))
	scale := NodeFromAny(g, tensor.Ones(Float64, 1, 1), WithName("scale"))
	bias := NodeFromAny(g, tensor.New(tensor.WithShape(1, 1), tensor.Of(Float64)), WithName("bias"))
	var ys Nodes
	for _, mean := range []float64{1, 2} {
		y, _, _, op, err := BatchNorm(x, scale, bias, 0.9, 0)
		require.NoError(t, err)
		require.NoError(t, op.SetStats(tensor.New(tensor.WithShape(1), tensor.WithBacking([]float64{mean})), tensor.Ones(Float64, 1)))
		ys = append(ys, y)
	}
	m := NewTapeMachine(g, EvalMode())
	defer m.Close()
	require.NoError(t, m.RunAll())
	require.Equal(t, []float64{0, 2}, ys[0].Value().Data())
	require.Equal(t, []float64{-1, 1}, ys[1].Value().Data())
}

// Constants are the same if their type and value are, and not because of their names or hashes.
func TestExprGraph_constants(t *testing.T) {
	large := func(middle float64) *Node {
		backing := make([]float64, 1000) // only the first and the last elements are part of the hash
		backing[500] = middle
		return NewConstant(tensor.New(tensor.WithBacking(backing)))
	}
	nan := NewConstant(math.NaN())
	for name, tc := range map[string]struct {
		a, b *Node
		same bool
	}{
		"equal tensors":         {large(1), large(1), true},
		"large tensors":         {large(1), large(2), false},
		"equal scalars":         {NewConstant(1.5), NewConstant(1.5), true},
		"equal, other names":    {NewConstant(1.5, WithName("a")), NewConstant(1.5, WithName("b")), true},
		"types of scalars":      {NewConstant(float32(1)), NewConstant(float64(1)), false},
		"types of tensors":      {NewConstant(tensor.Ones(Float32, 2)), NewConstant(tensor.Ones(Float64, 2)), false},
		"values with one name":  {NewConstant(1.0, WithName("c")), NewConstant(2.0, WithName("c")), false},
		"scalar and its tensor": {NewConstant(1.0), NewConstant(tensor.Ones(Float64, 1)), false},
		"the same NaN":          {nan, nan, true},
	} {
		g := NewGraph()
		a, b := g.AddNode(tc.a), g.AddNode(tc.b)
		require.Equal(t, tc.same, a == b, name)
		for original, n := range map[*Node]*Node{tc.a: a, tc.b: b} {
			require.True(t, ValueEq(original.Value(), n.Value()) || name == "the same NaN", name)
			require.Equal(t, original.Dtype(), n.Dtype(), name)
			require.Same(t, g, n.g, name)
			require.Nil(t, original.g, "%s: other graphs can use the constant too", name)
			require.Same(t, n, g.AddNode(original), name)
			require.Same(t, n, g.AddNode(n), name)
		}
		if tc.same {
			require.Len(t, g.constants, 1, name)
		} else {
			require.Len(t, g.constants, 2, name)
		}
	}
}

// Nodes with the same hash are compared, because different ones can have the same.
func TestNodeEq_collisions(t *testing.T) {
	g := NewGraph()
	x, y := NewScalar(g, Float64, WithName("x")), NewScalar(g, Float64, WithName("y"))
	require.True(t, nodeEq(Must(Add(x, y)), Must(Add(x, y))))
	require.False(t, nodeEq(Must(Square(x)), Must(Square(y))))
	require.False(t, nodeEq(Must(Sub(x, y)), Must(Sub(y, x))))
	r := UniformRandomNode(g, Float64, 0, 1, 2)
	require.True(t, nodeEq(r, r))
	require.False(t, nodeEq(r, UniformRandomNode(g, Float64, 0, 1, 2)))
}

// Removing one of several nodes with the same hash leaves the others in the graph.
func TestExprGraph_removeCollision(t *testing.T) {
	g := NewGraph()
	x := NewVector(g, Float64, WithShape(1000), WithName("x"))
	var nodes Nodes
	for i := 1; i <= 3; i++ {
		backing := make([]float64, 1000)
		backing[500] = float64(i)
		nodes = append(nodes, Must(Add(x, NewConstant(tensor.New(tensor.WithBacking(backing))))))
	}
	require.Equal(t, nodes[0].Hashcode(), nodes[1].Hashcode())
	require.Equal(t, 7, strings.Count(g.String(), "\n\t"))

	for i, n := range nodes {
		count := len(g.all)
		g.RemoveNode(n)
		require.Len(t, g.all, count-1)
		require.NotContains(t, g.all, n)
		for _, other := range nodes[i+1:] {
			id := other.ID()
			require.Same(t, other, g.AddNode(other))
			require.Equal(t, id, other.ID())
			require.Len(t, g.all, count-1)
		}
	}
}
