package gorgonia

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

func TestCTCLossDo(t *testing.T) {
	testCases := []struct {
		Dtype tensor.Dtype

		reduction Reduction

		logProbsInit  InitWFn
		logProbsShape tensor.Shape

		targetsInit  InitWFn
		targetsShape tensor.Shape

		inputLengthsInit  InitWFn
		inputLengthsShape tensor.Shape

		targetLengthsInit  InitWFn
		targetLengthsShape tensor.Shape

		expectedOutput    tensor.Tensor
		expectedInputGrad tensor.Tensor
	}{
		{
			Dtype:              Float64,
			reduction:          ReductionMean,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 4, 4},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{4, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{4},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{4},
			expectedOutput: tensor.New(
				tensor.WithShape(),
				tensor.WithBacking([]float64{-1.428742987863855}),
			),
			expectedInputGrad: tensor.New(
				tensor.WithShape(4, 4, 4),
				tensor.WithBacking([]float64{0.10020039410845782, 0.126256270885521, 0.027324773394886606, 0.12880681674418962, 0.10530174088250635, 0.13140888704700301, 0.03252917420971209, 0.13406352265677707, 0.11061127756782767, 0.1367717854631513, 0.03794597065099818, 0.1395347588073589, 0.1161375005558798, 0.14235354791557772, 0.04358383074869564, 0.14522928034103538, 0.07178905592820517, 0.14816310641504568, 0.09955197333599734, 0.15115619970715644, 0.07777554182425013, 0.1542097574945929, 0.10565939426919368, 0.15732500124118473, 0.08400634084440456, 0.16050317708596767, 0.11201606377899259, 0.1637455563416559, 0.09049142359640858, 0.167053436003184, 0.11863215389277151, 0.17042813926652223, 0.09724116759622355, 0.17387101605797253, 0.12551825176622028, 0.17738344357415717, 0.10426637387427144, 0.18096682683291557, 0.13268537662504915, 0.18462259923533034, 0.11157828425938772, 0.1883522231391067, 0.1401449973981003, 0.1921571904435352, 0.11918859936814595, 0.19603902318627112, 0.14790905107008132, 0.19999927415217003, 0.1772096943825695, 0.20403952749442236, 0.1058897647290582, 0.2081613993682358, 0.18545385032081863, 0.21236653857731883, 0.1143004636646495, 0.2166566272334244, 0.19403445664547048, 0.2210333814292169, 0.12305440973530135, 0.22549855192473212, 0.20296524415727146, 0.23005392484770468, 0.13216561112233494, 0.2347013224080429}),
			),
		},
		{
			Dtype:              Float32,
			reduction:          ReductionSum,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 4, 4},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{4, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{4},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{4},
			expectedOutput: tensor.New(
				tensor.WithShape(),
				tensor.WithBacking([]float32{-11.429942}),
			),
			expectedInputGrad: tensor.New(
				tensor.WithShape(4, 4, 4),
				tensor.WithBacking([]float32{0.8016031, 1.0100502, 0.21859795, 1.0304545, 0.8424139, 1.0512711, 0.26023316, 1.0725082, 0.88489014, 1.0941743, 0.303568, 1.116278, 0.9291, 1.1388284, 0.3486709, 1.1618342, 0.57431227, 1.1853049, 0.79641575, 1.2092496, 0.6222042, 1.2336781, 0.84527516, 1.2586, 0.6720507, 1.2840254, 0.8961285, 1.3099644, 0.7239313, 1.3364275, 0.94905716, 1.363425, 0.7779292, 1.3909681, 1.0041459, 1.4190674, 0.83413076, 1.4477345, 1.0614828, 1.4769807, 0.89262605, 1.5068176, 1.1211598, 1.5372573, 0.9535085, 1.5683119, 1.1832721, 1.599994, 1.4176772, 1.6323159, 0.8471178, 1.6652908, 1.4836304, 1.6989319, 0.9144034, 1.7332526, 1.5522753, 1.7682667, 0.98443496, 1.803988, 1.6237215, 1.8404309, 1.0573245, 1.87761}),
			),
		},
		{
			Dtype:              Float64,
			reduction:          ReductionSum,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 3, 5},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{3, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{3},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{3},
			expectedOutput: tensor.New(
				tensor.WithShape(),
				tensor.WithBacking([]float64{-8.27245792718313}),
			),
			expectedInputGrad: tensor.New(
				tensor.WithShape(4, 3, 5),
				tensor.WithBacking([]float64{0.8016031528676626, 1.010050167084168, 0.21859818715909318, 1.030454533953517, 1.0408107741923882, 0.8528742492436868, 1.0618365465453596, 0.27090502838655417, 1.0832870676749586, 1.0941742837052104, 0.9067740709433104, 1.1162780704588713, 0.32589369871171314, 1.1388283833246218, 1.1502737988572274, 0.5626358191621145, 1.1735108709918103, 0.784503274886534, 1.1972173631218102, 1.2092495976572515, 0.6222043345940012, 1.2336780599567434, 0.8452751541535495, 1.258600009929478, 1.2712491503214047, 0.684826993121573, 1.2969300866657718, 0.9091628742994162, 1.323129812337437, 1.3364274880254723, 0.7506603840098345, 1.3634251141321778, 0.9763261879021259, 1.3909681284637805, 1.404947590563594, 0.8198691250270892, 1.4333294145603404, 1.0469330382294935, 1.462284589434225, 1.476980793882643, 0.8926262740751021, 1.506817785112854, 1.1211599791848028, 1.5372575235482817, 1.5527072185113364, 1.3699153383578317, 1.584073984994482, 0.7983910403496982, 1.6160744021928939, 1.6323162199553793, 1.4503244235677912, 1.6652911949458866, 0.8804244968312241, 1.698932308618551, 1.716006862184859, 1.5348561707350583, 1.7506725002961017, 0.9666638985660732, 1.7860384307500738, 1.8039884153978574}),
			),
		},
	}

	for i, tC := range testCases {
		t.Run(fmt.Sprintf("Example #%v %v (%v)", i+1, tC.Dtype, tC.logProbsShape), func(t *testing.T) {
			ac := require.New(t)

			g := NewGraph()
			logProbs := NewTensor(g, tC.Dtype, tC.logProbsShape.Dims(), WithShape(tC.logProbsShape...), WithInit(tC.logProbsInit), WithName("logProbs"))
			targets := NewTensor(g, tensor.Int, tC.targetsShape.Dims(), WithShape(tC.targetsShape...), WithInit(tC.targetsInit), WithName("targets"))
			inputLengths := NewTensor(g, tensor.Int, tC.inputLengthsShape.Dims(), WithShape(tC.inputLengthsShape...), WithInit(tC.inputLengthsInit), WithName("inputLengths"))
			targetLengths := NewTensor(g, tensor.Int, tC.targetLengthsShape.Dims(), WithShape(tC.targetLengthsShape...), WithInit(tC.targetLengthsInit), WithName("targetLengths"))

			val, err := CTCLoss(logProbs, targets, inputLengths, targetLengths, tC.reduction)
			ac.NoError(err)

			_, err = Grad(val, logProbs)
			ac.NoError(err)

			vm := NewTapeMachine(g)
			ac.NoError(vm.RunAll())

			ac.Equal(tC.expectedOutput.Shape(), val.Shape())
			ac.InDelta(tC.expectedOutput.Data(), val.Value().Data(), 1e-5, "actual: %#v", val.Value().Data())

			t.Logf("dx: %#v", logProbs.Deriv().Value().Data())

			ac.Equal(tC.expectedInputGrad.Shape(), logProbs.Deriv().Shape())
			ac.InDeltaSlice(tC.expectedInputGrad.Data(), logProbs.Deriv().Value().Data(), 1e-5, "actual: %#v", logProbs.Deriv().Value().Data())
		})
	}
}

// The sequences and the targets have different lengths, and one target is empty. The expected values are from PyTorch 2.16.
func TestCTCLoss_lengths(t *testing.T) {
	want := map[Reduction]struct {
		loss float64
		grad []float64
	}{
		ReductionMean: {-1.0578357047279947, []float64{0.107205056, 0.192319233, 0.0860552558, 0.0440231671, 0.143790842, 0.370362747, 0.0827745893, 0.052541131, 0.453726919, 0.495656707, 0.127452723, 0.287189985, 0.270068251, 0.0852372469, -0.022730256, 0.159108929, 0.33809585, 0.0913448863, 0.0804499331, 0.259369991, 0.23245819, 0.134219473, 0.24825871, 0.893139951, 0.0553926034, 0.041035773, 0.0871206354, 0.284564421, 0.0785149986, 0.0493094413, 0.325780873, 0.203267313, -0.189087974, 0.216021394, 0.861389559, 0.402726475, -0.0135536386, 0.118940682, 0.239619523, 0.0806202124, 0.0630459904, 0.127691809, 0.354829019, 0.0789731767, 0, 0, 0, 0, 0.072790465, 0.301686607, 0.0117044278, 0.0428217178, 0, 0, 0, 0, 0, 0, 0, 0}},
		ReductionSum:  {-6.556777367655625, []float64{0.964845502, 1.7308731, 0.774497302, 0.396208503, 0.862745053, 2.22217648, 0.496647536, 0.315246786, 1.36118076, 1.48697012, 0.38235817, 0.861569954, 2.43061426, 0.767135222, -0.204572304, 1.43198036, 2.0285751, 0.548069318, 0.482699599, 1.55621995, 0.697374569, 0.402658419, 0.744776131, 2.67941985, 0.49853343, 0.369321957, 0.784085719, 2.56107979, 0.471089992, 0.295856648, 1.95468524, 1.21960388, -0.567263922, 0.648064182, 2.58416868, 1.20817943, -0.121982747, 1.07046614, 2.15657571, 0.725581912, 0.378275942, 0.766150852, 2.12897411, 0.47383906, 0, 0, 0, 0, 0.655114185, 2.71517946, 0.10533985, 0.38539546, 0, 0, 0, 0, 0, 0, 0, 0}},
	}
	for reduction, want := range want {
		for _, dt := range []tensor.Dtype{Float64, Float32} {
			for _, targets := range []*tensor.Dense{
				tensor.New(tensor.WithShape(3, 3), tensor.WithBacking([]int{1, 2, 2, 3, 1, 1, 2, 3, 1})),
				tensor.New(tensor.WithBacking([]int{1, 2, 2, 3, 1})),
			} {
				g := NewGraph()
				x := NewTensor(g, dt, 3, WithShape(5, 3, 4), WithName("x"), WithInit(func(dt tensor.Dtype, s ...int) interface{} {
					f64s, f32s := make([]float64, 60), make([]float32, 60)
					for i := range f64s {
						f64s[i] = math.Sin(float64(i) * 1.7)
						f32s[i] = float32(f64s[i])
					}
					if dt == Float32 {
						return f32s
					}
					return f64s
				}))
				inputLengths := NodeFromAny(g, tensor.New(tensor.WithBacking([]int{5, 4, 3})), WithName("input lengths"))
				targetLengths := NodeFromAny(g, tensor.New(tensor.WithBacking([]int{3, 2, 0})), WithName("target lengths"))
				loss := Must(CTCLoss(x, NodeFromAny(g, targets, WithName("targets")), inputLengths, targetLengths, reduction))
				grads, err := Grad(loss, x)
				require.NoError(t, err)
				m := NewTapeMachine(g)
				require.NoError(t, m.RunAll())
				require.InDelta(t, want.loss, toFloat64s(loss.Value())[0], 1e-5)
				require.InDeltaSlice(t, want.grad, toFloat64s(grads[0].Value()), 1e-5)
				m.Close()
			}
		}
	}
}

func BenchmarkCTCLossForward(b *testing.B) {
	testCases := []struct {
		Dtype tensor.Dtype

		reduction Reduction

		logProbsInit  InitWFn
		logProbsShape tensor.Shape

		targetsInit  InitWFn
		targetsShape tensor.Shape

		inputLengthsInit  InitWFn
		inputLengthsShape tensor.Shape

		targetLengthsInit  InitWFn
		targetLengthsShape tensor.Shape
	}{
		{
			Dtype:              Float64,
			reduction:          ReductionMean,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 4, 4},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{4, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{4},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{4},
		},
		{
			Dtype:              Float64,
			reduction:          ReductionMean,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 1024, 4},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{1024, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{1024},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{1024},
		},
		{
			Dtype:              Float64,
			reduction:          ReductionMean,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 1024, 1024},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{1024, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{1024},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{1024},
		},
		{
			Dtype:              Float64,
			reduction:          ReductionMean,
			logProbsInit:       RangedFromWithStep(0.0, 0.01),
			logProbsShape:      tensor.Shape{4, 2048, 8},
			targetsInit:        RangedFromWithStep(2, 0),
			targetsShape:       tensor.Shape{2048, 4},
			inputLengthsInit:   RangedFromWithStep(4, 0),
			inputLengthsShape:  tensor.Shape{2048},
			targetLengthsInit:  RangedFromWithStep(2, 0),
			targetLengthsShape: tensor.Shape{2048},
		},
	}

	for i, tC := range testCases {
		op := newCTCLossOp(tC.Dtype, tC.targetsShape.Dims(), ReductionSum)

		logsProbs := tensor.New(
			tensor.WithShape(tC.logProbsShape...),
			tensor.WithBacking(tC.logProbsInit(op.dtype, tC.logProbsShape...)),
		)
		targets := tensor.New(
			tensor.WithShape(tC.targetsShape...),
			tensor.WithBacking(tC.targetsInit(Int, tC.targetsShape...)),
		)
		inputLengths := tensor.New(
			tensor.WithShape(tC.inputLengthsShape...),
			tensor.WithBacking(tC.inputLengthsInit(Int, tC.inputLengthsShape...)),
		)
		targetLengths := tensor.New(
			tensor.WithShape(tC.targetLengthsShape...),
			tensor.WithBacking(tC.targetLengthsInit(Int, tC.targetLengthsShape...)),
		)

		b.Run(fmt.Sprintf("Benchmark #%v %v (%v)", i+1, tC.Dtype, tC.logProbsShape), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				_, err := op.Do(logsProbs, targets, inputLengths, targetLengths)
				b.StopTimer()
				if err != nil {
					panic(err)
				}
				b.StartTimer()
			}
		})
	}
}
