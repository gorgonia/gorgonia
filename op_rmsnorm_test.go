package gorgonia

import (
	"math"
	"math/rand"
	"testing"

	"gorgonia.org/tensor"
)

// independentRMSNorm computes RMSNorm directly from its mathematical definition
// without calling the production kernels.
func independentRMSNorm(x, scale []float64, eps float64) []float64 {
	D := len(scale)
	rows := len(x) / D
	out := make([]float64, len(x))
	for r := 0; r < rows; r++ {
		var meanSq float64
		for i := 0; i < D; i++ {
			v := x[r*D+i]
			meanSq += v * v
		}
		meanSq /= float64(D)
		denom := math.Sqrt(meanSq + eps)
		for i := 0; i < D; i++ {
			out[r*D+i] = (x[r*D+i] / denom) * scale[i]
		}
	}
	return out
}

func TestRMSNormForwardAndBackward(t *testing.T) {
	m := NewEagerMachine()
	g := m.Graph()

	xData := []float64{1.0, -2.0, 3.0, -0.5, 0.25, 4.0, -1.5, 2.0}
	sData := []float64{0.8, 1.2, -0.5, 1.5}
	x := NewTensor(g, tensor.Float64, 2, WithShape(2, 4), WithValue(tensor.New(tensor.WithShape(2, 4), tensor.WithBacking(append([]float64(nil), xData...)))), RequiresGrad())
	s := NewTensor(g, tensor.Float64, 1, WithShape(4), WithValue(tensor.New(tensor.WithShape(4), tensor.WithBacking(append([]float64(nil), sData...)))), RequiresGrad())

	const eps = 1e-6
	y, err := RMSNorm(x, s, eps)
	if err != nil {
		t.Fatalf("RMSNorm: %v", err)
	}
	wantY := independentRMSNorm(xData, sData, eps)
	gotY := y.Value().(*tensor.Dense).Float64s()
	for i := range wantY {
		if math.Abs(gotY[i]-wantY[i]) > 1e-12 {
			t.Fatalf("forward[%d] = %v, want %v", i, gotY[i], wantY[i])
		}
	}

	loss, err := Sum(Must(Square(y)))
	if err != nil {
		t.Fatalf("loss: %v", err)
	}
	if err := m.Backward(loss); err != nil {
		t.Fatalf("Backward: %v", err)
	}

	evalLoss := func(xv, sv []float64) float64 {
		out := independentRMSNorm(xv, sv, eps)
		var sum float64
		for _, v := range out {
			sum += v * v
		}
		return sum
	}
	const h = 1e-6
	xgVal, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	xg := xgVal.(*tensor.Dense).Float64s()
	for i := range xData {
		p := append([]float64(nil), xData...)
		q := append([]float64(nil), xData...)
		p[i] += h
		q[i] -= h
		num := (evalLoss(p, sData) - evalLoss(q, sData)) / (2 * h)
		if math.Abs(xg[i]-num) > 1e-5 {
			t.Fatalf("x grad[%d] = %v, finite diff = %v", i, xg[i], num)
		}
	}
	sgVal, err := s.Grad()
	if err != nil {
		t.Fatalf("s.Grad: %v", err)
	}
	sg := sgVal.(*tensor.Dense).Float64s()
	for i := range sData {
		p := append([]float64(nil), sData...)
		q := append([]float64(nil), sData...)
		p[i] += h
		q[i] -= h
		num := (evalLoss(xData, p) - evalLoss(xData, q)) / (2 * h)
		if math.Abs(sg[i]-num) > 1e-5 {
			t.Fatalf("scale grad[%d] = %v, finite diff = %v", i, sg[i], num)
		}
	}
}

func TestRMSNormFloat32ParallelAndValidation(t *testing.T) {
	// Exercise parallel float32 forward and backward (large 3D shape: 4 x 64 x 32 = 256 rows).
	rng := rand.New(rand.NewSource(99))
	const B, S, D = 4, 64, 32
	x64 := make([]float64, B*S*D)
	x32 := make([]float32, B*S*D)
	for i := range x32 {
		v := (rng.Float32()*2 - 1) * 1.5
		x32[i] = v
		x64[i] = float64(v)
	}
	s64 := make([]float64, D)
	s32 := make([]float32, D)
	for i := range s32 {
		v := rng.Float32() + 0.25
		s32[i] = v
		s64[i] = float64(v)
	}

	m := NewEagerMachine()
	g := m.Graph()
	x := NewTensor(g, tensor.Float32, 3, WithShape(B, S, D), WithValue(tensor.New(tensor.WithShape(B, S, D), tensor.WithBacking(x32))), RequiresGrad())
	sc := NewTensor(g, tensor.Float32, 1, WithShape(D), WithValue(tensor.New(tensor.WithShape(D), tensor.WithBacking(s32))), RequiresGrad())
	const eps = 1e-6

	y, err := RMSNorm(x, sc, eps)
	if err != nil {
		t.Fatalf("RMSNorm f32: %v", err)
	}
	wantY := independentRMSNorm(x64, s64, eps)
	gotY := y.Value().(*tensor.Dense).Float32s()
	for i, w := range wantY {
		if math.Abs(float64(gotY[i])-w) > 1e-5 {
			t.Fatalf("f32 forward[%d] = %v, want %v", i, gotY[i], w)
		}
	}

	loss, err := Sum(Must(Square(y)))
	if err != nil {
		t.Fatalf("loss: %v", err)
	}
	if err := m.Backward(loss); err != nil {
		t.Fatalf("Backward f32: %v", err)
	}
	xgVal, err := x.Grad()
	if err != nil {
		t.Fatalf("x.Grad: %v", err)
	}
	sgVal, err := sc.Grad()
	if err != nil {
		t.Fatalf("sc.Grad: %v", err)
	}
	// Compare f32 grads against f64 grads on identical data.
	m64 := NewEagerMachine()
	g64 := m64.Graph()
	xN64 := NewTensor(g64, tensor.Float64, 3, WithShape(B, S, D), WithValue(tensor.New(tensor.WithShape(B, S, D), tensor.WithBacking(x64))), RequiresGrad())
	sN64 := NewTensor(g64, tensor.Float64, 1, WithShape(D), WithValue(tensor.New(tensor.WithShape(D), tensor.WithBacking(s64))), RequiresGrad())
	y64 := Must(RMSNorm(xN64, sN64, eps))
	if err := m64.Backward(Must(Sum(Must(Square(y64))))); err != nil {
		t.Fatalf("Backward f64: %v", err)
	}
	xg32 := xgVal.(*tensor.Dense).Float32s()
	xg64 := MustGrad(xN64).(*tensor.Dense).Float64s()
	for i := range xg32 {
		if math.Abs(float64(xg32[i])-xg64[i]) > 1e-3 {
			t.Fatalf("f32 x.Grad[%d] = %v, f64 = %v", i, xg32[i], xg64[i])
		}
	}
	sg32 := sgVal.(*tensor.Dense).Float32s()
	sg64 := MustGrad(sN64).(*tensor.Dense).Float64s()
	for i := range sg32 {
		if math.Abs(float64(sg32[i])-sg64[i]) > 1e-2 {
			t.Fatalf("f32 s.Grad[%d] = %v, f64 = %v", i, sg32[i], sg64[i])
		}
	}

	// Verify rmsNormDiffOp overrides DiffWRT and SymDiff cleanly.
	diffOp := rmsNormDiffOp{rmsNormOp: rmsNormOp{epsilon: eps, d: 2}, wrt: 0}
	for _, b := range diffOp.DiffWRT(3) {
		if b {
			t.Fatal("rmsNormDiffOp.DiffWRT should be all false")
		}
	}
	if _, err := diffOp.SymDiff(nil, nil, nil); err == nil {
		t.Fatal("rmsNormDiffOp.SymDiff should return NYI error")
	}

	// Verify D == 0 rejected in InferShape.
	mBad := NewEagerMachine(EvalMode())
	gBad := mBad.Graph()
	xZero := NodeFromAny(gBad, tensor.New(tensor.WithShape(2, 0), tensor.WithBacking([]float32{})))
	sZero := NodeFromAny(gBad, tensor.New(tensor.WithShape(0), tensor.WithBacking([]float32{})))
	if _, err := RMSNorm(xZero, sZero, eps); err == nil {
		t.Fatal("expected error for D == 0")
	}
}

func MustGrad(n *Node) Value {
	v, err := n.Grad()
	if err != nil {
		panic(err)
	}
	return v
}
