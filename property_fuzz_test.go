package gorgonia

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"testing"

	"gorgonia.org/tensor"
)

// propertyInputs is the number of deterministic pseudorandom inputs run by each
// TestProperty_* test. Override with PROPERTY_INPUTS and PROPERTY_SEED, or run
// the corresponding Fuzz* target to explore new inputs with coverage guidance.
const propertyInputs = 250

type choices struct{ data []byte }

func (c *choices) intn(n int) int {
	if len(c.data) == 0 || n <= 1 {
		return 0
	}
	x := int(c.data[0])
	c.data = c.data[1:]
	return x % n
}

func (c *choices) bool() bool { return c.intn(2) == 1 }

func (c *choices) oneIn(n int) bool { return c.intn(n) == n-1 }

func (c *choices) float32() float32 {
	if c.oneIn(12) {
		special := []float32{
			0, float32(math.Copysign(0, -1)), 1, -1, 0.5, -0.5,
			2.5, -3.5, 1e-6, -1e-6, 10, -10,
		}
		return special[c.intn(len(special))]
	}
	if len(c.data) == 0 {
		return 0
	}
	b := int8(c.data[0])
	c.data = c.data[1:]
	return float32(b) * 0.05
}

func (c *choices) float32WithSpecial() float32 {
	if c.oneIn(8) {
		special := []float32{
			0, float32(math.Copysign(0, -1)), 1, -1,
			float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)),
			float32(math.MaxFloat32), -float32(math.MaxFloat32),
			float32(math.SmallestNonzeroFloat32), -87.0, -88.0, -200.0,
		}
		return special[c.intn(len(special))]
	}
	if len(c.data) >= 5 && c.oneIn(16) {
		u := binary.LittleEndian.Uint32(c.data[:4])
		c.data = c.data[4:]
		return math.Float32frombits(u)
	}
	return c.float32()
}

func (c *choices) float32s(n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = c.float32()
	}
	return s
}

func (c *choices) float64s(n int) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = float64(c.float32())
	}
	return s
}

func propertyEnv(name string, def int) int {
	if s := os.Getenv(name); s != "" {
		v, err := strconv.Atoi(s)
		if err != nil {
			panic(name + " must be an integer: " + err.Error())
		}
		return v
	}
	return def
}

func testProperty(t *testing.T, check func(t testing.TB, data []byte)) {
	seed := propertyEnv("PROPERTY_SEED", 1)
	n := propertyEnv("PROPERTY_INPUTS", propertyInputs)
	maxFail := propertyEnv("PROPERTY_FAILURES", 5)
	failures := 0
	for i := 0; i < n; i++ {
		r := rand.New(rand.NewSource(int64(seed)*1000003 + int64(i)))
		data := make([]byte, r.Intn(400))
		r.Read(data)
		ok := t.Run(fmt.Sprint(i), func(t *testing.T) { check(t, data) })
		if !ok {
			if failures++; failures >= maxFail {
				t.Fatalf("stopped after %d failures", failures)
			}
		}
	}
}

func fuzzProperty(f *testing.F, check func(t testing.TB, data []byte)) {
	for i := 0; i < 20; i++ {
		r := rand.New(rand.NewSource(int64(i)))
		data := make([]byte, 20*i)
		r.Read(data)
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) { check(t, data) })
}

func TestProperty_conv2d(t *testing.T)        { testProperty(t, checkConv2dProperty) }
func FuzzConv2d(f *testing.F)                 { fuzzProperty(f, checkConv2dProperty) }
func TestProperty_pool(t *testing.T)          { testProperty(t, checkMaxPoolProperty) }
func FuzzMaxPool(f *testing.F)                { fuzzProperty(f, checkMaxPoolProperty) }
func TestProperty_activations(t *testing.T)   { testProperty(t, checkActivationsProperty) }
func FuzzActivations(f *testing.F)            { fuzzProperty(f, checkActivationsProperty) }
func TestProperty_attention(t *testing.T)     { testProperty(t, checkAttentionProperty) }
func FuzzAttention(f *testing.F)              { fuzzProperty(f, checkAttentionProperty) }
func TestProperty_batchedMatMul(t *testing.T) { testProperty(t, checkBatchedMatMulProperty) }
func FuzzBatchedMatMul(f *testing.F)          { fuzzProperty(f, checkBatchedMatMulProperty) }
func TestProperty_eagerRelease(t *testing.T)  { testProperty(t, checkEagerReleaseProperty) }
func FuzzEagerRelease(f *testing.F)           { fuzzProperty(f, checkEagerReleaseProperty) }
func TestProperty_qops(t *testing.T)          { testProperty(t, checkQOpsProperty) }
func FuzzQOps(f *testing.F)                   { fuzzProperty(f, checkQOpsProperty) }

func checkQOpsProperty(t testing.TB, data []byte) {
	var seed int64
	for i := 0; i < len(data) && i < 8; i++ {
		seed = (seed << 8) | int64(data[i])
	}
	if len(data) > 8 {
		seed ^= int64(uint64(len(data)) * 0x9e3779b97f4a7c15)
	}
	r := rand.New(rand.NewSource(seed))
	m := NewEagerMachine(EvalMode())

	// 1. QConv2d & QConv2dAddReLU vs FP32 GroupedConv2d (+ AddReLU)
	batch := 1 + r.Intn(2)
	ic := 1 + r.Intn(12)
	oc := 1 + r.Intn(16)
	kh := 1 + 2*r.Intn(2) // 1 or 3
	kw := kh
	pad := 0
	if kh == 3 {
		pad = r.Intn(2)
	}
	stride := 1 + r.Intn(2)
	h := kh + stride*(1+r.Intn(6))
	w := kw + stride*(1+r.Intn(6))

	imData := make([]float32, batch*ic*h*w)
	wData := make([]float32, oc*ic*kh*kw)
	bData := make([]float32, oc)
	for i := range imData {
		imData[i] = float32(r.Intn(11)-5) * 0.25
	}
	for i := range wData {
		wData[i] = float32(r.Intn(11)-5) * 0.1
	}
	for i := range bData {
		bData[i] = float32(r.Intn(7)-3) * 0.1
	}
	imT := tensor.New(tensor.WithShape(batch, ic, h, w), tensor.WithBacking(imData))
	wT := tensor.New(tensor.WithShape(oc, ic, kh, kw), tensor.WithBacking(wData))
	bT := tensor.New(tensor.WithShape(oc), tensor.WithBacking(bData))
	qw, err := PackQWeights(wT, bT)
	if err != nil {
		t.Fatalf("PackQWeights conv: %v", err)
	}
	relu := r.Intn(2) == 0
	withRes := r.Intn(2) == 0

	var wantC, gotC []float32
	if err := m.NoGrad(func() error {
		imN := NodeFromAny(m.Graph(), imT)
		wN := NodeFromAny(m.Graph(), wT)
		bN := NodeFromAny(m.Graph(), bT)
		if withRes {
			cRef, err := GroupedConv2d(imN, wN, bN, []int{pad, pad}, []int{stride, stride}, nil, 1)
			if err != nil {
				return err
			}
			resData := make([]float32, cRef.Shape().TotalSize())
			for i := range resData {
				resData[i] = float32(r.Intn(9)-4) * 0.2
			}
			resN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(cRef.Shape()...), tensor.WithBacking(resData)))
			refN, err := AddReLU(cRef, resN)
			if err != nil {
				return err
			}
			wantC = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
			qN, err := QConv2dAddReLU(imN, resN, qw, []int{pad, pad}, []int{stride, stride}, nil)
			if err != nil {
				return err
			}
			gotC = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
			return nil
		}
		var refN *Node
		if relu {
			refN, err = GroupedConv2dReLU(imN, wN, bN, []int{pad, pad}, []int{stride, stride}, nil, 1)
		} else {
			refN, err = GroupedConv2d(imN, wN, bN, []int{pad, pad}, []int{stride, stride}, nil, 1)
		}
		if err != nil {
			return err
		}
		wantC = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
		qN, err := QConv2d(imN, qw, []int{pad, pad}, []int{stride, stride}, nil, relu)
		if err != nil {
			return err
		}
		gotC = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
		return nil
	}); err != nil {
		t.Fatalf("QConv2d fuzz err: %v", err)
	}
	assertQuantClose(t, "FuzzQConv2d", wantC, gotC, 1.25, 0.5, ic*kh*kw)

	// 2. QLinear vs FP32 Linear (+ ReLU)
	sq := 1 + r.Intn(20)
	inD := 1 + r.Intn(24)
	outD := 1 + r.Intn(24)
	xL := make([]float32, sq*inD)
	wL := make([]float32, outD*inD)
	bL := make([]float32, outD)
	for i := range xL {
		xL[i] = float32(r.Intn(11)-5) * 0.25
	}
	for i := range wL {
		wL[i] = float32(r.Intn(11)-5) * 0.1
	}
	for i := range bL {
		bL[i] = float32(r.Intn(7)-3) * 0.1
	}
	qwL, err := PackQWeights(
		tensor.New(tensor.WithShape(outD, inD), tensor.WithBacking(wL)),
		tensor.New(tensor.WithShape(outD), tensor.WithBacking(bL)),
	)
	if err != nil {
		t.Fatalf("PackQWeights linear: %v", err)
	}
	var wantL, gotL []float32
	if err := m.NoGrad(func() error {
		xN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, inD), tensor.WithBacking(xL)))
		wN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(outD, inD), tensor.WithBacking(wL)))
		bN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(outD), tensor.WithBacking(bL)))
		refN, err := Linear(xN, wN, bN)
		if err != nil {
			return err
		}
		if relu {
			refN, err = Rectify(refN)
			if err != nil {
				return err
			}
		}
		wantL = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
		qN, err := QLinear(xN, qwL, relu)
		if err != nil {
			return err
		}
		gotL = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
		return nil
	}); err != nil {
		t.Fatalf("QLinear fuzz err: %v", err)
	}
	assertQuantClose(t, "FuzzQLinear", wantL, gotL, 1.25, 0.5, inD)

	// 3. QMultiHeadAttention (packed & unpacked) vs FP32 MultiHeadAttention
	nHeads := 1 + r.Intn(4)
	headDim := 4 * (1 + r.Intn(4))
	dModel := nHeads * headDim
	sk := 1 + r.Intn(20)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	packed := r.Intn(2) == 0
	if packed {
		sk = sq
	}
	var wantA, gotA []float32
	if err := m.NoGrad(func() error {
		vData := make([]float32, sk*dModel)
		for i := range vData {
			vData[i] = float32(r.Intn(11)-5) * 0.2
		}
		vN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(vData)))
		if packed {
			qkData := make([]float32, sq*2*dModel)
			for i := range qkData {
				qkData[i] = float32(r.Intn(11)-5) * 0.2
			}
			qkN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, 2*dModel), tensor.WithBacking(qkData)))
			refN, err := MultiHeadAttentionPackedQK(qkN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			wantA = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
			qN, err := QMultiHeadAttentionPackedQK(qkN, vN, nHeads, scale)
			if err != nil {
				return err
			}
			gotA = append([]float32(nil), qN.Value().(*tensor.Dense).Float32s()...)
			return nil
		}
		qData := make([]float32, sq*dModel)
		kData := make([]float32, sk*dModel)
		for i := range qData {
			qData[i] = float32(r.Intn(11)-5) * 0.2
		}
		for i := range kData {
			kData[i] = float32(r.Intn(11)-5) * 0.2
		}
		qN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sq, dModel), tensor.WithBacking(qData)))
		kN := NodeFromAny(m.Graph(), tensor.New(tensor.WithShape(sk, dModel), tensor.WithBacking(kData)))
		refN, err := MultiHeadAttention(qN, kN, vN, nHeads, scale)
		if err != nil {
			return err
		}
		wantA = append([]float32(nil), refN.Value().(*tensor.Dense).Float32s()...)
		qOut, err := QMultiHeadAttention(qN, kN, vN, nHeads, scale)
		if err != nil {
			return err
		}
		gotA = append([]float32(nil), qOut.Value().(*tensor.Dense).Float32s()...)
		return nil
	}); err != nil {
		t.Fatalf("QMHA fuzz err: %v", err)
	}
	assertQuantClose(t, "FuzzQMHA", wantA, gotA, 1.0, 1.0, headDim)
}

func assertQuantClose(t testing.TB, name string, want, got []float32, maxIn, maxW float64, k int) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s length mismatch: want %d, got %d", name, len(want), len(got))
	}
	var diffSq, normSq float64
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("%s non-finite output at %d: %v (want %v)", name, i, got[i], want[i])
		}
		d := float64(want[i]) - float64(got[i])
		diffSq += d * d
		normSq += float64(want[i]) * float64(want[i])
	}
	// Bound L2 error by relative tolerance plus INT8 quantization noise floor
	// proportional to max(|x|)*max(|w|)*sqrt(K)/127 per output element.
	qFloor := 0.04 * maxIn * maxW * math.Sqrt(float64(k)*float64(len(want)))
	if math.Sqrt(diffSq) > 0.05*math.Sqrt(normSq)+qFloor {
		t.Fatalf("%s: l2_diff=%.4e > bound %.4e (norm=%.4e, floor=%.4e)",
			name, math.Sqrt(diffSq), 0.05*math.Sqrt(normSq)+qFloor, math.Sqrt(normSq), qFloor)
	}
}
