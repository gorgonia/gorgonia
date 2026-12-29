package gorgonia

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"testing"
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
