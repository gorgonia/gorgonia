package simd

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

var binaryOps = []string{Add: "Add", Sub: "Sub", Mul: "Mul", Div: "Div"}

// sameFloat reports whether both numbers are equal, including the sign of 0. All NaNs are the same.
func sameFloat(a, b float32) bool {
	return math.Float32bits(a) == math.Float32bits(b) || a != a && b != b
}

func checkBinary(op BinaryOp, out []float32, n int, a, b Operand[float32]) error {
	at := func(o Operand[float32], i int) float32 {
		if o.Number {
			return o.X[i/n*o.Next]
		}
		return o.X[i/n*o.Next+i%n]
	}
	want := make([]float32, len(out))
	for i := range want {
		want[i] = binaryOne(op, at(a, i), at(b, i))
	}
	for name, binary := range map[string]func(BinaryOp, []float32, int, Operand[float32], Operand[float32]){"Binary": Binary, "BinaryGeneric": BinaryGeneric[float32]} {
		binary(op, out, n, a, b)
		for i := range want {
			if !sameFloat(out[i], want[i]) {
				return fmt.Errorf("%s: %s of rows of %d elements, number %v and %v, next %d and %d: got %v op %v = %v instead of %v at %d of %d",
					name, binaryOps[op], n, a.Number, b.Number, a.Next, b.Next, at(a, i), at(b, i), out[i], want[i], i, len(out))
			}
		}
	}
	return nil
}

// testBinary checks all operations and kinds of operands for rows of n elements. They are in slices that end after the last element.
func testBinary(t *testing.T, r *rand.Rand, slice func(n int) []float32, n int) {
	t.Helper()
	special := []float32{0, float32(math.Copysign(0, -1)), float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), math.MaxFloat32, math.SmallestNonzeroFloat32}
	rows := 1 + r.Intn(4)
	operand := func(number bool) Operand[float32] {
		size := n
		if number {
			size = 1
		}
		next := []int{0, size, size + r.Intn(5)}[r.Intn(3)]
		o := Operand[float32]{X: slice((rows-1)*next + size), Next: next, Number: number}
		if r.Intn(2) == 0 {
			o.X[r.Intn(len(o.X))] = special[r.Intn(len(special))]
		}
		return o
	}
	for op := range binaryOps {
		for kind := 0; kind < 4; kind++ {
			a, b := operand(kind&1 != 0), operand(kind&2 != 0)
			if err := checkBinary(BinaryOp(op), slice(rows*n), n, a, b); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestBinary(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	const guard = -77
	for i := 0; i < 1500; i++ {
		n := 1 + i%150
		var guards [][]float32
		testBinary(t, r, func(n int) []float32 {
			s := make([]float32, n+2)
			for i := range s {
				s[i] = float32(r.NormFloat64())
			}
			s[0], s[n+1] = guard, guard
			guards = append(guards, s)
			return s[1 : n+1 : n+1]
		}, n)
		for _, s := range guards {
			if s[0] != guard || s[len(s)-1] != guard {
				t.Fatalf("Binary wrote outside of a slice for rows of %d elements", n)
			}
		}
	}
	Binary(Add, nil, 0, Operand[float32]{}, Operand[float32]{})

	// in place
	for op := range binaryOps {
		x, y, want := make([]float32, 99), make([]float32, 99), make([]float32, 99)
		for i := range x {
			x[i], y[i] = float32(r.NormFloat64()), float32(r.NormFloat64())
			want[i] = binaryOne(BinaryOp(op), x[i], y[i])
		}
		x2 := append([]float32(nil), x...)
		Binary(BinaryOp(op), x2, 33, Operand[float32]{X: x2, Next: 33}, Operand[float32]{X: y, Next: 33})
		Binary(BinaryOp(op), y, 99, Operand[float32]{X: x}, Operand[float32]{X: y})
		for i := range want {
			if x2[i] != want[i] || y[i] != want[i] {
				t.Fatalf("%s in place: got %v and %v instead of %v at %d", binaryOps[op], x2[i], y[i], want[i], i)
			}
		}
	}
}

func TestBinaryPanics(t *testing.T) {
	x := make([]float32, 12)
	for name, f := range map[string]func(){
		"short operand": func() { Binary(Add, x, 4, Operand[float32]{X: x[:11], Next: 4}, Operand[float32]{X: x, Next: 4}) },
		"short numbers": func() {
			Binary(Add, x, 4, Operand[float32]{X: x, Next: 4}, Operand[float32]{X: x[:2], Next: 1, Number: true})
		},
		"no numbers":    func() { Binary(Add, x, 4, Operand[float32]{X: x, Next: 4}, Operand[float32]{Number: true}) },
		"part of a row": func() { Binary(Add, x, 5, Operand[float32]{X: x}, Operand[float32]{X: x}) },
		"no row":        func() { Binary(Add, x, 0, Operand[float32]{X: x}, Operand[float32]{X: x}) },
		"negative next": func() { Binary(Add, x, 4, Operand[float32]{X: x, Next: -4}, Operand[float32]{X: x, Next: 4}) },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", name)
				}
			}()
			f()
		}()
	}
}

func FuzzBinary(f *testing.F) {
	f.Add(uint8(3), uint8(0), uint8(2), uint8(3), []byte{0, 0, 0x80, 0x3f, 0, 0, 0, 0, 0, 0, 0xc0, 0x7f, 0, 0, 0, 0x80})
	f.Fuzz(func(t *testing.T, op, kind, rows, n uint8, data []byte) {
		x := floatsFromBytes(data, 1024)
		if rows == 0 || n == 0 || len(x) == 0 {
			return
		}
		operand := func(number, repeat bool) Operand[float32] {
			o := Operand[float32]{Next: int(n), Number: number}
			size := int(n)
			if number {
				o.Next, size = 1, 1
			}
			if repeat {
				o.Next = 0
			}
			o.X = make([]float32, (int(rows)-1)*o.Next+size)
			for i := range o.X {
				o.X[i] = x[i%len(x)]
			}
			x = append(x[len(x)/2:], x[:len(x)/2]...)
			return o
		}
		out := make([]float32, int(rows)*int(n)+1)
		out[len(out)-1] = -77
		if err := checkBinary(BinaryOp(op%4), out[:len(out)-1], int(n), operand(kind&1 != 0, kind&2 != 0), operand(kind&4 != 0, kind&8 != 0)); err != nil {
			t.Fatal(err)
		}
		if out[len(out)-1] != -77 {
			t.Fatal("Binary wrote after the end")
		}
	})
}

func BenchmarkBinary(b *testing.B) {
	for _, n := range []int{4, 16, 256, 4096} {
		x, out := make([]float32, 4096), make([]float32, 4096)
		for i := range x {
			x[i] = float32(i + 1)
		}
		for op, name := range binaryOps {
			for kind, y := range map[string]Operand[float32]{"Vector": {X: x, Next: n}, "Row": {X: x}, "Number": {X: x, Next: 1, Number: true}} {
				b.Run(fmt.Sprintf("%s%s/%d", name, kind, n), func(b *testing.B) {
					b.SetBytes(4 * 4096)
					for i := 0; i < b.N; i++ {
						Binary(BinaryOp(op), out, n, Operand[float32]{X: x, Next: n}, y)
					}
				})
			}
		}
	}
}
