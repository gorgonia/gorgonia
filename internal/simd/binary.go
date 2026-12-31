package simd

// BinaryOp is an operation on two numbers.
type BinaryOp uint8

// The operations.
const (
	Add BinaryOp = iota
	Sub
	Mul
	Div
)

// Operand is what an operation reads for rows of n elements. A row starts Next elements after the one before it. If Number is true, it has
// only one element, which is used n times.
type Operand[T float32 | float64] struct {
	X      []T
	Next   int
	Number bool
}

// check panics if there are not enough elements.
func (o Operand[T]) check(rows, n int) {
	if o.Number {
		n = 1
	}
	if o.Next < 0 || len(o.X) < (rows-1)*o.Next+n {
		panic("simd: an operand is too short")
	}
}

// Binary computes out = a op b, where out is rows of n elements. Its length must be a multiple of n. An operand can be the same memory as
// out if it has the same elements in the same places, but not overlap it in another way.
func Binary(op BinaryOp, out []float32, n int, a, b Operand[float32]) {
	if !Available || a.Number && b.Number {
		BinaryGeneric(op, out, n, a, b)
		return
	}
	rows := rowsOf(out, n, a, b)
	if rows == 0 {
		return
	}
	if a.Number && (op == Add || op == Mul) {
		a, b = b, a
	}
	pOut, pA, pB := &out[0], &a.X[0], &b.X[0]
	nextA, nextB := 4*a.Next, 4*b.Next
	if !a.Number {
		nextA -= 4 * n
	}
	if !b.Number {
		nextB -= 4 * n
	}
	switch op {
	case Add:
		if b.Number {
			addVN(rows, n, pOut, pA, nextA, pB, nextB)
		} else {
			addVV(rows, n, pOut, pA, nextA, pB, nextB)
		}
	case Mul:
		if b.Number {
			mulVN(rows, n, pOut, pA, nextA, pB, nextB)
		} else {
			mulVV(rows, n, pOut, pA, nextA, pB, nextB)
		}
	case Sub:
		if a.Number {
			subNV(rows, n, pOut, pA, nextA, pB, nextB)
		} else if b.Number {
			subVN(rows, n, pOut, pA, nextA, pB, nextB)
		} else {
			subVV(rows, n, pOut, pA, nextA, pB, nextB)
		}
	case Div:
		if a.Number {
			divNV(rows, n, pOut, pA, nextA, pB, nextB)
		} else if b.Number {
			divVN(rows, n, pOut, pA, nextA, pB, nextB)
		} else {
			divVV(rows, n, pOut, pA, nextA, pB, nextB)
		}
	}
}

// rowsOf returns the number of rows, and panics if a slice has the wrong length.
func rowsOf[T float32 | float64](out []T, n int, a, b Operand[T]) int {
	if len(out) == 0 {
		return 0
	}
	if n <= 0 || len(out)%n != 0 {
		panic("simd: the result doesn't have whole rows")
	}
	rows := len(out) / n
	a.check(rows, n)
	b.check(rows, n)
	return rows
}

// BinaryGeneric is Binary for all types.
func BinaryGeneric[T float32 | float64](op BinaryOp, out []T, n int, a, b Operand[T]) {
	for row, rows := 0, rowsOf(out, n, a, b); row < rows; row++ {
		out, x, y := out[row*n:row*n+n], a.X[row*a.Next:], b.X[row*b.Next:]
		switch {
		case a.Number && b.Number:
			v := binaryOne(op, x[0], y[0])
			for i := range out {
				out[i] = v
			}
		case a.Number:
			numberVector(op, out, x[0], y[:n])
		case b.Number:
			vectorNumber(op, out, x[:n], y[0])
		default:
			vectorVector(op, out, x[:n], y[:n])
		}
	}
}

func vectorVector[T float32 | float64](op BinaryOp, out, a, b []T) {
	switch op {
	case Add:
		for i, v := range a {
			out[i] = v + b[i]
		}
	case Sub:
		for i, v := range a {
			out[i] = v - b[i]
		}
	case Mul:
		for i, v := range a {
			out[i] = v * b[i]
		}
	case Div:
		for i, v := range a {
			out[i] = v / b[i]
		}
	}
}

func vectorNumber[T float32 | float64](op BinaryOp, out, a []T, b T) {
	switch op {
	case Add:
		for i, v := range a {
			out[i] = v + b
		}
	case Sub:
		for i, v := range a {
			out[i] = v - b
		}
	case Mul:
		for i, v := range a {
			out[i] = v * b
		}
	case Div:
		for i, v := range a {
			out[i] = v / b
		}
	}
}

func numberVector[T float32 | float64](op BinaryOp, out []T, a T, b []T) {
	switch op {
	case Add:
		for i, v := range b {
			out[i] = a + v
		}
	case Sub:
		for i, v := range b {
			out[i] = a - v
		}
	case Mul:
		for i, v := range b {
			out[i] = a * v
		}
	case Div:
		for i, v := range b {
			out[i] = a / v
		}
	}
}

func binaryOne[T float32 | float64](op BinaryOp, a, b T) T {
	switch op {
	case Add:
		return a + b
	case Sub:
		return a - b
	case Mul:
		return a * b
	}
	return a / b
}
