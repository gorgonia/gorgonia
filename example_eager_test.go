package gorgonia_test

import (
	"fmt"
	"log"

	. "gorgonia.org/gorgonia"
)

// With an EagerMachine, operations are executed as they're applied, so Go's control flow can depend on their results.
func Example_eager() {
	m := NewEagerMachine()
	g := m.Graph()

	w := NewScalar(g, Float64, WithValue(3.0), RequiresGrad())
	y := Must(Square(w))
	fmt.Println(y.Value())

	if y.Value().Data().(float64) > 5 {
		y = Must(Mul(y, w))
	}

	if err := m.Backward(y); err != nil { // d(w³)/dw
		log.Fatal(err)
	}
	fmt.Println(w.Grad())

	// Output:
	// 9
	// 27 <nil>
}
