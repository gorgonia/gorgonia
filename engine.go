package gorgonia

import "gorgonia.org/tensor"

// StandardEngine is the default CPU engine for gorgonia
type StandardEngine struct {
	tensor.StdEng
}
