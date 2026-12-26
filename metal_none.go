//go:build !darwin || !metal

package gorgonia

import "github.com/pkg/errors"

// NewMetalMachine creates an EagerMachine that uses the GPU of a Mac. It needs the build tag metal.
func NewMetalMachine(opts ...VMOpt) (*EagerMachine, error) {
	return nil, errors.New("Built without support for Metal. It needs macOS and the build tag metal")
}
