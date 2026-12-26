//go:build !darwin || !metal

package gorgonia

import "github.com/pkg/errors"

var errNoMetal = errors.New("Built without support for Metal. It needs macOS and the build tag metal")

// NewMetalMachine creates an EagerMachine that uses the GPU of a Mac. It needs the build tag metal.
func NewMetalMachine(opts ...VMOpt) (*EagerMachine, error) {
	return nil, errNoMetal
}

// MetalStats describes what a machine from NewMetalMachine did, to find out why it's slow. It needs the build tag metal.
func MetalStats(m *EagerMachine) (string, error) { return "", errNoMetal }
