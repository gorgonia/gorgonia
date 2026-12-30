//go:build !noasm

package simd

func init() { boundsTests = append(boundsTests, TestBounds) }
