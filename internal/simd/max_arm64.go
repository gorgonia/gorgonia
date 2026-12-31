//go:build !noasm

package simd

// maxRows sets each element of out to the largest element of a row of x. n has to be at least 8.
//
//go:noescape
func maxRows(rows, n int, out, x *float32)
