//go:build (!arm64 && !amd64) || noasm

package simd

func maxRows(rows, n int, out, x *float32) { panic("unreachable") }
