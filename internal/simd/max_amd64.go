//go:build !noasm

package simd

func maxRows(rows, n int, out, x *float32) {
	if useAVX2 {
		maxRowsAVX2(rows, n, out, x)
		return
	}
	maxRowsSSE2(rows, n, out, x)
}

//go:noescape
func maxRowsAVX2(rows, n int, out, x *float32)

//go:noescape
func maxRowsSSE2(rows, n int, out, x *float32)
