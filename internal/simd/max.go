package simd

// maxPerCall is the number of elements that a loop in assembly reads at most, because it can't be interrupted.
const maxPerCall = 1 << 16

// MaxRows sets each element of out to the largest element of a row of x. The rows have the same length, which can't be 0. The largest
// element is NaN if one of them is.
func MaxRows(out, x []float32) {
	n := rowLength(len(out), len(x))
	if !Available || n < 8 {
		maxRowsShort(out, x, n)
		return
	}
	if n > maxPerCall {
		for i := range out {
			out[i] = maxLong(x[i*n : (i+1)*n])
		}
		return
	}
	for most := maxPerCall / n; len(out) > 0; {
		rows := min(most, len(out))
		maxRows(rows, n, &out[0], &x[0])
		out, x = out[rows:], x[rows*n:]
	}
}

// maxLong returns the largest element of x, which has at least 8.
func maxLong(x []float32) float32 {
	var best, part float32
	maxRows(1, min(maxPerCall, len(x)), &best, &x[0])
	for from := maxPerCall; from < len(x); from += maxPerCall {
		// the last part can start earlier, as it makes no difference if elements are read twice
		from := min(from, len(x)-8)
		maxRows(1, min(maxPerCall, len(x)-from), &part, &x[from])
		best = max(best, part)
	}
	return best
}

// maxRowsShort is MaxRows without assembly, for rows of n elements.
func maxRowsShort(out, x []float32, n int) {
	for i := range out {
		row := x[i*n : (i+1)*n]
		best := row[0]
		for _, v := range row[1:] {
			best = max(best, v)
		}
		out[i] = best
	}
}

func rowLength(rows, size int) int {
	if rows == 0 {
		return 0
	}
	if size == 0 || size%rows != 0 {
		panic("simd: the rows don't have the same length, or are empty")
	}
	return size / rows
}
