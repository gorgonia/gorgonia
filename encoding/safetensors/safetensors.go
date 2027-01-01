// Package safetensors reads and writes Hugging Face .safetensors weight files
// using Gorgonia dense tensors without external dependencies.
package safetensors

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"unsafe"

	"gorgonia.org/tensor"
)

const (
	// maxHeaderBytes caps the JSON metadata header to prevent DoS allocations
	// from malformed files (matches Hugging Face safetensors' 100 MiB cap).
	maxHeaderBytes = 100 << 20
)

type tensorMeta struct {
	Dtype       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

// IsSafetensors reports whether r begins with a valid safetensors header
// prefix: an 8-byte little-endian uint64 header length within bounds followed
// by a JSON object opening brace '{'.
func IsSafetensors(r io.ReaderAt, size int64) bool {
	if size < 10 {
		return false
	}
	var prefix [9]byte
	if _, err := r.ReadAt(prefix[:], 0); err != nil {
		return false
	}
	hdrLen := binary.LittleEndian.Uint64(prefix[:8])
	if hdrLen < 2 || hdrLen > maxHeaderBytes || int64(8+hdrLen) > size {
		return false
	}
	return prefix[8] == '{'
}

// LoadFile loads all tensors from a .safetensors file at path.
func LoadFile(path string) (map[string]*tensor.Dense, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	return LoadReader(f, info.Size())
}

func checkedMulInt64(a, b int64) (int64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a < 0 || b < 0 {
		return 0, false
	}
	if a > math.MaxInt64/b {
		return 0, false
	}
	return a * b, true
}

// LoadReader parses a .safetensors stream from r of total byte length size.
func LoadReader(r io.ReaderAt, size int64) (map[string]*tensor.Dense, error) {
	if size < 10 {
		return nil, fmt.Errorf("safetensors: file too small (%d bytes)", size)
	}
	var lenBuf [8]byte
	if _, err := r.ReadAt(lenBuf[:], 0); err != nil {
		return nil, fmt.Errorf("safetensors: read header length: %w", err)
	}
	hdrLen := binary.LittleEndian.Uint64(lenBuf[:])
	if hdrLen < 2 || hdrLen > maxHeaderBytes || int64(8+hdrLen) > size {
		return nil, fmt.Errorf("safetensors: invalid header length %d (file size %d)", hdrLen, size)
	}

	hdrBytes := make([]byte, hdrLen)
	if _, err := r.ReadAt(hdrBytes, 8); err != nil {
		return nil, fmt.Errorf("safetensors: read header: %w", err)
	}
	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(hdrBytes, &rawMap); err != nil {
		return nil, fmt.Errorf("safetensors: parse header JSON: %w", err)
	}

	dataStart := int64(8 + hdrLen)
	dataLen := size - dataStart

	type parsedEntry struct {
		name  string
		meta  tensorMeta
		numel int
	}
	entries := make([]parsedEntry, 0, len(rawMap))

	for name, raw := range rawMap {
		if name == "__metadata__" {
			continue
		}
		var meta tensorMeta
		if err := json.Unmarshal(raw, &meta); err != nil {
			return nil, fmt.Errorf("safetensors: parse entry %q: %w", name, err)
		}
		start, end := meta.DataOffsets[0], meta.DataOffsets[1]
		if start < 0 || end < start || end > dataLen {
			return nil, fmt.Errorf("safetensors: tensor %q offsets [%d,%d] out of range [0,%d]", name, start, end, dataLen)
		}
		numel := int64(1)
		for _, d := range meta.Shape {
			if d < 0 {
				return nil, fmt.Errorf("safetensors: tensor %q has negative dim %d", name, d)
			}
			var ok bool
			numel, ok = checkedMulInt64(numel, int64(d))
			if !ok {
				return nil, fmt.Errorf("safetensors: tensor %q shape %v overflows element count", name, meta.Shape)
			}
		}
		elemSize, err := dtypeByteSize(meta.Dtype)
		if err != nil {
			return nil, fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		wantBytes, ok := checkedMulInt64(numel, elemSize)
		if !ok {
			return nil, fmt.Errorf("safetensors: tensor %q byte size overflows", name)
		}
		byteLen := end - start
		if wantBytes != byteLen {
			return nil, fmt.Errorf("safetensors: tensor %q byte length %d != shape %v * %d", name, byteLen, meta.Shape, elemSize)
		}
		if numel > int64(math.MaxInt) {
			return nil, fmt.Errorf("safetensors: tensor %q element count %d exceeds MaxInt", name, numel)
		}
		entries = append(entries, parsedEntry{name: name, meta: meta, numel: int(numel)})
	}

	// Reject overlapping non-empty tensor byte ranges to prevent crafted headers
	// from aliasing the same file bytes into huge total allocations.
	slices.SortFunc(entries, func(a, b parsedEntry) int {
		if a.meta.DataOffsets[0] != b.meta.DataOffsets[0] {
			if a.meta.DataOffsets[0] < b.meta.DataOffsets[0] {
				return -1
			}
			return 1
		}
		if a.meta.DataOffsets[1] < b.meta.DataOffsets[1] {
			return -1
		}
		if a.meta.DataOffsets[1] > b.meta.DataOffsets[1] {
			return 1
		}
		return 0
	})
	var prevEnd int64
	var prevName string
	for _, e := range entries {
		start, end := e.meta.DataOffsets[0], e.meta.DataOffsets[1]
		if end == start {
			continue
		}
		if prevName != "" && start < prevEnd {
			return nil, fmt.Errorf("safetensors: tensors %q and %q have overlapping data offsets", prevName, e.name)
		}
		prevEnd = end
		prevName = e.name
	}

	out := make(map[string]*tensor.Dense, len(entries))
	for _, e := range entries {
		byteLen := e.meta.DataOffsets[1] - e.meta.DataOffsets[0]
		buf := make([]byte, byteLen)
		if byteLen > 0 {
			if _, err := r.ReadAt(buf, dataStart+e.meta.DataOffsets[0]); err != nil {
				return nil, fmt.Errorf("safetensors: read tensor %q: %w", e.name, err)
			}
		}
		t, err := decodeTensor(e.meta.Dtype, e.meta.Shape, e.numel, buf)
		if err != nil {
			return nil, fmt.Errorf("safetensors: decode tensor %q: %w", e.name, err)
		}
		out[e.name] = t
	}
	return out, nil
}

func dtypeByteSize(dt string) (int64, error) {
	switch dt {
	case "F64", "I64", "U64":
		return 8, nil
	case "F32", "I32", "U32":
		return 4, nil
	case "F16", "BF16", "I16", "U16":
		return 2, nil
	case "I8", "U8", "BOOL":
		return 1, nil
	default:
		return 0, fmt.Errorf("unsupported dtype %q", dt)
	}
}

func decodeTensor(dt string, shape []int, numel int, buf []byte) (*tensor.Dense, error) {
	sh := tensor.Shape(shape)
	if len(sh) == 0 {
		sh = tensor.Shape{}
	}
	switch dt {
	case "F32":
		vals := make([]float32, numel)
		if isLittleEndian() && numel > 0 {
			copy(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), numel*4), buf)
		} else {
			for i := 0; i < numel; i++ {
				vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
			}
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "F64":
		vals := make([]float64, numel)
		for i := 0; i < numel; i++ {
			vals[i] = math.Float64frombits(binary.LittleEndian.Uint64(buf[i*8:]))
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "BF16":
		vals := make([]float32, numel)
		for i := 0; i < numel; i++ {
			bits := uint32(binary.LittleEndian.Uint16(buf[i*2:])) << 16
			vals[i] = math.Float32frombits(bits)
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "F16":
		vals := make([]float32, numel)
		for i := 0; i < numel; i++ {
			vals[i] = float16ToFloat32(binary.LittleEndian.Uint16(buf[i*2:]))
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "I64":
		vals := make([]int64, numel)
		for i := 0; i < numel; i++ {
			vals[i] = int64(binary.LittleEndian.Uint64(buf[i*8:]))
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "U64":
		vals := make([]uint64, numel)
		for i := 0; i < numel; i++ {
			vals[i] = binary.LittleEndian.Uint64(buf[i*8:])
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "I32":
		vals := make([]int32, numel)
		for i := 0; i < numel; i++ {
			vals[i] = int32(binary.LittleEndian.Uint32(buf[i*4:]))
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "U32":
		vals := make([]uint32, numel)
		for i := 0; i < numel; i++ {
			vals[i] = binary.LittleEndian.Uint32(buf[i*4:])
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "I16":
		vals := make([]int16, numel)
		for i := 0; i < numel; i++ {
			vals[i] = int16(binary.LittleEndian.Uint16(buf[i*2:]))
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "U16":
		vals := make([]uint16, numel)
		for i := 0; i < numel; i++ {
			vals[i] = binary.LittleEndian.Uint16(buf[i*2:])
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "I8":
		vals := make([]int8, numel)
		for i := 0; i < numel; i++ {
			vals[i] = int8(buf[i])
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "U8":
		vals := make([]uint8, numel)
		copy(vals, buf)
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	case "BOOL":
		vals := make([]bool, numel)
		for i := 0; i < numel; i++ {
			vals[i] = buf[i] != 0
		}
		return tensor.New(tensor.WithShape(sh...), tensor.WithBacking(vals)), nil
	default:
		return nil, fmt.Errorf("unsupported dtype %q", dt)
	}
}

func isLittleEndian() bool {
	var x uint16 = 1
	return *(*byte)(unsafe.Pointer(&x)) == 1
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal: normalize mantissa and track signed exponent cleanly.
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= ^uint32(0x400)
		return math.Float32frombits(sign | (uint32(exp+127-15) << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | (uint32(exp+127-15) << 23) | (mant << 13))
	}
}
