package safetensors

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"unicode/utf8"
	"unsafe"

	"gorgonia.org/tensor"
)

// SaveFile atomically writes tensors (and optional string metadata) to path in
// Hugging Face .safetensors format. If path is a symlink, the resolved target
// is updated in place; existing file permissions are preserved (new files use
// mode 0644).
func SaveFile(path string, tensors map[string]*tensor.Dense, metadata map[string]string) error {
	target := path
	if resolved, err := filepath.EvalSymlinks(path); err == nil {
		target = resolved
	} else if fi, lerr := os.Lstat(path); lerr == nil && fi.Mode()&os.ModeSymlink != 0 {
		// Dangling symlink: resolve relative link target so we write to its destination.
		if link, rerr := os.Readlink(path); rerr == nil {
			if !filepath.IsAbs(link) {
				link = filepath.Join(filepath.Dir(path), link)
			}
			target = link
		}
	}

	mode := os.FileMode(0o644)
	if info, err := os.Stat(target); err == nil {
		mode = info.Mode().Perm()
	}

	dir := filepath.Dir(target)
	tmp, err := os.CreateTemp(dir, ".safetensors-*.tmp")
	if err != nil {
		return fmt.Errorf("safetensors: create temp file: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = tmp.Close()
			_ = os.Remove(tmpName)
		}
	}()

	bw := bufio.NewWriterSize(tmp, 1<<20)
	if err := Write(bw, tensors, metadata); err != nil {
		return err
	}
	if err := bw.Flush(); err != nil {
		return fmt.Errorf("safetensors: flush %s: %w", target, err)
	}
	if err := tmp.Chmod(mode); err != nil {
		return fmt.Errorf("safetensors: chmod %s: %w", target, err)
	}
	if err := tmp.Sync(); err != nil {
		return fmt.Errorf("safetensors: sync %s: %w", target, err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("safetensors: close %s: %w", target, err)
	}
	if err := os.Rename(tmpName, target); err != nil {
		return fmt.Errorf("safetensors: rename to %s: %w", target, err)
	}
	cleanup = false
	return nil
}

// Write serializes tensors (and optional string metadata) in Hugging Face
// .safetensors format to w. Tensors are ordered by descending element byte
// size, then lexicographically by name, for deterministic aligned output.
func Write(w io.Writer, tensors map[string]*tensor.Dense, metadata map[string]string) error {
	type prepared struct {
		name     string
		dense    *tensor.Dense
		dtype    string
		elemSize int64
		shape    []int
		bytes    int64
	}
	items := make([]prepared, 0, len(tensors))
	for name, t := range tensors {
		if name == "__metadata__" {
			return fmt.Errorf("safetensors: reserved tensor name %q", name)
		}
		if !utf8.ValidString(name) {
			return fmt.Errorf("safetensors: tensor name %q is not valid UTF-8", name)
		}
		if t == nil {
			return fmt.Errorf("safetensors: tensor %q is nil", name)
		}
		dtName, elemSize, err := tensorDtypeToString(t.Dtype())
		if err != nil {
			return fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		dense, err := ensureContiguousRowMajor(t)
		if err != nil {
			return fmt.Errorf("safetensors: tensor %q: %w", name, err)
		}
		sh := dense.Shape()
		shapeSlice := make([]int, len(sh))
		numel := int64(1)
		for i, d := range sh {
			if d < 0 {
				return fmt.Errorf("safetensors: tensor %q has negative dim %d", name, d)
			}
			shapeSlice[i] = d
			var ok bool
			numel, ok = checkedMulInt64(numel, int64(d))
			if !ok {
				return fmt.Errorf("safetensors: tensor %q shape %v overflows element count", name, sh)
			}
		}
		nbytes, ok := checkedMulInt64(numel, elemSize)
		if !ok {
			return fmt.Errorf("safetensors: tensor %q byte size overflows", name)
		}
		items = append(items, prepared{
			name:     name,
			dense:    dense,
			dtype:    dtName,
			elemSize: elemSize,
			shape:    shapeSlice,
			bytes:    nbytes,
		})
	}
	// Order largest element sizes first (8 -> 4 -> 2 -> 1), then by name, so
	// multi-byte tensors keep natural alignment in the data section.
	slices.SortFunc(items, func(a, b prepared) int {
		if a.elemSize != b.elemSize {
			if a.elemSize > b.elemSize {
				return -1
			}
			return 1
		}
		if a.name < b.name {
			return -1
		}
		if a.name > b.name {
			return 1
		}
		return 0
	})

	var hdrBuf bytes.Buffer
	hdrBuf.WriteByte('{')
	firstField := true

	if len(metadata) > 0 {
		metaKeys := make([]string, 0, len(metadata))
		for k, v := range metadata {
			if !utf8.ValidString(k) {
				return fmt.Errorf("safetensors: metadata key %q is not valid UTF-8", k)
			}
			if !utf8.ValidString(v) {
				return fmt.Errorf("safetensors: metadata value for %q is not valid UTF-8", k)
			}
			metaKeys = append(metaKeys, k)
		}
		slices.Sort(metaKeys)
		hdrBuf.WriteString(`"__metadata__":{`)
		for i, k := range metaKeys {
			if i > 0 {
				hdrBuf.WriteByte(',')
			}
			kb, err := json.Marshal(k)
			if err != nil {
				return fmt.Errorf("safetensors: marshal metadata key %q: %w", k, err)
			}
			vb, err := json.Marshal(metadata[k])
			if err != nil {
				return fmt.Errorf("safetensors: marshal metadata value for %q: %w", k, err)
			}
			hdrBuf.Write(kb)
			hdrBuf.WriteByte(':')
			hdrBuf.Write(vb)
		}
		hdrBuf.WriteByte('}')
		firstField = false
	}

	var offset int64
	for _, it := range items {
		end := offset + it.bytes
		if end < offset {
			return fmt.Errorf("safetensors: total payload size overflows int64")
		}
		if !firstField {
			hdrBuf.WriteByte(',')
		}
		firstField = false
		kb, err := json.Marshal(it.name)
		if err != nil {
			return fmt.Errorf("safetensors: marshal tensor name %q: %w", it.name, err)
		}
		meta := tensorMeta{
			Dtype:       it.dtype,
			Shape:       it.shape,
			DataOffsets: [2]int64{offset, end},
		}
		mb, err := json.Marshal(meta)
		if err != nil {
			return fmt.Errorf("safetensors: marshal metadata for %q: %w", it.name, err)
		}
		hdrBuf.Write(kb)
		hdrBuf.WriteByte(':')
		hdrBuf.Write(mb)
		offset = end
	}
	hdrBuf.WriteByte('}')

	// Pad JSON header with spaces so tensor payload starts 8-byte aligned.
	for hdrBuf.Len()%8 != 0 {
		hdrBuf.WriteByte(' ')
	}
	if hdrBuf.Len() > maxHeaderBytes {
		return fmt.Errorf("safetensors: header length %d exceeds maximum %d", hdrBuf.Len(), maxHeaderBytes)
	}

	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(hdrBuf.Len()))
	if _, err := w.Write(lenBuf[:]); err != nil {
		return fmt.Errorf("safetensors: write header length: %w", err)
	}
	if _, err := w.Write(hdrBuf.Bytes()); err != nil {
		return fmt.Errorf("safetensors: write header: %w", err)
	}

	for _, it := range items {
		if it.bytes == 0 {
			continue
		}
		if err := writeTensorData(w, it.dense, it.dtype); err != nil {
			return fmt.Errorf("safetensors: write tensor %q: %w", it.name, err)
		}
	}
	return nil
}

func tensorDtypeToString(dt tensor.Dtype) (string, int64, error) {
	switch dt {
	case tensor.Float32:
		return "F32", 4, nil
	case tensor.Float64:
		return "F64", 8, nil
	case tensor.Int64:
		return "I64", 8, nil
	case tensor.Uint64:
		return "U64", 8, nil
	case tensor.Int32:
		return "I32", 4, nil
	case tensor.Uint32:
		return "U32", 4, nil
	case tensor.Int16:
		return "I16", 2, nil
	case tensor.Uint16:
		return "U16", 2, nil
	case tensor.Int8:
		return "I8", 1, nil
	case tensor.Uint8:
		return "U8", 1, nil
	case tensor.Bool:
		return "BOOL", 1, nil
	default:
		return "", 0, fmt.Errorf("unsupported dtype %v", dt)
	}
}

func ensureContiguousRowMajor(t *tensor.Dense) (*tensor.Dense, error) {
	if o := t.DataOrder(); o.IsRowMajor() && o.IsContiguous() && !t.RequiresIterator() {
		return t, nil
	}
	out := tensor.New(tensor.Of(t.Dtype()), tensor.WithShape(t.Shape().Clone()...))
	if err := tensor.Copy(out, t); err != nil {
		return nil, fmt.Errorf("materialize row-major copy: %w", err)
	}
	return out, nil
}

func writeTensorData(w io.Writer, t *tensor.Dense, dt string) error {
	switch dt {
	case "F32":
		vals := t.Float32s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
			return err
		}
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
		}
		_, err := w.Write(buf)
		return err
	case "F64":
		vals := t.Float64s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*8))
			return err
		}
		buf := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
		}
		_, err := w.Write(buf)
		return err
	case "I64":
		vals := t.Int64s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*8))
			return err
		}
		buf := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(buf[i*8:], uint64(v))
		}
		_, err := w.Write(buf)
		return err
	case "U64":
		vals := t.Uint64s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*8))
			return err
		}
		buf := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(buf[i*8:], v)
		}
		_, err := w.Write(buf)
		return err
	case "I32":
		vals := t.Int32s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
			return err
		}
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:], uint32(v))
		}
		_, err := w.Write(buf)
		return err
	case "U32":
		vals := t.Uint32s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4))
			return err
		}
		buf := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[i*4:], v)
		}
		_, err := w.Write(buf)
		return err
	case "I16":
		vals := t.Int16s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*2))
			return err
		}
		buf := make([]byte, len(vals)*2)
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[i*2:], uint16(v))
		}
		_, err := w.Write(buf)
		return err
	case "U16":
		vals := t.Uint16s()
		if isLittleEndian() {
			_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*2))
			return err
		}
		buf := make([]byte, len(vals)*2)
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[i*2:], v)
		}
		_, err := w.Write(buf)
		return err
	case "I8":
		vals := t.Int8s()
		_, err := w.Write(unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)))
		return err
	case "U8":
		vals := t.Uint8s()
		_, err := w.Write(vals)
		return err
	case "BOOL":
		vals := t.Bools()
		buf := make([]byte, len(vals))
		for i, v := range vals {
			if v {
				buf[i] = 1
			}
		}
		_, err := w.Write(buf)
		return err
	default:
		return fmt.Errorf("unsupported dtype %q", dt)
	}
}
