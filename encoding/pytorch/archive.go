package pytorch

import (
	"archive/zip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"strings"
	"unsafe"

	"gorgonia.org/tensor"
)

var nativeLittleEndian = func() bool {
	var b [2]byte
	binary.NativeEndian.PutUint16(b[:], 1)
	return b[0] == 1
}()

func isNativeByteOrder(bo binary.ByteOrder) bool {
	return (nativeLittleEndian && bo == binary.LittleEndian) ||
		(!nativeLittleEndian && bo == binary.BigEndian)
}

// StorageType identifies the PyTorch storage element type inside a checkpoint.
type StorageType string

const (
	FloatStorage         StorageType = "FloatStorage"
	DoubleStorage        StorageType = "DoubleStorage"
	HalfStorage          StorageType = "HalfStorage"
	BFloat16Storage      StorageType = "BFloat16Storage"
	LongStorage          StorageType = "LongStorage"
	IntStorage           StorageType = "IntStorage"
	ShortStorage         StorageType = "ShortStorage"
	CharStorage          StorageType = "CharStorage"
	ByteStorage          StorageType = "ByteStorage"
	BoolStorage          StorageType = "BoolStorage"
	ComplexFloatStorage  StorageType = "ComplexFloatStorage"
	ComplexDoubleStorage StorageType = "ComplexDoubleStorage"
)

func parseStorageType(name string) (StorageType, bool) {
	switch StorageType(name) {
	case FloatStorage, DoubleStorage, HalfStorage, BFloat16Storage,
		LongStorage, IntStorage, ShortStorage, CharStorage, ByteStorage, BoolStorage,
		ComplexFloatStorage, ComplexDoubleStorage:
		return StorageType(name), true
	default:
		return "", false
	}
}

// ElementSize returns the byte width of one element in the serialized storage.
func (s StorageType) ElementSize() int {
	switch s {
	case BoolStorage, ByteStorage, CharStorage:
		return 1
	case ShortStorage, HalfStorage, BFloat16Storage:
		return 2
	case IntStorage, FloatStorage:
		return 4
	case LongStorage, DoubleStorage, ComplexFloatStorage:
		return 8
	case ComplexDoubleStorage:
		return 16
	default:
		return 0
	}
}

// Dtype returns the Gorgonia tensor.Dtype produced when reading this storage.
// HalfStorage (float16) and BFloat16Storage are widened to tensor.Float32.
func (s StorageType) Dtype() tensor.Dtype {
	switch s {
	case FloatStorage, HalfStorage, BFloat16Storage:
		return tensor.Float32
	case DoubleStorage:
		return tensor.Float64
	case LongStorage:
		return tensor.Int64
	case IntStorage:
		return tensor.Int32
	case ShortStorage:
		return tensor.Int16
	case CharStorage:
		return tensor.Int8
	case ByteStorage:
		return tensor.Uint8
	case BoolStorage:
		return tensor.Bool
	case ComplexFloatStorage:
		return tensor.Complex64
	case ComplexDoubleStorage:
		return tensor.Complex128
	default:
		return tensor.Dtype{}
	}
}

// Default size limits applied when reading ZIP entries to guard against
// decompression bombs in untrusted checkpoints.
const (
	DefaultMaxPickleSize  int64 = 64 << 20 // 64 MiB
	DefaultMaxStorageSize int64 = 4 << 30  // 4 GiB per storage entry
	maxByteOrderFileSize  int64 = 64
)

// Option configures how a PyTorch archive is parsed.
type Option func(*openConfig)

type openConfig struct {
	ignoreUnknownGlobals bool
	maxPickleSize        int64
	maxStorageSize       int64
}

// WithIgnoreUnknownGlobals allows loading checkpoints that contain non-tensor
// custom Python objects (such as argparse.Namespace or optimizer classes) by
// replacing them with inert *OpaqueObject values instead of returning an
// UnsupportedGlobalError. Known dangerous code-execution globals (such as
// os, subprocess, and builtins.eval/exec) are still rejected.
func WithIgnoreUnknownGlobals() Option {
	return func(c *openConfig) {
		c.ignoreUnknownGlobals = true
	}
}

// WithMaxPickleSize sets the maximum allowed decompressed size in bytes for
// data.pkl (default DefaultMaxPickleSize). Non-positive values use the default.
func WithMaxPickleSize(maxBytes int64) Option {
	return func(c *openConfig) {
		c.maxPickleSize = maxBytes
	}
}

// WithMaxStorageSize sets the maximum allowed decompressed size in bytes for
// any single tensor storage entry (default DefaultMaxStorageSize). Non-positive
// values use the default.
func WithMaxStorageSize(maxBytes int64) Option {
	return func(c *openConfig) {
		c.maxStorageSize = maxBytes
	}
}

// TensorInfo describes a tensor present in the archive without reading its
// binary payload from disk.
type TensorInfo struct {
	Name        string
	Shape       tensor.Shape
	Strides     []int
	Offset      int64
	StorageKey  string
	StorageType StorageType
	Dtype       tensor.Dtype
}

// Archive represents an opened PyTorch ZIP checkpoint (.pth, .pt, .bin).
// Call Close when done if it was opened with Open.
type Archive struct {
	closer         io.Closer
	ra             io.ReaderAt
	size           int64
	zr             *zip.Reader
	prefix         string
	byteOrder      binary.ByteOrder
	maxStorageSize int64
	files          map[string]*zip.File
	root           any
}

// Open opens a PyTorch ZIP checkpoint file from disk and parses its data.pkl
// index. Binary tensor payloads are read lazily when Tensor or Tensors is called.
func Open(filepath string, opts ...Option) (*Archive, error) {
	f, err := os.Open(filepath)
	if err != nil {
		return nil, err
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	arch, err := OpenReader(f, info.Size(), opts...)
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	arch.closer = f
	return arch, nil
}

// OpenReader opens a PyTorch ZIP checkpoint from r and parses its data.pkl index.
func OpenReader(r io.ReaderAt, size int64, opts ...Option) (*Archive, error) {
	cfg := openConfig{
		maxPickleSize:  DefaultMaxPickleSize,
		maxStorageSize: DefaultMaxStorageSize,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.maxPickleSize <= 0 {
		cfg.maxPickleSize = DefaultMaxPickleSize
	}
	if cfg.maxStorageSize <= 0 {
		cfg.maxStorageSize = DefaultMaxStorageSize
	}

	zr, err := zip.NewReader(r, size)
	if err != nil {
		return nil, fmt.Errorf("pytorch: open zip archive: %w", err)
	}

	files := make(map[string]*zip.File, len(zr.File))
	var pklFile *zip.File
	var prefix string
	for _, f := range zr.File {
		files[f.Name] = f
		if path.Base(f.Name) == "data.pkl" && pklFile == nil {
			pklFile = f
			dir := path.Dir(f.Name)
			if dir != "." {
				prefix = dir + "/"
			}
		}
	}
	if pklFile == nil {
		return nil, fmt.Errorf("pytorch: archive does not contain data.pkl")
	}

	bo := binary.ByteOrder(binary.LittleEndian)
	if boFile, ok := files[prefix+"byteorder"]; ok {
		boBytes, err := readZipFile(boFile, maxByteOrderFileSize)
		if err != nil {
			return nil, fmt.Errorf("pytorch: read byteorder: %w", err)
		}
		if strings.TrimSpace(string(boBytes)) == "big" {
			bo = binary.BigEndian
		}
	}

	pklBytes, err := readZipFile(pklFile, cfg.maxPickleSize)
	if err != nil {
		return nil, fmt.Errorf("pytorch: read %s: %w", pklFile.Name, err)
	}

	root, err := decodePickle(pklBytes, cfg.ignoreUnknownGlobals)
	if err != nil {
		return nil, err
	}

	return &Archive{
		ra:             r,
		size:           size,
		zr:             zr,
		prefix:         prefix,
		byteOrder:      bo,
		maxStorageSize: cfg.maxStorageSize,
		files:          files,
		root:           root,
	}, nil
}

// Close closes the underlying file if the archive was opened via Open.
func (a *Archive) Close() error {
	if a.closer != nil {
		err := a.closer.Close()
		a.closer = nil
		return err
	}
	return nil
}

// Root returns the decoded top-level Python object (typically *OrderedDict or
// map[string]any). Tensors inside it remain lazy descriptors; use Tensor or
// Tensors to materialize them.
func (a *Archive) Root() any { return a.root }

// Metadata returns non-tensor entries at the archive root, preserving strings,
// numbers, booleans, and nested maps (for example, "metadata", "epoch", etc.).
func (a *Archive) Metadata() map[string]any {
	out := make(map[string]any)
	switch r := a.root.(type) {
	case *OrderedDict:
		for _, k := range r.Keys {
			v := r.Values[k]
			if !containsTensors(v) {
				out[k] = sanitizeMetadata(v)
			}
		}
	case map[string]any:
		for k, v := range r {
			if !containsTensors(v) {
				out[k] = sanitizeMetadata(v)
			}
		}
	}
	return out
}

// List returns descriptors for all tensors under root (or under the nested
// subtree specified by path segments, e.g. List("model")) without reading any
// binary storage blobs.
func (a *Archive) List(subtree ...string) ([]TensorInfo, error) {
	node, err := lookupPath(a.root, subtree)
	if err != nil {
		return nil, err
	}
	var refs []namedTensorRef
	collectTensorRefs(node, "", &refs)
	infos := make([]TensorInfo, len(refs))
	for i, r := range refs {
		infos[i] = TensorInfo{
			Name:        r.name,
			Shape:       tensor.Shape(r.ref.shape).Clone(),
			Strides:     append([]int(nil), r.ref.strides...),
			Offset:      r.ref.offset,
			StorageKey:  r.ref.storage.key,
			StorageType: r.ref.storage.storageType,
			Dtype:       r.ref.storage.storageType.Dtype(),
		}
	}
	return infos, nil
}

// Tensor materializes a single tensor addressed by its key path (for example
// Tensor("class_embed.weight") for a flat state_dict, or
// Tensor("model", "class_embed.weight") for a nested checkpoint).
func (a *Archive) Tensor(keys ...string) (*tensor.Dense, error) {
	node, err := lookupPath(a.root, keys)
	if err != nil {
		return nil, err
	}
	ref, ok := node.(tensorRef)
	if !ok {
		return nil, fmt.Errorf("pytorch: %q is %T, not a tensor", strings.Join(keys, "."), node)
	}
	return a.readTensor(ref, nil)
}

// Tensors materializes every tensor under root (or under the nested subtree
// specified by path segments, e.g. Tensors("model")).
//
// Keys are returned relative to the selected subtree. Nested sub-dictionaries
// are joined with ".".
func (a *Archive) Tensors(subtree ...string) (map[string]*tensor.Dense, error) {
	node, err := lookupPath(a.root, subtree)
	if err != nil {
		return nil, err
	}
	var refs []namedTensorRef
	collectTensorRefs(node, "", &refs)

	// Cache raw storage bytes if multiple tensors share the same storage key.
	storageCounts := make(map[string]int, len(refs))
	for _, r := range refs {
		storageCounts[r.ref.storage.key]++
	}
	cache := make(map[string][]byte)

	out := make(map[string]*tensor.Dense, len(refs))
	for _, r := range refs {
		var storageCache map[string][]byte
		if storageCounts[r.ref.storage.key] > 1 {
			storageCache = cache
		}
		t, err := a.readTensor(r.ref, storageCache)
		if err != nil {
			return nil, fmt.Errorf("pytorch: load tensor %q: %w", r.name, err)
		}
		out[r.name] = t
	}
	return out, nil
}

// Load is a convenience function that opens a PyTorch checkpoint file,
// materializes all tensors under root (or the optional subtree keys), and
// closes the file.
func Load(filepath string, opts ...Option) (map[string]*tensor.Dense, error) {
	arch, err := Open(filepath, opts...)
	if err != nil {
		return nil, err
	}
	defer arch.Close()
	return arch.Tensors()
}

// LoadSubtree opens a PyTorch checkpoint file, materializes all tensors under
// the given nested key path (e.g. "model" or "state_dict"), and closes it.
func LoadSubtree(filepath string, subtree []string, opts ...Option) (map[string]*tensor.Dense, error) {
	arch, err := Open(filepath, opts...)
	if err != nil {
		return nil, err
	}
	defer arch.Close()
	return arch.Tensors(subtree...)
}

type namedTensorRef struct {
	name string
	ref  tensorRef
}

func lookupPath(root any, keys []string) (any, error) {
	cur := root
	for i, k := range keys {
		switch node := cur.(type) {
		case *OrderedDict:
			v, ok := node.Get(k)
			if !ok {
				return nil, fmt.Errorf("pytorch: key %q not found", strings.Join(keys[:i+1], "."))
			}
			cur = v
		case map[string]any:
			v, ok := node[k]
			if !ok {
				return nil, fmt.Errorf("pytorch: key %q not found", strings.Join(keys[:i+1], "."))
			}
			cur = v
		default:
			return nil, fmt.Errorf("pytorch: cannot descend into %T at key %q", cur, k)
		}
	}
	return cur, nil
}

func collectTensorRefs(node any, prefix string, out *[]namedTensorRef) {
	switch v := node.(type) {
	case tensorRef:
		*out = append(*out, namedTensorRef{name: prefix, ref: v})
	case *OrderedDict:
		for _, k := range v.Keys {
			next := k
			if prefix != "" {
				next = prefix + "." + k
			}
			collectTensorRefs(v.Values[k], next, out)
		}
	case map[string]any:
		for k, val := range v {
			next := k
			if prefix != "" {
				next = prefix + "." + k
			}
			collectTensorRefs(val, next, out)
		}
	}
}

func containsTensors(node any) bool {
	switch v := node.(type) {
	case tensorRef:
		return true
	case *OrderedDict:
		for _, k := range v.Keys {
			if containsTensors(v.Values[k]) {
				return true
			}
		}
	case map[string]any:
		for _, val := range v {
			if containsTensors(val) {
				return true
			}
		}
	}
	return false
}

func sanitizeMetadata(v any) any {
	switch x := v.(type) {
	case *OrderedDict:
		m := make(map[string]any, len(x.Keys))
		for _, k := range x.Keys {
			m[k] = sanitizeMetadata(x.Values[k])
		}
		return m
	case map[string]any:
		m := make(map[string]any, len(x))
		for k, val := range x {
			m[k] = sanitizeMetadata(val)
		}
		return m
	case *[]any:
		s := make([]any, len(*x))
		for i, val := range *x {
			s[i] = sanitizeMetadata(val)
		}
		return s
	case pickleTuple:
		s := make([]any, len(x))
		for i, val := range x {
			s[i] = sanitizeMetadata(val)
		}
		return s
	default:
		return v
	}
}

func (a *Archive) readStorageBytes(key string, cache map[string][]byte) ([]byte, error) {
	if cache != nil {
		if raw, ok := cache[key]; ok {
			return raw, nil
		}
	}
	entryName := a.prefix + "data/" + key
	zf, ok := a.files[entryName]
	if !ok {
		return nil, fmt.Errorf("storage %q not found in archive", entryName)
	}
	raw, err := readZipFile(zf, a.maxStorageSize)
	if err != nil {
		return nil, err
	}
	if cache != nil {
		cache[key] = raw
	}
	return raw, nil
}

func (a *Archive) readTensor(ref tensorRef, cache map[string][]byte) (*tensor.Dense, error) {
	elemSize := ref.storage.storageType.ElementSize()
	if elemSize == 0 {
		return nil, fmt.Errorf("unsupported storage type %q", ref.storage.storageType)
	}
	if ref.offset < 0 {
		return nil, fmt.Errorf("negative storage offset %d", ref.offset)
	}

	numel, err := shapeNumel(ref.shape)
	if err != nil {
		return nil, err
	}
	if numel > int64(math.MaxInt) {
		return nil, fmt.Errorf("tensor element count %d overflows int", numel)
	}

	contiguous := isContiguous(ref.shape, ref.strides)

	// Fast path: uncompressed (zip.Store) contiguous native-endian numeric
	// storage can be read straight into the destination slice via ReaderAt
	// without allocating an intermediate byte buffer or hashing CRC32.
	if contiguous && cache == nil && isNativeByteOrder(a.byteOrder) && supportsDirectByteCopy(ref.storage.storageType) {
		entryName := a.prefix + "data/" + ref.storage.key
		zf, ok := a.files[entryName]
		if !ok {
			return nil, fmt.Errorf("storage %q not found in archive", entryName)
		}
		if zf.Method == zip.Store && a.ra != nil {
			return a.readStoredDirect(zf, ref, numel, elemSize)
		}
	}

	raw, err := a.readStorageBytes(ref.storage.key, cache)
	if err != nil {
		return nil, err
	}
	if err := validateTensorBounds(int64(len(raw)), elemSize, ref, numel, contiguous); err != nil {
		return nil, err
	}

	backing, err := decodeElements(raw, a.byteOrder, ref.storage.storageType, ref.offset, ref.shape, ref.strides, numel, contiguous)
	if err != nil {
		return nil, err
	}

	return wrapDense(ref.shape, backing), nil
}

func wrapDense(shape []int, backing any) *tensor.Dense {
	if len(shape) == 0 {
		return tensor.New(tensor.WithShape(), tensor.WithBacking(backing))
	}
	return tensor.New(tensor.WithShape(shape...), tensor.WithBacking(backing))
}

func supportsDirectByteCopy(st StorageType) bool {
	switch st {
	case FloatStorage, DoubleStorage,
		LongStorage, IntStorage, ShortStorage, CharStorage, ByteStorage,
		ComplexFloatStorage, ComplexDoubleStorage:
		return true
	default:
		return false
	}
}

func validateTensorBounds(rawBytes int64, elemSize int, ref tensorRef, numel int64, contiguous bool) error {
	totalStorageElems := rawBytes / int64(elemSize)
	if numel == 0 {
		return nil
	}
	if contiguous {
		endIdx, err := safeAddInt64(ref.offset, numel)
		if err != nil {
			return fmt.Errorf("tensor offset+numel overflow: %w", err)
		}
		if endIdx > totalStorageElems {
			return fmt.Errorf("tensor range [%d:%d] exceeds storage length %d", ref.offset, endIdx, totalStorageElems)
		}
		endBytes, err := safeMulInt64(endIdx, int64(elemSize))
		if err != nil || endBytes > rawBytes {
			return fmt.Errorf("tensor byte range exceeds storage size %d", rawBytes)
		}
		return nil
	}
	maxIdx, minIdx, err := stridedBounds(ref.offset, ref.shape, ref.strides)
	if err != nil {
		return fmt.Errorf("strided tensor bounds overflow: %w", err)
	}
	if minIdx < 0 || maxIdx >= totalStorageElems {
		return fmt.Errorf("strided tensor bounds [%d..%d] out of storage length %d", minIdx, maxIdx, totalStorageElems)
	}
	endElem, err := safeAddInt64(maxIdx, 1)
	if err != nil {
		return fmt.Errorf("strided tensor end index overflow: %w", err)
	}
	endBytes, err := safeMulInt64(endElem, int64(elemSize))
	if err != nil || endBytes > rawBytes {
		return fmt.Errorf("strided tensor byte range exceeds storage size %d", rawBytes)
	}
	return nil
}

func (a *Archive) readStoredDirect(zf *zip.File, ref tensorRef, numel int64, elemSize int) (*tensor.Dense, error) {
	if zf.UncompressedSize64 > uint64(a.maxStorageSize) {
		return nil, fmt.Errorf("entry %q uncompressed size %d exceeds limit %d", zf.Name, zf.UncompressedSize64, a.maxStorageSize)
	}
	if zf.CompressedSize64 != zf.UncompressedSize64 {
		return nil, fmt.Errorf("entry %q stored size mismatch (%d != %d)", zf.Name, zf.CompressedSize64, zf.UncompressedSize64)
	}
	rawBytes := int64(zf.UncompressedSize64)
	if err := validateTensorBounds(rawBytes, elemSize, ref, numel, true); err != nil {
		return nil, err
	}
	dataOff, err := zf.DataOffset()
	if err != nil {
		return nil, fmt.Errorf("locate entry %q: %w", zf.Name, err)
	}
	entryEnd, err := safeAddInt64(dataOff, rawBytes)
	if err != nil || dataOff < 0 || entryEnd > a.size {
		return nil, fmt.Errorf("entry %q extends past archive end", zf.Name)
	}

	backing, dstBytes, err := allocBacking(ref.storage.storageType, int(numel))
	if err != nil {
		return nil, err
	}
	if len(dstBytes) > 0 {
		byteOff, err := safeMulInt64(ref.offset, int64(elemSize))
		if err != nil {
			return nil, fmt.Errorf("tensor byte offset overflow: %w", err)
		}
		readOff, err := safeAddInt64(dataOff, byteOff)
		if err != nil {
			return nil, fmt.Errorf("tensor file offset overflow: %w", err)
		}
		if err := readFullAt(a.ra, dstBytes, readOff); err != nil {
			return nil, fmt.Errorf("read storage %q: %w", zf.Name, err)
		}
	}
	return wrapDense(ref.shape, backing), nil
}

func readFullAt(r io.ReaderAt, dst []byte, off int64) error {
	var total int
	for total < len(dst) {
		n, err := r.ReadAt(dst[total:], off+int64(total))
		total += n
		if err != nil {
			if err == io.EOF && total == len(dst) {
				return nil
			}
			return err
		}
		if n == 0 {
			return io.ErrUnexpectedEOF
		}
	}
	return nil
}

func allocBacking(st StorageType, n int) (backing any, rawView []byte, err error) {
	switch st {
	case FloatStorage:
		s := make([]float32, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*4)
		}
		return s, rawView, nil
	case DoubleStorage:
		s := make([]float64, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*8)
		}
		return s, rawView, nil
	case LongStorage:
		s := make([]int64, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*8)
		}
		return s, rawView, nil
	case IntStorage:
		s := make([]int32, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*4)
		}
		return s, rawView, nil
	case ShortStorage:
		s := make([]int16, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*2)
		}
		return s, rawView, nil
	case CharStorage:
		s := make([]int8, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n)
		}
		return s, rawView, nil
	case ByteStorage:
		s := make([]uint8, n)
		return s, s, nil
	case ComplexFloatStorage:
		s := make([]complex64, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*8)
		}
		return s, rawView, nil
	case ComplexDoubleStorage:
		s := make([]complex128, n)
		if n > 0 {
			rawView = unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), n*16)
		}
		return s, rawView, nil
	default:
		return nil, nil, fmt.Errorf("unsupported direct-copy storage type %q", st)
	}
}

func readZipFile(zf *zip.File, maxBytes int64) ([]byte, error) {
	if zf.UncompressedSize64 > uint64(maxBytes) {
		return nil, fmt.Errorf("entry %q uncompressed size %d exceeds limit %d", zf.Name, zf.UncompressedSize64, maxBytes)
	}
	rc, err := zf.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()

	// Pre-allocate to the declared uncompressed size (capped to avoid trusting
	// an inflated header before reading) to avoid repeated io.ReadAll growth.
	hint := int64(zf.UncompressedSize64)
	if hint > maxBytes {
		hint = maxBytes
	}
	if hint > 64<<20 {
		hint = 64 << 20
	}
	buf := make([]byte, 0, hint+1)
	lr := io.LimitReader(rc, maxBytes+1)
	for {
		if len(buf) == cap(buf) {
			newCap := cap(buf) * 2
			if newCap < 512 {
				newCap = 512
			}
			if int64(newCap) > maxBytes+1 {
				newCap = int(maxBytes + 1)
			}
			next := make([]byte, len(buf), newCap)
			copy(next, buf)
			buf = next
		}
		n, err := lr.Read(buf[len(buf):cap(buf)])
		buf = buf[:len(buf)+n]
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
	}
	if int64(len(buf)) > maxBytes {
		return nil, fmt.Errorf("entry %q decompressed data exceeds limit %d", zf.Name, maxBytes)
	}
	return buf, nil
}

func shapeNumel(shape []int) (int64, error) {
	var n int64 = 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d in shape %v", d, shape)
		}
		if d == 0 {
			return 0, nil
		}
		if n > math.MaxInt64/int64(d) {
			return 0, fmt.Errorf("shape %v overflows int64", shape)
		}
		n *= int64(d)
	}
	return n, nil
}

func isContiguous(shape, strides []int) bool {
	if len(shape) == 0 {
		return true
	}
	expected := 1
	for i := len(shape) - 1; i >= 0; i-- {
		if shape[i] == 0 {
			return true
		}
		if shape[i] != 1 && strides[i] != expected {
			return false
		}
		expected *= shape[i]
	}
	return true
}

func stridedBounds(offset int64, shape, strides []int) (maxIdx, minIdx int64, err error) {
	maxIdx = offset
	minIdx = offset
	for i, d := range shape {
		if d <= 1 {
			continue
		}
		delta, err := safeMulInt64(int64(d-1), int64(strides[i]))
		if err != nil {
			return 0, 0, err
		}
		if delta >= 0 {
			maxIdx, err = safeAddInt64(maxIdx, delta)
			if err != nil {
				return 0, 0, err
			}
		} else {
			minIdx, err = safeAddInt64(minIdx, delta)
			if err != nil {
				return 0, 0, err
			}
		}
	}
	return maxIdx, minIdx, nil
}

func safeAddInt64(a, b int64) (int64, error) {
	if b > 0 && a > math.MaxInt64-b {
		return 0, fmt.Errorf("int64 overflow adding %d + %d", a, b)
	}
	if b < 0 && a < math.MinInt64-b {
		return 0, fmt.Errorf("int64 underflow adding %d + %d", a, b)
	}
	return a + b, nil
}

func safeMulInt64(a, b int64) (int64, error) {
	if a == 0 || b == 0 {
		return 0, nil
	}
	if a == math.MinInt64 && b == -1 || b == math.MinInt64 && a == -1 {
		return 0, fmt.Errorf("int64 overflow multiplying %d * %d", a, b)
	}
	res := a * b
	if res/b != a {
		return 0, fmt.Errorf("int64 overflow multiplying %d * %d", a, b)
	}
	return res, nil
}

func decodeElements(
	raw []byte,
	bo binary.ByteOrder,
	st StorageType,
	offset int64,
	shape, strides []int,
	numel int64,
	contiguous bool,
) (any, error) {
	n := int(numel)
	elemSize := st.ElementSize()

	// Fast path for contiguous native-endian slices already in raw: single copy
	// instead of per-element closure calls.
	if contiguous && isNativeByteOrder(bo) && supportsDirectByteCopy(st) {
		backing, dstBytes, err := allocBacking(st, n)
		if err != nil {
			return nil, err
		}
		if len(dstBytes) > 0 {
			base := offset * int64(elemSize)
			copy(dstBytes, raw[base:base+int64(len(dstBytes))])
		}
		return backing, nil
	}

	// Fast contiguous loops for Half/BFloat16/Bool and non-native byte order.
	if contiguous {
		base := offset * int64(elemSize)
		switch st {
		case FloatStorage:
			out := make([]float32, n)
			for i := 0; i < n; i++ {
				out[i] = math.Float32frombits(bo.Uint32(raw[base+int64(i)*4:]))
			}
			return out, nil
		case DoubleStorage:
			out := make([]float64, n)
			for i := 0; i < n; i++ {
				out[i] = math.Float64frombits(bo.Uint64(raw[base+int64(i)*8:]))
			}
			return out, nil
		case HalfStorage:
			out := make([]float32, n)
			for i := 0; i < n; i++ {
				out[i] = float16ToFloat32(bo.Uint16(raw[base+int64(i)*2:]))
			}
			return out, nil
		case BFloat16Storage:
			out := make([]float32, n)
			for i := 0; i < n; i++ {
				out[i] = math.Float32frombits(uint32(bo.Uint16(raw[base+int64(i)*2:])) << 16)
			}
			return out, nil
		case LongStorage:
			out := make([]int64, n)
			for i := 0; i < n; i++ {
				out[i] = int64(bo.Uint64(raw[base+int64(i)*8:]))
			}
			return out, nil
		case IntStorage:
			out := make([]int32, n)
			for i := 0; i < n; i++ {
				out[i] = int32(bo.Uint32(raw[base+int64(i)*4:]))
			}
			return out, nil
		case ShortStorage:
			out := make([]int16, n)
			for i := 0; i < n; i++ {
				out[i] = int16(bo.Uint16(raw[base+int64(i)*2:]))
			}
			return out, nil
		case CharStorage:
			out := make([]int8, n)
			for i := 0; i < n; i++ {
				out[i] = int8(raw[base+int64(i)])
			}
			return out, nil
		case ByteStorage:
			out := make([]uint8, n)
			copy(out, raw[base:base+int64(n)])
			return out, nil
		case BoolStorage:
			out := make([]bool, n)
			for i := 0; i < n; i++ {
				out[i] = raw[base+int64(i)] != 0
			}
			return out, nil
		case ComplexFloatStorage:
			out := make([]complex64, n)
			for i := 0; i < n; i++ {
				off := base + int64(i)*8
				out[i] = complex(math.Float32frombits(bo.Uint32(raw[off:])), math.Float32frombits(bo.Uint32(raw[off+4:])))
			}
			return out, nil
		case ComplexDoubleStorage:
			out := make([]complex128, n)
			for i := 0; i < n; i++ {
				off := base + int64(i)*16
				out[i] = complex(math.Float64frombits(bo.Uint64(raw[off:])), math.Float64frombits(bo.Uint64(raw[off+8:])))
			}
			return out, nil
		default:
			return nil, fmt.Errorf("unsupported storage type %q", st)
		}
	}

	// Non-contiguous strided fallback.
	visit := func(fn func(outIdx int, byteOff int64)) {
		if n == 0 {
			return
		}
		coords := make([]int, len(shape))
		for i := 0; i < n; i++ {
			idx := offset
			for d := range shape {
				idx += int64(coords[d]) * int64(strides[d])
			}
			fn(i, idx*int64(elemSize))
			for d := len(shape) - 1; d >= 0; d-- {
				coords[d]++
				if coords[d] < shape[d] {
					break
				}
				coords[d] = 0
			}
		}
	}

	switch st {
	case FloatStorage:
		out := make([]float32, n)
		visit(func(i int, off int64) {
			out[i] = math.Float32frombits(bo.Uint32(raw[off:]))
		})
		return out, nil
	case DoubleStorage:
		out := make([]float64, n)
		visit(func(i int, off int64) {
			out[i] = math.Float64frombits(bo.Uint64(raw[off:]))
		})
		return out, nil
	case HalfStorage:
		out := make([]float32, n)
		visit(func(i int, off int64) {
			out[i] = float16ToFloat32(bo.Uint16(raw[off:]))
		})
		return out, nil
	case BFloat16Storage:
		out := make([]float32, n)
		visit(func(i int, off int64) {
			out[i] = math.Float32frombits(uint32(bo.Uint16(raw[off:])) << 16)
		})
		return out, nil
	case LongStorage:
		out := make([]int64, n)
		visit(func(i int, off int64) {
			out[i] = int64(bo.Uint64(raw[off:]))
		})
		return out, nil
	case IntStorage:
		out := make([]int32, n)
		visit(func(i int, off int64) {
			out[i] = int32(bo.Uint32(raw[off:]))
		})
		return out, nil
	case ShortStorage:
		out := make([]int16, n)
		visit(func(i int, off int64) {
			out[i] = int16(bo.Uint16(raw[off:]))
		})
		return out, nil
	case CharStorage:
		out := make([]int8, n)
		visit(func(i int, off int64) {
			out[i] = int8(raw[off])
		})
		return out, nil
	case ByteStorage:
		out := make([]uint8, n)
		visit(func(i int, off int64) {
			out[i] = raw[off]
		})
		return out, nil
	case BoolStorage:
		out := make([]bool, n)
		visit(func(i int, off int64) {
			out[i] = raw[off] != 0
		})
		return out, nil
	case ComplexFloatStorage:
		out := make([]complex64, n)
		visit(func(i int, off int64) {
			re := math.Float32frombits(bo.Uint32(raw[off:]))
			im := math.Float32frombits(bo.Uint32(raw[off+4:]))
			out[i] = complex(re, im)
		})
		return out, nil
	case ComplexDoubleStorage:
		out := make([]complex128, n)
		visit(func(i int, off int64) {
			re := math.Float64frombits(bo.Uint64(raw[off:]))
			im := math.Float64frombits(bo.Uint64(raw[off+8:]))
			out[i] = complex(re, im)
		})
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported storage type %q", st)
	}
}

// float16ToFloat32 converts an IEEE 754 binary16 bit pattern to float32.
func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x03ff)

	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal float16 -> normalize to float32
		e := uint32(127 - 14)
		for (mant & 0x0400) == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x03ff
		return math.Float32frombits(sign | (e << 23) | (mant << 13))
	case 0x1f:
		// Inf or NaN
		return math.Float32frombits(sign | (0xff << 23) | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
}
