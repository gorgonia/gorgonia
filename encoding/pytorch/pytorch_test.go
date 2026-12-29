package pytorch

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// buildSyntheticZip builds an in-memory PyTorch ZIP archive with the given
// data.pkl bytes, byteorder ("little" or "big"), and raw storage blobs.
func buildSyntheticZip(t *testing.T, pkl []byte, byteOrder string, storages map[string][]byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)

	writeEntry := func(name string, data []byte) {
		w, err := zw.Create(name)
		require.NoError(t, err)
		_, err = w.Write(data)
		require.NoError(t, err)
	}

	writeEntry("archive/data.pkl", pkl)
	writeEntry("archive/version", []byte("3\n"))
	if byteOrder != "" {
		writeEntry("archive/byteorder", []byte(byteOrder))
	}
	for k, v := range storages {
		writeEntry("archive/data/"+k, v)
	}
	require.NoError(t, zw.Close())
	return buf.Bytes()
}

// encodePklString encodes a SHORT_BINUNICODE or BINUNICODE opcode.
func encodePklString(buf *bytes.Buffer, s string) {
	if len(s) < 256 {
		buf.WriteByte(0x8c) // SHORT_BINUNICODE
		buf.WriteByte(byte(len(s)))
	} else {
		buf.WriteByte('X') // BINUNICODE
		_ = binary.Write(buf, binary.LittleEndian, uint32(len(s)))
	}
	buf.WriteString(s)
}

func encodePklInt(buf *bytes.Buffer, v int64) {
	switch {
	case v >= 0 && v < 256:
		buf.WriteByte('K') // BININT1
		buf.WriteByte(byte(v))
	case v >= 0 && v < 65536:
		buf.WriteByte('M') // BININT2
		_ = binary.Write(buf, binary.LittleEndian, uint16(v))
	case v >= math.MinInt32 && v <= math.MaxInt32:
		buf.WriteByte('J') // BININT
		_ = binary.Write(buf, binary.LittleEndian, int32(v))
	default:
		buf.WriteByte(0x8a) // LONG1 (8-byte signed little-endian)
		buf.WriteByte(8)
		_ = binary.Write(buf, binary.LittleEndian, v)
	}
}

func encodePklIntTuple(buf *bytes.Buffer, vals []int) {
	switch len(vals) {
	case 0:
		buf.WriteByte(')') // EMPTY_TUPLE
	case 1:
		encodePklInt(buf, int64(vals[0]))
		buf.WriteByte(0x85) // TUPLE1
	case 2:
		encodePklInt(buf, int64(vals[0]))
		encodePklInt(buf, int64(vals[1]))
		buf.WriteByte(0x86) // TUPLE2
	case 3:
		encodePklInt(buf, int64(vals[0]))
		encodePklInt(buf, int64(vals[1]))
		encodePklInt(buf, int64(vals[2]))
		buf.WriteByte(0x87) // TUPLE3
	default:
		buf.WriteByte('(') // MARK
		for _, v := range vals {
			encodePklInt(buf, int64(v))
		}
		buf.WriteByte('t') // TUPLE
	}
}

func encodeRebuildTensorV2(buf *bytes.Buffer, storageType, storageKey string, numel, offset int64, shape, strides []int) {
	// GLOBAL torch._utils _rebuild_tensor_v2
	buf.WriteString("ctorch._utils\n_rebuild_tensor_v2\n")
	buf.WriteByte('(') // MARK for _rebuild_tensor_v2 args
	// Persistent ID tuple: ("storage", torch.<Storage>, key, "cpu", numel)
	buf.WriteByte('(') // MARK for pid tuple
	encodePklString(buf, "storage")
	buf.WriteString("ctorch\n" + storageType + "\n")
	encodePklString(buf, storageKey)
	encodePklString(buf, "cpu")
	encodePklInt(buf, numel)
	buf.WriteByte('t') // TUPLE
	buf.WriteByte('Q') // BINPERSID

	encodePklInt(buf, offset)
	encodePklIntTuple(buf, shape)
	encodePklIntTuple(buf, strides)
	buf.WriteByte(0x89) // NEWFALSE (requires_grad)
	buf.WriteString("ccollections\nOrderedDict\n)R")
	buf.WriteByte('t') // TUPLE args
	buf.WriteByte('R') // REDUCE
}

func TestFloat16ToFloat32(t *testing.T) {
	cases := []struct {
		name string
		bits uint16
		want float32
	}{
		{"zero", 0x0000, 0},
		{"neg_zero", 0x8000, float32(math.Copysign(0, -1))},
		{"one", 0x3c00, 1.0},
		{"neg_two", 0xc000, -2.0},
		{"half", 0x3800, 0.5},
		{"neg_1_25", 0xbd00, -1.25},
		{"smallest_subnormal", 0x0001, float32(math.Ldexp(1, -24))},
		{"largest_subnormal", 0x03ff, float32(1023) * float32(math.Ldexp(1, -24))},
		{"max_normal", 0x7bff, 65504.0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := float16ToFloat32(tc.bits)
			assert.Equal(t, math.Float32bits(tc.want), math.Float32bits(got))
		})
	}
	assert.True(t, math.IsInf(float64(float16ToFloat32(0x7c00)), +1))
	assert.True(t, math.IsInf(float64(float16ToFloat32(0xfc00)), -1))
	assert.True(t, math.IsNaN(float64(float16ToFloat32(0x7e00))))
}

func TestOpenReader_AllStorageDtypesStridesAndMetadata(t *testing.T) {
	// Exercises all 12 PyTorch storage dtypes, transposed and offset views
	// sharing a storage, 0-D scalar, empty tensor, and nested metadata.
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x04}) // PROTO 4
	pkl.WriteByte('}')            // EMPTY_DICT root
	pkl.WriteByte('(')            // MARK

	encodePklString(&pkl, "model")
	pkl.WriteString("ccollections\nOrderedDict\n)R")
	pkl.WriteByte('(') // MARK for model OrderedDict
	encodePklString(&pkl, "w_f32")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 6, 0, []int{2, 3}, []int{3, 1})
	encodePklString(&pkl, "w_t")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 6, 0, []int{3, 2}, []int{1, 3})
	encodePklString(&pkl, "w_sub")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 6, 1, []int{2, 2}, []int{3, 1})
	encodePklString(&pkl, "w_f64")
	encodeRebuildTensorV2(&pkl, "DoubleStorage", "1", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_f16")
	encodeRebuildTensorV2(&pkl, "HalfStorage", "2", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_bf16")
	encodeRebuildTensorV2(&pkl, "BFloat16Storage", "3", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_i64")
	encodeRebuildTensorV2(&pkl, "LongStorage", "4", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_i32")
	encodeRebuildTensorV2(&pkl, "IntStorage", "5", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_i16")
	encodeRebuildTensorV2(&pkl, "ShortStorage", "6", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_i8")
	encodeRebuildTensorV2(&pkl, "CharStorage", "7", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_u8")
	encodeRebuildTensorV2(&pkl, "ByteStorage", "8", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_bool")
	encodeRebuildTensorV2(&pkl, "BoolStorage", "9", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_c64")
	encodeRebuildTensorV2(&pkl, "ComplexFloatStorage", "10", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_c128")
	encodeRebuildTensorV2(&pkl, "ComplexDoubleStorage", "11", 1, 0, []int{1}, []int{1})
	encodePklString(&pkl, "scalar")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "12", 1, 0, []int{}, []int{})
	encodePklString(&pkl, "empty")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "13", 0, 0, []int{0, 4}, []int{4, 1})
	pkl.WriteByte('u') // SETITEMS

	encodePklString(&pkl, "metadata")
	pkl.WriteByte('}')
	pkl.WriteByte('(')
	encodePklString(&pkl, "version")
	encodePklString(&pkl, "v1")
	encodePklString(&pkl, "epoch")
	encodePklInt(&pkl, 7)
	pkl.WriteByte('u')

	pkl.WriteByte('u') // SETITEMS root
	pkl.WriteByte('.') // STOP

	pack := func(vals ...any) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}

	zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{
		"0":  pack(float32(0), float32(1), float32(2), float32(3), float32(4), float32(5)),
		"1":  pack(float64(1.5), float64(-2.25)),
		"2":  pack(uint16(0x3800), uint16(0xbd00)), // 0.5, -1.25
		"3":  pack(uint16(0x3f80), uint16(0x4000)), // 1.0, 2.0 in bf16
		"4":  pack(int64(10), int64(-20)),
		"5":  pack(int32(100000), int32(-200000)),
		"6":  pack(int16(-32768), int16(32767)),
		"7":  pack(int8(-128), int8(127)),
		"8":  {0, 255},
		"9":  {1, 0},
		"10": pack(float32(1.5), float32(-2.0), float32(3.0), float32(0.5)),
		"11": pack(float64(2.5), float64(-4.25)),
		"12": pack(float32(3.5)),
		"13": {},
	})

	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.NoError(t, err)
	defer arch.Close()

	meta := arch.Metadata()
	require.Contains(t, meta, "metadata")
	assert.Equal(t, map[string]any{"version": "v1", "epoch": int64(7)}, meta["metadata"])
	assert.NotContains(t, meta, "model")

	infos, err := arch.List("model")
	require.NoError(t, err)
	require.Len(t, infos, 16)
	assert.Equal(t, "w_f32", infos[0].Name)
	assert.Equal(t, tensor.Shape{2, 3}, infos[0].Shape)
	assert.Equal(t, FloatStorage, infos[0].StorageType)
	assert.Equal(t, tensor.Float32, infos[0].Dtype)

	single, err := arch.Tensor("model", "w_sub")
	require.NoError(t, err)
	assert.Equal(t, tensor.Shape{2, 2}, single.Shape())
	assert.Equal(t, []float32{1, 2, 4, 5}, single.Float32s())

	tensors, err := arch.Tensors("model")
	require.NoError(t, err)
	require.Len(t, tensors, 16)
	assert.Equal(t, []float32{0, 1, 2, 3, 4, 5}, tensors["w_f32"].Float32s())
	assert.Equal(t, tensor.Shape{3, 2}, tensors["w_t"].Shape())
	assert.Equal(t, []float32{0, 3, 1, 4, 2, 5}, tensors["w_t"].Float32s())
	assert.Equal(t, []float64{1.5, -2.25}, tensors["w_f64"].Float64s())
	assert.Equal(t, []float32{0.5, -1.25}, tensors["w_f16"].Float32s())
	assert.Equal(t, []float32{1.0, 2.0}, tensors["w_bf16"].Float32s())
	assert.Equal(t, []int64{10, -20}, tensors["w_i64"].Int64s())
	assert.Equal(t, []int32{100000, -200000}, tensors["w_i32"].Int32s())
	assert.Equal(t, []int16{-32768, 32767}, tensors["w_i16"].Int16s())
	assert.Equal(t, []int8{-128, 127}, tensors["w_i8"].Int8s())
	assert.Equal(t, []uint8{0, 255}, tensors["w_u8"].Uint8s())
	assert.Equal(t, []bool{true, false}, tensors["w_bool"].Bools())
	assert.Equal(t, []complex64{complex(1.5, -2.0), complex(3.0, 0.5)}, tensors["w_c64"].Complex64s())
	assert.Equal(t, []complex128{complex(2.5, -4.25)}, tensors["w_c128"].Complex128s())
	assert.True(t, tensors["scalar"].IsScalar())
	assert.Equal(t, float32(3.5), tensors["scalar"].Data())
	assert.Equal(t, tensor.Shape{0, 4}, tensors["empty"].Shape())
	assert.Empty(t, tensors["empty"].Float32s())
}

func TestOpenReader_Protocol4Opcodes(t *testing.T) {
	// Exercises FRAME (0x95), STACK_GLOBAL (0x93), MEMOIZE (0x94), BINGET (h),
	// NEWOBJ (0x81), NEWOBJ_EX (0x92), and BUILD (b).
	var body bytes.Buffer

	// Construct root OrderedDict via STACK_GLOBAL + NEWOBJ + MEMOIZE(idx=0)
	encodePklString(&body, "collections")
	body.WriteByte(0x94) // memo 0: "collections"
	encodePklString(&body, "OrderedDict")
	body.WriteByte(0x94) // memo 1: "OrderedDict"
	body.WriteByte(0x93) // STACK_GLOBAL
	body.WriteByte(0x94) // memo 2: OrderedDict global
	body.WriteByte(')')  // EMPTY_TUPLE
	body.WriteByte(0x81) // NEWOBJ -> *OrderedDict
	body.WriteByte(0x94) // memo 3: root OrderedDict

	// Populate root OrderedDict via BUILD with a state dict {"a": tensor, "b": tensor}
	body.WriteByte('}') // EMPTY_DICT (state)
	body.WriteByte('(') // MARK

	// Key "a" built via STACK_GLOBAL _rebuild_tensor_v2 + MEMOIZE
	encodePklString(&body, "a")
	encodePklString(&body, "torch._utils")
	encodePklString(&body, "_rebuild_tensor_v2")
	body.WriteByte(0x93) // STACK_GLOBAL
	body.WriteByte(0x94) // memo 4: _rebuild_tensor_v2
	body.WriteByte('(')  // MARK args
	body.WriteByte('(')  // MARK pid
	encodePklString(&body, "storage")
	encodePklString(&body, "torch")
	encodePklString(&body, "FloatStorage")
	body.WriteByte(0x93) // STACK_GLOBAL
	body.WriteByte(0x94) // memo 5: FloatStorage
	encodePklString(&body, "0")
	encodePklString(&body, "cpu")
	encodePklInt(&body, 2)
	body.WriteByte('t') // TUPLE pid
	body.WriteByte('Q') // BINPERSID
	encodePklInt(&body, 0)
	encodePklIntTuple(&body, []int{2})
	encodePklIntTuple(&body, []int{1})
	body.WriteByte(0x89) // NEWFALSE
	// Empty hooks OrderedDict via BINGET(2) + NEWOBJ_EX (args=(), kwargs={})
	body.Write([]byte{'h', 2}) // BINGET memo 2 (OrderedDict global)
	body.WriteByte(')')        // EMPTY_TUPLE
	body.WriteByte('}')        // EMPTY_DICT kwargs
	body.WriteByte(0x92)       // NEWOBJ_EX
	body.WriteByte('t')        // TUPLE args
	body.WriteByte('R')        // REDUCE

	// Key "b" reuses memoized _rebuild_tensor_v2 (4) and FloatStorage (5)
	encodePklString(&body, "b")
	body.Write([]byte{'h', 4}) // BINGET _rebuild_tensor_v2
	body.WriteByte('(')
	body.WriteByte('(')
	encodePklString(&body, "storage")
	body.Write([]byte{'h', 5}) // BINGET FloatStorage
	encodePklString(&body, "1")
	encodePklString(&body, "cpu")
	encodePklInt(&body, 2)
	body.WriteByte('t')
	body.WriteByte('Q')
	encodePklInt(&body, 0)
	encodePklIntTuple(&body, []int{2})
	encodePklIntTuple(&body, []int{1})
	body.WriteByte(0x89)
	body.Write([]byte{'h', 2})
	body.WriteByte(')')
	body.WriteByte('R')
	body.WriteByte('t')
	body.WriteByte('R')

	body.WriteByte('u') // SETITEMS state dict
	body.WriteByte('b') // BUILD onto root OrderedDict
	body.WriteByte('.') // STOP

	// Wrap body in PROTO 4 + FRAME(len(body))
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x04})
	pkl.WriteByte(0x95) // FRAME
	_ = binary.Write(&pkl, binary.LittleEndian, uint64(body.Len()))
	pkl.Write(body.Bytes())

	f32 := func(vals ...float32) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}

	zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{
		"0": f32(10, 20),
		"1": f32(-3.5, 4.5),
	})

	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.NoError(t, err)
	defer arch.Close()

	tensors, err := arch.Tensors()
	require.NoError(t, err)
	require.Len(t, tensors, 2)
	assert.Equal(t, []float32{10, 20}, tensors["a"].Float32s())
	assert.Equal(t, []float32{-3.5, 4.5}, tensors["b"].Float32s())
}

func TestOpenReader_BigEndian(t *testing.T) {
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x02})
	pkl.WriteByte('}')
	encodePklString(&pkl, "x")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 2, 0, []int{2}, []int{1})
	pkl.WriteByte('s')
	pkl.WriteByte('.')

	var raw bytes.Buffer
	_ = binary.Write(&raw, binary.BigEndian, float32(1.25))
	_ = binary.Write(&raw, binary.BigEndian, float32(-4.5))

	zipBytes := buildSyntheticZip(t, pkl.Bytes(), "big", map[string][]byte{"0": raw.Bytes()})
	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.NoError(t, err)
	defer arch.Close()

	got, err := arch.Tensor("x")
	require.NoError(t, err)
	assert.Equal(t, []float32{1.25, -4.5}, got.Float32s())
}

func TestOpenReader_GlobalAllowlistAndSafety(t *testing.T) {
	t.Run("dangerous global rejected even with WithIgnoreUnknownGlobals", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteString("cos\nsystem\n")
		encodePklString(&pkl, "echo pwn")
		pkl.WriteByte(0x85) // TUPLE1
		pkl.WriteByte('R')  // REDUCE
		pkl.WriteByte('.')  // STOP

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", nil)

		for _, opts := range [][]Option{nil, {WithIgnoreUnknownGlobals()}} {
			_, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), opts...)
			require.Error(t, err)
			var uge *UnsupportedGlobalError
			require.True(t, errors.As(err, &uge))
			assert.Equal(t, "os", uge.Module)
			assert.Equal(t, "system", uge.Name)
		}
	})

	t.Run("benign unknown metadata global allowed with WithIgnoreUnknownGlobals", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		pkl.WriteByte('(')
		encodePklString(&pkl, "args")
		pkl.WriteString("cargparse\nNamespace\n)R")
		pkl.WriteByte('}')
		encodePklString(&pkl, "lr")
		encodePklInt(&pkl, 1)
		pkl.WriteByte('s')
		pkl.WriteByte('b') // BUILD state onto OpaqueObject
		encodePklString(&pkl, "w")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 2, 0, []int{2}, []int{1})
		pkl.WriteByte('u')
		pkl.WriteByte('.')

		var raw bytes.Buffer
		_ = binary.Write(&raw, binary.LittleEndian, float32(7))
		_ = binary.Write(&raw, binary.LittleEndian, float32(8))
		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{"0": raw.Bytes()})

		// Strict rejects argparse.Namespace
		_, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.Error(t, err)

		// Lenient converts argparse.Namespace to *OpaqueObject and loads tensors
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), WithIgnoreUnknownGlobals())
		require.NoError(t, err)
		defer arch.Close()

		got, err := arch.Tensor("w")
		require.NoError(t, err)
		assert.Equal(t, []float32{7, 8}, got.Float32s())
		meta := arch.Metadata()
		opaque, ok := meta["args"].(*OpaqueObject)
		require.True(t, ok)
		assert.Equal(t, "argparse", opaque.Module)
		assert.Equal(t, "Namespace", opaque.Name)
		assert.Equal(t, map[string]any{"lr": int64(1)}, opaque.State)
	})
}

func TestOpenReader_ErrorsAndBounds(t *testing.T) {
	t.Run("not a zip", func(t *testing.T) {
		bad := []byte("not a zip archive at all")
		_, err := OpenReader(bytes.NewReader(bad), int64(len(bad)))
		require.Error(t, err)
	})

	t.Run("missing data.pkl", func(t *testing.T) {
		var buf bytes.Buffer
		zw := zip.NewWriter(&buf)
		w, _ := zw.Create("archive/version")
		_, _ = w.Write([]byte("3\n"))
		_ = zw.Close()
		_, err := OpenReader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		require.Error(t, err)
	})

	t.Run("missing storage blob", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "99", 2, 0, []int{2}, []int{1})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", nil)
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.NoError(t, err)
		defer arch.Close()
		_, err = arch.Tensor("x")
		require.Error(t, err)
	})

	t.Run("oversized data.pkl rejected", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "pad")
		encodePklString(&pkl, string(bytes.Repeat([]byte("a"), 256)))
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", nil)
		_, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), WithMaxPickleSize(64))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "exceeds limit")
	})

	t.Run("oversized storage rejected", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 128, 0, []int{128}, []int{1})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{
			"0": make([]byte, 128*4),
		})
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), WithMaxStorageSize(64))
		require.NoError(t, err)
		defer arch.Close()

		_, err = arch.Tensor("x")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "exceeds limit")
	})

	t.Run("negative storage offset rejected", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 2, -1, []int{2}, []int{1})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{"0": make([]byte, 8)})
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.NoError(t, err)
		defer arch.Close()
		_, err = arch.Tensor("x")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "negative storage offset")
	})

	t.Run("contiguous range exceeding storage rejected", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 2, 1, []int{2}, []int{1})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{"0": make([]byte, 8)})
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.NoError(t, err)
		defer arch.Close()
		_, err = arch.Tensor("x")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "exceeds storage length")
	})

	t.Run("offset plus numel int64 overflow rejected without panic", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 2, math.MaxInt64-1, []int{4}, []int{1})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{"0": make([]byte, 16)})
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.NoError(t, err)
		defer arch.Close()
		_, err = arch.Tensor("x")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "overflow")
	})

	t.Run("strided bounds int64 overflow rejected without panic", func(t *testing.T) {
		var pkl bytes.Buffer
		pkl.Write([]byte{0x80, 0x02})
		pkl.WriteByte('}')
		encodePklString(&pkl, "x")
		encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 4, 0, []int{3, 2}, []int{math.MaxInt64 / 2, math.MaxInt64 / 2})
		pkl.WriteByte('s')
		pkl.WriteByte('.')

		zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{"0": make([]byte, 16)})
		arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
		require.NoError(t, err)
		defer arch.Close()
		_, err = arch.Tensor("x")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "overflow")
	})
}

func TestOpenReader_StoredFastPath(t *testing.T) {
	// PyTorch saves data/<id> entries with zip.Store (uncompressed). Exercise
	// the direct ReaderAt fast path across dtypes, non-zero offsets, empty
	// tensors, and WithMaxStorageSize enforcement.
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x02})
	pkl.WriteByte('}')
	pkl.WriteByte('(')
	encodePklString(&pkl, "f32")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "0", 4, 1, []int{3}, []int{1})
	encodePklString(&pkl, "f64")
	encodeRebuildTensorV2(&pkl, "DoubleStorage", "1", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "i64")
	encodeRebuildTensorV2(&pkl, "LongStorage", "2", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "c64")
	encodeRebuildTensorV2(&pkl, "ComplexFloatStorage", "3", 1, 0, []int{1}, []int{1})
	encodePklString(&pkl, "empty")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "4", 0, 0, []int{0, 2}, []int{2, 1})
	pkl.WriteByte('u')
	pkl.WriteByte('.')

	pack := func(vals ...any) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	writeStored := func(name string, data []byte) {
		hdr := &zip.FileHeader{Name: name, Method: zip.Store}
		w, err := zw.CreateHeader(hdr)
		require.NoError(t, err)
		_, err = w.Write(data)
		require.NoError(t, err)
	}
	writeStored("archive/data.pkl", pkl.Bytes())
	writeStored("archive/byteorder", []byte("little"))
	writeStored("archive/data/0", pack(float32(99), float32(1.5), float32(2.5), float32(-3.5)))
	writeStored("archive/data/1", pack(float64(4.25), float64(-8.5)))
	writeStored("archive/data/2", pack(int64(123), int64(-456)))
	writeStored("archive/data/3", pack(float32(1.0), float32(-2.0)))
	writeStored("archive/data/4", nil)
	require.NoError(t, zw.Close())

	zipBytes := buf.Bytes()
	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.NoError(t, err)
	defer arch.Close()

	got, err := arch.Tensors()
	require.NoError(t, err)
	assert.Equal(t, []float32{1.5, 2.5, -3.5}, got["f32"].Float32s())
	assert.Equal(t, []float64{4.25, -8.5}, got["f64"].Float64s())
	assert.Equal(t, []int64{123, -456}, got["i64"].Int64s())
	assert.Equal(t, []complex64{complex(1.0, -2.0)}, got["c64"].Complex64s())
	assert.Equal(t, tensor.Shape{0, 2}, got["empty"].Shape())

	// Enforce WithMaxStorageSize on stored entries as well.
	limited, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), WithMaxStorageSize(8))
	require.NoError(t, err)
	defer limited.Close()
	_, err = limited.Tensor("f32") // 16 bytes > 8 byte limit
	require.Error(t, err)
	assert.Contains(t, err.Error(), "exceeds limit")
}
