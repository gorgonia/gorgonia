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
	if v >= 0 && v < 256 {
		buf.WriteByte('K') // BININT1
		buf.WriteByte(byte(v))
	} else if v >= 0 && v < 65536 {
		buf.WriteByte('M') // BININT2
		_ = binary.Write(buf, binary.LittleEndian, uint16(v))
	} else {
		buf.WriteByte('J') // BININT
		_ = binary.Write(buf, binary.LittleEndian, int32(v))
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

func TestOpenReader_DtypesStridesAndMetadata(t *testing.T) {
	// Build a pickle containing:
	// {
	//   "model": OrderedDict({
	//      "w_f32": [2, 3] contiguous float32,
	//      "w_t":   [3, 2] transposed view sharing storage "0",
	//      "w_sub": [2, 2] offset slice from storage "0",
	//      "w_f16": [2] float16 -> float32,
	//      "w_bf16": [2] bfloat16 -> float32,
	//      "w_i64": [2] int64,
	//      "w_bool": [2] bool,
	//      "scalar": [] 0-D float32,
	//      "empty": [0, 4] empty float32,
	//   }),
	//   "metadata": {"version": "v1", "epoch": 7}
	// }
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
	encodePklString(&pkl, "w_f16")
	encodeRebuildTensorV2(&pkl, "HalfStorage", "1", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_bf16")
	encodeRebuildTensorV2(&pkl, "BFloat16Storage", "2", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_i64")
	encodeRebuildTensorV2(&pkl, "LongStorage", "3", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "w_bool")
	encodeRebuildTensorV2(&pkl, "BoolStorage", "4", 2, 0, []int{2}, []int{1})
	encodePklString(&pkl, "scalar")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "5", 1, 0, []int{}, []int{})
	encodePklString(&pkl, "empty")
	encodeRebuildTensorV2(&pkl, "FloatStorage", "6", 0, 0, []int{0, 4}, []int{4, 1})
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

	f32Bytes := func(vals ...float32) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}
	u16Bytes := func(vals ...uint16) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}
	i64Bytes := func(vals ...int64) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}

	zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", map[string][]byte{
		"0": f32Bytes(0, 1, 2, 3, 4, 5),
		"1": u16Bytes(0x3800, 0xbd00), // 0.5, -1.25
		"2": u16Bytes(0x3f80, 0x4000), // 1.0, 2.0 in bf16
		"3": i64Bytes(10, -20),
		"4": {1, 0},
		"5": f32Bytes(3.5),
		"6": {},
	})

	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.NoError(t, err)
	defer arch.Close()

	// Metadata
	meta := arch.Metadata()
	require.Contains(t, meta, "metadata")
	assert.Equal(t, map[string]any{"version": "v1", "epoch": int64(7)}, meta["metadata"])
	assert.NotContains(t, meta, "model")

	// Lazy List preserves OrderedDict order
	infos, err := arch.List("model")
	require.NoError(t, err)
	require.Len(t, infos, 9)
	assert.Equal(t, "w_f32", infos[0].Name)
	assert.Equal(t, tensor.Shape{2, 3}, infos[0].Shape)
	assert.Equal(t, FloatStorage, infos[0].StorageType)
	assert.Equal(t, tensor.Float32, infos[0].Dtype)

	// Single lazy tensor lookup
	single, err := arch.Tensor("model", "w_sub")
	require.NoError(t, err)
	assert.Equal(t, tensor.Shape{2, 2}, single.Shape())
	assert.Equal(t, []float32{1, 2, 4, 5}, single.Float32s())

	// Full subtree load
	tensors, err := arch.Tensors("model")
	require.NoError(t, err)
	require.Len(t, tensors, 9)
	assert.Equal(t, []float32{0, 1, 2, 3, 4, 5}, tensors["w_f32"].Float32s())
	assert.Equal(t, tensor.Shape{3, 2}, tensors["w_t"].Shape())
	assert.Equal(t, []float32{0, 3, 1, 4, 2, 5}, tensors["w_t"].Float32s())
	assert.Equal(t, []float32{0.5, -1.25}, tensors["w_f16"].Float32s())
	assert.Equal(t, []float32{1.0, 2.0}, tensors["w_bf16"].Float32s())
	assert.Equal(t, []int64{10, -20}, tensors["w_i64"].Int64s())
	assert.Equal(t, []bool{true, false}, tensors["w_bool"].Bools())
	assert.True(t, tensors["scalar"].IsScalar())
	assert.Equal(t, float32(3.5), tensors["scalar"].Data())
	assert.Equal(t, tensor.Shape{0, 4}, tensors["empty"].Shape())
	assert.Empty(t, tensors["empty"].Float32s())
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

func TestOpenReader_RejectsUnsafeGlobals(t *testing.T) {
	// Malicious pickle attempting os.system("echo pwn")
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x02})
	pkl.WriteString("cos\nsystem\n")
	encodePklString(&pkl, "echo pwn")
	pkl.WriteByte(0x85) // TUPLE1
	pkl.WriteByte('R')  // REDUCE
	pkl.WriteByte('.')  // STOP

	zipBytes := buildSyntheticZip(t, pkl.Bytes(), "little", nil)

	_, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	require.Error(t, err)
	var uge *UnsupportedGlobalError
	require.True(t, errors.As(err, &uge))
	assert.Equal(t, "os", uge.Module)
	assert.Equal(t, "system", uge.Name)

	// WithIgnoreUnknownGlobals produces an inert *OpaqueObject without running anything.
	arch, err := OpenReader(bytes.NewReader(zipBytes), int64(len(zipBytes)), WithIgnoreUnknownGlobals())
	require.NoError(t, err)
	defer arch.Close()
	opaque, ok := arch.Root().(*OpaqueObject)
	require.True(t, ok)
	assert.Equal(t, "os", opaque.Module)
	assert.Equal(t, "system", opaque.Name)
}

func TestOpenReader_Errors(t *testing.T) {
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
}
