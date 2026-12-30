package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"gorgonia.org/tensor"
)

func packSafetensors(t *testing.T, hdr map[string]any, data []byte) []byte {
	t.Helper()
	hdrBytes, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	_ = binary.Write(&out, binary.LittleEndian, uint64(len(hdrBytes)))
	out.Write(hdrBytes)
	out.Write(data)
	return out.Bytes()
}

func TestLoadReader_AllDtypes(t *testing.T) {
	var data bytes.Buffer
	hdr := map[string]any{
		"__metadata__": map[string]string{"format": "pt"},
	}
	add := func(name, dtype string, shape []int, write func(*bytes.Buffer)) {
		start := int64(data.Len())
		write(&data)
		end := int64(data.Len())
		hdr[name] = map[string]any{
			"dtype":        dtype,
			"shape":        shape,
			"data_offsets": []int64{start, end},
		}
	}

	add("f32", "F32", []int{2, 2}, func(b *bytes.Buffer) {
		for _, v := range []float32{1.5, -2.25, 0, 3.75} {
			_ = binary.Write(b, binary.LittleEndian, math.Float32bits(v))
		}
	})
	add("f64", "F64", []int{2}, func(b *bytes.Buffer) {
		for _, v := range []float64{3.141592653589793, -1e-9} {
			_ = binary.Write(b, binary.LittleEndian, math.Float64bits(v))
		}
	})
	add("bf16", "BF16", []int{2}, func(b *bytes.Buffer) {
		for _, v := range []float32{1.0, -2.5} {
			_ = binary.Write(b, binary.LittleEndian, uint16(math.Float32bits(v)>>16))
		}
	})
	// F16: 0x0000 (+0), 0x0001 (smallest subnormal 2^-24), 0x3c00 (1.0), 0x7c00 (+Inf), 0x7e00 (NaN)
	add("f16", "F16", []int{5}, func(b *bytes.Buffer) {
		for _, bits := range []uint16{0x0000, 0x0001, 0x3c00, 0x7c00, 0x7e00} {
			_ = binary.Write(b, binary.LittleEndian, bits)
		}
	})
	add("i64", "I64", []int{}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, int64(-42))
	})
	add("u64", "U64", []int{1}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint64(1<<63+7))
	})
	add("i32", "I32", []int{2}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, int32(-7))
		_ = binary.Write(b, binary.LittleEndian, int32(9))
	})
	add("u32", "U32", []int{1}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint32(3000000000))
	})
	add("i16", "I16", []int{1}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, int16(-1234))
	})
	add("u16", "U16", []int{1}, func(b *bytes.Buffer) {
		_ = binary.Write(b, binary.LittleEndian, uint16(60000))
	})
	add("i8", "I8", []int{2}, func(b *bytes.Buffer) {
		b.Write([]byte{0xfe, 0x05}) // -2, 5
	})
	add("u8", "U8", []int{2}, func(b *bytes.Buffer) {
		b.Write([]byte{0, 255})
	})
	add("bool", "BOOL", []int{2}, func(b *bytes.Buffer) {
		b.Write([]byte{0, 1})
	})
	add("empty", "F32", []int{0, 4}, func(*bytes.Buffer) {})

	raw := packSafetensors(t, hdr, data.Bytes())
	p := filepath.Join(t.TempDir(), "all.safetensors")
	if err := os.WriteFile(p, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if !IsSafetensors(bytes.NewReader(raw), int64(len(raw))) {
		t.Fatal("IsSafetensors returned false for valid stream")
	}

	got, err := LoadFile(p)
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	if len(got) != 14 {
		t.Fatalf("got %d tensors, want 14", len(got))
	}
	if got["f32"].Dtype() != tensor.Float32 || got["f32"].Float32s()[3] != 3.75 {
		t.Fatalf("f32 mismatch: %v", got["f32"].Data())
	}
	if got["f64"].Dtype() != tensor.Float64 || got["f64"].Float64s()[0] != 3.141592653589793 {
		t.Fatalf("f64 mismatch: %v", got["f64"].Data())
	}
	if got["bf16"].Float32s()[1] != -2.5 {
		t.Fatalf("bf16 mismatch: %v", got["bf16"].Data())
	}
	f16v := got["f16"].Float32s()
	if f16v[0] != 0 || math.Abs(float64(f16v[1])-math.Ldexp(1, -24)) > 1e-12 || f16v[2] != 1.0 || !math.IsInf(float64(f16v[3]), 1) || !math.IsNaN(float64(f16v[4])) {
		t.Fatalf("f16 mismatch: %v", f16v)
	}
	if got["i64"].Int64s()[0] != -42 || got["u64"].Uint64s()[0] != uint64(1<<63+7) {
		t.Fatalf("64-bit ints mismatch")
	}
	if got["i32"].Int32s()[0] != -7 || got["u32"].Uint32s()[0] != 3000000000 {
		t.Fatalf("32-bit ints mismatch")
	}
	if got["i16"].Int16s()[0] != -1234 || got["u16"].Uint16s()[0] != 60000 {
		t.Fatalf("16-bit ints mismatch")
	}
	if got["i8"].Int8s()[0] != -2 || got["u8"].Uint8s()[1] != 255 {
		t.Fatalf("8-bit ints mismatch")
	}
	if got["bool"].Bools()[0] || !got["bool"].Bools()[1] {
		t.Fatalf("bool mismatch")
	}
	if !got["empty"].Shape().Eq(tensor.Shape{0, 4}) {
		t.Fatalf("empty shape = %v", got["empty"].Shape())
	}
}

func TestLoadReader_RejectsMalformed(t *testing.T) {
	if IsSafetensors(bytes.NewReader([]byte("short")), 5) {
		t.Fatal("short input should not be safetensors")
	}
	if IsSafetensors(bytes.NewReader([]byte{2, 0, 0, 0, 0, 0, 0, 0, 'X', '}'}), 10) {
		t.Fatal("non-JSON opening brace should not be safetensors")
	}

	cases := []struct {
		name string
		raw  []byte
	}{
		{"too_small", []byte("12345")},
		{"huge_hdr_len", []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, '{', '}'}},
		{"invalid_json", func() []byte {
			var b bytes.Buffer
			_ = binary.Write(&b, binary.LittleEndian, uint64(4))
			b.WriteString("{bad")
			return b.Bytes()
		}()},
		{"negative_dim", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{-1, 4}, "data_offsets": []int64{0, 0}},
		}, nil)},
		{"shape_mul_overflow", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{1 << 32, 1 << 32}, "data_offsets": []int64{0, 0}},
		}, nil)},
		{"bytes_mul_overflow_dos", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{1 << 62}, "data_offsets": []int64{0, 0}},
		}, nil)},
		{"offsets_out_of_range", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int64{0, 8}},
		}, make([]byte, 4))},
		{"overlapping_tensors", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int64{0, 8}},
			"b": map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int64{4, 12}},
		}, make([]byte, 12))},
		{"byte_len_mismatch", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F32", "shape": []int{3}, "data_offsets": []int64{0, 8}},
		}, make([]byte, 8))},
		{"unsupported_dtype", packSafetensors(t, map[string]any{
			"a": map[string]any{"dtype": "F8_E4M3", "shape": []int{2}, "data_offsets": []int64{0, 2}},
		}, make([]byte, 2))},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := LoadReader(bytes.NewReader(tc.raw), int64(len(tc.raw))); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}
