package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"gorgonia.org/tensor"
)

func TestWriteAndSaveFileRoundtrip(t *testing.T) {
	orig := map[string]*tensor.Dense{
		"f32":   tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1.5, -2.25, 0, 3.125, -4, 5.5})),
		"f64":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]float64{1.23456789012345, -9.87654321})),
		"i64":   tensor.New(tensor.WithShape(3), tensor.WithBacking([]int64{-10, 0, 9223372036854775807})),
		"u64":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]uint64{0, 18446744073709551615})),
		"i32":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]int32{-42, 42})),
		"u32":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]uint32{7, 4000000000})),
		"i16":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]int16{-1234, 5678})),
		"u16":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]uint16{0, 65535})),
		"i8":    tensor.New(tensor.WithShape(3), tensor.WithBacking([]int8{-128, 0, 127})),
		"u8":    tensor.New(tensor.WithShape(3), tensor.WithBacking([]uint8{0, 128, 255})),
		"bool":  tensor.New(tensor.WithShape(3), tensor.WithBacking([]bool{true, false, true})),
		"empty": tensor.New(tensor.WithShape(0, 4), tensor.WithBacking([]float32{})),
	}
	meta := map[string]string{"format": "pt", "version": "1"}

	var buf1, buf2 bytes.Buffer
	if err := Write(&buf1, orig, meta); err != nil {
		t.Fatalf("Write 1 failed: %v", err)
	}
	if err := Write(&buf2, orig, meta); err != nil {
		t.Fatalf("Write 2 failed: %v", err)
	}
	if !bytes.Equal(buf1.Bytes(), buf2.Bytes()) {
		t.Fatalf("Write output is not deterministic")
	}

	raw := buf1.Bytes()
	hdrLen := binary.LittleEndian.Uint64(raw[:8])
	if hdrLen%8 != 0 {
		t.Fatalf("header length %d is not 8-byte aligned", hdrLen)
	}
	if !IsSafetensors(bytes.NewReader(raw), int64(len(raw))) {
		t.Fatalf("IsSafetensors returned false for written output")
	}

	got, err := LoadReader(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		t.Fatalf("LoadReader failed: %v", err)
	}
	if len(got) != len(orig) {
		t.Fatalf("got %d tensors, want %d", len(got), len(orig))
	}
	for name, want := range orig {
		g, ok := got[name]
		if !ok {
			t.Fatalf("missing tensor %q", name)
		}
		if g.Dtype() != want.Dtype() || !g.Shape().Eq(want.Shape()) {
			t.Fatalf("tensor %q mismatch: got (%v, %v), want (%v, %v)", name, g.Dtype(), g.Shape(), want.Dtype(), want.Shape())
		}
		if want.Size() > 0 && !g.Eq(want) {
			t.Fatalf("tensor %q values mismatch: got %v, want %v", name, g.Data(), want.Data())
		}
	}

	// Test non-contiguous transposed view serialization and SaveFile roundtrip.
	transposed := tensor.New(tensor.WithShape(2, 3), tensor.WithBacking([]float32{1, 2, 3, 4, 5, 6}))
	if err := transposed.T(1, 0); err != nil {
		t.Fatalf("transpose failed: %v", err)
	}
	path := filepath.Join(t.TempDir(), "model.safetensors")
	if err := SaveFile(path, map[string]*tensor.Dense{"w": transposed}, nil); err != nil {
		t.Fatalf("SaveFile failed: %v", err)
	}
	loaded, err := LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile failed: %v", err)
	}
	wantVals := []float32{1, 4, 2, 5, 3, 6}
	gotVals := loaded["w"].Float32s()
	if len(gotVals) != len(wantVals) {
		t.Fatalf("loaded transposed len %d != %d", len(gotVals), len(wantVals))
	}
	for i := range wantVals {
		if gotVals[i] != wantVals[i] {
			t.Fatalf("loaded transposed[%d] = %v, want %v", i, gotVals[i], wantVals[i])
		}
	}
}

func TestWriteErrors(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, map[string]*tensor.Dense{"__metadata__": tensor.New(tensor.WithShape(1), tensor.WithBacking([]float32{1}))}, nil); err == nil {
		t.Fatalf("expected error for reserved name __metadata__")
	}
	if err := Write(&buf, map[string]*tensor.Dense{"x": nil}, nil); err == nil {
		t.Fatalf("expected error for nil tensor")
	}
	if err := Write(&buf, map[string]*tensor.Dense{"x": tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{1, 2}))}, nil); err == nil {
		t.Fatalf("expected error for platform-dependent tensor.Int")
	}
	if err := Write(&buf, map[string]*tensor.Dense{"bad\xff": tensor.New(tensor.WithShape(1), tensor.WithBacking([]float32{1}))}, nil); err == nil {
		t.Fatalf("expected error for invalid UTF-8 tensor name")
	}
	if err := Write(&buf, map[string]*tensor.Dense{"ok": tensor.New(tensor.WithShape(1), tensor.WithBacking([]float32{1}))}, map[string]string{"k\xff": "v"}); err == nil {
		t.Fatalf("expected error for invalid UTF-8 metadata key")
	}
	if err := Write(&buf, map[string]*tensor.Dense{"ok": tensor.New(tensor.WithShape(1), tensor.WithBacking([]float32{1}))}, map[string]string{"k": "v\xff"}); err == nil {
		t.Fatalf("expected error for invalid UTF-8 metadata value")
	}
}

func TestWriteAlignmentAndSaveFilePermissionsSymlink(t *testing.T) {
	// Verify dtype-size descending ordering keeps F32 4-byte aligned even when
	// a BOOL tensor has an alphabetically earlier name.
	var buf bytes.Buffer
	err := Write(&buf, map[string]*tensor.Dense{
		"a_bool": tensor.New(tensor.WithShape(3), tensor.WithBacking([]bool{true, false, true})),
		"z_f32":  tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{1.0, 2.0})),
	}, nil)
	if err != nil {
		t.Fatalf("Write failed: %v", err)
	}
	raw := buf.Bytes()
	hdrLen := binary.LittleEndian.Uint64(raw[:8])
	var hdr map[string]tensorMeta
	if err := json.Unmarshal(raw[8:8+hdrLen], &hdr); err != nil {
		t.Fatalf("parse header: %v", err)
	}
	if hdr["z_f32"].DataOffsets[0]%4 != 0 {
		t.Fatalf("F32 offset %d is not 4-byte aligned", hdr["z_f32"].DataOffsets[0])
	}

	// SaveFile preserves existing mode and writes through symlinks.
	dir := t.TempDir()
	realPath := filepath.Join(dir, "weights.safetensors")
	linkPath := filepath.Join(dir, "latest.safetensors")
	if err := os.WriteFile(realPath, []byte("old"), 0o640); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	if err := os.Chmod(realPath, 0o640); err != nil {
		t.Fatalf("Chmod: %v", err)
	}
	if err := os.Symlink(realPath, linkPath); err != nil {
		t.Fatalf("Symlink: %v", err)
	}
	w := map[string]*tensor.Dense{"w": tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{3, 4}))}
	if err := SaveFile(linkPath, w, nil); err != nil {
		t.Fatalf("SaveFile via symlink: %v", err)
	}
	fi, err := os.Lstat(linkPath)
	if err != nil {
		t.Fatalf("Lstat symlink: %v", err)
	}
	if fi.Mode()&os.ModeSymlink == 0 {
		t.Fatalf("SaveFile replaced symlink with regular file")
	}
	rfi, err := os.Stat(realPath)
	if err != nil {
		t.Fatalf("Stat target: %v", err)
	}
	if rfi.Mode().Perm() != 0o640 {
		t.Fatalf("target mode = %o, want 0640", rfi.Mode().Perm())
	}
	loaded, err := LoadFile(linkPath)
	if err != nil {
		t.Fatalf("LoadFile via symlink: %v", err)
	}
	if loaded["w"].Float32s()[0] != 3 || loaded["w"].Float32s()[1] != 4 {
		t.Fatalf("unexpected loaded values: %v", loaded["w"].Float32s())
	}

	// New files get readable mode 0644 (not 0600 from os.CreateTemp).
	newPath := filepath.Join(dir, "new.safetensors")
	if err := SaveFile(newPath, w, nil); err != nil {
		t.Fatalf("SaveFile new: %v", err)
	}
	nfi, err := os.Stat(newPath)
	if err != nil {
		t.Fatalf("Stat new: %v", err)
	}
	if nfi.Mode().Perm() != 0o644 {
		t.Fatalf("new file mode = %o, want 0644", nfi.Mode().Perm())
	}
}
