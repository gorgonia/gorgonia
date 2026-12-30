package weights

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	G "gorgonia.org/gorgonia"
	"gorgonia.org/tensor"
)

func writeSamplePyTorchArchive(t *testing.T, dir, filename string) string {
	t.Helper()
	var pkl bytes.Buffer
	pkl.Write([]byte{0x80, 0x02}) // PROTO 2
	pkl.WriteByte('}')            // EMPTY_DICT
	pkl.WriteByte('(')            // MARK

	putStr := func(s string) {
		pkl.WriteByte('X')
		_ = binary.Write(&pkl, binary.LittleEndian, uint32(len(s)))
		pkl.WriteString(s)
	}
	putTensor := func(key, storageKey string, n int) {
		putStr(key)
		pkl.WriteString("ctorch._utils\n_rebuild_tensor_v2\n(")
		pkl.WriteByte('(')
		putStr("storage")
		pkl.WriteString("ctorch\nFloatStorage\n")
		putStr(storageKey)
		putStr("cpu")
		pkl.WriteByte('K')
		pkl.WriteByte(byte(n))
		pkl.WriteByte('t')
		pkl.WriteByte('Q')
		pkl.Write([]byte{'K', 0}) // offset 0
		pkl.Write([]byte{'K', byte(n), 0x85})
		pkl.Write([]byte{'K', 1, 0x85})
		pkl.WriteByte(0x89)
		pkl.WriteString("ccollections\nOrderedDict\n)RtR")
	}

	putStr("model")
	pkl.WriteString("ccollections\nOrderedDict\n)R(")
	putTensor("layer.weight", "0", 3)
	putTensor("layer.bias", "1", 2)
	pkl.WriteByte('u') // SETITEMS model

	pkl.WriteByte('u') // SETITEMS root
	pkl.WriteByte('.') // STOP

	f32 := func(vals ...float32) []byte {
		var b bytes.Buffer
		for _, v := range vals {
			_ = binary.Write(&b, binary.LittleEndian, v)
		}
		return b.Bytes()
	}

	var zbuf bytes.Buffer
	zw := zip.NewWriter(&zbuf)
	add := func(name string, data []byte) {
		w, err := zw.Create(name)
		require.NoError(t, err)
		_, err = w.Write(data)
		require.NoError(t, err)
	}
	add("ckpt/data.pkl", pkl.Bytes())
	add("ckpt/byteorder", []byte("little"))
	add("ckpt/data/0", f32(1, 2, 3))
	add("ckpt/data/1", f32(4, 5))
	require.NoError(t, zw.Close())

	p := filepath.Join(dir, filename)
	require.NoError(t, os.WriteFile(p, zbuf.Bytes(), 0o600))
	return p
}

func TestLoadAndApply(t *testing.T) {
	dir := t.TempDir()
	// Use a non-.pth extension to prove magic-byte detection works regardless of extension.
	path := writeSamplePyTorchArchive(t, dir, "weights.bin")

	vals, err := Load(path, WithSubtree("model"))
	require.NoError(t, err)
	require.Len(t, vals, 2)
	assert.Equal(t, []float32{1, 2, 3}, vals["layer.weight"].Float32s())
	assert.Equal(t, []float32{4, 5}, vals["layer.bias"].Float32s())

	g := G.NewGraph()
	wNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{0, 0, 0})))
	bNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{0, 0})))

	params := map[string]*G.Node{
		"weight": wNode,
		"bias":   bNode,
	}
	require.NoError(t, Apply(params, vals, WithPrefix("layer.")))
	assert.Equal(t, []float32{1, 2, 3}, wNode.Value().(*tensor.Dense).Float32s())
	assert.Equal(t, []float32{4, 5}, bNode.Value().(*tensor.Dense).Float32s())
}

func TestApply_AtomicValidation(t *testing.T) {
	t.Run("shape mismatch leaves all nodes untouched", func(t *testing.T) {
		g := G.NewGraph()
		wNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{9, 9, 9})))
		bNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(4), tensor.WithBacking([]float32{8, 8, 8, 8})))

		vals := map[string]*tensor.Dense{
			"weight": tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{1, 2, 3})),
			"bias":   tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{4, 5})),
		}
		err := Apply(map[string]*G.Node{"weight": wNode, "bias": bNode}, vals)
		require.Error(t, err)
		assert.Equal(t, []float32{9, 9, 9}, wNode.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, []float32{8, 8, 8, 8}, bNode.Value().(*tensor.Dense).Float32s())
	})

	t.Run("strict missing parameter errors and leaves all nodes untouched", func(t *testing.T) {
		g := G.NewGraph()
		wNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{9, 9, 9})))
		bNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(2), tensor.WithBacking([]float32{8, 8})))

		vals := map[string]*tensor.Dense{
			"weight": tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{1, 2, 3})),
		}
		err := Apply(map[string]*G.Node{"weight": wNode, "bias": bNode}, vals)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "bias")
		assert.Equal(t, []float32{9, 9, 9}, wNode.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, []float32{8, 8}, bNode.Value().(*tensor.Dense).Float32s())

		// Non-strict allows missing parameters and updates the present ones.
		require.NoError(t, Apply(map[string]*G.Node{"weight": wNode, "bias": bNode}, vals, WithStrict(false)))
		assert.Equal(t, []float32{1, 2, 3}, wNode.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, []float32{8, 8}, bNode.Value().(*tensor.Dense).Float32s())
	})

	t.Run("unsupported dtype rejected before any node is mutated", func(t *testing.T) {
		g := G.NewGraph()
		wNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{9, 9, 9})))
		iNode := G.NodeFromAny(g, tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{7, 7})))

		vals := map[string]*tensor.Dense{
			"weight": tensor.New(tensor.WithShape(3), tensor.WithBacking([]float32{1, 2, 3})),
			"idx":    tensor.New(tensor.WithShape(2), tensor.WithBacking([]int{4, 5})),
		}
		err := Apply(map[string]*G.Node{"weight": wNode, "idx": iNode}, vals)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unsupported dtype")
		assert.Equal(t, []float32{9, 9, 9}, wNode.Value().(*tensor.Dense).Float32s())
		assert.Equal(t, []int{7, 7}, iNode.Value().(*tensor.Dense).Ints())
	})
}

func TestLoad_UnsupportedFormat(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "bad.bin")
	require.NoError(t, os.WriteFile(p, []byte("hello world"), 0o600))
	_, err := Load(p)
	require.Error(t, err)
}

func TestLoadSafetensorsAndSubtree(t *testing.T) {
	var data bytes.Buffer
	for _, v := range []float32{1.5, -2.5, 3.0} {
		_ = binary.Write(&data, binary.LittleEndian, math.Float32bits(v))
	}
	for _, v := range []float32{4.0, 5.0} {
		_ = binary.Write(&data, binary.LittleEndian, math.Float32bits(v))
	}
	hdr := map[string]any{
		"model.layer.weight": map[string]any{"dtype": "F32", "shape": []int{3}, "data_offsets": []int64{0, 12}},
		"other.bias":         map[string]any{"dtype": "F32", "shape": []int{2}, "data_offsets": []int64{12, 20}},
	}
	hdrBytes, err := json.Marshal(hdr)
	require.NoError(t, err)
	var raw bytes.Buffer
	_ = binary.Write(&raw, binary.LittleEndian, uint64(len(hdrBytes)))
	raw.Write(hdrBytes)
	raw.Write(data.Bytes())

	// Use a generic .bin extension to prove magic-byte dispatch works.
	p := filepath.Join(t.TempDir(), "model.bin")
	require.NoError(t, os.WriteFile(p, raw.Bytes(), 0o600))

	all, err := Load(p)
	require.NoError(t, err)
	require.Len(t, all, 2)
	assert.Equal(t, []float32{1.5, -2.5, 3.0}, all["model.layer.weight"].Float32s())

	sub, err := Load(p, WithSubtree("model", "layer"))
	require.NoError(t, err)
	require.Len(t, sub, 1)
	assert.Equal(t, []float32{1.5, -2.5, 3.0}, sub["weight"].Float32s())

	_, err = Load(p, WithSubtree("missing"))
	require.Error(t, err)
}
