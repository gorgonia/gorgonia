// Package weights provides a thin, format-agnostic wrapper for loading model
// weights into Gorgonia tensors and copying them into parameter nodes.
//
// Format detection inspects file magic bytes rather than trusting the filename
// extension alone, dispatching PyTorch ZIP checkpoints (.pth, .pt, .bin) to
// gorgonia.org/gorgonia/encoding/pytorch and Hugging Face .safetensors files to
// gorgonia.org/gorgonia/encoding/safetensors.
package weights

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"strings"

	G "gorgonia.org/gorgonia"
	"gorgonia.org/gorgonia/encoding/pytorch"
	"gorgonia.org/gorgonia/encoding/safetensors"
	"gorgonia.org/tensor"
)

var zipMagic = []byte{'P', 'K', 0x03, 0x04}

// LoadOption configures how weights are loaded from a file.
type LoadOption func(*loadConfig)

type loadConfig struct {
	subtree              []string
	ignoreUnknownGlobals bool
}

// WithSubtree selects a nested dictionary path inside a checkpoint archive
// (for example, WithSubtree("model") or WithSubtree("state_dict")).
// Returned tensor keys are relative to that subtree.
func WithSubtree(keys ...string) LoadOption {
	return func(c *loadConfig) {
		c.subtree = append([]string(nil), keys...)
	}
}

// WithIgnoreUnknownGlobals allows loading PyTorch checkpoints that contain
// custom non-tensor Python objects (such as argparse.Namespace or optimizer
// metadata) alongside model weights.
func WithIgnoreUnknownGlobals() LoadOption {
	return func(c *loadConfig) {
		c.ignoreUnknownGlobals = true
	}
}

// Load reads a weight file from disk, detecting its format by magic bytes, and
// returns its tensors keyed by parameter name.
func Load(path string, opts ...LoadOption) (map[string]*tensor.Dense, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	return LoadReader(f, info.Size(), opts...)
}

// LoadReader reads a weight archive from r, detecting its format by magic bytes.
func LoadReader(r io.ReaderAt, size int64, opts ...LoadOption) (map[string]*tensor.Dense, error) {
	var cfg loadConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	var magic [4]byte
	if size >= 4 {
		if _, err := r.ReadAt(magic[:], 0); err != nil && err != io.EOF {
			return nil, fmt.Errorf("weights: read header: %w", err)
		}
	}

	if bytes.Equal(magic[:], zipMagic) {
		var pOpts []pytorch.Option
		if cfg.ignoreUnknownGlobals {
			pOpts = append(pOpts, pytorch.WithIgnoreUnknownGlobals())
		}
		arch, err := pytorch.OpenReader(r, size, pOpts...)
		if err != nil {
			return nil, err
		}
		defer arch.Close()
		return arch.Tensors(cfg.subtree...)
	}

	if safetensors.IsSafetensors(r, size) {
		all, err := safetensors.LoadReader(r, size)
		if err != nil {
			return nil, err
		}
		if len(cfg.subtree) == 0 {
			return all, nil
		}
		prefix := strings.Join(cfg.subtree, ".") + "."
		sub := make(map[string]*tensor.Dense)
		for k, v := range all {
			if rest, ok := strings.CutPrefix(k, prefix); ok {
				sub[rest] = v
			}
		}
		if len(sub) == 0 {
			return nil, fmt.Errorf("weights: safetensors subtree %q not found", strings.Join(cfg.subtree, "."))
		}
		return sub, nil
	}

	return nil, fmt.Errorf("weights: unsupported weight file format (magic %x)", magic)
}

// ApplyOption configures how loaded tensors are copied into Gorgonia nodes.
type ApplyOption func(*applyConfig)

type applyConfig struct {
	prefix string
	strict bool
}

// WithPrefix prepends prefix when looking up each parameter name in values.
func WithPrefix(prefix string) ApplyOption {
	return func(c *applyConfig) {
		c.prefix = prefix
	}
}

// WithStrict controls whether missing parameters return an error (default true).
// When false, parameters absent from values are left unchanged.
func WithStrict(strict bool) ApplyOption {
	return func(c *applyConfig) {
		c.strict = strict
	}
}

// Apply copies loaded tensor values into the corresponding Gorgonia parameter
// nodes. Validation is atomic: if any parameter is missing (when strict) or
// has a mismatched dtype or shape, an error is returned and no nodes are
// modified.
func Apply(params map[string]*G.Node, values map[string]*tensor.Dense, opts ...ApplyOption) error {
	cfg := applyConfig{strict: true}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	type pair struct {
		dst *tensor.Dense
		src *tensor.Dense
	}
	pairs := make([]pair, 0, len(params))

	for name, node := range params {
		src, ok := values[cfg.prefix+name]
		if !ok {
			if cfg.strict {
				return fmt.Errorf("weights: missing tensor %q", cfg.prefix+name)
			}
			continue
		}
		dst, ok := node.Value().(*tensor.Dense)
		if !ok {
			return fmt.Errorf("weights: parameter %q has non-dense value %T", name, node.Value())
		}
		if !isSupportedDtype(dst.Dtype()) {
			return fmt.Errorf("weights: parameter %q has unsupported dtype %v", name, dst.Dtype())
		}
		if dst.Dtype() != src.Dtype() || !dst.Shape().Eq(src.Shape()) {
			return fmt.Errorf(
				"weights: parameter %q expects %v %v, got %v %v",
				name, dst.Dtype(), dst.Shape(), src.Dtype(), src.Shape(),
			)
		}
		pairs = append(pairs, pair{dst: dst, src: src})
	}

	for _, p := range pairs {
		if err := copyDense(p.dst, p.src); err != nil {
			return err
		}
	}
	return nil
}

func isSupportedDtype(dt tensor.Dtype) bool {
	switch dt {
	case tensor.Float32, tensor.Float64,
		tensor.Int64, tensor.Int32, tensor.Int16, tensor.Int8, tensor.Uint8,
		tensor.Bool, tensor.Complex64, tensor.Complex128:
		return true
	default:
		return false
	}
}

func copyDense(dst, src *tensor.Dense) error {
	switch dst.Dtype() {
	case tensor.Float32:
		copy(dst.Float32s(), src.Float32s())
	case tensor.Float64:
		copy(dst.Float64s(), src.Float64s())
	case tensor.Int64:
		copy(dst.Int64s(), src.Int64s())
	case tensor.Int32:
		copy(dst.Int32s(), src.Int32s())
	case tensor.Int16:
		copy(dst.Int16s(), src.Int16s())
	case tensor.Int8:
		copy(dst.Int8s(), src.Int8s())
	case tensor.Uint8:
		copy(dst.Uint8s(), src.Uint8s())
	case tensor.Bool:
		copy(dst.Bools(), src.Bools())
	case tensor.Complex64:
		copy(dst.Complex64s(), src.Complex64s())
	case tensor.Complex128:
		copy(dst.Complex128s(), src.Complex128s())
	default:
		return fmt.Errorf("weights: unsupported dtype %v", dst.Dtype())
	}
	return nil
}
