// Package pytorch reads PyTorch checkpoint archives (.pth, .pt, .bin)
// saved in the standard ZIP format (PyTorch 1.6+) into Gorgonia tensors.
//
// Checkpoints are decoded by a pure-Go, allowlisted pickle virtual machine
// (analogous to torch.load with weights_only=True): only safe PyTorch tensor,
// storage, and container constructors are executed, preventing arbitrary code
// execution from untrusted files.
//
// Opening an archive parses only the small data.pkl index; binary tensor
// storage blobs are read lazily when Tensor or Tensors is called.
package pytorch
