package pytorch

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/big"
	"strconv"
	"strings"
)

// UnsupportedGlobalError is returned when a pickle stream references a Python
// global outside the safe PyTorch allowlist (and WithIgnoreUnknownGlobals was
// not set).
type UnsupportedGlobalError struct {
	Module string
	Name   string
}

func (e *UnsupportedGlobalError) Error() string {
	return fmt.Sprintf("pytorch: unsupported pickle global %q.%q", e.Module, e.Name)
}

// OrderedDict represents a Python collections.OrderedDict while preserving
// insertion order of keys.
type OrderedDict struct {
	Keys   []string
	Values map[string]any
}

// NewOrderedDict creates an empty OrderedDict.
func NewOrderedDict() *OrderedDict {
	return &OrderedDict{Values: make(map[string]any)}
}

// Set inserts or replaces key with value while maintaining insertion order.
func (d *OrderedDict) Set(key string, value any) {
	if _, exists := d.Values[key]; !exists {
		d.Keys = append(d.Keys, key)
	}
	d.Values[key] = value
}

// Get looks up key in the OrderedDict.
func (d *OrderedDict) Get(key string) (any, bool) {
	v, ok := d.Values[key]
	return v, ok
}

// OpaqueObject is a placeholder for non-allowlisted Python objects when
// WithIgnoreUnknownGlobals is enabled.
type OpaqueObject struct {
	Module string
	Name   string
	Args   []any
	State  any
}

// pickleGlobal is a reference to a Python module.name callable or type.
type pickleGlobal struct {
	module string
	name   string
}

// storageRef is produced by BINPERSID for a PyTorch storage entry inside the
// ZIP archive's data/ directory.
type storageRef struct {
	storageType StorageType
	key         string
	location    string
	numElements int64
}

// tensorRef is a lazy tensor descriptor constructed by _rebuild_tensor*.
type tensorRef struct {
	storage storageRef
	offset  int64
	shape   []int
	strides []int
}

type pickleMark struct{}

var markSentinel = pickleMark{}

type pickleTuple []any

type pickleVM struct {
	r                    *bufio.Reader
	totalSize            int64
	stack                []any
	memo                 map[int]any
	ignoreUnknownGlobals bool
}

func decodePickle(data []byte, ignoreUnknownGlobals bool) (any, error) {
	vm := &pickleVM{
		r:                    bufio.NewReaderSize(bytes.NewReader(data), 4096),
		totalSize:            int64(len(data)),
		stack:                make([]any, 0, 64),
		memo:                 make(map[int]any, 64),
		ignoreUnknownGlobals: ignoreUnknownGlobals,
	}
	return vm.run()
}

func (vm *pickleVM) push(v any) {
	vm.stack = append(vm.stack, v)
}

func (vm *pickleVM) pop() (any, error) {
	if len(vm.stack) == 0 {
		return nil, fmt.Errorf("pytorch: pickle stack underflow")
	}
	v := vm.stack[len(vm.stack)-1]
	vm.stack = vm.stack[:len(vm.stack)-1]
	return v, nil
}

func (vm *pickleVM) peek() (any, error) {
	if len(vm.stack) == 0 {
		return nil, fmt.Errorf("pytorch: pickle stack underflow")
	}
	return vm.stack[len(vm.stack)-1], nil
}

func (vm *pickleVM) popMark() ([]any, error) {
	for i := len(vm.stack) - 1; i >= 0; i-- {
		if _, ok := vm.stack[i].(pickleMark); ok {
			items := make([]any, len(vm.stack)-i-1)
			copy(items, vm.stack[i+1:])
			vm.stack = vm.stack[:i]
			return items, nil
		}
	}
	return nil, fmt.Errorf("pytorch: missing MARK on pickle stack")
}

func (vm *pickleVM) readByte() (byte, error) {
	return vm.r.ReadByte()
}

func (vm *pickleVM) readExact(n int64) ([]byte, error) {
	if n < 0 || n > vm.totalSize {
		return nil, fmt.Errorf("pytorch: invalid pickle payload length %d", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(vm.r, buf); err != nil {
		return nil, err
	}
	return buf, nil
}

func (vm *pickleVM) readLine() (string, error) {
	line, err := vm.r.ReadString('\n')
	if err != nil {
		return "", err
	}
	return strings.TrimRight(line, "\r\n"), nil
}

func (vm *pickleVM) readUint16() (uint16, error) {
	var b [2]byte
	if _, err := io.ReadFull(vm.r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint16(b[:]), nil
}

func (vm *pickleVM) readUint32() (uint32, error) {
	var b [4]byte
	if _, err := io.ReadFull(vm.r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (vm *pickleVM) readUint64() (uint64, error) {
	var b [8]byte
	if _, err := io.ReadFull(vm.r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

func (vm *pickleVM) run() (any, error) {
	for {
		op, err := vm.readByte()
		if err != nil {
			return nil, fmt.Errorf("pytorch: unexpected EOF in pickle stream: %w", err)
		}

		switch op {
		// Framing & control
		case 0x80: // PROTO
			proto, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			if proto > 5 {
				return nil, fmt.Errorf("pytorch: unsupported pickle protocol %d", proto)
			}
		case 0x95: // FRAME (protocol 4+)
			if _, err := vm.readUint64(); err != nil {
				return nil, err
			}
		case '.': // STOP
			return vm.pop()

		// Constants & numbers
		case 'N': // NONE
			vm.push(nil)
		case 0x88: // NEWTRUE
			vm.push(true)
		case 0x89: // NEWFALSE
			vm.push(false)
		case 'K': // BININT1
			b, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			vm.push(int64(b))
		case 'M': // BININT2
			v, err := vm.readUint16()
			if err != nil {
				return nil, err
			}
			vm.push(int64(v))
		case 'J': // BININT
			v, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			vm.push(int64(int32(v)))
		case 'I': // INT (decimal text; 00/01 for bool in protocol 0/1)
			line, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			switch line {
			case "00":
				vm.push(false)
			case "01":
				vm.push(true)
			default:
				v, err := strconv.ParseInt(line, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("pytorch: invalid INT %q: %w", line, err)
				}
				vm.push(v)
			}
		case 'L': // LONG (decimal text with optional trailing L)
			line, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			line = strings.TrimSuffix(line, "L")
			v, err := strconv.ParseInt(line, 10, 64)
			if err != nil {
				bi, ok := new(big.Int).SetString(line, 10)
				if !ok {
					return nil, fmt.Errorf("pytorch: invalid LONG %q", line)
				}
				vm.push(bi)
			} else {
				vm.push(v)
			}
		case 0x8a: // LONG1
			n, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(decodeSignedLittleEndianInt(buf))
		case 0x8b: // LONG4
			n, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(int32(n)))
			if err != nil {
				return nil, err
			}
			vm.push(decodeSignedLittleEndianInt(buf))
		case 'G': // BINFLOAT (IEEE 754 big-endian float64)
			var b [8]byte
			if _, err := io.ReadFull(vm.r, b[:]); err != nil {
				return nil, err
			}
			vm.push(math.Float64frombits(binary.BigEndian.Uint64(b[:])))

		// Strings & bytes
		case 'X': // BINUNICODE
			n, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(string(buf))
		case 0x8c: // SHORT_BINUNICODE
			n, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(string(buf))
		case 0x8d: // BINUNICODE8
			n, err := vm.readUint64()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(string(buf))
		case 'T': // BINSTRING
			n, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(int32(n)))
			if err != nil {
				return nil, err
			}
			vm.push(string(buf))
		case 'U': // SHORT_BINSTRING
			n, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(string(buf))
		case 'B': // BINBYTES
			n, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(buf)
		case 'C': // SHORT_BINBYTES
			n, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(buf)
		case 0x8e, 0x96: // BINBYTES8, BYTEARRAY8
			n, err := vm.readUint64()
			if err != nil {
				return nil, err
			}
			buf, err := vm.readExact(int64(n))
			if err != nil {
				return nil, err
			}
			vm.push(buf)

		// Containers & stack manipulation
		case '(': // MARK
			vm.push(markSentinel)
		case '0': // POP
			if _, err := vm.pop(); err != nil {
				return nil, err
			}
		case '1': // POP_MARK
			if _, err := vm.popMark(); err != nil {
				return nil, err
			}
		case '2': // DUP
			v, err := vm.peek()
			if err != nil {
				return nil, err
			}
			vm.push(v)
		case ')': // EMPTY_TUPLE
			vm.push(pickleTuple{})
		case 't': // TUPLE
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			vm.push(pickleTuple(items))
		case 0x85: // TUPLE1
			a, err := vm.pop()
			if err != nil {
				return nil, err
			}
			vm.push(pickleTuple{a})
		case 0x86: // TUPLE2
			b, err := vm.pop()
			if err != nil {
				return nil, err
			}
			a, err := vm.pop()
			if err != nil {
				return nil, err
			}
			vm.push(pickleTuple{a, b})
		case 0x87: // TUPLE3
			c, err := vm.pop()
			if err != nil {
				return nil, err
			}
			b, err := vm.pop()
			if err != nil {
				return nil, err
			}
			a, err := vm.pop()
			if err != nil {
				return nil, err
			}
			vm.push(pickleTuple{a, b, c})
		case ']': // EMPTY_LIST
			vm.push(&[]any{})
		case 'l': // LIST
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			vm.push(&items)
		case 'a': // APPEND
			val, err := vm.pop()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			listPtr, ok := target.(*[]any)
			if !ok {
				return nil, fmt.Errorf("pytorch: APPEND on non-list %T", target)
			}
			*listPtr = append(*listPtr, val)
		case 'e': // APPENDS
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			listPtr, ok := target.(*[]any)
			if !ok {
				return nil, fmt.Errorf("pytorch: APPENDS on non-list %T", target)
			}
			*listPtr = append(*listPtr, items...)
		case '}': // EMPTY_DICT
			vm.push(make(map[string]any))
		case 'd': // DICT
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			m := make(map[string]any, len(items)/2)
			if err := setDictItems(m, items); err != nil {
				return nil, err
			}
			vm.push(m)
		case 's': // SETITEM
			val, err := vm.pop()
			if err != nil {
				return nil, err
			}
			key, err := vm.pop()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			if err := setDictItem(target, key, val); err != nil {
				return nil, err
			}
		case 'u': // SETITEMS
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			if err := setDictItems(target, items); err != nil {
				return nil, err
			}
		case 0x8f: // EMPTY_SET
			vm.push(&[]any{})
		case 0x90: // ADDITEMS
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			if setPtr, ok := target.(*[]any); ok {
				*setPtr = append(*setPtr, items...)
			}
		case 0x91: // FROZENSET
			items, err := vm.popMark()
			if err != nil {
				return nil, err
			}
			vm.push(pickleTuple(items))

		// Memo
		case 'p': // PUT
			line, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			idx, err := strconv.Atoi(line)
			if err != nil {
				return nil, fmt.Errorf("pytorch: invalid PUT index %q: %w", line, err)
			}
			v, err := vm.peek()
			if err != nil {
				return nil, err
			}
			vm.memo[idx] = v
		case 'q': // BINPUT
			idx, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			v, err := vm.peek()
			if err != nil {
				return nil, err
			}
			vm.memo[int(idx)] = v
		case 'r': // LONG_BINPUT
			idx, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			v, err := vm.peek()
			if err != nil {
				return nil, err
			}
			vm.memo[int(idx)] = v
		case 0x94: // MEMOIZE
			v, err := vm.peek()
			if err != nil {
				return nil, err
			}
			vm.memo[len(vm.memo)] = v
		case 'g': // GET
			line, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			idx, err := strconv.Atoi(line)
			if err != nil {
				return nil, fmt.Errorf("pytorch: invalid GET index %q: %w", line, err)
			}
			v, ok := vm.memo[idx]
			if !ok {
				return nil, fmt.Errorf("pytorch: missing pickle memo index %d", idx)
			}
			vm.push(v)
		case 'h': // BINGET
			idx, err := vm.readByte()
			if err != nil {
				return nil, err
			}
			v, ok := vm.memo[int(idx)]
			if !ok {
				return nil, fmt.Errorf("pytorch: missing pickle memo index %d", idx)
			}
			vm.push(v)
		case 'j': // LONG_BINGET
			idx, err := vm.readUint32()
			if err != nil {
				return nil, err
			}
			v, ok := vm.memo[int(idx)]
			if !ok {
				return nil, fmt.Errorf("pytorch: missing pickle memo index %d", idx)
			}
			vm.push(v)

		// Globals, persistent IDs & object construction
		case 'c': // GLOBAL
			mod, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			name, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			if err := vm.checkGlobal(mod, name); err != nil {
				return nil, err
			}
			vm.push(pickleGlobal{module: mod, name: name})
		case 0x93: // STACK_GLOBAL
			nameVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			modVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			mod, ok1 := modVal.(string)
			name, ok2 := nameVal.(string)
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("pytorch: STACK_GLOBAL expects string module and name, got %T and %T", modVal, nameVal)
			}
			if err := vm.checkGlobal(mod, name); err != nil {
				return nil, err
			}
			vm.push(pickleGlobal{module: mod, name: name})
		case 'R': // REDUCE
			argsVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			fnVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			args, ok := argsVal.(pickleTuple)
			if !ok {
				return nil, fmt.Errorf("pytorch: REDUCE expects tuple args, got %T", argsVal)
			}
			res, err := vm.reduce(fnVal, args)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case 0x81: // NEWOBJ
			argsVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			clsVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			args, ok := argsVal.(pickleTuple)
			if !ok {
				return nil, fmt.Errorf("pytorch: NEWOBJ expects tuple args, got %T", argsVal)
			}
			res, err := vm.reduce(clsVal, args)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case 0x92: // NEWOBJ_EX
			_, err := vm.pop() // kwargs
			if err != nil {
				return nil, err
			}
			argsVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			clsVal, err := vm.pop()
			if err != nil {
				return nil, err
			}
			args, ok := argsVal.(pickleTuple)
			if !ok {
				return nil, fmt.Errorf("pytorch: NEWOBJ_EX expects tuple args, got %T", argsVal)
			}
			res, err := vm.reduce(clsVal, args)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case 'b': // BUILD
			state, err := vm.pop()
			if err != nil {
				return nil, err
			}
			target, err := vm.peek()
			if err != nil {
				return nil, err
			}
			switch obj := target.(type) {
			case *OrderedDict:
				if stateMap, ok := state.(map[string]any); ok {
					for k, v := range stateMap {
						obj.Set(k, v)
					}
				}
			case *OpaqueObject:
				obj.State = state
			}
		case 'Q': // BINPERSID
			pid, err := vm.pop()
			if err != nil {
				return nil, err
			}
			ref, err := parsePersistentID(pid)
			if err != nil {
				return nil, err
			}
			vm.push(ref)
		case 'P': // PERSID
			line, err := vm.readLine()
			if err != nil {
				return nil, err
			}
			vm.push(line)

		default:
			return nil, fmt.Errorf("pytorch: unsupported pickle opcode 0x%02x (%q)", op, op)
		}
	}
}

func (vm *pickleVM) checkGlobal(module, name string) error {
	if isAllowedGlobal(module, name) {
		return nil
	}
	if vm.ignoreUnknownGlobals && !isDangerousGlobal(module, name) {
		return nil
	}
	return &UnsupportedGlobalError{Module: module, Name: name}
}

func isDangerousGlobal(module, name string) bool {
	switch module {
	case "os", "posix", "nt", "subprocess", "shutil", "sys", "importlib", "commands", "pty", "socket":
		return true
	case "builtins", "__builtin__":
		switch name {
		case "eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "delattr", "globals", "locals", "vars":
			return true
		}
	}
	return false
}

func isAllowedGlobal(module, name string) bool {
	switch module {
	case "collections":
		return name == "OrderedDict"
	case "torch":
		_, ok := parseStorageType(name)
		return ok
	case "torch.storage":
		return name == "_TypedStorage"
	case "torch._utils":
		switch name {
		case "_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3", "_rebuild_parameter":
			return true
		}
	case "_codecs":
		return name == "encode"
	case "builtins", "__builtin__":
		switch name {
		case "set", "frozenset", "bytearray", "complex":
			return true
		}
	}
	return false
}

func (vm *pickleVM) reduce(fnVal any, args pickleTuple) (any, error) {
	g, ok := fnVal.(pickleGlobal)
	if !ok {
		if vm.ignoreUnknownGlobals {
			return &OpaqueObject{Args: args}, nil
		}
		return nil, fmt.Errorf("pytorch: REDUCE target is not a global (%T)", fnVal)
	}

	switch {
	case g.module == "collections" && g.name == "OrderedDict":
		od := NewOrderedDict()
		if len(args) == 1 {
			if err := populateOrderedDictFromPairs(od, args[0]); err != nil {
				return nil, err
			}
		}
		return od, nil

	case g.module == "torch._utils" && (g.name == "_rebuild_tensor_v2" || g.name == "_rebuild_tensor" || g.name == "_rebuild_tensor_v3"):
		return rebuildTensor(args)

	case g.module == "torch._utils" && g.name == "_rebuild_parameter":
		if len(args) < 1 {
			return nil, fmt.Errorf("pytorch: _rebuild_parameter expects at least 1 arg")
		}
		return args[0], nil

	case g.module == "torch.storage" && g.name == "_TypedStorage":
		if len(args) >= 1 {
			return args[0], nil
		}
		return storageRef{}, nil

	case g.module == "_codecs" && g.name == "encode":
		if len(args) >= 1 {
			if s, ok := args[0].(string); ok {
				return []byte(s), nil
			}
			if b, ok := args[0].([]byte); ok {
				return b, nil
			}
		}
		return []byte(nil), nil

	case (g.module == "builtins" || g.module == "__builtin__") && (g.name == "set" || g.name == "frozenset"):
		if len(args) == 1 {
			return args[0], nil
		}
		return &[]any{}, nil

	case (g.module == "builtins" || g.module == "__builtin__") && g.name == "bytearray":
		if len(args) >= 1 {
			if b, ok := args[0].([]byte); ok {
				return b, nil
			}
		}
		return []byte(nil), nil

	case (g.module == "builtins" || g.module == "__builtin__") && g.name == "complex":
		if len(args) == 2 {
			re, _ := asFloat64(args[0])
			im, _ := asFloat64(args[1])
			return complex(re, im), nil
		}
		return complex(0, 0), nil
	}

	if vm.ignoreUnknownGlobals {
		return &OpaqueObject{Module: g.module, Name: g.name, Args: args}, nil
	}
	return nil, &UnsupportedGlobalError{Module: g.module, Name: g.name}
}

func parsePersistentID(pid any) (storageRef, error) {
	tup, ok := pid.(pickleTuple)
	if !ok || len(tup) < 5 {
		return storageRef{}, fmt.Errorf("pytorch: unexpected BINPERSID payload %T (%v)", pid, pid)
	}
	tag, _ := tup[0].(string)
	if tag != "storage" {
		return storageRef{}, fmt.Errorf("pytorch: unsupported persistent id type %q", tag)
	}

	var st StorageType
	switch s := tup[1].(type) {
	case pickleGlobal:
		var ok bool
		st, ok = parseStorageType(s.name)
		if !ok {
			return storageRef{}, fmt.Errorf("pytorch: unsupported storage type %q.%q", s.module, s.name)
		}
	case string:
		var ok bool
		st, ok = parseStorageType(s)
		if !ok {
			return storageRef{}, fmt.Errorf("pytorch: unsupported storage type %q", s)
		}
	default:
		return storageRef{}, fmt.Errorf("pytorch: unexpected storage type %T", tup[1])
	}

	key, ok := tup[2].(string)
	if !ok {
		return storageRef{}, fmt.Errorf("pytorch: storage key is %T, expected string", tup[2])
	}
	location, _ := tup[3].(string)
	numel, err := asInt64(tup[4])
	if err != nil {
		return storageRef{}, fmt.Errorf("pytorch: invalid storage size: %w", err)
	}

	return storageRef{
		storageType: st,
		key:         key,
		location:    location,
		numElements: numel,
	}, nil
}

func rebuildTensor(args pickleTuple) (tensorRef, error) {
	// _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None)
	// _rebuild_tensor(storage, storage_offset, size, stride)
	if len(args) < 4 {
		return tensorRef{}, fmt.Errorf("pytorch: _rebuild_tensor expects at least 4 args, got %d", len(args))
	}
	storage, ok := args[0].(storageRef)
	if !ok {
		return tensorRef{}, fmt.Errorf("pytorch: _rebuild_tensor storage arg is %T, expected storageRef", args[0])
	}
	offset, err := asInt64(args[1])
	if err != nil {
		return tensorRef{}, fmt.Errorf("pytorch: invalid storage_offset: %w", err)
	}
	shape, err := asIntSlice(args[2])
	if err != nil {
		return tensorRef{}, fmt.Errorf("pytorch: invalid tensor shape: %w", err)
	}
	strides, err := asIntSlice(args[3])
	if err != nil {
		return tensorRef{}, fmt.Errorf("pytorch: invalid tensor stride: %w", err)
	}
	if len(strides) != len(shape) {
		return tensorRef{}, fmt.Errorf("pytorch: shape %v and stride %v length mismatch", shape, strides)
	}
	return tensorRef{
		storage: storage,
		offset:  offset,
		shape:   shape,
		strides: strides,
	}, nil
}

func setDictItem(target, key, val any) error {
	k := formatDictKey(key)
	switch d := target.(type) {
	case map[string]any:
		d[k] = val
		return nil
	case *OrderedDict:
		d.Set(k, val)
		return nil
	default:
		return fmt.Errorf("pytorch: SETITEM on non-dict %T", target)
	}
}

func setDictItems(target any, items []any) error {
	if len(items)%2 != 0 {
		return fmt.Errorf("pytorch: odd number of items (%d) in SETITEMS", len(items))
	}
	for i := 0; i < len(items); i += 2 {
		if err := setDictItem(target, items[i], items[i+1]); err != nil {
			return err
		}
	}
	return nil
}

func populateOrderedDictFromPairs(od *OrderedDict, arg any) error {
	var pairs []any
	switch v := arg.(type) {
	case *[]any:
		pairs = *v
	case pickleTuple:
		pairs = v
	default:
		return nil
	}
	for _, p := range pairs {
		var pair []any
		switch pv := p.(type) {
		case pickleTuple:
			pair = pv
		case *[]any:
			pair = *pv
		}
		if len(pair) == 2 {
			od.Set(formatDictKey(pair[0]), pair[1])
		}
	}
	return nil
}

func formatDictKey(key any) string {
	switch k := key.(type) {
	case string:
		return k
	case int64:
		return strconv.FormatInt(k, 10)
	default:
		return fmt.Sprint(k)
	}
}

func asInt64(v any) (int64, error) {
	switch n := v.(type) {
	case int64:
		return n, nil
	case int:
		return int64(n), nil
	case *big.Int:
		if !n.IsInt64() {
			return 0, fmt.Errorf("integer %s overflows int64", n.String())
		}
		return n.Int64(), nil
	default:
		return 0, fmt.Errorf("expected integer, got %T", v)
	}
}

func asFloat64(v any) (float64, error) {
	switch n := v.(type) {
	case float64:
		return n, nil
	case int64:
		return float64(n), nil
	default:
		return 0, fmt.Errorf("expected float, got %T", v)
	}
}

func asIntSlice(v any) ([]int, error) {
	var raw []any
	switch s := v.(type) {
	case pickleTuple:
		raw = s
	case *[]any:
		raw = *s
	default:
		return nil, fmt.Errorf("expected tuple or list, got %T", v)
	}
	out := make([]int, len(raw))
	for i, item := range raw {
		n, err := asInt64(item)
		if err != nil {
			return nil, err
		}
		out[i] = int(n)
	}
	return out, nil
}

// decodeSignedLittleEndianInt decodes a Python two's-complement little-endian
// integer (used by LONG1 and LONG4 opcodes).
func decodeSignedLittleEndianInt(b []byte) any {
	if len(b) == 0 {
		return int64(0)
	}
	neg := b[len(b)-1]&0x80 != 0
	if len(b) <= 8 {
		var u uint64
		if neg {
			u = ^uint64(0)
		}
		for i := len(b) - 1; i >= 0; i-- {
			u = (u << 8) | uint64(b[i])
		}
		return int64(u)
	}
	// Arbitrary-precision fallback
	be := make([]byte, len(b))
	for i := range b {
		be[len(b)-1-i] = b[i]
	}
	if !neg {
		return new(big.Int).SetBytes(be)
	}
	// Two's complement: invert bits and add 1
	for i := range be {
		be[i] = ^be[i]
	}
	bi := new(big.Int).SetBytes(be)
	bi.Add(bi, big.NewInt(1))
	bi.Neg(bi)
	return bi
}
