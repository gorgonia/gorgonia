//go:build arm64 && !noasm

#include "textflag.h"

// The assembler of older versions of Go doesn't know these instructions. They all work on 4 floats, and the operands are in Go's order:
// the destination is the last one. FSUB is d = n - m, FDIV is d = n / m, and FMLA and FMLS are d ±= n * m.
#define FADD(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
#define FSUB(m, n, d) WORD $(0x4EA0D400 | (m)<<16 | (n)<<5 | (d))
#define FMUL(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d))
#define FDIV(m, n, d) WORD $(0x6E20FC00 | (m)<<16 | (n)<<5 | (d))
#define FMLA(m, n, d) WORD $(0x4E20CC00 | (m)<<16 | (n)<<5 | (d))
#define FMLS(m, n, d) WORD $(0x4EA0CC00 | (m)<<16 | (n)<<5 | (d))
#define FMAX(m, n, d) WORD $(0x4E20F400 | (m)<<16 | (n)<<5 | (d))
#define FMIN(m, n, d) WORD $(0x4EA0F400 | (m)<<16 | (n)<<5 | (d))
#define FABS(n, d) WORD $(0x4EA0F800 | (n)<<5 | (d))
#define FRINTN(n, d) WORD $(0x4E218800 | (n)<<5 | (d))
#define FCVTNS(n, d) WORD $(0x4E21A800 | (n)<<5 | (d))
#define FADDP(m, n, d) WORD $(0x6E20D400 | (m)<<16 | (n)<<5 | (d))
#define FMAXP(m, n, d) WORD $(0x6E20F400 | (m)<<16 | (n)<<5 | (d))
// FCMGT: Vd.4S = (Vn.4S > Vm.4S) ? 0xffffffff : 0 (false for NaN)
#define FCMGT(m, n, d) WORD $(0x6EA0E400 | (m)<<16 | (n)<<5 | (d))
// VBIC: Vd.16B = Vn.16B & ~Vm.16B
#define VBIC(m, n, d) WORD $(0x4E601C00 | (m)<<16 | (n)<<5 | (d))
// SIGN fills each element with its sign bit
#define SIGN(n, d) WORD $(0x4F210400 | (n)<<5 | (d))
// FCVTL / FCVTL2: float32x2 -> float64x2 widening
#define FCVTL_2D(n, d)  WORD $(0x0E617800 | (n)<<5 | (d))
#define FCVTL2_2D(n, d) WORD $(0x4E617800 | (n)<<5 | (d))
// FMLA.2D: Vd.2D += Vn.2D * Vm.2D
#define FMLA_2D(m, n, d) WORD $(0x4E60CC00 | (m)<<16 | (n)<<5 | (d))

// func dot(n int, a, b *float32) float32
TEXT ·dot(SB), NOSPLIT, $0-28
	MOVD n+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SUBS $16, R0
	BLT  tail4

loop16:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMLA(0, 4, 16)
	FMLA(1, 5, 17)
	FMLA(2, 6, 18)
	FMLA(3, 7, 19)
	SUBS $16, R0
	BGE  loop16

tail4:
	ADDS $12, R0
	BLT  tail1

loop4:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R2), [V4.S4]
	FMLA(0, 4, 16)
	SUBS $4, R0
	BGE  loop4

tail1:
	FADD(17, 16, 16)
	FADD(19, 18, 18)
	FADD(18, 16, 16)
	FADDP(16, 16, 16)
	FADDP(16, 16, 16)
	ADDS $4, R0
	BEQ  done

loop1:
	FMOVS.P 4(R1), F0
	FMOVS.P 4(R2), F4
	FMADDS  F0, F16, F4, F16
	SUBS    $1, R0
	BNE     loop1

done:
	FMOVS F16, ret+24(FP)
	RET

// The loop over the elements of the kernel. R2 is the position in the input, R3 the distance of its rows, R4 the kernel, R5 its height and
// R6 its width. V24 holds init. LOAD reads the input at R10 and moves on by an element, FIRST and SECOND multiply it with V20 and add it to
// one of two sets of sums, as one alone would have to wait for the previous addition.
#define CORRELATE(row, pair, odd, next, LOAD, FIRST, SECOND) \
	MOVD   R2, R7; \
	MOVD   R4, R8; \
	MOVD   R5, R9; \
row: ; \
	MOVD   R7, R10; \
	SUBS   $2, R6, R11; \
	BLT    odd; \
pair: ; \
	VLD1R.P 4(R8), [V20.S4]; \
	LOAD; \
	FIRST; \
	VLD1R.P 4(R8), [V20.S4]; \
	LOAD; \
	SECOND; \
	SUBS   $2, R11; \
	BGE    pair; \
odd: ; \
	ADDS   $2, R11; \
	BEQ    next; \
	VLD1R.P 4(R8), [V20.S4]; \
	LOAD; \
	FIRST; \
next: ; \
	ADD    R3, R7; \
	SUBS   $1, R9; \
	BNE    row

#define LOAD16 VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]; ADD $4, R10
#define FIRST16 FMLA(20, 0, 16); FMLA(20, 1, 17); FMLA(20, 2, 18); FMLA(20, 3, 19)
#define SECOND16 FMLA(20, 0, 4); FMLA(20, 1, 5); FMLA(20, 2, 6); FMLA(20, 3, 7)
#define LOAD8 VLD1 (R10), [V0.S4, V1.S4]; ADD $4, R10
#define FIRST8 FMLA(20, 0, 16); FMLA(20, 1, 17)
#define SECOND8 FMLA(20, 0, 4); FMLA(20, 1, 5)
#define LOAD4 VLD1 (R10), [V0.S4]; ADD $4, R10
#define FIRST4 FMLA(20, 0, 16)
#define SECOND4 FMLA(20, 0, 4)

// func correlate(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)
TEXT ·correlate(SB), NOSPLIT, $0-60
	MOVD  n+0(FP), R0
	MOVD  out+8(FP), R1
	MOVD  in+16(FP), R2
	MOVD  stride+24(FP), R3
	MOVD  w+32(FP), R4
	MOVD  kh+40(FP), R5
	MOVD  kw+48(FP), R6
	FMOVS init+56(FP), F24
	VDUP  V24.S[0], V24.S4
	LSL   $2, R3

blocks16:
	CMP  $16, R0
	BLT  blocks8
	VORR V24.B16, V24.B16, V16.B16
	VORR V24.B16, V24.B16, V17.B16
	VORR V24.B16, V24.B16, V18.B16
	VORR V24.B16, V24.B16, V19.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	CORRELATE(b16row, b16pair, b16odd, b16next, LOAD16, FIRST16, SECOND16)
	FADD(4, 16, 16)
	FADD(5, 17, 17)
	FADD(6, 18, 18)
	FADD(7, 19, 19)
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
	ADD  $64, R2
	SUB  $16, R0
	B    blocks16

blocks8:
	CMP  $8, R0
	BLT  blocks4
	VORR V24.B16, V24.B16, V16.B16
	VORR V24.B16, V24.B16, V17.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	CORRELATE(b8row, b8pair, b8odd, b8next, LOAD8, FIRST8, SECOND8)
	FADD(4, 16, 16)
	FADD(5, 17, 17)
	VST1.P [V16.S4, V17.S4], 32(R1)
	ADD  $32, R2
	SUB  $8, R0

blocks4:
	CBZ  R0, end
	CMP  $4, R0
	BGE  full

	// Go back, such that the last block ends with the last element. Some elements are computed twice.
	SUB  $4, R0, R12
	LSL  $2, R12
	ADD  R12, R1
	ADD  R12, R2
	MOVD $4, R0

full:
	VORR V24.B16, V24.B16, V16.B16
	VEOR V4.B16, V4.B16, V4.B16
	CORRELATE(b4row, b4pair, b4odd, b4next, LOAD4, FIRST4, SECOND4)
	FADD(4, 16, 16)
	VST1.P [V16.S4], 16(R1)
	ADD  $16, R2
	SUB  $4, R0
	B    blocks4

end:
	RET

// Φ(-|x|) = exp(-x²/2)·(a1·t + a2·t² + ... + a5·t⁵) with t = 1/(1+k·|x|), which has an error of less than 7.5e-8.
// This is formula 26.2.17 of Abramowitz and Stegun. PyTorch uses the equivalent one for erf.
DATA geluConst<>+0(SB)/4, $1.0
DATA geluConst<>+4(SB)/4, $0.2316419
DATA geluConst<>+8(SB)/4, $0.127414796   // a1
DATA geluConst<>+12(SB)/4, $-0.142248368 // a2
DATA geluConst<>+16(SB)/4, $0.7107068705 // a3
DATA geluConst<>+20(SB)/4, $-0.7265760135 // a4
DATA geluConst<>+24(SB)/4, $0.5307027145 // a5
DATA geluConst<>+28(SB)/4, $-0.5
DATA geluConst<>+32(SB)/4, $-87.0        // exp of less is almost a denormal number
DATA geluConst<>+36(SB)/4, $1.44269504088896341 // 1/log(2)
DATA geluConst<>+40(SB)/4, $0.693359375  // the first digits of log(2)
DATA geluConst<>+44(SB)/4, $-2.12194440e-4 // the rest of log(2)
DATA geluConst<>+48(SB)/4, $0.5
DATA geluConst<>+52(SB)/4, $0.166666667
DATA geluConst<>+56(SB)/4, $0.0416666667
DATA geluConst<>+60(SB)/4, $0.00833333333
DATA geluConst<>+64(SB)/4, $0.00138888889
DATA geluConst<>+68(SB)/4, $0.398942280401432678 // 1/√(2π)
GLOBL geluConst<>(SB), RODATA|NOPTR, $72

#define LOADCONST \
	MOVD   $geluConst<>(SB), R4; \
	VLD1R.P 4(R4), [V16.S4]; \
	VLD1R.P 4(R4), [V17.S4]; \
	VLD1R.P 4(R4), [V18.S4]; \
	VLD1R.P 4(R4), [V19.S4]; \
	VLD1R.P 4(R4), [V20.S4]; \
	VLD1R.P 4(R4), [V21.S4]; \
	VLD1R.P 4(R4), [V22.S4]; \
	VLD1R.P 4(R4), [V23.S4]; \
	VLD1R.P 4(R4), [V24.S4]; \
	VLD1R.P 4(R4), [V25.S4]; \
	VLD1R.P 4(R4), [V26.S4]; \
	VLD1R.P 4(R4), [V27.S4]; \
	VLD1R.P 4(R4), [V28.S4]; \
	VLD1R.P 4(R4), [V29.S4]; \
	VLD1R.P 4(R4), [V30.S4]; \
	VLD1R.P 4(R4), [V31.S4]; \
	VLD1R.P 4(R4), [V14.S4]; \
	VLD1R.P 4(R4), [V15.S4]

// r = y - n·log(2) is the argument of exp without its power of two, exp(r) is the series up to r⁶/720, and 2ⁿ is multiplied
// by adding n to the exponent of the float.
//
// NORMAL computes V7 = Φ(V0) and V4 = exp(-V0²/2). The division is at the start, because it takes long, and exp doesn't need it.
#define NORMAL \
	FABS(0, 1); \
	VORR   V16.B16, V16.B16, V10.B16; \
	FMLA(17, 1, 10); \
	FDIV(10, 16, 1); \
	FMUL(0, 0, 2); \
	FMUL(23, 2, 2); \
	FMAX(24, 2, 2); \
	FMUL(25, 2, 3); \
	FRINTN(3, 3); \
	FMLS(26, 3, 2); \
	FMLS(27, 3, 2); \
	VORR   V31.B16, V31.B16, V4.B16; \
	FMLA(2, 14, 4); \
	VORR   V30.B16, V30.B16, V5.B16; \
	FMLA(2, 4, 5); \
	VORR   V29.B16, V29.B16, V4.B16; \
	FMLA(2, 5, 4); \
	VORR   V28.B16, V28.B16, V5.B16; \
	FMLA(2, 4, 5); \
	VORR   V16.B16, V16.B16, V4.B16; \
	FMLA(2, 5, 4); \
	VORR   V16.B16, V16.B16, V5.B16; \
	FMLA(2, 4, 5); \
	FCVTNS(3, 3); \
	VSHL   $23, V3.S4, V3.S4; \
	VADD   V3.S4, V5.S4, V4.S4; \
	VORR   V21.B16, V21.B16, V6.B16; \
	FMLA(1, 22, 6); \
	VORR   V20.B16, V20.B16, V7.B16; \
	FMLA(1, 6, 7); \
	VORR   V19.B16, V19.B16, V6.B16; \
	FMLA(1, 7, 6); \
	VORR   V18.B16, V18.B16, V7.B16; \
	FMLA(1, 6, 7); \
	FMUL(1, 7, 7); \
	FMUL(4, 7, 6); \
	FSUB(6, 16, 5); \
	SIGN(0, 7); \
	VBSL   V5.B16, V6.B16, V7.B16

// func gelu(n int, out, x *float32)
TEXT ·gelu(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2
	LOADCONST

loop:
	VLD1.P 16(R2), [V0.S4]
	NORMAL
	FMUL(0, 7, 7)
	VST1.P [V7.S4], 16(R1)
	SUBS $4, R0
	BNE  loop
	RET

// func geluDiff(n int, out, x, grad *float32)
TEXT ·geluDiff(SB), NOSPLIT, $0-32
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2
	MOVD grad+24(FP), R3
	LOADCONST
	FMOVS $16.0, F8
	VDUP V8.S[0], V8.S4
	FMOVS $-16.0, F9
	VDUP V9.S[0], V9.S4

loop:
	VLD1.P 16(R2), [V0.S4]
	NORMAL
	// exp was cut off at -87, so a large x has to be cut off too, or their product would be large instead of 0
	FMIN(8, 0, 0)
	FMAX(9, 0, 0)
	FMUL(15, 0, 0)
	FMLA(0, 4, 7)
	VLD1.P 16(R3), [V1.S4]
	FMUL(1, 7, 7)
	VST1.P [V7.S4], 16(R1)
	SUBS $4, R0
	BNE  loop
	RET

// func dots8(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)
//
// V16-V23 hold the sums for each of the positions in a.
TEXT ·dots8(SB), NOSPLIT, $0-56
	MOVD h+0(FP), R0
	MOVD n+8(FP), R1
	MOVD a+16(FP), R2
	MOVD strideA+24(FP), R3
	MOVD b+32(FP), R4
	MOVD strideB+40(FP), R5
	MOVD sums+48(FP), R6
	LSL  $2, R3
	LSL  $2, R5
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	MOVD $4, R13

rows:
	MOVD R2, R7
	MOVD R4, R8
	MOVD R1, R9

columns:
	VLD1.P 16(R8), [V24.S4]
	MOVD   R7, R10
	VLD1.P (R10)(R13), [V0.S4]
	VLD1.P (R10)(R13), [V1.S4]
	VLD1.P (R10)(R13), [V2.S4]
	VLD1.P (R10)(R13), [V3.S4]
	VLD1.P (R10)(R13), [V4.S4]
	VLD1.P (R10)(R13), [V5.S4]
	VLD1.P (R10)(R13), [V6.S4]
	VLD1   (R10), [V7.S4]
	FMLA(24, 0, 16)
	FMLA(24, 1, 17)
	FMLA(24, 2, 18)
	FMLA(24, 3, 19)
	FMLA(24, 4, 20)
	FMLA(24, 5, 21)
	FMLA(24, 6, 22)
	FMLA(24, 7, 23)
	ADD  $16, R7
	SUBS $4, R9
	BNE  columns

	ADD  R3, R2
	ADD  R5, R4
	SUBS $1, R0
	BNE  rows

	// add the 4 elements of each sum
	FADDP(17, 16, 16)
	FADDP(19, 18, 18)
	FADDP(21, 20, 20)
	FADDP(23, 22, 22)
	FADDP(18, 16, 16)
	FADDP(22, 20, 17)
	VST1 [V16.S4, V17.S4], (R6)
	RET

// func relu(n int, out, x *float32)
TEXT ·relu(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2
	VEOR V16.B16, V16.B16, V16.B16
	SUBS $16, R0
	BLT  relu_tail4

relu_loop16:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMAX(0, 16, 0)
	FMAX(1, 16, 1)
	FMAX(2, 16, 2)
	FMAX(3, 16, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1)
	SUBS $16, R0
	BGE  relu_loop16

relu_tail4:
	ADDS $12, R0
	BLT  relu_done

relu_loop4:
	VLD1.P 16(R2), [V0.S4]
	FMAX(0, 16, 0)
	VST1.P [V0.S4], 16(R1)
	SUBS $4, R0
	BGE  relu_loop4

relu_done:
	RET

// func addRelu(n int, out, a, b *float32)
TEXT ·addRelu(SB), NOSPLIT, $0-32
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD a+16(FP), R2
	MOVD b+24(FP), R3
	VEOR V16.B16, V16.B16, V16.B16
	SUBS $16, R0
	BLT  addrelu_tail4

addrelu_loop16:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R3), [V4.S4, V5.S4, V6.S4, V7.S4]
	FADD(4, 0, 0)
	FADD(5, 1, 1)
	FADD(6, 2, 2)
	FADD(7, 3, 3)
	FMAX(0, 16, 0)
	FMAX(1, 16, 1)
	FMAX(2, 16, 2)
	FMAX(3, 16, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1)
	SUBS $16, R0
	BGE  addrelu_loop16

addrelu_tail4:
	ADDS $12, R0
	BLT  addrelu_done

addrelu_loop4:
	VLD1.P 16(R2), [V0.S4]
	VLD1.P 16(R3), [V4.S4]
	FADD(4, 0, 0)
	FMAX(0, 16, 0)
	VST1.P [V0.S4], 16(R1)
	SUBS $4, R0
	BGE  addrelu_loop4

addrelu_done:
	RET

// func fill(n int, dst *float32, val float32)
TEXT ·fill(SB), NOSPLIT, $0-20
	MOVD  n+0(FP), R0
	MOVD  dst+8(FP), R1
	FMOVS val+16(FP), F0
	VDUP  V0.S[0], V0.S4
	VORR  V0.B16, V0.B16, V1.B16
	VORR  V0.B16, V0.B16, V2.B16
	VORR  V0.B16, V0.B16, V3.B16
	SUBS  $16, R0
	BLT   fill_tail4

fill_loop16:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1)
	SUBS $16, R0
	BGE  fill_loop16

fill_tail4:
	ADDS $12, R0
	BLT  fill_done

fill_loop4:
	VST1.P [V0.S4], 16(R1)
	SUBS $4, R0
	BGE  fill_loop4

fill_done:
	RET

DATA smConst<>+0(SB)/4, $-87.0
DATA smConst<>+4(SB)/4, $1.44269504088896341
DATA smConst<>+8(SB)/4, $0.693359375
DATA smConst<>+12(SB)/4, $-2.12194440e-4
DATA smConst<>+16(SB)/4, $1.0
DATA smConst<>+20(SB)/4, $0.5
DATA smConst<>+24(SB)/4, $0.166666667
DATA smConst<>+28(SB)/4, $0.0416666667
DATA smConst<>+32(SB)/4, $0.00833333333
DATA smConst<>+36(SB)/4, $0.00138888889
GLOBL smConst<>(SB), RODATA|NOPTR, $40

// func softmaxRow(n int, out, x *float32)
// Caller guarantees n >= 4. out and x may alias.
TEXT ·softmaxRow(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2

	MOVD R0, R3
	MOVD R2, R4
	VLD1 (R4), [V16.S4]
	VORR V16.B16, V16.B16, V17.B16
	VORR V16.B16, V16.B16, V18.B16
	VORR V16.B16, V16.B16, V19.B16
	SUBS $16, R3
	BLT  sm_max_tail4

sm_max_loop16:
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMAX(0, 16, 16)
	FMAX(1, 17, 17)
	FMAX(2, 18, 18)
	FMAX(3, 19, 19)
	SUBS $16, R3
	BGE  sm_max_loop16

sm_max_tail4:
	ADDS $12, R3
	BLT  sm_max_reduce

sm_max_loop4:
	VLD1.P 16(R4), [V0.S4]
	FMAX(0, 16, 16)
	SUBS $4, R3
	BGE  sm_max_loop4

sm_max_reduce:
	FMAX(17, 16, 16)
	FMAX(19, 18, 18)
	FMAX(18, 16, 16)
	FMAXP(16, 16, 16)
	FMAXP(16, 16, 16)
	ADDS $4, R3
	BEQ  sm_pass2_init

sm_max_loop1:
	VLD1R.P 4(R4), [V0.S4]
	FMAX(0, 16, 16)
	SUBS $1, R3
	BNE  sm_max_loop1

sm_pass2_init:
	MOVD    $smConst<>(SB), R5
	VLD1R.P 4(R5), [V24.S4]
	VLD1R.P 4(R5), [V25.S4]
	VLD1R.P 4(R5), [V26.S4]
	VLD1R.P 4(R5), [V27.S4]
	VLD1R.P 4(R5), [V28.S4]
	VLD1R.P 4(R5), [V29.S4]
	VLD1R.P 4(R5), [V30.S4]
	VLD1R.P 4(R5), [V31.S4]
	VLD1R.P 4(R5), [V14.S4]
	VLD1R.P 4(R5), [V15.S4]

	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16

	MOVD R0, R3
	MOVD R1, R6
	MOVD R2, R4
	SUBS $8, R3
	BLT  sm_exp_tail4

sm_exp_loop8:
	VLD1.P 32(R4), [V0.S4, V1.S4]
	FSUB(16, 0, 0)
	FSUB(16, 1, 1)
	// V8/V9 = (-87.0 > z), i.e. lanes that underflow (incl. -Inf); false for NaN.
	FCMGT(0, 24, 8)
	FCMGT(1, 24, 9)
	FMAX(24, 0, 0)
	FMAX(24, 1, 1)
	FMUL(25, 0, 2)
	FMUL(25, 1, 3)
	FRINTN(2, 2)
	FRINTN(3, 3)
	FMLS(26, 2, 0)
	FMLS(26, 3, 1)
	FMLS(27, 2, 0)
	FMLS(27, 3, 1)

	VORR V14.B16, V14.B16, V6.B16
	VORR V14.B16, V14.B16, V7.B16
	FMLA(0, 15, 6)
	FMLA(1, 15, 7)
	VORR V31.B16, V31.B16, V4.B16
	VORR V31.B16, V31.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)
	VORR V30.B16, V30.B16, V6.B16
	VORR V30.B16, V30.B16, V7.B16
	FMLA(0, 4, 6)
	FMLA(1, 5, 7)
	VORR V29.B16, V29.B16, V4.B16
	VORR V29.B16, V29.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)
	VORR V28.B16, V28.B16, V6.B16
	VORR V28.B16, V28.B16, V7.B16
	FMLA(0, 4, 6)
	FMLA(1, 5, 7)
	VORR V28.B16, V28.B16, V4.B16
	VORR V28.B16, V28.B16, V5.B16
	FMLA(0, 6, 4)
	FMLA(1, 7, 5)

	FCVTNS(2, 2)
	FCVTNS(3, 3)
	VSHL $23, V2.S4, V2.S4
	VSHL $23, V3.S4, V3.S4
	VADD V2.S4, V4.S4, V4.S4
	VADD V3.S4, V5.S4, V5.S4
	VBIC(8, 4, 4)
	VBIC(9, 5, 5)

	VST1.P [V4.S4, V5.S4], 32(R6)
	FADD(4, 20, 20)
	FADD(5, 21, 21)
	SUBS $8, R3
	BGE  sm_exp_loop8

sm_exp_tail4:
	ADDS $4, R3
	BLT  sm_exp_tail1

	VLD1.P 16(R4), [V0.S4]
	FSUB(16, 0, 0)
	FCMGT(0, 24, 8)
	FMAX(24, 0, 0)
	FMUL(25, 0, 1)
	FRINTN(1, 1)
	FMLS(26, 1, 0)
	FMLS(27, 1, 0)
	VORR V14.B16, V14.B16, V2.B16
	FMLA(0, 15, 2)
	VORR V31.B16, V31.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V30.B16, V30.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V29.B16, V29.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V28.B16, V28.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V28.B16, V28.B16, V3.B16
	FMLA(0, 2, 3)
	FCVTNS(1, 1)
	VSHL $23, V1.S4, V1.S4
	VADD V1.S4, V3.S4, V3.S4
	VBIC(8, 3, 3)
	VST1.P [V3.S4], 16(R6)
	FADD(3, 20, 20)
	SUB  $4, R3

sm_exp_tail1:
	ADDS $4, R3
	BEQ  sm_pass3_init

sm_exp_loop1:
	VLD1R.P 4(R4), [V0.S4]
	FSUB(16, 0, 0)
	FCMGT(0, 24, 8)
	FMAX(24, 0, 0)
	FMUL(25, 0, 1)
	FRINTN(1, 1)
	FMLS(26, 1, 0)
	FMLS(27, 1, 0)
	VORR V14.B16, V14.B16, V2.B16
	FMLA(0, 15, 2)
	VORR V31.B16, V31.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V30.B16, V30.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V29.B16, V29.B16, V3.B16
	FMLA(0, 2, 3)
	VORR V28.B16, V28.B16, V2.B16
	FMLA(0, 3, 2)
	VORR V28.B16, V28.B16, V3.B16
	FMLA(0, 2, 3)
	FCVTNS(1, 1)
	VSHL $23, V1.S4, V1.S4
	VADD V1.S4, V3.S4, V3.S4
	VBIC(8, 3, 3)
	FMOVS.P F3, 4(R6)
	FADDS F3, F22, F22
	SUBS $1, R3
	BNE  sm_exp_loop1

sm_pass3_init:
	FADD(21, 20, 20)
	FADDP(20, 20, 20)
	FADDP(20, 20, 20)
	FADDS F22, F20, F20
	FDIVS F20, F28, F20
	VDUP  V20.S[0], V20.S4

	MOVD R0, R3
	MOVD R1, R6
	SUBS $16, R3
	BLT  sm_scale_tail4

sm_scale_loop16:
	VLD1 (R6), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMUL(20, 0, 0)
	FMUL(20, 1, 1)
	FMUL(20, 2, 2)
	FMUL(20, 3, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R6)
	SUBS $16, R3
	BGE  sm_scale_loop16

sm_scale_tail4:
	ADDS $12, R3
	BLT  sm_scale_tail1

sm_scale_loop4:
	VLD1 (R6), [V0.S4]
	FMUL(20, 0, 0)
	VST1.P [V0.S4], 16(R6)
	SUBS $4, R3
	BGE  sm_scale_loop4

sm_scale_tail1:
	ADDS $4, R3
	BEQ  sm_done

sm_scale_loop1:
	FMOVS (R6), F0
	FMULS F20, F0, F0
	FMOVS.P F0, 4(R6)
	SUBS $1, R3
	BNE  sm_scale_loop1

sm_done:
	RET

// func maxPool3x3S2Row(n int, dst, r0, r1, r2 *float32)
// Computes n (positive multiple of 4) stride-2 3x3 max-pool outputs per row:
//   dst[i] = max(r0[2i..2i+2], r1[2i..2i+2], r2[2i..2i+2])
TEXT ·maxPool3x3S2Row(SB), NOSPLIT, $0-40
	MOVD n+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD r0+16(FP), R2
	MOVD r1+24(FP), R3
	MOVD r2+32(FP), R4

mp3_loop4:
	// Load 8 consecutive floats deinterleaved into even (0,2,4,6) and odd (1,3,5,7),
	// advancing each row pointer by 32 bytes so (Rn) points directly at index 8.
	VLD2.P 32(R2), [V0.S4, V1.S4]
	VLD2.P 32(R3), [V2.S4, V3.S4]
	FMAX(2, 0, 0)
	FMAX(3, 1, 1)
	VLD2.P 32(R4), [V2.S4, V3.S4]
	FMAX(2, 0, 0)
	FMAX(3, 1, 1)

	// Column 8 vertical max -> lane 0 of V2
	FMOVS (R2), F2
	FMOVS (R3), F3
	FMOVS (R4), F4
	FMAXS F3, F2, F2
	FMAXS F4, F2, F2

	// V5 = [m2, m4, m6, m8]
	VEXT $4, V2.B16, V0.B16, V5.B16

	// Horizontal max of [m(2i), m(2i+1), m(2i+2)]
	FMAX(1, 0, 0)
	FMAX(5, 0, 0)
	VST1.P [V0.S4], 16(R1)

	SUBS $4, R0
	BNE  mp3_loop4
	RET

// func layerNormRow(n int, dst, x, scale, bias *float32, eps float32)
TEXT ·layerNormRow(SB), NOSPLIT, $0-44
	MOVD  n+0(FP), R0
	MOVD  dst+8(FP), R1
	MOVD  x+16(FP), R2
	MOVD  scale+24(FP), R5
	MOVD  bias+32(FP), R6
	FMOVS eps+40(FP), F21

	// Pass 1: mean = sum(x) / n
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	MOVD R0, R3
	MOVD R2, R4
	SUBS $16, R3
	BLT  ln_m_tail4

ln_m_loop16:
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	FADD(0, 16, 16)
	FADD(1, 17, 17)
	FADD(2, 18, 18)
	FADD(3, 19, 19)
	SUBS $16, R3
	BGE  ln_m_loop16

ln_m_tail4:
	ADDS $12, R3
	BLT  ln_m_reduce

ln_m_loop4:
	VLD1.P 16(R4), [V0.S4]
	FADD(0, 16, 16)
	SUBS $4, R3
	BGE  ln_m_loop4

ln_m_reduce:
	FADD(17, 16, 16)
	FADD(19, 18, 18)
	FADD(18, 16, 16)
	FADDP(16, 16, 16)
	FADDP(16, 16, 16)
	ADDS $4, R3
	BEQ  ln_m_done

ln_m_loop1:
	FMOVS.P 4(R4), F0
	FADDS F0, F16, F16
	SUBS $1, R3
	BNE  ln_m_loop1

ln_m_done:
	SCVTFS R0, F20
	FDIVS F20, F16, F16
	VDUP  V16.S[0], V16.S4 // V16 = mean

	// Pass 2: rstd = 1 / sqrt(sum((x - mean)^2) / n + eps)
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V22.B16, V22.B16, V22.B16
	MOVD R0, R3
	MOVD R2, R4
	SUBS $16, R3
	BLT  ln_v_tail4

ln_v_loop16:
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	FSUB(16, 0, 0)
	FSUB(16, 1, 1)
	FSUB(16, 2, 2)
	FSUB(16, 3, 3)
	FMLA(0, 0, 17)
	FMLA(1, 1, 18)
	FMLA(2, 2, 19)
	FMLA(3, 3, 22)
	SUBS $16, R3
	BGE  ln_v_loop16

ln_v_tail4:
	ADDS $12, R3
	BLT  ln_v_reduce

ln_v_loop4:
	VLD1.P 16(R4), [V0.S4]
	FSUB(16, 0, 0)
	FMLA(0, 0, 17)
	SUBS $4, R3
	BGE  ln_v_loop4

ln_v_reduce:
	FADD(18, 17, 17)
	FADD(22, 19, 19)
	FADD(19, 17, 17)
	FADDP(17, 17, 17)
	FADDP(17, 17, 17)
	ADDS $4, R3
	BEQ  ln_v_done

ln_v_loop1:
	FMOVS.P 4(R4), F0
	FSUBS F16, F0, F0
	FMADDS F0, F17, F0, F17
	SUBS $1, R3
	BNE  ln_v_loop1

ln_v_done:
	FDIVS F20, F17, F17
	FADDS F21, F17, F17
	FSQRTS F17, F17
	FMOVS $1.0, F23
	FDIVS F17, F23, F17
	VDUP  V17.S[0], V17.S4 // V17 = rstd

	// Pass 3: dst = (x - mean) * rstd * scale + bias
	MOVD R0, R3
	SUBS $8, R3
	BLT  ln_o_tail4

ln_o_loop8:
	VLD1.P 32(R2), [V0.S4, V1.S4]
	VLD1.P 32(R5), [V2.S4, V3.S4]
	VLD1.P 32(R6), [V4.S4, V5.S4]
	FSUB(16, 0, 0)
	FSUB(16, 1, 1)
	FMUL(17, 0, 0)
	FMUL(17, 1, 1)
	FMLA(2, 0, 4)
	FMLA(3, 1, 5)
	VST1.P [V4.S4, V5.S4], 32(R1)
	SUBS $8, R3
	BGE  ln_o_loop8

ln_o_tail4:
	ADDS $4, R3
	BLT  ln_o_tail1

ln_o_loop4:
	VLD1.P 16(R2), [V0.S4]
	VLD1.P 16(R5), [V2.S4]
	VLD1.P 16(R6), [V4.S4]
	FSUB(16, 0, 0)
	FMUL(17, 0, 0)
	FMLA(2, 0, 4)
	VST1.P [V4.S4], 16(R1)
	SUBS $4, R3
	BGE  ln_o_loop4

ln_o_tail1:
	ADDS $4, R3
	BEQ  ln_done

ln_o_loop1:
	FMOVS.P 4(R2), F0
	FMOVS.P 4(R5), F2
	FMOVS.P 4(R6), F4
	FSUBS F16, F0, F0
	FMULS F17, F0, F0
	FMADDS F2, F4, F0, F4
	FMOVS.P F4, 4(R1)
	SUBS $1, R3
	BNE  ln_o_loop1

ln_done:
	RET

// func dwConvBHWCPixel(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
TEXT ·dwConvBHWCPixel(SB), NOSPLIT, $0-72
	MOVD c+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD inBase+16(FP), R2
	MOVD wBase+24(FP), R3
	MOVD bias+32(FP), R4
	MOVD kRows+40(FP), R5
	MOVD kCols+48(FP), R6
	MOVD inRowStride+56(FP), R7
	MOVD wRowStride+64(FP), R8
	LSL  $2, R7
	LSL  $2, R8
	LSL  $2, R0, R9 // c * 4 bytes between adjacent kx pixels/taps

	SUBS $16, R0
	BLT  dw_tail4

dw16_loop:
	CBZ  R4, dw16_zero
	VLD1.P 64(R4), [V16.S4, V17.S4, V18.S4, V19.S4]
	B    dw16_taps
dw16_zero:
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
dw16_taps:
	MOVD R2, R10
	MOVD R3, R11
	MOVD R5, R12
dw16_ry:
	MOVD R10, R13
	MOVD R11, R14
	MOVD R6, R15
dw16_rx:
	VLD1 (R13), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R14), [V4.S4, V5.S4, V6.S4, V7.S4]
	FMLA(0, 4, 16)
	FMLA(1, 5, 17)
	FMLA(2, 6, 18)
	FMLA(3, 7, 19)
	ADD  R9, R13
	ADD  R9, R14
	SUBS $1, R15
	BNE  dw16_rx
	ADD  R7, R10
	ADD  R8, R11
	SUBS $1, R12
	BNE  dw16_ry
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
	ADD  $64, R2
	ADD  $64, R3
	SUBS $16, R0
	BGE  dw16_loop

dw_tail4:
	ADDS $12, R0
	BLT  dw_tail1

dw4_loop:
	CBZ  R4, dw4_zero
	VLD1.P 16(R4), [V16.S4]
	B    dw4_taps
dw4_zero:
	VEOR V16.B16, V16.B16, V16.B16
dw4_taps:
	MOVD R2, R10
	MOVD R3, R11
	MOVD R5, R12
dw4_ry:
	MOVD R10, R13
	MOVD R11, R14
	MOVD R6, R15
dw4_rx:
	VLD1 (R13), [V0.S4]
	VLD1 (R14), [V4.S4]
	FMLA(0, 4, 16)
	ADD  R9, R13
	ADD  R9, R14
	SUBS $1, R15
	BNE  dw4_rx
	ADD  R7, R10
	ADD  R8, R11
	SUBS $1, R12
	BNE  dw4_ry
	VST1.P [V16.S4], 16(R1)
	ADD  $16, R2
	ADD  $16, R3
	SUBS $4, R0
	BGE  dw4_loop

dw_tail1:
	ADDS $4, R0
	BEQ  dw_done

dw1_loop:
	CBZ  R4, dw1_zero
	FMOVS.P 4(R4), F16
	B    dw1_taps
dw1_zero:
	VEOR V16.B16, V16.B16, V16.B16
dw1_taps:
	MOVD R2, R10
	MOVD R3, R11
	MOVD R5, R12
dw1_ry:
	MOVD R10, R13
	MOVD R11, R14
	MOVD R6, R15
dw1_rx:
	FMOVS (R13), F0
	FMOVS (R14), F4
	FMADDS F0, F16, F4, F16
	ADD  R9, R13
	ADD  R9, R14
	SUBS $1, R15
	BNE  dw1_rx
	ADD  R7, R10
	ADD  R8, R11
	SUBS $1, R12
	BNE  dw1_ry
	FMOVS.P F16, 4(R1)
	ADD  $4, R2
	ADD  $4, R3
	SUBS $1, R0
	BNE  dw1_loop

dw_done:
	RET

// func accumSqF32ToF64(n int, acc *float64, x *float32)
// Accumulates acc[i] += float64(x[i]) * float64(x[i]) for n (positive multiple of 4).
TEXT ·accumSqF32ToF64(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD acc+8(FP), R1
	MOVD x+16(FP), R2
	SUBS $8, R0
	BLT  asq_tail4

asq_loop8:
	VLD1.P 32(R2), [V0.S4, V1.S4]
	VLD1   (R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	FCVTL_2D(0, 8)
	FCVTL2_2D(0, 9)
	FCVTL_2D(1, 10)
	FCVTL2_2D(1, 11)
	FMLA_2D(8, 8, 4)
	FMLA_2D(9, 9, 5)
	FMLA_2D(10, 10, 6)
	FMLA_2D(11, 11, 7)
	VST1.P [V4.D2, V5.D2, V6.D2, V7.D2], 64(R1)
	SUBS $8, R0
	BGE  asq_loop8

asq_tail4:
	ADDS $4, R0
	BLT  asq_done

asq_loop4:
	VLD1.P 16(R2), [V0.S4]
	VLD1   (R1), [V4.D2, V5.D2]
	FCVTL_2D(0, 8)
	FCVTL2_2D(0, 9)
	FMLA_2D(8, 8, 4)
	FMLA_2D(9, 9, 5)
	VST1.P [V4.D2, V5.D2], 32(R1)
	SUBS $4, R0
	BGE  asq_loop4

asq_done:
	RET

// func mulAddVecF32(n int, dst, x, scale, bias *float32)
// Computes dst[i] = x[i]*scale[i] + bias[i] for n (positive multiple of 4).
TEXT ·mulAddVecF32(SB), NOSPLIT, $0-40
	MOVD n+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD x+16(FP), R2
	MOVD scale+24(FP), R3
	MOVD bias+32(FP), R4
	SUBS $16, R0
	BLT  mav_tail4

mav_loop16:
	VLD1.P 64(R4), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R3), [V16.S4, V17.S4, V18.S4, V19.S4]
	FMLA(16, 4, 0)
	FMLA(17, 5, 1)
	FMLA(18, 6, 2)
	FMLA(19, 7, 3)
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1)
	SUBS $16, R0
	BGE  mav_loop16

mav_tail4:
	ADDS $12, R0
	BLT  mav_done

mav_loop4:
	VLD1.P 16(R4), [V0.S4]
	VLD1.P 16(R2), [V4.S4]
	VLD1.P 16(R3), [V16.S4]
	FMLA(16, 4, 0)
	VST1.P [V0.S4], 16(R1)
	SUBS $4, R0
	BGE  mav_loop4

mav_done:
	RET

// func gatherStride2F32(n int, dst, src *float32)
// Computes dst[i] = src[2*i] for n (positive multiple of 4); caller guarantees len(src) >= 2*n.
TEXT ·gatherStride2F32(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	SUBS $16, R0
	BLT  gs2f_tail4

gs2f_loop16:
	VLD2.P 32(R2), [V0.S4, V1.S4]
	VLD2.P 32(R2), [V2.S4, V3.S4]
	VLD2.P 32(R2), [V4.S4, V5.S4]
	VLD2.P 32(R2), [V6.S4, V7.S4]
	VST1.P [V0.S4], 16(R1)
	VST1.P [V2.S4], 16(R1)
	VST1.P [V4.S4], 16(R1)
	VST1.P [V6.S4], 16(R1)
	SUBS $16, R0
	BGE  gs2f_loop16

gs2f_tail4:
	ADDS $12, R0
	BLT  gs2f_done

gs2f_loop4:
	VLD2.P 32(R2), [V0.S4, V1.S4]
	VST1.P [V0.S4], 16(R1)
	SUBS $4, R0
	BGE  gs2f_loop4

gs2f_done:
	RET

// func gatherStride2I8(n int, dst, src *int8)
// Computes dst[i] = src[2*i] for n (positive multiple of 16); caller guarantees len(src) >= 2*n.
TEXT ·gatherStride2I8(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	SUBS $32, R0
	BLT  gs2i_tail16

gs2i_loop32:
	VLD2.P 32(R2), [V0.B16, V1.B16]
	VLD2.P 32(R2), [V2.B16, V3.B16]
	VST1.P [V0.B16], 16(R1)
	VST1.P [V2.B16], 16(R1)
	SUBS $32, R0
	BGE  gs2i_loop32

gs2i_tail16:
	ADDS $16, R0
	BLT  gs2i_done

gs2i_loop16:
	VLD2.P 32(R2), [V0.B16, V1.B16]
	VST1.P [V0.B16], 16(R1)
	SUBS $16, R0
	BGE  gs2i_loop16

gs2i_done:
	RET

// func dwConvBHWC4Pixels16(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
// Computes 4 horizontally adjacent BHWC depthwise-conv output pixels (strideW=1)
// across c channels (positive multiple of 16), reusing each weight vector across
// all 4 pixels in 16 NEON accumulators (V16..V31).
TEXT ·dwConvBHWC4Pixels16(SB), NOSPLIT, $0-72
	MOVD c+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD inBase+16(FP), R2
	MOVD wBase+24(FP), R3
	MOVD bias+32(FP), R4
	MOVD kRows+40(FP), R5
	MOVD kCols+48(FP), R6
	MOVD inRowStride+56(FP), R7
	MOVD wRowStride+64(FP), R8
	LSL  $2, R7
	LSL  $2, R8
	LSL  $2, R0, R9 // c * 4 bytes between adjacent pixels/taps

	ADD  R9, R1, R20 // dst pixel 1
	ADD  R9, R20, R21 // dst pixel 2
	ADD  R9, R21, R22 // dst pixel 3

dw4p_loop:
	CBZ  R4, dw4p_zero
	VLD1.P 64(R4), [V16.S4, V17.S4, V18.S4, V19.S4]
	VORR V16.B16, V16.B16, V20.B16; VORR V17.B16, V17.B16, V21.B16
	VORR V18.B16, V18.B16, V22.B16; VORR V19.B16, V19.B16, V23.B16
	VORR V16.B16, V16.B16, V24.B16; VORR V17.B16, V17.B16, V25.B16
	VORR V18.B16, V18.B16, V26.B16; VORR V19.B16, V19.B16, V27.B16
	VORR V16.B16, V16.B16, V28.B16; VORR V17.B16, V17.B16, V29.B16
	VORR V18.B16, V18.B16, V30.B16; VORR V19.B16, V19.B16, V31.B16
	B    dw4p_taps

dw4p_zero:
	VEOR V16.B16, V16.B16, V16.B16; VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16; VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16; VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16; VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16; VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16; VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16; VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16; VEOR V31.B16, V31.B16, V31.B16

dw4p_taps:
	MOVD R2, R10
	MOVD R3, R11
	MOVD R5, R12
dw4p_ry:
	MOVD R10, R13
	MOVD R11, R14
	MOVD R6, R15
	ADD  R9, R13, R16
	ADD  R9, R16, R17
	ADD  R9, R17, R19
dw4p_rx:
	VLD1 (R14), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1 (R13), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMLA(0, 4, 16); FMLA(1, 5, 17); FMLA(2, 6, 18); FMLA(3, 7, 19)
	VLD1 (R16), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMLA(0, 4, 20); FMLA(1, 5, 21); FMLA(2, 6, 22); FMLA(3, 7, 23)
	VLD1 (R17), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMLA(0, 4, 24); FMLA(1, 5, 25); FMLA(2, 6, 26); FMLA(3, 7, 27)
	VLD1 (R19), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMLA(0, 4, 28); FMLA(1, 5, 29); FMLA(2, 6, 30); FMLA(3, 7, 31)
	ADD  R9, R13
	ADD  R9, R16
	ADD  R9, R17
	ADD  R9, R19
	ADD  R9, R14
	SUBS $1, R15
	BNE  dw4p_rx
	ADD  R7, R10
	ADD  R8, R11
	SUBS $1, R12
	BNE  dw4p_ry

	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R1)
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R20)
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R21)
	VST1.P [V28.S4, V29.S4, V30.S4, V31.S4], 64(R22)
	ADD  $64, R2
	ADD  $64, R3
	SUBS $16, R0
	BNE  dw4p_loop
	RET

// SIGMOID_V0 computes V7 = sigmoid(V0) using smConst<> loaded into V24..V31, V14, V15 and zero in V20.
// Clobbers V1..V6, V8. Preserves V0.
#define SIGMOID_V0 \
	FABS(0, 1); \
	FSUB(1, 20, 1); \
	FCMGT(1, 24, 8); \
	FMAX(24, 1, 1); \
	FMUL(25, 1, 2); \
	FRINTN(2, 2); \
	FMLS(26, 2, 1); \
	FMLS(27, 2, 1); \
	VORR V14.B16, V14.B16, V3.B16; \
	FMLA(1, 15, 3); \
	VORR V31.B16, V31.B16, V4.B16; \
	FMLA(1, 3, 4); \
	VORR V30.B16, V30.B16, V3.B16; \
	FMLA(1, 4, 3); \
	VORR V29.B16, V29.B16, V4.B16; \
	FMLA(1, 3, 4); \
	VORR V28.B16, V28.B16, V3.B16; \
	FMLA(1, 4, 3); \
	VORR V28.B16, V28.B16, V4.B16; \
	FMLA(1, 3, 4); \
	FCVTNS(2, 2); \
	VSHL $23, V2.S4, V2.S4; \
	VADD V2.S4, V4.S4, V4.S4; \
	VBIC(8, 4, 4); \
	FADD(28, 4, 5); \
	FDIV(5, 28, 5); \
	FMUL(4, 5, 6); \
	SIGN(0, 7); \
	VBSL V5.B16, V6.B16, V7.B16

#define LOAD_SMCONST \
	MOVD    $smConst<>(SB), R5; \
	VLD1R.P 4(R5), [V24.S4]; \
	VLD1R.P 4(R5), [V25.S4]; \
	VLD1R.P 4(R5), [V26.S4]; \
	VLD1R.P 4(R5), [V27.S4]; \
	VLD1R.P 4(R5), [V28.S4]; \
	VLD1R.P 4(R5), [V29.S4]; \
	VLD1R.P 4(R5), [V30.S4]; \
	VLD1R.P 4(R5), [V31.S4]; \
	VLD1R.P 4(R5), [V14.S4]; \
	VLD1R.P 4(R5), [V15.S4]; \
	VEOR    V20.B16, V20.B16, V20.B16

// func silu(n int, out, x *float32)
TEXT ·silu(SB), NOSPLIT, $0-24
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2
	LOAD_SMCONST

silu_loop:
	VLD1.P 16(R2), [V0.S4]
	SIGMOID_V0
	FMUL(0, 7, 7)
	VST1.P [V7.S4], 16(R1)
	SUBS $4, R0
	BNE  silu_loop
	RET

// func siluDiff(n int, out, x, grad *float32)
TEXT ·siluDiff(SB), NOSPLIT, $0-32
	MOVD n+0(FP), R0
	MOVD out+8(FP), R1
	MOVD x+16(FP), R2
	MOVD grad+24(FP), R3
	LOAD_SMCONST
	FSUB(24, 20, 21) // V21 = +87.0

siludiff_loop:
	VLD1.P 16(R2), [V0.S4]
	SIGMOID_V0
	FSUB(7, 28, 8)   // V8 = 1 - sigmoid(x)
	FMAX(24, 0, 1)
	FMIN(21, 1, 1)   // V1 = clamp(x, -87, 87)
	VORR V28.B16, V28.B16, V9.B16
	FMLA(1, 8, 9)    // V9 = 1 + clamp(x)*(1 - sigmoid(x))
	FMUL(7, 9, 7)    // V7 = sigmoid(x) * V9
	VLD1.P 16(R3), [V1.S4]
	FMUL(1, 7, 7)
	VST1.P [V7.S4], 16(R1)
	SUBS $4, R0
	BNE  siludiff_loop
	RET

// BINARY computes rows of n elements, of which each is OP of an element of a and one of b. V in the name is an operand with n elements for a row, and N
// one with a single number for it. After a row, R3 and R5 are added to the pointers to the operands. R8 is n for the rest of a row.
// OP works on more elements than there are for the last ones. The others are 0, and are not stored.
#define BINARYVV(OP) \
row: \
	MOVD R7, R8 \
	SUBS $16, R8 \
	BLT tail4 \
loop16: \
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4] \
	VLD1.P 64(R4), [V4.S4, V5.S4, V6.S4, V7.S4] \
	OP(4, 0, 0) \
	OP(5, 1, 1) \
	OP(6, 2, 2) \
	OP(7, 3, 3) \
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1) \
	SUBS $16, R8 \
	BGE loop16 \
tail4: \
	ADDS $12, R8 \
	BLT tail1 \
loop4: \
	VLD1.P 16(R2), [V0.S4] \
	VLD1.P 16(R4), [V4.S4] \
	OP(4, 0, 0) \
	VST1.P [V0.S4], 16(R1) \
	SUBS $4, R8 \
	BGE loop4 \
tail1: \
	ADDS $4, R8 \
	BEQ next \
loop1: \
	FMOVS.P 4(R2), F0 \
	FMOVS.P 4(R4), F4 \
	OP(4, 0, 0) \
	FMOVS.P F0, 4(R1) \
	SUBS $1, R8 \
	BGT loop1 \
next: \
	ADD R3, R2 \
	ADD R5, R4 \
	SUBS $1, R0 \
	BGT row \
	RET

#define BINARYVN(OP) \
row: \
	MOVD R7, R8 \
	FMOVS (R4), F16 \
	VDUP V16.S[0], V16.S4 \
	SUBS $16, R8 \
	BLT tail4 \
loop16: \
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4] \
	OP(16, 0, 0) \
	OP(16, 1, 1) \
	OP(16, 2, 2) \
	OP(16, 3, 3) \
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1) \
	SUBS $16, R8 \
	BGE loop16 \
tail4: \
	ADDS $12, R8 \
	BLT tail1 \
loop4: \
	VLD1.P 16(R2), [V0.S4] \
	OP(16, 0, 0) \
	VST1.P [V0.S4], 16(R1) \
	SUBS $4, R8 \
	BGE loop4 \
tail1: \
	ADDS $4, R8 \
	BEQ next \
loop1: \
	FMOVS.P 4(R2), F0 \
	OP(16, 0, 0) \
	FMOVS.P F0, 4(R1) \
	SUBS $1, R8 \
	BGT loop1 \
next: \
	ADD R3, R2 \
	ADD R5, R4 \
	SUBS $1, R0 \
	BGT row \
	RET

#define BINARYNV(OP) \
row: \
	MOVD R7, R8 \
	FMOVS (R2), F16 \
	VDUP V16.S[0], V16.S4 \
	SUBS $16, R8 \
	BLT tail4 \
loop16: \
	VLD1.P 64(R4), [V4.S4, V5.S4, V6.S4, V7.S4] \
	OP(4, 16, 0) \
	OP(5, 16, 1) \
	OP(6, 16, 2) \
	OP(7, 16, 3) \
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R1) \
	SUBS $16, R8 \
	BGE loop16 \
tail4: \
	ADDS $12, R8 \
	BLT tail1 \
loop4: \
	VLD1.P 16(R4), [V4.S4] \
	OP(4, 16, 0) \
	VST1.P [V0.S4], 16(R1) \
	SUBS $4, R8 \
	BGE loop4 \
tail1: \
	ADDS $4, R8 \
	BEQ next \
loop1: \
	FMOVS.P 4(R4), F4 \
	OP(4, 16, 0) \
	FMOVS.P F0, 4(R1) \
	SUBS $1, R8 \
	BGT loop1 \
next: \
	ADD R3, R2 \
	ADD R5, R4 \
	SUBS $1, R0 \
	BGT row \
	RET

// func addVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVV(FADD)

// func addVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVN(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVN(FADD)

// func mulVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVV(FMUL)

// func mulVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVN(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVN(FMUL)

// func subVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVV(FSUB)

// func subVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVN(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVN(FSUB)

// func subNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subNV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYNV(FSUB)

// func divVV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVV(FDIV)

// func divVN(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVN(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYVN(FDIV)

// func divNV(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divNV(SB), NOSPLIT, $0-56
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R7
	MOVD out+16(FP), R1
	MOVD a+24(FP), R2
	MOVD nextA+32(FP), R3
	MOVD b+40(FP), R4
	MOVD nextB+48(FP), R5
	BINARYNV(FDIV)
