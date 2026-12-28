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
// SIGN fills each element with its sign bit
#define SIGN(n, d) WORD $(0x4F210400 | (n)<<5 | (d))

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
// NORMAL computes V7 = Φ(V0) and V4 = exp(-V0²/2)
#define NORMAL \
	FABS(0, 1); \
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
	VORR   V16.B16, V16.B16, V5.B16; \
	FMLA(17, 1, 5); \
	FDIV(5, 16, 5); \
	VORR   V21.B16, V21.B16, V6.B16; \
	FMLA(5, 22, 6); \
	VORR   V20.B16, V20.B16, V7.B16; \
	FMLA(5, 6, 7); \
	VORR   V19.B16, V19.B16, V6.B16; \
	FMLA(5, 7, 6); \
	VORR   V18.B16, V18.B16, V7.B16; \
	FMLA(5, 6, 7); \
	FMUL(5, 7, 7); \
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
