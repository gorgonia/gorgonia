//go:build arm64 && !noasm

#include "textflag.h"

// ARMv8.2-A FEAT_FP16 encodings (verified with clang -march=armv8.2-a+fp16):
// FMLA Vd.8H, Vn.8H, Vm.H[i]  (0 <= i <= 7, 0 <= m <= 15)
#define FMLA_H(i, m, n, d) WORD $(0x4F001000 | (((i)&3)<<20) | (((i)>>2)<<11) | ((m)<<16) | ((n)<<5) | (d))
// FCVTN / FCVTN2 (float32x4 -> float16x4 / upper float16x8)
#define FCVTN_4H(n, d)  WORD $(0x0E216800 | ((n)<<5) | (d))
#define FCVTN2_8H(n, d) WORD $(0x4E216800 | ((n)<<5) | (d))
// FCVTL / FCVTL2 (float16x4 / upper float16x8 -> float32x4)
#define FCVTL_4S(n, d)  WORD $(0x0E217800 | ((n)<<5) | (d))
#define FCVTL2_4S(n, d) WORD $(0x4E217800 | ((n)<<5) | (d))
// FADD / FMUL Vd.4S, Vn.4S, Vm.4S
#define FADD_4S(m, n, d) WORD $(0x4E20D400 | ((m)<<16) | ((n)<<5) | (d))
#define FMUL_4S(m, n, d) WORD $(0x6E20DC00 | ((m)<<16) | ((n)<<5) | (d))

#define F16_STEP(bLo, bHi, aReg) \
	FMLA_H(0, aReg, bLo, 16); FMLA_H(0, aReg, bHi, 17); \
	FMLA_H(1, aReg, bLo, 18); FMLA_H(1, aReg, bHi, 19); \
	FMLA_H(2, aReg, bLo, 20); FMLA_H(2, aReg, bHi, 21); \
	FMLA_H(3, aReg, bLo, 22); FMLA_H(3, aReg, bHi, 23); \
	FMLA_H(4, aReg, bLo, 24); FMLA_H(4, aReg, bHi, 25); \
	FMLA_H(5, aReg, bLo, 26); FMLA_H(5, aReg, bHi, 27); \
	FMLA_H(6, aReg, bLo, 28); FMLA_H(6, aReg, bHi, 29); \
	FMLA_H(7, aReg, bLo, 30); FMLA_H(7, aReg, bHi, 31)

#define STORE_F16_ROW(lo, hi) \
	FCVTL_4S(lo, 0);  FCVTL2_4S(lo, 1); \
	FCVTL_4S(hi, 2);  FCVTL2_4S(hi, 3); \
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R3)

#define ACCUM_F16_ROW(lo, hi) \
	FCVTL_4S(lo, 0);  FCVTL2_4S(lo, 1); \
	FCVTL_4S(hi, 2);  FCVTL2_4S(hi, 3); \
	VLD1 (R3), [V4.S4, V5.S4, V6.S4, V7.S4]; \
	FADD_4S(0, 4, 4); FADD_4S(1, 5, 5); \
	FADD_4S(2, 6, 6); FADD_4S(3, 7, 7); \
	VST1 [V4.S4, V5.S4, V6.S4, V7.S4], (R3)

// func kernelF16(k int, a, b *uint16, c *float32, ldc, accum int)
// Computes an 8x16 FP16 GEMM tile over k steps, widens to float32, and either
// stores (accum == 0) or adds into (accum != 0) c (row stride ldc >= 16).
//   a: [k, 8] float16 (16 bytes per k-step)
//   b: [k, 16] float16 (32 bytes per k-step)
TEXT ·kernelF16(SB), NOSPLIT, $0-48
	MOVD k+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	MOVD accum+40(FP), R5
	LSL  $2, R4

	VEOR V16.B16, V16.B16, V16.B16; VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16; VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16; VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16; VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16; VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16; VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16; VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16; VEOR V31.B16, V31.B16, V31.B16

	CMP  $0, R0
	BLE  kf16_write
	SUBS $2, R0
	BLT  kf16_tail1

kf16_loop2:
	VLD1.P 32(R2), [V0.H8, V1.H8]
	VLD1.P 16(R1), [V2.H8]
	VLD1.P 32(R2), [V3.H8, V4.H8]
	VLD1.P 16(R1), [V5.H8]
	F16_STEP(0, 1, 2)
	F16_STEP(3, 4, 5)
	SUBS $2, R0
	BGE  kf16_loop2

kf16_tail1:
	ADDS $2, R0
	BEQ  kf16_write

kf16_loop1:
	VLD1.P 32(R2), [V0.H8, V1.H8]
	VLD1.P 16(R1), [V2.H8]
	F16_STEP(0, 1, 2)
	SUBS $1, R0
	BNE  kf16_loop1

kf16_write:
	CBNZ R5, kf16_accum
	STORE_F16_ROW(16, 17); ADD R4, R3
	STORE_F16_ROW(18, 19); ADD R4, R3
	STORE_F16_ROW(20, 21); ADD R4, R3
	STORE_F16_ROW(22, 23); ADD R4, R3
	STORE_F16_ROW(24, 25); ADD R4, R3
	STORE_F16_ROW(26, 27); ADD R4, R3
	STORE_F16_ROW(28, 29); ADD R4, R3
	STORE_F16_ROW(30, 31)
	RET

kf16_accum:
	ACCUM_F16_ROW(16, 17); ADD R4, R3
	ACCUM_F16_ROW(18, 19); ADD R4, R3
	ACCUM_F16_ROW(20, 21); ADD R4, R3
	ACCUM_F16_ROW(22, 23); ADD R4, R3
	ACCUM_F16_ROW(24, 25); ADD R4, R3
	ACCUM_F16_ROW(26, 27); ADD R4, R3
	ACCUM_F16_ROW(28, 29); ADD R4, R3
	ACCUM_F16_ROW(30, 31)
	RET

// func packAF16_8(k4 int, dst *uint16, src *float32, lda int)
// Converts and transposes 8 rows x (k4*4) cols of float32 (row stride lda)
// into [k4*4, 8] float16 packed panel order.
TEXT ·packAF16_8(SB), NOSPLIT, $0-32
	MOVD k4+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	MOVD lda+24(FP), R3
	CMP  $0, R0
	BLE  paf_done
	LSL  $2, R3 // row stride in bytes
	ADD  R3, R2, R4
	ADD  R3, R4, R5
	ADD  R3, R5, R6
	ADD  R3, R6, R7
	ADD  R3, R7, R9
	ADD  R3, R9, R10
	ADD  R3, R10, R11

paf_loop:
	// Top 4 rows x 4 cols -> transpose 4x4 -> FCVTN_4H into V16..V19 low halves
	VLD1.P 16(R2), [V0.S4]
	VLD1.P 16(R4), [V1.S4]
	VLD1.P 16(R5), [V2.S4]
	VLD1.P 16(R6), [V3.S4]
	VZIP1 V1.S4, V0.S4, V4.S4
	VZIP2 V1.S4, V0.S4, V5.S4
	VZIP1 V3.S4, V2.S4, V6.S4
	VZIP2 V3.S4, V2.S4, V7.S4
	VZIP1 V6.D2, V4.D2, V0.D2
	VZIP2 V6.D2, V4.D2, V1.D2
	VZIP1 V7.D2, V5.D2, V2.D2
	VZIP2 V7.D2, V5.D2, V3.D2
	FCVTN_4H(0, 16)
	FCVTN_4H(1, 17)
	FCVTN_4H(2, 18)
	FCVTN_4H(3, 19)

	// Bottom 4 rows x 4 cols -> transpose 4x4 -> FCVTN2_8H into V16..V19 upper halves
	VLD1.P 16(R7), [V0.S4]
	VLD1.P 16(R9), [V1.S4]
	VLD1.P 16(R10), [V2.S4]
	VLD1.P 16(R11), [V3.S4]
	VZIP1 V1.S4, V0.S4, V4.S4
	VZIP2 V1.S4, V0.S4, V5.S4
	VZIP1 V3.S4, V2.S4, V6.S4
	VZIP2 V3.S4, V2.S4, V7.S4
	VZIP1 V6.D2, V4.D2, V0.D2
	VZIP2 V6.D2, V4.D2, V1.D2
	VZIP1 V7.D2, V5.D2, V2.D2
	VZIP2 V7.D2, V5.D2, V3.D2
	FCVTN2_8H(0, 16)
	FCVTN2_8H(1, 17)
	FCVTN2_8H(2, 18)
	FCVTN2_8H(3, 19)

	VST1.P [V16.H8, V17.H8, V18.H8, V19.H8], 64(R1)
	SUBS $1, R0
	BNE  paf_loop

paf_done:
	RET

// func packFP16B_16(k int, dst *uint16, src *float32, ldb int)
// Converts k rows x 16 cols of float32 (row stride ldb) into contiguous [k, 16] float16.
TEXT ·packFP16B_16(SB), NOSPLIT, $0-32
	MOVD k+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	MOVD ldb+24(FP), R3
	CMP  $0, R0
	BLE  pbf_done
	LSL  $2, R3 // row stride in bytes

pbf_loop:
	VLD1 (R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	ADD  R3, R2
	FCVTN_4H(0, 4)
	FCVTN2_8H(1, 4)
	FCVTN_4H(2, 5)
	FCVTN2_8H(3, 5)
	VST1.P [V4.H8, V5.H8], 32(R1)
	SUBS $1, R0
	BNE  pbf_loop

pbf_done:
	RET

// func packFP16BScaled_16(k int, dst *uint16, src *float32, ldb int, scale float32)
// Scales k rows x 16 cols of float32 by scale and converts to contiguous [k, 16] float16.
TEXT ·packFP16BScaled_16(SB), NOSPLIT, $0-36
	MOVD  k+0(FP), R0
	MOVD  dst+8(FP), R1
	MOVD  src+16(FP), R2
	MOVD  ldb+24(FP), R3
	FMOVS scale+32(FP), F6
	CMP   $0, R0
	BLE   pbfs_done
	VDUP  V6.S[0], V6.S4
	LSL   $2, R3

pbfs_loop:
	VLD1 (R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	ADD  R3, R2
	FMUL_4S(6, 0, 0)
	FMUL_4S(6, 1, 1)
	FMUL_4S(6, 2, 2)
	FMUL_4S(6, 3, 3)
	FCVTN_4H(0, 4)
	FCVTN2_8H(1, 4)
	FCVTN_4H(2, 5)
	FCVTN2_8H(3, 5)
	VST1.P [V4.H8, V5.H8], 32(R1)
	SUBS $1, R0
	BNE  pbfs_loop

pbfs_done:
	RET
