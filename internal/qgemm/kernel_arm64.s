//go:build arm64 && !noasm

#include "textflag.h"

// SDOT Vd.4S, Vn.16B, Vm.4B[i] (ARMv8.2-A FEAT_DotProd)
#define SDOT(i, m, n, d) WORD $(0x4F80E000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))
// SCVTF Vd.4S, Vn.4S (signed int32 -> float32)
#define SCVTF(n, d) WORD $(0x4E21D800 | (n)<<5 | (d))
// FADD Vd.4S, Vn.4S, Vm.4S
#define FADD(m, n, d) WORD $(0x4E20D400 | (m)<<16 | (n)<<5 | (d))
// FMUL Vd.4S, Vn.4S, Vm.4S
#define FMUL(m, n, d) WORD $(0x6E20DC00 | (m)<<16 | (n)<<5 | (d))
// FMUL Vd.4S, Vn.4S, Vm.S[i]
#define FMUL_S(i, m, n, d) WORD $(0x4F809000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))
// FMLA Vd.4S, Vn.4S, Vm.S[i]
#define FMLA_S(i, m, n, d) WORD $(0x4F801000 | ((i)&1)<<21 | ((i)>>1)<<11 | (m)<<16 | (n)<<5 | (d))
// FMAX Vd.4S, Vn.4S, Vm.4S
#define FMAX(m, n, d) WORD $(0x4E20F400 | (m)<<16 | (n)<<5 | (d))
// FMAXP Vd.4S, Vn.4S, Vm.4S
#define FMAXP(m, n, d) WORD $(0x6E20F400 | (m)<<16 | (n)<<5 | (d))
// FABS Vd.4S, Vn.4S
#define FABS(n, d) WORD $(0x4EA0F800 | (n)<<5 | (d))
// FCVTNS Vd.4S, Vn.4S (float32 -> round-to-nearest int32)
#define FCVTNS(n, d) WORD $(0x4E21A800 | (n)<<5 | (d))
// SQXTN / SQXTN2 (saturating signed narrow)
#define SQXTN_4H(n, d)  WORD $(0x0E614800 | (n)<<5 | (d))
#define SQXTN2_8H(n, d) WORD $(0x4E614800 | (n)<<5 | (d))
#define SQXTN_8B(n, d)  WORD $(0x0E214800 | (n)<<5 | (d))
#define SQXTN2_16B(n, d) WORD $(0x4E214800 | (n)<<5 | (d))

#define ZERO_ACC \
	VEOR V8.B16, V8.B16, V8.B16;   VEOR V9.B16, V9.B16, V9.B16;   VEOR V10.B16, V10.B16, V10.B16; \
	VEOR V11.B16, V11.B16, V11.B16; VEOR V12.B16, V12.B16, V12.B16; VEOR V13.B16, V13.B16, V13.B16; \
	VEOR V14.B16, V14.B16, V14.B16; VEOR V15.B16, V15.B16, V15.B16; VEOR V16.B16, V16.B16, V16.B16; \
	VEOR V17.B16, V17.B16, V17.B16; VEOR V18.B16, V18.B16, V18.B16; VEOR V19.B16, V19.B16, V19.B16; \
	VEOR V20.B16, V20.B16, V20.B16; VEOR V21.B16, V21.B16, V21.B16; VEOR V22.B16, V22.B16, V22.B16; \
	VEOR V23.B16, V23.B16, V23.B16; VEOR V24.B16, V24.B16, V24.B16; VEOR V25.B16, V25.B16, V25.B16; \
	VEOR V26.B16, V26.B16, V26.B16; VEOR V27.B16, V27.B16, V27.B16; VEOR V28.B16, V28.B16, V28.B16; \
	VEOR V29.B16, V29.B16, V29.B16; VEOR V30.B16, V30.B16, V30.B16; VEOR V31.B16, V31.B16, V31.B16

#define SDOT_STEP \
	VLD1.P 48(R2), [V0.B16, V1.B16, V2.B16]; \
	VLD1.P 32(R1), [V3.B16, V4.B16]; \
	SDOT(0, 3, 0, 8);  SDOT(0, 3, 1, 9);  SDOT(0, 3, 2, 10); \
	SDOT(1, 3, 0, 11); SDOT(1, 3, 1, 12); SDOT(1, 3, 2, 13); \
	SDOT(2, 3, 0, 14); SDOT(2, 3, 1, 15); SDOT(2, 3, 2, 16); \
	SDOT(3, 3, 0, 17); SDOT(3, 3, 1, 18); SDOT(3, 3, 2, 19); \
	SDOT(0, 4, 0, 20); SDOT(0, 4, 1, 21); SDOT(0, 4, 2, 22); \
	SDOT(1, 4, 0, 23); SDOT(1, 4, 1, 24); SDOT(1, 4, 2, 25); \
	SDOT(2, 4, 0, 26); SDOT(2, 4, 1, 27); SDOT(2, 4, 2, 28); \
	SDOT(3, 4, 0, 29); SDOT(3, 4, 1, 30); SDOT(3, 4, 2, 31)

// func kernelI8(k4 int, a, b *int8, c *int32, ldc int)
// Accumulates an 8x12 int32 tile: c += a * b over k4 groups of 4 int8 elements.
TEXT ·kernelI8(SB), NOSPLIT, $0-40
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	LSL  $2, R4
	ZERO_ACC

loop_i8:
	SDOT_STEP
	SUBS $1, R0
	BNE  loop_i8

	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V8.S4, V0.S4, V0.S4;  VADD V9.S4, V1.S4, V1.S4;  VADD V10.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V11.S4, V0.S4, V0.S4; VADD V12.S4, V1.S4, V1.S4; VADD V13.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V14.S4, V0.S4, V0.S4; VADD V15.S4, V1.S4, V1.S4; VADD V16.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V17.S4, V0.S4, V0.S4; VADD V18.S4, V1.S4, V1.S4; VADD V19.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V20.S4, V0.S4, V0.S4; VADD V21.S4, V1.S4, V1.S4; VADD V22.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V23.S4, V0.S4, V0.S4; VADD V24.S4, V1.S4, V1.S4; VADD V25.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V26.S4, V0.S4, V0.S4; VADD V27.S4, V1.S4, V1.S4; VADD V28.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	ADD  R4, R3
	VLD1 (R3), [V0.S4, V1.S4, V2.S4]
	VADD V29.S4, V0.S4, V0.S4; VADD V30.S4, V1.S4, V1.S4; VADD V31.S4, V2.S4, V2.S4
	VST1 [V0.S4, V1.S4, V2.S4], (R3)
	RET

// Store one dequantized row: V[r0..r2] = float32(V[r0..r2])*V[sreg][si] + bsrc
// If R7 != 0, apply ReLU via FMAX with V7 (zeros).
#define DEQUANT_ROW(r0, r1, r2, sreg, si, bsrc, lbl_store) \
	SCVTF(r0, r0); SCVTF(r1, r1); SCVTF(r2, r2); \
	VDUP bsrc, V0.S4; \
	VORR V0.B16, V0.B16, V1.B16; \
	VORR V0.B16, V0.B16, V2.B16; \
	FMLA_S(si, sreg, r0, 0); \
	FMLA_S(si, sreg, r1, 1); \
	FMLA_S(si, sreg, r2, 2); \
	CBZ  R7, lbl_store; \
	FMAX(7, 0, 0); FMAX(7, 1, 1); FMAX(7, 2, 2); \
lbl_store: ; \
	VST1 [V0.S4, V1.S4, V2.S4], (R3)

// func kernelI8Dequant(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int)
// Computes an 8x12 tile over full k4 and writes fused float32(acc)*rowScale[r] + rowBias[r]
// (with optional ReLU) directly to c. rowScale and rowBias must have >= 8 elements.
TEXT ·kernelI8Dequant(SB), NOSPLIT, $0-64
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	MOVD rowScale+40(FP), R5
	MOVD rowBias+48(FP), R6
	MOVD relu+56(FP), R7
	LSL  $2, R4
	ZERO_ACC

loop_dq:
	SDOT_STEP
	SUBS $1, R0
	BNE  loop_dq

	// Load 8 row scales into V3, V4 and 8 row biases into V5, V6; zeros in V7.
	VLD1 (R5), [V3.S4, V4.S4]
	VLD1 (R6), [V5.S4, V6.S4]
	VEOR V7.B16, V7.B16, V7.B16

	DEQUANT_ROW(8,  9,  10, 3, 0, V5.S[0], dq_s0); ADD R4, R3
	DEQUANT_ROW(11, 12, 13, 3, 1, V5.S[1], dq_s1); ADD R4, R3
	DEQUANT_ROW(14, 15, 16, 3, 2, V5.S[2], dq_s2); ADD R4, R3
	DEQUANT_ROW(17, 18, 19, 3, 3, V5.S[3], dq_s3); ADD R4, R3
	DEQUANT_ROW(20, 21, 22, 4, 0, V6.S[0], dq_s4); ADD R4, R3
	DEQUANT_ROW(23, 24, 25, 4, 1, V6.S[1], dq_s5); ADD R4, R3
	DEQUANT_ROW(26, 27, 28, 4, 2, V6.S[2], dq_s6); ADD R4, R3
	DEQUANT_ROW(29, 30, 31, 4, 3, V6.S[3], dq_s7)
	RET

// Dequantize one accumulator row in-place into (r0v, r1v, r2v).
#define DEQUANT_INPLACE(r0, r1, r2, r0v, r1v, r2v, sreg, si, bsrc, lbl) \
	SCVTF(r0, r0); SCVTF(r1, r1); SCVTF(r2, r2); \
	VDUP bsrc, V0.S4; \
	VORR V0.B16, V0.B16, V1.B16; \
	VORR V0.B16, V0.B16, V2.B16; \
	FMLA_S(si, sreg, r0, 0); \
	FMLA_S(si, sreg, r1, 1); \
	FMLA_S(si, sreg, r2, 2); \
	CBZ  R7, lbl; \
	FMAX(7, 0, 0); FMAX(7, 1, 1); FMAX(7, 2, 2); \
lbl: ; \
	VORR V0.B16, V0.B16, r0v.B16; \
	VORR V1.B16, V1.B16, r1v.B16; \
	VORR V2.B16, V2.B16, r2v.B16

// Transpose 8 rows x 4 cols (top 4 in a..d, bottom 4 in e..h) into 4 rows x 8 cols
// and store directly to c (stride R4 bytes, R9 = R4 - 16).
#define TRANS_STORE_4X8(a, b, c, d, e, f, g, h) \
	VZIP1 b.S4, a.S4, V0.S4; \
	VZIP2 b.S4, a.S4, V1.S4; \
	VZIP1 d.S4, c.S4, V2.S4; \
	VZIP2 d.S4, c.S4, V3.S4; \
	VZIP1 V2.D2, V0.D2, a.D2; \
	VZIP2 V2.D2, V0.D2, b.D2; \
	VZIP1 V3.D2, V1.D2, c.D2; \
	VZIP2 V3.D2, V1.D2, d.D2; \
	VZIP1 f.S4, e.S4, V0.S4; \
	VZIP2 f.S4, e.S4, V1.S4; \
	VZIP1 h.S4, g.S4, V2.S4; \
	VZIP2 h.S4, g.S4, V3.S4; \
	VZIP1 V2.D2, V0.D2, V4.D2; \
	VZIP2 V2.D2, V0.D2, V5.D2; \
	VZIP1 V3.D2, V1.D2, V6.D2; \
	VZIP2 V3.D2, V1.D2, V7.D2; \
	VST1.P [a.S4], 16(R3); VST1 [V4.S4], (R3); ADD R9, R3; \
	VST1.P [b.S4], 16(R3); VST1 [V5.S4], (R3); ADD R9, R3; \
	VST1.P [c.S4], 16(R3); VST1 [V6.S4], (R3); ADD R9, R3; \
	VST1.P [d.S4], 16(R3); VST1 [V7.S4], (R3); ADD R9, R3

// func kernelI8DequantTransOut(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int)
// Computes an 8x12 tile over full k4 and writes transposed 12x8 float32 directly
// to c (row stride ldc >= 8): c[j*ldc + i] = dequant(acc[i, j]).
TEXT ·kernelI8DequantTransOut(SB), NOSPLIT, $0-64
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	MOVD rowScale+40(FP), R5
	MOVD rowBias+48(FP), R6
	MOVD relu+56(FP), R7
	LSL  $2, R4
	SUB  $16, R4, R9
	ZERO_ACC

loop_dqt:
	SDOT_STEP
	SUBS $1, R0
	BNE  loop_dqt

	VLD1 (R5), [V3.S4, V4.S4]
	VLD1 (R6), [V5.S4, V6.S4]
	VEOR V7.B16, V7.B16, V7.B16

	DEQUANT_INPLACE(8,  9,  10, V8,  V9,  V10, 3, 0, V5.S[0], dqt_s0)
	DEQUANT_INPLACE(11, 12, 13, V11, V12, V13, 3, 1, V5.S[1], dqt_s1)
	DEQUANT_INPLACE(14, 15, 16, V14, V15, V16, 3, 2, V5.S[2], dqt_s2)
	DEQUANT_INPLACE(17, 18, 19, V17, V18, V19, 3, 3, V5.S[3], dqt_s3)
	DEQUANT_INPLACE(20, 21, 22, V20, V21, V22, 4, 0, V6.S[0], dqt_s4)
	DEQUANT_INPLACE(23, 24, 25, V23, V24, V25, 4, 1, V6.S[1], dqt_s5)
	DEQUANT_INPLACE(26, 27, 28, V26, V27, V28, 4, 2, V6.S[2], dqt_s6)
	DEQUANT_INPLACE(29, 30, 31, V29, V30, V31, 4, 3, V6.S[3], dqt_s7)

	TRANS_STORE_4X8(V8,  V11, V14, V17, V20, V23, V26, V29)
	TRANS_STORE_4X8(V9,  V12, V15, V18, V21, V24, V27, V30)
	TRANS_STORE_4X8(V10, V13, V16, V19, V22, V25, V28, V31)
	RET

// Dequantize one accumulator row in-place with per-column scales in V0..V2,
// row scale in V[sreg][si], row bias in bsrc, and optional ReLU (R7 != 0).
#define DEQUANT_INPLACE_PERCOL(r0, r1, r2, sreg, si, bsrc, lbl) \
	SCVTF(r0, r0); SCVTF(r1, r1); SCVTF(r2, r2); \
	FMUL(0, r0, r0); FMUL(1, r1, r1); FMUL(2, r2, r2); \
	FMUL_S(si, sreg, r0, r0); \
	FMUL_S(si, sreg, r1, r1); \
	FMUL_S(si, sreg, r2, r2); \
	VDUP bsrc, V7.S4; \
	FADD(7, r0, r0); FADD(7, r1, r1); FADD(7, r2, r2); \
	CBZ  R7, lbl; \
	VEOR V7.B16, V7.B16, V7.B16; \
	FMAX(7, r0, r0); FMAX(7, r1, r1); FMAX(7, r2, r2); \
lbl:

// func kernelI8DequantTransOutPerCol(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, colScale *float32, relu int)
// Computes an 8x12 tile over full k4 and writes transposed 12x8 float32 directly
// to c (row stride ldc >= 8): c[j*ldc + i] = float32(acc[i, j])*colScale[j]*rowScale[i] + rowBias[i] (+ ReLU).
TEXT ·kernelI8DequantTransOutPerCol(SB), NOSPLIT, $0-72
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	MOVD rowScale+40(FP), R5
	MOVD rowBias+48(FP), R6
	MOVD colScale+56(FP), R8
	MOVD relu+64(FP), R7
	LSL  $2, R4
	SUB  $16, R4, R9
	ZERO_ACC
	CMP  $0, R0
	BLE  dqtpc_dequant

loop_dqtpc:
	SDOT_STEP
	SUBS $1, R0
	BNE  loop_dqtpc

dqtpc_dequant:
	VLD1 (R8), [V0.S4, V1.S4, V2.S4]
	VLD1 (R5), [V3.S4, V4.S4]
	VLD1 (R6), [V5.S4, V6.S4]

	DEQUANT_INPLACE_PERCOL(8,  9,  10, 3, 0, V5.S[0], dqtpc_s0)
	DEQUANT_INPLACE_PERCOL(11, 12, 13, 3, 1, V5.S[1], dqtpc_s1)
	DEQUANT_INPLACE_PERCOL(14, 15, 16, 3, 2, V5.S[2], dqtpc_s2)
	DEQUANT_INPLACE_PERCOL(17, 18, 19, 3, 3, V5.S[3], dqtpc_s3)
	DEQUANT_INPLACE_PERCOL(20, 21, 22, 4, 0, V6.S[0], dqtpc_s4)
	DEQUANT_INPLACE_PERCOL(23, 24, 25, 4, 1, V6.S[1], dqtpc_s5)
	DEQUANT_INPLACE_PERCOL(26, 27, 28, 4, 2, V6.S[2], dqtpc_s6)
	DEQUANT_INPLACE_PERCOL(29, 30, 31, 4, 3, V6.S[3], dqtpc_s7)

	TRANS_STORE_4X8(V8,  V11, V14, V17, V20, V23, V26, V29)
	TRANS_STORE_4X8(V9,  V12, V15, V18, V21, V24, V27, V30)
	TRANS_STORE_4X8(V10, V13, V16, V19, V22, V25, V28, V31)
	RET

// Store one dequantized row with fused residual add + ReLU:
//   c[r] = max(float32(acc[r])*scale[r] + bias[r] + res[r], 0)
#define DEQUANT_ADD_RELU_ROW(r0, r1, r2, sreg, si, bsrc) \
	SCVTF(r0, r0); SCVTF(r1, r1); SCVTF(r2, r2); \
	VDUP bsrc, V0.S4; \
	VORR V0.B16, V0.B16, V1.B16; \
	VORR V0.B16, V0.B16, V2.B16; \
	FMLA_S(si, sreg, r0, 0); \
	FMLA_S(si, sreg, r1, 1); \
	FMLA_S(si, sreg, r2, 2); \
	VLD1 (R7), [V8.S4, V9.S4, V10.S4]; \
	FADD(8, 0, 0); FADD(9, 1, 1); FADD(10, 2, 2); \
	FMAX(7, 0, 0); FMAX(7, 1, 1); FMAX(7, 2, 2); \
	VST1 [V0.S4, V1.S4, V2.S4], (R3)

// func kernelI8DequantAddReLU(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, res *float32, ldres int)
TEXT ·kernelI8DequantAddReLU(SB), NOSPLIT, $0-72
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD ldc+32(FP), R4
	MOVD rowScale+40(FP), R5
	MOVD rowBias+48(FP), R6
	MOVD res+56(FP), R7
	MOVD ldres+64(FP), R8
	LSL  $2, R4
	LSL  $2, R8
	ZERO_ACC

loop_dqar:
	SDOT_STEP
	SUBS $1, R0
	BNE  loop_dqar

	VLD1 (R5), [V3.S4, V4.S4]
	VLD1 (R6), [V5.S4, V6.S4]
	VEOR V7.B16, V7.B16, V7.B16

	// V8..V10 hold row 0's accumulators and are consumed before VLD1 (R7) on row 0,
	// leaving V8..V10 free as residual scratch registers for all 8 rows.
	DEQUANT_ADD_RELU_ROW(8,  9,  10, 3, 0, V5.S[0]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(11, 12, 13, 3, 1, V5.S[1]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(14, 15, 16, 3, 2, V5.S[2]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(17, 18, 19, 3, 3, V5.S[3]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(20, 21, 22, 4, 0, V6.S[0]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(23, 24, 25, 4, 1, V6.S[1]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(26, 27, 28, 4, 2, V6.S[2]); ADD R4, R3; ADD R8, R7
	DEQUANT_ADD_RELU_ROW(29, 30, 31, 4, 3, V6.S[3])
	RET

// func maxAbsF32(n int, src *float32) float32
TEXT ·maxAbsF32(SB), NOSPLIT, $0-20
	MOVD n+0(FP), R0
	MOVD src+8(FP), R1
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SUBS $16, R0
	BLT  ma_tail4

ma_loop16:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	FABS(0, 0); FMAX(0, 16, 16)
	FABS(1, 1); FMAX(1, 17, 17)
	FABS(2, 2); FMAX(2, 18, 18)
	FABS(3, 3); FMAX(3, 19, 19)
	SUBS $16, R0
	BGE  ma_loop16

ma_tail4:
	ADDS $12, R0
	BLT  ma_reduce

ma_loop4:
	VLD1.P 16(R1), [V0.S4]
	FABS(0, 0)
	FMAX(0, 16, 16)
	SUBS $4, R0
	BGE  ma_loop4

ma_reduce:
	FMAX(17, 16, 16)
	FMAX(19, 18, 18)
	FMAX(18, 16, 16)
	FMAXP(16, 16, 16)
	FMAXP(16, 16, 16)
	ADDS $4, R0
	BEQ  ma_done

ma_loop1:
	VLD1R.P 4(R1), [V0.S4]
	FABS(0, 0)
	FMAX(0, 16, 16)
	SUBS $1, R0
	BNE  ma_loop1

ma_done:
	FMOVS F16, ret+16(FP)
	RET

// func quantizeSym(n int, dst *int8, src *float32, invScale float32)
// Caller guarantees n is a positive multiple of 16.
TEXT ·quantizeSym(SB), NOSPLIT, $0-28
	MOVD  n+0(FP), R0
	MOVD  dst+8(FP), R1
	MOVD  src+16(FP), R2
	FMOVS invScale+24(FP), F16
	VDUP  V16.S[0], V16.S4

qs_loop16:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	FMUL(16, 0, 0)
	FMUL(16, 1, 1)
	FMUL(16, 2, 2)
	FMUL(16, 3, 3)
	FCVTNS(0, 0)
	FCVTNS(1, 1)
	FCVTNS(2, 2)
	FCVTNS(3, 3)
	SQXTN_4H(0, 4)
	SQXTN2_8H(1, 4)
	SQXTN_4H(2, 5)
	SQXTN2_8H(3, 5)
	SQXTN_8B(4, 6)
	SQXTN2_16B(5, 6)
	VST1.P [V6.B16], 16(R1)
	SUBS $16, R0
	BNE  qs_loop16
	RET

// func packB12(k4 int, dst, src *int8, ldb int)
// Packs k4 groups of 4 consecutive rows x 12 columns from row-major src
// (stride ldb, caller guarantees >= 16 readable bytes per row from src)
// into dst in SDOT panel order (48 bytes per k-group: 12 cols x 4 k-bytes).
TEXT ·packB12(SB), NOSPLIT, $0-32
	MOVD k4+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	MOVD ldb+24(FP), R3
	CMP  $0, R0
	BLE  pb12_done
	LSL  $2, R3, R7 // 4 * ldb

pb12_loop:
	ADD  R3, R2, R4
	ADD  R3, R4, R5
	ADD  R3, R5, R6
	VLD1 (R2), [V0.B16]
	VLD1 (R4), [V1.B16]
	VLD1 (R5), [V2.B16]
	VLD1 (R6), [V3.B16]
	ADD  R7, R2

	VZIP1 V1.B16, V0.B16, V4.B16
	VZIP2 V1.B16, V0.B16, V5.B16
	VZIP1 V3.B16, V2.B16, V6.B16
	VZIP2 V3.B16, V2.B16, V7.B16

	VZIP1 V6.H8, V4.H8, V0.H8
	VZIP2 V6.H8, V4.H8, V1.H8
	VZIP1 V7.H8, V5.H8, V2.H8

	VST1.P [V0.B16, V1.B16, V2.B16], 48(R1)
	SUBS $1, R0
	BNE  pb12_loop

pb12_done:
	RET

#define PACK_BT_QUAD(baseReg) \
	ADD  R3, baseReg, R4; \
	ADD  R3, R4, R5; \
	ADD  R3, R5, R6; \
	VLD1 (baseReg), [V0.B16]; \
	VLD1 (R4), [V1.B16]; \
	VLD1 (R5), [V2.B16]; \
	VLD1 (R6), [V3.B16]; \
	ADD  $16, baseReg; \
	VZIP1 V1.S4, V0.S4, V4.S4; \
	VZIP2 V1.S4, V0.S4, V5.S4; \
	VZIP1 V3.S4, V2.S4, V6.S4; \
	VZIP2 V3.S4, V2.S4, V7.S4; \
	VZIP1 V6.D2, V4.D2, V0.D2; \
	VZIP2 V6.D2, V4.D2, V1.D2; \
	VZIP1 V7.D2, V5.D2, V2.D2; \
	VZIP2 V7.D2, V5.D2, V3.D2; \
	VST1.P [V0.B16], 16(R1); \
	VST1.P [V1.B16], 16(R13); \
	VST1.P [V2.B16], 16(R14); \
	VST1.P [V3.B16], 16(R15)

// func packBTrans12(k16 int, dst, src *int8, ldb int)
// Packs k16 blocks of 16 k-bytes (= 4 k-groups) from 12 consecutive rows of
// row-major src (stride ldb) into dst in SDOT panel order (48 bytes per k-group).
TEXT ·packBTrans12(SB), NOSPLIT, $0-32
	MOVD k16+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD src+16(FP), R2
	MOVD ldb+24(FP), R3
	CMP  $0, R0
	BLE  pbt12_done
	LSL  $2, R3, R7 // 4 * ldb
	ADD  R7, R2, R10
	ADD  R7, R10, R11
	ADD  $48, R1, R13
	ADD  $96, R1, R14
	ADD  $144, R1, R15

pbt12_loop:
	PACK_BT_QUAD(R2)
	PACK_BT_QUAD(R10)
	PACK_BT_QUAD(R11)
	ADD  $144, R1
	ADD  $144, R13
	ADD  $144, R14
	ADD  $144, R15
	SUBS $1, R0
	BNE  pbt12_loop

pbt12_done:
	RET

// func kernelI8Gemv(k4 int, a, b *int8, c, rowScale, rowBias, colScale *float32, relu int)
// Computes an 8x1 matrix-vector product over k4 groups of 4 int8 elements and
// writes float32(acc[r])*(*colScale)*rowScale[r] + rowBias[r] (+ ReLU) to c[0..7].
TEXT ·kernelI8Gemv(SB), NOSPLIT, $0-64
	MOVD k4+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD c+24(FP), R3
	MOVD rowScale+32(FP), R4
	MOVD rowBias+40(FP), R5
	MOVD colScale+48(FP), R6
	MOVD relu+56(FP), R7

	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16

	CMP  $4, R0
	BLT  gemv_rem_check

	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

gemv_loop4:
	VLD1.P 16(R2), [V0.B16]
	VLD1.P 32(R1), [V3.B16, V4.B16]
	SDOT(0, 0, 3, 8)
	SDOT(0, 0, 4, 9)
	VLD1.P 32(R1), [V5.B16, V6.B16]
	SDOT(1, 0, 5, 10)
	SDOT(1, 0, 6, 11)
	VLD1.P 32(R1), [V3.B16, V4.B16]
	SDOT(2, 0, 3, 12)
	SDOT(2, 0, 4, 13)
	VLD1.P 32(R1), [V5.B16, V6.B16]
	SDOT(3, 0, 5, 14)
	SDOT(3, 0, 6, 15)
	SUB  $4, R0
	CMP  $4, R0
	BGE  gemv_loop4

	VADD V10.S4, V8.S4, V8.S4
	VADD V11.S4, V9.S4, V9.S4
	VADD V12.S4, V8.S4, V8.S4
	VADD V13.S4, V9.S4, V9.S4
	VADD V14.S4, V8.S4, V8.S4
	VADD V15.S4, V9.S4, V9.S4

gemv_rem_check:
	CBZ  R0, gemv_dequant

gemv_loop1:
	MOVW.P 4(R2), R10
	VMOV   R10, V0.S[0]
	VLD1.P 32(R1), [V3.B16, V4.B16]
	SDOT(0, 0, 3, 8)
	SDOT(0, 0, 4, 9)
	SUBS $1, R0
	BNE  gemv_loop1

gemv_dequant:
	SCVTF(8, 8)
	SCVTF(9, 9)
	FMOVS (R6), F5
	FMUL_S(0, 5, 8, 8)
	FMUL_S(0, 5, 9, 9)
	VLD1 (R4), [V1.S4, V2.S4]
	VLD1 (R5), [V3.S4, V4.S4]
	FMUL(1, 8, 8)
	FMUL(2, 9, 9)
	FADD(3, 8, 8)
	FADD(4, 9, 9)
	CBZ  R7, gemv_store
	VEOR V7.B16, V7.B16, V7.B16
	FMAX(7, 8, 8)
	FMAX(7, 9, 9)

gemv_store:
	VST1 [V8.S4, V9.S4], (R3)
	RET
