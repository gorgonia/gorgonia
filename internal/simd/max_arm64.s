//go:build !noasm

#include "textflag.h"

// The assembler of older versions of Go doesn't know these instructions. The result is NaN if an element is.
#define FMAX(m, n, d) WORD $(0x4E20F400 | (m)<<16 | (n)<<5 | (d))
#define FMAXV(n, d) WORD $(0x6E30F800 | (n)<<5 | (d))

// func maxRows(rows, n int, out, x *float32)
TEXT ·maxRows(SB), NOSPLIT, $0-32
	MOVD rows+0(FP), R0
	MOVD n+8(FP), R1
	MOVD out+16(FP), R2
	MOVD x+24(FP), R3

row:
	ADD R1<<2, R3, R4 // the end
	CMP $32, R1
	BLT short
	VLD1.P 64(R3), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R3), [V4.S4, V5.S4, V6.S4, V7.S4]
	SUB $128, R4, R5

loop32:
	CMP R5, R3
	BHI combine
	VLD1.P 64(R3), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1.P 64(R3), [V20.S4, V21.S4, V22.S4, V23.S4]
	FMAX(16, 0, 0)
	FMAX(17, 1, 1)
	FMAX(18, 2, 2)
	FMAX(19, 3, 3)
	FMAX(20, 4, 4)
	FMAX(21, 5, 5)
	FMAX(22, 6, 6)
	FMAX(23, 7, 7)
	B loop32

combine:
	FMAX(1, 0, 0)
	FMAX(3, 2, 2)
	FMAX(5, 4, 4)
	FMAX(7, 6, 6)
	FMAX(2, 0, 0)
	FMAX(6, 4, 4)
	FMAX(4, 0, 0)
	B vectors

short:
	VLD1.P 16(R3), [V0.S4]

vectors:
	SUB $16, R4, R5

loop4:
	CMP R5, R3
	BHS last
	VLD1.P 16(R3), [V16.S4]
	FMAX(16, 0, 0)
	B loop4

last:
	// this can start before the end of the previous vector, as it makes no difference if elements are read twice
	VLD1 (R5), [V16.S4]
	FMAX(16, 0, 0)
	FMAXV(0, 0)
	FMOVS.P F0, 4(R2)
	MOVD R4, R3
	SUBS $1, R0
	BNE row
	RET
