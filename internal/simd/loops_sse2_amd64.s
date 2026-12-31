//go:build amd64 && !noasm

#include "textflag.h"

// Every constant is repeated 8 times. The first ones are for exp(x) = 2^n * exp(r).
//
// The ones of GELU are for Φ(-|x|) = exp(-x²/2)*(a1*t + a2*t² + ... + a5*t^5) with t = 1/(1+k*|x|), which has an error of less than 7.5e-8.
// This is formula 26.2.17 of Abramowitz and Stegun, like on ARM64.
DATA loopConst<>+0(SB)/8, $0x3f8000003f800000 // 1
DATA loopConst<>+8(SB)/8, $0x3f8000003f800000
DATA loopConst<>+16(SB)/8, $0x3f8000003f800000
DATA loopConst<>+24(SB)/8, $0x3f8000003f800000
DATA loopConst<>+32(SB)/8, $0x3f0000003f000000 // 1/2
DATA loopConst<>+40(SB)/8, $0x3f0000003f000000
DATA loopConst<>+48(SB)/8, $0x3f0000003f000000
DATA loopConst<>+56(SB)/8, $0x3f0000003f000000
DATA loopConst<>+64(SB)/8, $0xbf000000bf000000 // -1/2
DATA loopConst<>+72(SB)/8, $0xbf000000bf000000
DATA loopConst<>+80(SB)/8, $0xbf000000bf000000
DATA loopConst<>+88(SB)/8, $0xbf000000bf000000
DATA loopConst<>+96(SB)/8, $0x7fffffff7fffffff // all bits but the sign
DATA loopConst<>+104(SB)/8, $0x7fffffff7fffffff
DATA loopConst<>+112(SB)/8, $0x7fffffff7fffffff
DATA loopConst<>+120(SB)/8, $0x7fffffff7fffffff
DATA loopConst<>+128(SB)/8, $0x8000000080000000 // the sign
DATA loopConst<>+136(SB)/8, $0x8000000080000000
DATA loopConst<>+144(SB)/8, $0x8000000080000000
DATA loopConst<>+152(SB)/8, $0x8000000080000000
DATA loopConst<>+160(SB)/8, $0xc2ae0000c2ae0000 // -87.0, exp of less is almost a denormal number
DATA loopConst<>+168(SB)/8, $0xc2ae0000c2ae0000
DATA loopConst<>+176(SB)/8, $0xc2ae0000c2ae0000
DATA loopConst<>+184(SB)/8, $0xc2ae0000c2ae0000
DATA loopConst<>+192(SB)/8, $0x42ae000042ae0000 // 87.0
DATA loopConst<>+200(SB)/8, $0x42ae000042ae0000
DATA loopConst<>+208(SB)/8, $0x42ae000042ae0000
DATA loopConst<>+216(SB)/8, $0x42ae000042ae0000
DATA loopConst<>+224(SB)/8, $0x3fb8aa3b3fb8aa3b // 1/log(2) = 1.4426950408889634
DATA loopConst<>+232(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA loopConst<>+240(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA loopConst<>+248(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA loopConst<>+256(SB)/8, $0x3f3180003f318000 // 0.693359375, the first digits of log(2)
DATA loopConst<>+264(SB)/8, $0x3f3180003f318000
DATA loopConst<>+272(SB)/8, $0x3f3180003f318000
DATA loopConst<>+280(SB)/8, $0x3f3180003f318000
DATA loopConst<>+288(SB)/8, $0xb95e8083b95e8083 // -0.00021219444, the rest of log(2)
DATA loopConst<>+296(SB)/8, $0xb95e8083b95e8083
DATA loopConst<>+304(SB)/8, $0xb95e8083b95e8083
DATA loopConst<>+312(SB)/8, $0xb95e8083b95e8083
DATA loopConst<>+320(SB)/8, $0x3e2aaaab3e2aaaab // 1/3! = 0.166666667
DATA loopConst<>+328(SB)/8, $0x3e2aaaab3e2aaaab
DATA loopConst<>+336(SB)/8, $0x3e2aaaab3e2aaaab
DATA loopConst<>+344(SB)/8, $0x3e2aaaab3e2aaaab
DATA loopConst<>+352(SB)/8, $0x3d2aaaab3d2aaaab // 1/4! = 0.0416666667
DATA loopConst<>+360(SB)/8, $0x3d2aaaab3d2aaaab
DATA loopConst<>+368(SB)/8, $0x3d2aaaab3d2aaaab
DATA loopConst<>+376(SB)/8, $0x3d2aaaab3d2aaaab
DATA loopConst<>+384(SB)/8, $0x3c0888893c088889 // 1/5! = 0.00833333333
DATA loopConst<>+392(SB)/8, $0x3c0888893c088889
DATA loopConst<>+400(SB)/8, $0x3c0888893c088889
DATA loopConst<>+408(SB)/8, $0x3c0888893c088889
DATA loopConst<>+416(SB)/8, $0x3ab60b613ab60b61 // 1/6! = 0.00138888889
DATA loopConst<>+424(SB)/8, $0x3ab60b613ab60b61
DATA loopConst<>+432(SB)/8, $0x3ab60b613ab60b61
DATA loopConst<>+440(SB)/8, $0x3ab60b613ab60b61
DATA loopConst<>+448(SB)/8, $0x3e6d33893e6d3389 // k = 0.2316419
DATA loopConst<>+456(SB)/8, $0x3e6d33893e6d3389
DATA loopConst<>+464(SB)/8, $0x3e6d33893e6d3389
DATA loopConst<>+472(SB)/8, $0x3e6d33893e6d3389
DATA loopConst<>+480(SB)/8, $0x3e0279063e027906 // a1 = 0.127414796
DATA loopConst<>+488(SB)/8, $0x3e0279063e027906
DATA loopConst<>+496(SB)/8, $0x3e0279063e027906
DATA loopConst<>+504(SB)/8, $0x3e0279063e027906
DATA loopConst<>+512(SB)/8, $0xbe11a98ebe11a98e // a2 = -0.142248368
DATA loopConst<>+520(SB)/8, $0xbe11a98ebe11a98e
DATA loopConst<>+528(SB)/8, $0xbe11a98ebe11a98e
DATA loopConst<>+536(SB)/8, $0xbe11a98ebe11a98e
DATA loopConst<>+544(SB)/8, $0x3f35f0e33f35f0e3 // a3 = 0.7107068705
DATA loopConst<>+552(SB)/8, $0x3f35f0e33f35f0e3
DATA loopConst<>+560(SB)/8, $0x3f35f0e33f35f0e3
DATA loopConst<>+568(SB)/8, $0x3f35f0e33f35f0e3
DATA loopConst<>+576(SB)/8, $0xbf3a00e3bf3a00e3 // a4 = -0.7265760135
DATA loopConst<>+584(SB)/8, $0xbf3a00e3bf3a00e3
DATA loopConst<>+592(SB)/8, $0xbf3a00e3bf3a00e3
DATA loopConst<>+600(SB)/8, $0xbf3a00e3bf3a00e3
DATA loopConst<>+608(SB)/8, $0x3f07dc223f07dc22 // a5 = 0.5307027145
DATA loopConst<>+616(SB)/8, $0x3f07dc223f07dc22
DATA loopConst<>+624(SB)/8, $0x3f07dc223f07dc22
DATA loopConst<>+632(SB)/8, $0x3f07dc223f07dc22
DATA loopConst<>+640(SB)/8, $0x4180000041800000 // 16.0
DATA loopConst<>+648(SB)/8, $0x4180000041800000
DATA loopConst<>+656(SB)/8, $0x4180000041800000
DATA loopConst<>+664(SB)/8, $0x4180000041800000
DATA loopConst<>+672(SB)/8, $0xc1800000c1800000 // -16.0
DATA loopConst<>+680(SB)/8, $0xc1800000c1800000
DATA loopConst<>+688(SB)/8, $0xc1800000c1800000
DATA loopConst<>+696(SB)/8, $0xc1800000c1800000
DATA loopConst<>+704(SB)/8, $0x3ecc422a3ecc422a // 1/sqrt(2*pi) = 0.3989422804014327
DATA loopConst<>+712(SB)/8, $0x3ecc422a3ecc422a
DATA loopConst<>+720(SB)/8, $0x3ecc422a3ecc422a
DATA loopConst<>+728(SB)/8, $0x3ecc422a3ecc422a
DATA loopConst<>+736(SB)/8, $0xc2a00000c2a00000 // -80.0, the exp of less makes Φ(-|x|) a denormal number, and those are very slow
DATA loopConst<>+744(SB)/8, $0xc2a00000c2a00000
DATA loopConst<>+752(SB)/8, $0xc2a00000c2a00000
DATA loopConst<>+760(SB)/8, $0xc2a00000c2a00000
GLOBL loopConst<>(SB), RODATA|NOPTR, $768

// func geluSSE2(n int, out, x *float32)
TEXT ·geluSSE2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI

// Nearly every instruction needs the result of the one before. Two groups of 4 numbers give processors that don't look far ahead something
// to do while they wait.
loop8:
	CMPQ CX, $8
	JLT loop4
	// t = 1/(1+k*|x|). It is first, because a division takes long, and the exponential does not need it
	MOVUPS loopConst<>+96(SB), X15
	MOVUPS 0(SI), X1
	MOVUPS 16(SI), X7
	ANDPS X15, X1
	ANDPS X15, X7
	MOVUPS loopConst<>+448(SB), X15
	MULPS X15, X1
	MULPS X15, X7
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X1
	ADDPS X15, X7
	MOVAPS X15, X3
	MOVAPS X15, X9
	DIVPS X1, X3
	DIVPS X7, X9
	// r = -x²/2 - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	MOVUPS 0(SI), X2
	MOVUPS 16(SI), X8
	MULPS X2, X2
	MULPS X8, X8
	MOVUPS loopConst<>+64(SB), X15
	MULPS X15, X2
	MULPS X15, X8
	MOVUPS loopConst<>+736(SB), X15
	MOVAPS X2, X6
	MOVAPS X8, X12
	CMPPS X15, X6, $1
	CMPPS X15, X12, $1
	MOVAPS X15, X1
	MOVAPS X15, X7
	MAXPS X2, X1
	MAXPS X8, X7
	MOVAPS X1, X2
	MOVAPS X7, X8
	MOVUPS loopConst<>+224(SB), X15
	MOVAPS X2, X4
	MOVAPS X8, X10
	MULPS X15, X4
	MULPS X15, X10
	CVTPS2PL X4, X4
	CVTPS2PL X10, X10
	CVTPL2PS X4, X1
	CVTPL2PS X10, X7
	MOVUPS loopConst<>+256(SB), X14
	MOVAPS X14, X15
	MULPS X1, X14
	MULPS X7, X15
	SUBPS X14, X2
	SUBPS X15, X8
	MOVUPS loopConst<>+288(SB), X14
	MOVAPS X14, X15
	MULPS X1, X14
	MULPS X7, X15
	SUBPS X14, X2
	SUBPS X15, X8
	MOVUPS loopConst<>+416(SB), X15
	MOVAPS X15, X5
	MOVAPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+384(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+352(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+320(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+32(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X2, X5
	MULPS X8, X11
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	PSLLL $23, X4
	PSLLL $23, X10
	PADDL X4, X5
	PADDL X10, X11
	ANDNPS X5, X6
	ANDNPS X11, X12
	MOVUPS loopConst<>+608(SB), X15
	MOVAPS X15, X5
	MOVAPS X15, X11
	MULPS X3, X5
	MULPS X9, X11
	MOVUPS loopConst<>+576(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X3, X5
	MULPS X9, X11
	MOVUPS loopConst<>+544(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X3, X5
	MULPS X9, X11
	MOVUPS loopConst<>+512(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X3, X5
	MULPS X9, X11
	MOVUPS loopConst<>+480(SB), X15
	ADDPS X15, X5
	ADDPS X15, X11
	MULPS X3, X5
	MULPS X9, X11
	MULPS X6, X5
	MULPS X12, X11
	// Φ(x) is 1 minus that if x is positive
	MOVUPS loopConst<>+0(SB), X15
	MOVAPS X15, X4
	MOVAPS X15, X10
	SUBPS X5, X4
	SUBPS X11, X10
	MOVUPS 0(SI), X1
	MOVUPS 16(SI), X7
	MOVAPS X1, X2
	MOVAPS X7, X8
	PSRAL $31, X2
	PSRAL $31, X8
	ANDPS X2, X5
	ANDPS X8, X11
	ANDNPS X4, X2
	ANDNPS X10, X8
	ORPS X5, X2
	ORPS X11, X8
	MULPS X1, X2
	MULPS X7, X8
	MOVUPS X2, 0(DI)
	MOVUPS X8, 16(DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	MOVUPS (SI), X0
	MOVUPS loopConst<>+96(SB), X15
	MOVAPS X0, X1
	ANDPS X15, X1
	MOVAPS X0, X2
	MULPS X0, X2
	MOVUPS loopConst<>+64(SB), X15
	MULPS X15, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	MOVAPS X2, X6
	MOVUPS loopConst<>+736(SB), X15
	CMPPS X15, X6, $1
	MOVUPS loopConst<>+736(SB), X3
	MAXPS X2, X3
	MOVAPS X3, X2
	MOVUPS loopConst<>+224(SB), X15
	MOVAPS X2, X4
	MULPS X15, X4
	CVTPS2PL X4, X4
	CVTPL2PS X4, X3
	MOVUPS loopConst<>+256(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+288(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+416(SB), X5
	MULPS X2, X5
	MOVUPS loopConst<>+384(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+352(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+320(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+32(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	PSLLL $23, X4
	PADDL X4, X5
	ANDNPS X5, X6
	MOVAPS X6, X5
	// t = 1/(1+k*|x|)
	MOVUPS loopConst<>+448(SB), X15
	MULPS X15, X1
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X1
	MOVUPS loopConst<>+0(SB), X3
	DIVPS X1, X3
	MOVUPS loopConst<>+608(SB), X6
	MULPS X3, X6
	MOVUPS loopConst<>+576(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+544(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+512(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+480(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MULPS X5, X6
	MOVUPS loopConst<>+0(SB), X4
	SUBPS X6, X4
	MOVAPS X0, X7
	PSRAL $31, X7
	ANDPS X7, X6
	ANDNPS X4, X7
	ORPS X6, X7
	MULPS X0, X7
	MOVUPS X7, (DI)
	ADDQ $16, DI
	ADDQ $16, SI
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func geluDiffSSE2(n int, out, x, grad *float32)
TEXT ·geluDiffSSE2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI
	MOVQ grad+24(FP), DX

loop4:
	CMPQ CX, $4
	JLT done
	MOVUPS (SI), X0
	MOVUPS loopConst<>+96(SB), X15
	MOVAPS X0, X1
	ANDPS X15, X1
	MOVAPS X0, X2
	MULPS X0, X2
	MOVUPS loopConst<>+64(SB), X15
	MULPS X15, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	MOVAPS X2, X6
	MOVUPS loopConst<>+736(SB), X15
	CMPPS X15, X6, $1
	MOVUPS loopConst<>+736(SB), X3
	MAXPS X2, X3
	MOVAPS X3, X2
	MOVUPS loopConst<>+224(SB), X15
	MOVAPS X2, X4
	MULPS X15, X4
	CVTPS2PL X4, X4
	CVTPL2PS X4, X3
	MOVUPS loopConst<>+256(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+288(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+416(SB), X5
	MULPS X2, X5
	MOVUPS loopConst<>+384(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+352(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+320(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+32(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	PSLLL $23, X4
	PADDL X4, X5
	ANDNPS X5, X6
	MOVAPS X6, X5
	// t = 1/(1+k*|x|)
	MOVUPS loopConst<>+448(SB), X15
	MULPS X15, X1
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X1
	MOVUPS loopConst<>+0(SB), X3
	DIVPS X1, X3
	MOVUPS loopConst<>+608(SB), X6
	MULPS X3, X6
	MOVUPS loopConst<>+576(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+544(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+512(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MOVUPS loopConst<>+480(SB), X15
	ADDPS X15, X6
	MULPS X3, X6
	MULPS X5, X6
	MOVUPS loopConst<>+0(SB), X4
	SUBPS X6, X4
	MOVAPS X0, X7
	PSRAL $31, X7
	ANDPS X7, X6
	ANDNPS X4, X7
	ORPS X6, X7
	// x is limited to [-16, 16], as 0*Inf would be NaN
	MOVUPS loopConst<>+640(SB), X1
	MINPS X0, X1
	MOVUPS loopConst<>+672(SB), X2
	MAXPS X1, X2
	MOVUPS loopConst<>+704(SB), X15
	MULPS X15, X2
	MOVAPS X5, X15
	MULPS X2, X15
	ADDPS X15, X7
	MOVUPS (DX), X15
	MULPS X15, X7
	MOVUPS X7, (DI)
	ADDQ $16, DI
	ADDQ $16, SI
	ADDQ $16, DX
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func siluSSE2(n int, out, x *float32)
TEXT ·siluSSE2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI

loop4:
	CMPQ CX, $4
	JLT done
	MOVUPS (SI), X0
	MOVUPS loopConst<>+128(SB), X2
	ORPS X0, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	MOVAPS X2, X6
	MOVUPS loopConst<>+160(SB), X15
	CMPPS X15, X6, $1
	MOVUPS loopConst<>+160(SB), X3
	MAXPS X2, X3
	MOVAPS X3, X2
	MOVUPS loopConst<>+224(SB), X15
	MOVAPS X2, X4
	MULPS X15, X4
	CVTPS2PL X4, X4
	CVTPL2PS X4, X3
	MOVUPS loopConst<>+256(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+288(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+416(SB), X5
	MULPS X2, X5
	MOVUPS loopConst<>+384(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+352(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+320(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+32(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	PSLLL $23, X4
	PADDL X4, X5
	ANDNPS X5, X6
	MOVAPS X6, X5
	MOVUPS loopConst<>+0(SB), X15
	MOVAPS X5, X1
	ADDPS X15, X1
	DIVPS X1, X5
	MOVUPS loopConst<>+0(SB), X4
	SUBPS X5, X4
	MOVAPS X0, X7
	PSRAL $31, X7
	ANDPS X7, X5
	ANDNPS X4, X7
	ORPS X5, X7
	MULPS X0, X7
	MOVUPS X7, (DI)
	ADDQ $16, DI
	ADDQ $16, SI
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func siluDiffSSE2(n int, out, x, grad *float32)
TEXT ·siluDiffSSE2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI
	MOVQ grad+24(FP), DX

loop4:
	CMPQ CX, $4
	JLT done
	MOVUPS (SI), X0
	MOVUPS loopConst<>+128(SB), X2
	ORPS X0, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	MOVAPS X2, X6
	MOVUPS loopConst<>+160(SB), X15
	CMPPS X15, X6, $1
	MOVUPS loopConst<>+160(SB), X3
	MAXPS X2, X3
	MOVAPS X3, X2
	MOVUPS loopConst<>+224(SB), X15
	MOVAPS X2, X4
	MULPS X15, X4
	CVTPS2PL X4, X4
	CVTPL2PS X4, X3
	MOVUPS loopConst<>+256(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+288(SB), X15
	MULPS X3, X15
	SUBPS X15, X2
	MOVUPS loopConst<>+416(SB), X5
	MULPS X2, X5
	MOVUPS loopConst<>+384(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+352(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+320(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+32(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	MULPS X2, X5
	MOVUPS loopConst<>+0(SB), X15
	ADDPS X15, X5
	PSLLL $23, X4
	PADDL X4, X5
	ANDNPS X5, X6
	MOVAPS X6, X5
	MOVUPS loopConst<>+0(SB), X15
	MOVAPS X5, X1
	ADDPS X15, X1
	DIVPS X1, X5
	MOVUPS loopConst<>+0(SB), X4
	SUBPS X5, X4
	MOVAPS X0, X7
	PSRAL $31, X7
	ANDPS X7, X5
	ANDNPS X4, X7
	ORPS X5, X7
	// sigmoid(x) * (1 + x*(1-sigmoid(x))), where x is limited to [-87, 87]
	MOVUPS loopConst<>+192(SB), X1
	MINPS X0, X1
	MOVUPS loopConst<>+160(SB), X2
	MAXPS X1, X2
	MOVUPS loopConst<>+0(SB), X3
	MOVAPS X3, X4
	SUBPS X7, X4
	MOVAPS X4, X15
	MULPS X2, X15
	ADDPS X15, X3
	MULPS X3, X7
	MOVUPS (DX), X15
	MULPS X15, X7
	MOVUPS X7, (DI)
	ADDQ $16, DI
	ADDQ $16, SI
	ADDQ $16, DX
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func reluSSE2(n int, out, x *float32)
//
// MAXPS returns its second operand if one of them is NaN, so NaNs are kept.
TEXT ·reluSSE2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI

loop16:
	CMPQ CX, $16
	JLT loop4
	XORPS X0, X0
	XORPS X1, X1
	XORPS X2, X2
	XORPS X3, X3
	MOVUPS 0(SI), X15
	MAXPS X15, X0
	MOVUPS 16(SI), X15
	MAXPS X15, X1
	MOVUPS 32(SI), X15
	MAXPS X15, X2
	MOVUPS 48(SI), X15
	MAXPS X15, X3
	MOVUPS X0, 0(DI)
	MOVUPS X1, 16(DI)
	MOVUPS X2, 32(DI)
	MOVUPS X3, 48(DI)
	ADDQ $64, DI
	ADDQ $64, SI
	SUBQ $16, CX
	JMP loop16

loop4:
	CMPQ CX, $4
	JLT done
	XORPS X0, X0
	MOVUPS 0(SI), X15
	MAXPS X15, X0
	MOVUPS X0, 0(DI)
	ADDQ $16, DI
	ADDQ $16, SI
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func addReluSSE2(n int, out, a, b *float32)
TEXT ·addReluSSE2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ a+16(FP), SI
	MOVQ b+24(FP), DX

loop16:
	CMPQ CX, $16
	JLT loop4
	MOVUPS 0(SI), X0
	MOVUPS 0(DX), X15
	ADDPS X15, X0
	XORPS X8, X8
	MAXPS X0, X8
	MOVUPS 16(SI), X1
	MOVUPS 16(DX), X15
	ADDPS X15, X1
	XORPS X9, X9
	MAXPS X1, X9
	MOVUPS 32(SI), X2
	MOVUPS 32(DX), X15
	ADDPS X15, X2
	XORPS X10, X10
	MAXPS X2, X10
	MOVUPS 48(SI), X3
	MOVUPS 48(DX), X15
	ADDPS X15, X3
	XORPS X11, X11
	MAXPS X3, X11
	MOVUPS X8, 0(DI)
	MOVUPS X9, 16(DI)
	MOVUPS X10, 32(DI)
	MOVUPS X11, 48(DI)
	ADDQ $64, DI
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $16, CX
	JMP loop16

loop4:
	CMPQ CX, $4
	JLT done
	MOVUPS 0(SI), X0
	MOVUPS 0(DX), X15
	ADDPS X15, X0
	XORPS X8, X8
	MAXPS X0, X8
	MOVUPS X8, 0(DI)
	ADDQ $16, DI
	ADDQ $16, SI
	ADDQ $16, DX
	SUBQ $4, CX
	JMP loop4

done:
	RET

// func correlateSSE2(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)
//
// Blocks of elements of the output are computed at once. The products of the weights with an even and an odd index have sums of
// their own, because an addition has to wait for the one before it in the same sum.
TEXT ·correlateSSE2(SB), NOSPLIT, $0-60
	MOVQ n+0(FP), R8
	MOVQ out+8(FP), DI
	MOVQ in+16(FP), SI
	MOVQ stride+24(FP), R9
	SHLQ $2, R9

blocks16:
	CMPQ R8, $16
	JLT blocks8
	MOVSS init+56(FP), X0
	SHUFPS $0, X0, X0
	MOVAPS X0, X1
	MOVAPS X0, X2
	MOVAPS X0, X3
	XORPS X4, X4
	XORPS X5, X5
	XORPS X6, X6
	XORPS X7, X7
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row16:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd16
pair16:
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVSS 4(DX), X9
	SHUFPS $0, X9, X9
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 4(BX), X15
	MULPS X9, X15
	ADDPS X15, X4
	MOVUPS 16(BX), X15
	MULPS X8, X15
	ADDPS X15, X1
	MOVUPS 20(BX), X15
	MULPS X9, X15
	ADDPS X15, X5
	MOVUPS 32(BX), X15
	MULPS X8, X15
	ADDPS X15, X2
	MOVUPS 36(BX), X15
	MULPS X9, X15
	ADDPS X15, X6
	MOVUPS 48(BX), X15
	MULPS X8, X15
	ADDPS X15, X3
	MOVUPS 52(BX), X15
	MULPS X9, X15
	ADDPS X15, X7
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair16
odd16:
	ADDQ $2, CX
	JEQ next16
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 16(BX), X15
	MULPS X8, X15
	ADDPS X15, X1
	MOVUPS 32(BX), X15
	MULPS X8, X15
	ADDPS X15, X2
	MOVUPS 48(BX), X15
	MULPS X8, X15
	ADDPS X15, X3
	ADDQ $4, DX
next16:
	ADDQ R9, R10
	DECQ R12
	JNE row16
	ADDPS X4, X0
	MOVUPS X0, 0(DI)
	ADDPS X5, X1
	MOVUPS X1, 16(DI)
	ADDPS X6, X2
	MOVUPS X2, 32(DI)
	ADDPS X7, X3
	MOVUPS X3, 48(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $16, R8
	JMP blocks16

blocks8:
	CMPQ R8, $8
	JLT blocks4
	MOVSS init+56(FP), X0
	SHUFPS $0, X0, X0
	MOVAPS X0, X1
	XORPS X2, X2
	XORPS X3, X3
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row8:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd8
pair8:
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVSS 4(DX), X9
	SHUFPS $0, X9, X9
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 4(BX), X15
	MULPS X9, X15
	ADDPS X15, X2
	MOVUPS 16(BX), X15
	MULPS X8, X15
	ADDPS X15, X1
	MOVUPS 20(BX), X15
	MULPS X9, X15
	ADDPS X15, X3
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair8
odd8:
	ADDQ $2, CX
	JEQ next8
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 16(BX), X15
	MULPS X8, X15
	ADDPS X15, X1
	ADDQ $4, DX
next8:
	ADDQ R9, R10
	DECQ R12
	JNE row8
	ADDPS X2, X0
	MOVUPS X0, 0(DI)
	ADDPS X3, X1
	MOVUPS X1, 16(DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, R8
	JMP blocks8

blocks4:
	CMPQ R8, $4
	JLT last4
	MOVSS init+56(FP), X0
	SHUFPS $0, X0, X0
	XORPS X1, X1
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row4:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd4
pair4:
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVSS 4(DX), X9
	SHUFPS $0, X9, X9
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 4(BX), X15
	MULPS X9, X15
	ADDPS X15, X1
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair4
odd4:
	ADDQ $2, CX
	JEQ next4
	MOVSS (DX), X8
	SHUFPS $0, X8, X8
	MOVUPS 0(BX), X15
	MULPS X8, X15
	ADDPS X15, X0
	ADDQ $4, DX
next4:
	ADDQ R9, R10
	DECQ R12
	JNE row4
	ADDPS X1, X0
	MOVUPS X0, 0(DI)
	ADDQ $16, SI
	ADDQ $16, DI
	SUBQ $4, R8
	JMP blocks4

last4:
	TESTQ R8, R8
	JEQ done
	// Go back, such that the last block ends with the last element. Some elements are computed twice.
	LEAQ -16(SI)(R8*4), SI
	LEAQ -16(DI)(R8*4), DI
	MOVQ $4, R8
	JMP blocks4

done:
	RET

// func dots8SSE2(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)
TEXT ·dots8SSE2(SB), NOSPLIT, $0-56
	MOVQ h+0(FP), R8
	MOVQ a+16(FP), SI
	MOVQ strideA+24(FP), R9
	MOVQ b+32(FP), DX
	MOVQ strideB+40(FP), R10
	SHLQ $2, R9
	SHLQ $2, R10
	XORPS X0, X0
	XORPS X1, X1
	XORPS X2, X2
	XORPS X3, X3
	XORPS X4, X4
	XORPS X5, X5
	XORPS X6, X6
	XORPS X7, X7
row:
	MOVQ SI, AX
	MOVQ DX, BX
	MOVQ n+8(FP), CX
loop:
	MOVUPS (BX), X8
	MOVUPS 0(AX), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 4(AX), X15
	MULPS X8, X15
	ADDPS X15, X1
	MOVUPS 8(AX), X15
	MULPS X8, X15
	ADDPS X15, X2
	MOVUPS 12(AX), X15
	MULPS X8, X15
	ADDPS X15, X3
	MOVUPS 16(AX), X15
	MULPS X8, X15
	ADDPS X15, X4
	MOVUPS 20(AX), X15
	MULPS X8, X15
	ADDPS X15, X5
	MOVUPS 24(AX), X15
	MULPS X8, X15
	ADDPS X15, X6
	MOVUPS 28(AX), X15
	MULPS X8, X15
	ADDPS X15, X7
	ADDQ $16, AX
	ADDQ $16, BX
	SUBQ $4, CX
	JNE loop
	ADDQ R9, SI
	ADDQ R10, DX
	DECQ R8
	JNE row
	MOVQ sums+48(FP), DI
	MOVAPS X0, X8
	UNPCKLPS X1, X0
	UNPCKHPS X1, X8
	ADDPS X8, X0
	MOVAPS X2, X8
	UNPCKLPS X3, X2
	UNPCKHPS X3, X8
	ADDPS X8, X2
	MOVAPS X0, X8
	MOVLHPS X2, X0
	MOVHLPS X8, X2
	ADDPS X2, X0
	MOVUPS X0, 0(DI)
	MOVAPS X4, X8
	UNPCKLPS X5, X4
	UNPCKHPS X5, X8
	ADDPS X8, X4
	MOVAPS X6, X8
	UNPCKLPS X7, X6
	UNPCKHPS X7, X8
	ADDPS X8, X6
	MOVAPS X4, X8
	MOVLHPS X6, X4
	MOVHLPS X8, X6
	ADDPS X6, X4
	MOVUPS X4, 16(DI)
	RET

// func dwConvBHWCPixelSSE2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
TEXT ·dwConvBHWCPixelSSE2(SB), NOSPLIT, $0-72
	MOVQ c+0(FP), R11
	MOVQ dst+8(FP), DI
	MOVQ inBase+16(FP), SI
	MOVQ wBase+24(FP), DX
	MOVQ bias+32(FP), R8
	LEAQ (R11*4), AX

channels16:
	CMPQ R11, $16
	JLT channels4
	XORPS X0, X0
	XORPS X1, X1
	XORPS X2, X2
	XORPS X3, X3
	TESTQ R8, R8
	JEQ start16
	MOVUPS 0(R8), X0
	MOVUPS 16(R8), X1
	MOVUPS 32(R8), X2
	MOVUPS 48(R8), X3
	ADDQ $64, R8
start16:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row16:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap16:
	MOVUPS 0(BX), X8
	MOVUPS 0(R10), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 16(BX), X9
	MOVUPS 16(R10), X15
	MULPS X9, X15
	ADDPS X15, X1
	MOVUPS 32(BX), X10
	MOVUPS 32(R10), X15
	MULPS X10, X15
	ADDPS X15, X2
	MOVUPS 48(BX), X11
	MOVUPS 48(R10), X15
	MULPS X11, X15
	ADDPS X15, X3
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap16
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row16
	MOVUPS X0, 0(DI)
	MOVUPS X1, 16(DI)
	MOVUPS X2, 32(DI)
	MOVUPS X3, 48(DI)
	ADDQ $64, DI
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $16, R11
	JMP channels16

channels4:
	CMPQ R11, $4
	JLT channels1
	XORPS X0, X0
	TESTQ R8, R8
	JEQ start4
	MOVUPS 0(R8), X0
	ADDQ $16, R8
start4:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row4:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap4:
	MOVUPS 0(BX), X8
	MOVUPS 0(R10), X15
	MULPS X8, X15
	ADDPS X15, X0
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap4
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row4
	MOVUPS X0, 0(DI)
	ADDQ $16, DI
	ADDQ $16, SI
	ADDQ $16, DX
	SUBQ $4, R11
	JMP channels4

channels1:
	CMPQ R11, $1
	JLT done
	XORPS X0, X0
	TESTQ R8, R8
	JEQ start1
	MOVSS (R8), X0
	ADDQ $4, R8
start1:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row1:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap1:
	MOVSS (BX), X8
	MULSS (R10), X8
	ADDSS X8, X0
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap1
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row1
	MOVSS X0, (DI)
	ADDQ $4, DI
	ADDQ $4, SI
	ADDQ $4, DX
	SUBQ $1, R11
	JMP channels1

done:
	RET

// func dwConvBHWC4Pixels16SSE2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
//
// It computes 8 channels of the 4 pixels at once. X0-X7 hold the pixels, and X8-X9 the weights, which are the same for all of them.
TEXT ·dwConvBHWC4Pixels16SSE2(SB), NOSPLIT, $0-72
	MOVQ dst+8(FP), DI
	MOVQ inBase+16(FP), SI
	MOVQ wBase+24(FP), DX
	MOVQ bias+32(FP), R8
	MOVQ c+0(FP), AX
	SHLQ $2, AX
	LEAQ (AX)(AX*2), R11

channels:
	XORPS X0, X0
	XORPS X1, X1
	XORPS X2, X2
	XORPS X3, X3
	XORPS X4, X4
	XORPS X5, X5
	XORPS X6, X6
	XORPS X7, X7
	TESTQ R8, R8
	JEQ start
	MOVUPS 0(R8), X0
	MOVUPS 16(R8), X1
	MOVAPS X0, X2
	MOVAPS X1, X3
	MOVAPS X0, X4
	MOVAPS X1, X5
	MOVAPS X0, X6
	MOVAPS X1, X7
	ADDQ $32, R8
start:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap:
	MOVUPS (BX), X8
	MOVUPS 16(BX), X9
	MOVUPS (R10), X15
	MULPS X8, X15
	ADDPS X15, X0
	MOVUPS 16(R10), X15
	MULPS X9, X15
	ADDPS X15, X1
	MOVUPS (R10)(AX*1), X15
	MULPS X8, X15
	ADDPS X15, X2
	MOVUPS 16(R10)(AX*1), X15
	MULPS X9, X15
	ADDPS X15, X3
	MOVUPS (R10)(AX*2), X15
	MULPS X8, X15
	ADDPS X15, X4
	MOVUPS 16(R10)(AX*2), X15
	MULPS X9, X15
	ADDPS X15, X5
	MOVUPS (R10)(R11*1), X15
	MULPS X8, X15
	ADDPS X15, X6
	MOVUPS 16(R10)(R11*1), X15
	MULPS X9, X15
	ADDPS X15, X7
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row
	MOVUPS X0, (DI)
	MOVUPS X1, 16(DI)
	MOVUPS X2, (DI)(AX*1)
	MOVUPS X3, 16(DI)(AX*1)
	MOVUPS X4, (DI)(AX*2)
	MOVUPS X5, 16(DI)(AX*2)
	MOVUPS X6, (DI)(R11*1)
	MOVUPS X7, 16(DI)(R11*1)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, c+0(FP)
	JNE channels
	RET

// BINARYSSE2 computes rows of n elements, of which each is OP of an element of a and one of b. V in the name is an operand with n elements for a row, and N
// one with a single number for it. After a row, R8 and R9 are added to the pointers to the operands. BX is n for the rest of a row.
// OP works on more elements than there are for the last ones. The others are 0, and are not stored.
#define BINARYSSE2VV(OP) \
row: \
	MOVQ CX, BX \
	SUBQ $16, BX \
	JLT tail4 \
loop16: \
	MOVUPS 0(SI), X0 \
	MOVUPS 0(DX), X4 \
	OP X4, X0 \
	MOVUPS 16(SI), X1 \
	MOVUPS 16(DX), X5 \
	OP X5, X1 \
	MOVUPS 32(SI), X2 \
	MOVUPS 32(DX), X6 \
	OP X6, X2 \
	MOVUPS 48(SI), X3 \
	MOVUPS 48(DX), X7 \
	OP X7, X3 \
	MOVUPS X0, 0(DI) \
	MOVUPS X1, 16(DI) \
	MOVUPS X2, 32(DI) \
	MOVUPS X3, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, DX \
	ADDQ $64, DI \
	SUBQ $16, BX \
	JGE loop16 \
tail4: \
	ADDQ $12, BX \
	JLT tail1 \
loop4: \
	MOVUPS 0(SI), X0 \
	MOVUPS 0(DX), X4 \
	OP X4, X0 \
	MOVUPS X0, 0(DI) \
	ADDQ $16, SI \
	ADDQ $16, DX \
	ADDQ $16, DI \
	SUBQ $4, BX \
	JGE loop4 \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	MOVSS 0(SI), X0 \
	MOVSS 0(DX), X4 \
	OP X4, X0 \
	MOVSS X0, 0(DI) \
	ADDQ $4, SI \
	ADDQ $4, DX \
	ADDQ $4, DI \
	SUBQ $1, BX \
	JGT loop1 \
next: \
	ADDQ R8, SI \
	ADDQ R9, DX \
	SUBQ $1, AX \
	JGT row \
	RET

#define BINARYSSE2VN(OP) \
row: \
	MOVQ CX, BX \
	MOVSS 0(DX), X8 \
	SHUFPS $0, X8, X8 \
	SUBQ $16, BX \
	JLT tail4 \
loop16: \
	MOVUPS 0(SI), X0 \
	OP X8, X0 \
	MOVUPS 16(SI), X1 \
	OP X8, X1 \
	MOVUPS 32(SI), X2 \
	OP X8, X2 \
	MOVUPS 48(SI), X3 \
	OP X8, X3 \
	MOVUPS X0, 0(DI) \
	MOVUPS X1, 16(DI) \
	MOVUPS X2, 32(DI) \
	MOVUPS X3, 48(DI) \
	ADDQ $64, SI \
	ADDQ $64, DI \
	SUBQ $16, BX \
	JGE loop16 \
tail4: \
	ADDQ $12, BX \
	JLT tail1 \
loop4: \
	MOVUPS 0(SI), X0 \
	OP X8, X0 \
	MOVUPS X0, 0(DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
	SUBQ $4, BX \
	JGE loop4 \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	MOVSS 0(SI), X0 \
	OP X8, X0 \
	MOVSS X0, 0(DI) \
	ADDQ $4, SI \
	ADDQ $4, DI \
	SUBQ $1, BX \
	JGT loop1 \
next: \
	ADDQ R8, SI \
	ADDQ R9, DX \
	SUBQ $1, AX \
	JGT row \
	RET

#define BINARYSSE2NV(OP) \
row: \
	MOVQ CX, BX \
	MOVSS 0(SI), X8 \
	SHUFPS $0, X8, X8 \
	SUBQ $16, BX \
	JLT tail4 \
loop16: \
	MOVAPS X8, X0 \
	MOVUPS 0(DX), X4 \
	OP X4, X0 \
	MOVAPS X8, X1 \
	MOVUPS 16(DX), X5 \
	OP X5, X1 \
	MOVAPS X8, X2 \
	MOVUPS 32(DX), X6 \
	OP X6, X2 \
	MOVAPS X8, X3 \
	MOVUPS 48(DX), X7 \
	OP X7, X3 \
	MOVUPS X0, 0(DI) \
	MOVUPS X1, 16(DI) \
	MOVUPS X2, 32(DI) \
	MOVUPS X3, 48(DI) \
	ADDQ $64, DX \
	ADDQ $64, DI \
	SUBQ $16, BX \
	JGE loop16 \
tail4: \
	ADDQ $12, BX \
	JLT tail1 \
loop4: \
	MOVAPS X8, X0 \
	MOVUPS 0(DX), X4 \
	OP X4, X0 \
	MOVUPS X0, 0(DI) \
	ADDQ $16, DX \
	ADDQ $16, DI \
	SUBQ $4, BX \
	JGE loop4 \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	MOVAPS X8, X0 \
	MOVSS 0(DX), X4 \
	OP X4, X0 \
	MOVSS X0, 0(DI) \
	ADDQ $4, DX \
	ADDQ $4, DI \
	SUBQ $1, BX \
	JGT loop1 \
next: \
	ADDQ R8, SI \
	ADDQ R9, DX \
	SUBQ $1, AX \
	JGT row \
	RET

// func addVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VV(ADDPS)

// func addVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVNSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VN(ADDPS)

// func mulVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VV(MULPS)

// func mulVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVNSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VN(MULPS)

// func subVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VV(SUBPS)

// func subVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVNSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VN(SUBPS)

// func subNVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subNVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2NV(SUBPS)

// func divVVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VV(DIVPS)

// func divVNSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVNSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2VN(DIVPS)

// func divNVSSE2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divNVSSE2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYSSE2NV(DIVPS)
