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

// func geluAVX2(n int, out, x *float32)
TEXT ·geluAVX2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI

loop8:
	CMPQ CX, $8
	JLT loop4
	VMOVUPS (SI), Y0
	VANDPS loopConst<>+96(SB), Y0, Y1
	VMULPS Y0, Y0, Y2
	VMULPS loopConst<>+64(SB), Y2, Y2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+736(SB), Y2, Y6
	VMOVUPS loopConst<>+736(SB), Y3
	VMAXPS Y2, Y3, Y3
	VMOVAPS Y3, Y2
	VMULPS loopConst<>+224(SB), Y2, Y4
	VCVTPS2DQ Y4, Y4
	VCVTDQ2PS Y4, Y3
	VFNMADD231PS loopConst<>+256(SB), Y3, Y2
	VFNMADD231PS loopConst<>+288(SB), Y3, Y2
	VMOVUPS loopConst<>+416(SB), Y5
	VFMADD213PS loopConst<>+384(SB), Y2, Y5
	VFMADD213PS loopConst<>+352(SB), Y2, Y5
	VFMADD213PS loopConst<>+320(SB), Y2, Y5
	VFMADD213PS loopConst<>+32(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VPSLLD $23, Y4, Y4
	VPADDD Y4, Y5, Y5
	VANDNPS Y5, Y6, Y5
	// t = 1/(1+k*|x|)
	VMULPS loopConst<>+448(SB), Y1, Y1
	VADDPS loopConst<>+0(SB), Y1, Y1
	VMOVUPS loopConst<>+0(SB), Y3
	VDIVPS Y1, Y3, Y3
	VMOVUPS loopConst<>+608(SB), Y6
	VFMADD213PS loopConst<>+576(SB), Y3, Y6
	VFMADD213PS loopConst<>+544(SB), Y3, Y6
	VFMADD213PS loopConst<>+512(SB), Y3, Y6
	VFMADD213PS loopConst<>+480(SB), Y3, Y6
	VMULPS Y3, Y6, Y6
	VMULPS Y5, Y6, Y6
	VMOVUPS loopConst<>+0(SB), Y4
	VSUBPS Y6, Y4, Y4
	VBLENDVPS Y0, Y6, Y4, Y7
	VMULPS Y0, Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMOVUPS (SI), X0
	VANDPS loopConst<>+96(SB), X0, X1
	VMULPS X0, X0, X2
	VMULPS loopConst<>+64(SB), X2, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+736(SB), X2, X6
	VMOVUPS loopConst<>+736(SB), X3
	VMAXPS X2, X3, X3
	VMOVAPS X3, X2
	VMULPS loopConst<>+224(SB), X2, X4
	VCVTPS2DQ X4, X4
	VCVTDQ2PS X4, X3
	VFNMADD231PS loopConst<>+256(SB), X3, X2
	VFNMADD231PS loopConst<>+288(SB), X3, X2
	VMOVUPS loopConst<>+416(SB), X5
	VFMADD213PS loopConst<>+384(SB), X2, X5
	VFMADD213PS loopConst<>+352(SB), X2, X5
	VFMADD213PS loopConst<>+320(SB), X2, X5
	VFMADD213PS loopConst<>+32(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VPSLLD $23, X4, X4
	VPADDD X4, X5, X5
	VANDNPS X5, X6, X5
	// t = 1/(1+k*|x|)
	VMULPS loopConst<>+448(SB), X1, X1
	VADDPS loopConst<>+0(SB), X1, X1
	VMOVUPS loopConst<>+0(SB), X3
	VDIVPS X1, X3, X3
	VMOVUPS loopConst<>+608(SB), X6
	VFMADD213PS loopConst<>+576(SB), X3, X6
	VFMADD213PS loopConst<>+544(SB), X3, X6
	VFMADD213PS loopConst<>+512(SB), X3, X6
	VFMADD213PS loopConst<>+480(SB), X3, X6
	VMULPS X3, X6, X6
	VMULPS X5, X6, X6
	VMOVUPS loopConst<>+0(SB), X4
	VSUBPS X6, X4, X4
	VBLENDVPS X0, X6, X4, X7
	VMULPS X0, X7, X7
	VMOVUPS X7, (DI)

done:
	VZEROUPPER
	RET

// func geluDiffAVX2(n int, out, x, grad *float32)
TEXT ·geluDiffAVX2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI
	MOVQ grad+24(FP), DX

loop8:
	CMPQ CX, $8
	JLT loop4
	VMOVUPS (SI), Y0
	VANDPS loopConst<>+96(SB), Y0, Y1
	VMULPS Y0, Y0, Y2
	VMULPS loopConst<>+64(SB), Y2, Y2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+736(SB), Y2, Y6
	VMOVUPS loopConst<>+736(SB), Y3
	VMAXPS Y2, Y3, Y3
	VMOVAPS Y3, Y2
	VMULPS loopConst<>+224(SB), Y2, Y4
	VCVTPS2DQ Y4, Y4
	VCVTDQ2PS Y4, Y3
	VFNMADD231PS loopConst<>+256(SB), Y3, Y2
	VFNMADD231PS loopConst<>+288(SB), Y3, Y2
	VMOVUPS loopConst<>+416(SB), Y5
	VFMADD213PS loopConst<>+384(SB), Y2, Y5
	VFMADD213PS loopConst<>+352(SB), Y2, Y5
	VFMADD213PS loopConst<>+320(SB), Y2, Y5
	VFMADD213PS loopConst<>+32(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VPSLLD $23, Y4, Y4
	VPADDD Y4, Y5, Y5
	VANDNPS Y5, Y6, Y5
	// t = 1/(1+k*|x|)
	VMULPS loopConst<>+448(SB), Y1, Y1
	VADDPS loopConst<>+0(SB), Y1, Y1
	VMOVUPS loopConst<>+0(SB), Y3
	VDIVPS Y1, Y3, Y3
	VMOVUPS loopConst<>+608(SB), Y6
	VFMADD213PS loopConst<>+576(SB), Y3, Y6
	VFMADD213PS loopConst<>+544(SB), Y3, Y6
	VFMADD213PS loopConst<>+512(SB), Y3, Y6
	VFMADD213PS loopConst<>+480(SB), Y3, Y6
	VMULPS Y3, Y6, Y6
	VMULPS Y5, Y6, Y6
	VMOVUPS loopConst<>+0(SB), Y4
	VSUBPS Y6, Y4, Y4
	VBLENDVPS Y0, Y6, Y4, Y7
	// x is limited to [-16, 16], as 0*Inf would be NaN
	VMOVUPS loopConst<>+640(SB), Y1
	VMINPS Y0, Y1, Y1
	VMOVUPS loopConst<>+672(SB), Y2
	VMAXPS Y1, Y2, Y2
	VMULPS loopConst<>+704(SB), Y2, Y2
	VFMADD231PS Y5, Y2, Y7
	VMULPS (DX), Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMOVUPS (SI), X0
	VANDPS loopConst<>+96(SB), X0, X1
	VMULPS X0, X0, X2
	VMULPS loopConst<>+64(SB), X2, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+736(SB), X2, X6
	VMOVUPS loopConst<>+736(SB), X3
	VMAXPS X2, X3, X3
	VMOVAPS X3, X2
	VMULPS loopConst<>+224(SB), X2, X4
	VCVTPS2DQ X4, X4
	VCVTDQ2PS X4, X3
	VFNMADD231PS loopConst<>+256(SB), X3, X2
	VFNMADD231PS loopConst<>+288(SB), X3, X2
	VMOVUPS loopConst<>+416(SB), X5
	VFMADD213PS loopConst<>+384(SB), X2, X5
	VFMADD213PS loopConst<>+352(SB), X2, X5
	VFMADD213PS loopConst<>+320(SB), X2, X5
	VFMADD213PS loopConst<>+32(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VPSLLD $23, X4, X4
	VPADDD X4, X5, X5
	VANDNPS X5, X6, X5
	// t = 1/(1+k*|x|)
	VMULPS loopConst<>+448(SB), X1, X1
	VADDPS loopConst<>+0(SB), X1, X1
	VMOVUPS loopConst<>+0(SB), X3
	VDIVPS X1, X3, X3
	VMOVUPS loopConst<>+608(SB), X6
	VFMADD213PS loopConst<>+576(SB), X3, X6
	VFMADD213PS loopConst<>+544(SB), X3, X6
	VFMADD213PS loopConst<>+512(SB), X3, X6
	VFMADD213PS loopConst<>+480(SB), X3, X6
	VMULPS X3, X6, X6
	VMULPS X5, X6, X6
	VMOVUPS loopConst<>+0(SB), X4
	VSUBPS X6, X4, X4
	VBLENDVPS X0, X6, X4, X7
	// x is limited to [-16, 16], as 0*Inf would be NaN
	VMOVUPS loopConst<>+640(SB), X1
	VMINPS X0, X1, X1
	VMOVUPS loopConst<>+672(SB), X2
	VMAXPS X1, X2, X2
	VMULPS loopConst<>+704(SB), X2, X2
	VFMADD231PS X5, X2, X7
	VMULPS (DX), X7, X7
	VMOVUPS X7, (DI)

done:
	VZEROUPPER
	RET

// func siluAVX2(n int, out, x *float32)
TEXT ·siluAVX2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI

loop8:
	CMPQ CX, $8
	JLT loop4
	VMOVUPS (SI), Y0
	VMOVUPS loopConst<>+128(SB), Y2
	VORPS Y0, Y2, Y2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+160(SB), Y2, Y6
	VMOVUPS loopConst<>+160(SB), Y3
	VMAXPS Y2, Y3, Y3
	VMOVAPS Y3, Y2
	VMULPS loopConst<>+224(SB), Y2, Y4
	VCVTPS2DQ Y4, Y4
	VCVTDQ2PS Y4, Y3
	VFNMADD231PS loopConst<>+256(SB), Y3, Y2
	VFNMADD231PS loopConst<>+288(SB), Y3, Y2
	VMOVUPS loopConst<>+416(SB), Y5
	VFMADD213PS loopConst<>+384(SB), Y2, Y5
	VFMADD213PS loopConst<>+352(SB), Y2, Y5
	VFMADD213PS loopConst<>+320(SB), Y2, Y5
	VFMADD213PS loopConst<>+32(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VPSLLD $23, Y4, Y4
	VPADDD Y4, Y5, Y5
	VANDNPS Y5, Y6, Y5
	VADDPS loopConst<>+0(SB), Y5, Y1
	VDIVPS Y1, Y5, Y5
	VMOVUPS loopConst<>+0(SB), Y4
	VSUBPS Y5, Y4, Y4
	VBLENDVPS Y0, Y5, Y4, Y7
	VMULPS Y0, Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMOVUPS (SI), X0
	VMOVUPS loopConst<>+128(SB), X2
	VORPS X0, X2, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+160(SB), X2, X6
	VMOVUPS loopConst<>+160(SB), X3
	VMAXPS X2, X3, X3
	VMOVAPS X3, X2
	VMULPS loopConst<>+224(SB), X2, X4
	VCVTPS2DQ X4, X4
	VCVTDQ2PS X4, X3
	VFNMADD231PS loopConst<>+256(SB), X3, X2
	VFNMADD231PS loopConst<>+288(SB), X3, X2
	VMOVUPS loopConst<>+416(SB), X5
	VFMADD213PS loopConst<>+384(SB), X2, X5
	VFMADD213PS loopConst<>+352(SB), X2, X5
	VFMADD213PS loopConst<>+320(SB), X2, X5
	VFMADD213PS loopConst<>+32(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VPSLLD $23, X4, X4
	VPADDD X4, X5, X5
	VANDNPS X5, X6, X5
	VADDPS loopConst<>+0(SB), X5, X1
	VDIVPS X1, X5, X5
	VMOVUPS loopConst<>+0(SB), X4
	VSUBPS X5, X4, X4
	VBLENDVPS X0, X5, X4, X7
	VMULPS X0, X7, X7
	VMOVUPS X7, (DI)

done:
	VZEROUPPER
	RET

// func siluDiffAVX2(n int, out, x, grad *float32)
TEXT ·siluDiffAVX2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI
	MOVQ grad+24(FP), DX

loop8:
	CMPQ CX, $8
	JLT loop4
	VMOVUPS (SI), Y0
	VMOVUPS loopConst<>+128(SB), Y2
	VORPS Y0, Y2, Y2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+160(SB), Y2, Y6
	VMOVUPS loopConst<>+160(SB), Y3
	VMAXPS Y2, Y3, Y3
	VMOVAPS Y3, Y2
	VMULPS loopConst<>+224(SB), Y2, Y4
	VCVTPS2DQ Y4, Y4
	VCVTDQ2PS Y4, Y3
	VFNMADD231PS loopConst<>+256(SB), Y3, Y2
	VFNMADD231PS loopConst<>+288(SB), Y3, Y2
	VMOVUPS loopConst<>+416(SB), Y5
	VFMADD213PS loopConst<>+384(SB), Y2, Y5
	VFMADD213PS loopConst<>+352(SB), Y2, Y5
	VFMADD213PS loopConst<>+320(SB), Y2, Y5
	VFMADD213PS loopConst<>+32(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VFMADD213PS loopConst<>+0(SB), Y2, Y5
	VPSLLD $23, Y4, Y4
	VPADDD Y4, Y5, Y5
	VANDNPS Y5, Y6, Y5
	VADDPS loopConst<>+0(SB), Y5, Y1
	VDIVPS Y1, Y5, Y5
	VMOVUPS loopConst<>+0(SB), Y4
	VSUBPS Y5, Y4, Y4
	VBLENDVPS Y0, Y5, Y4, Y7
	// sigmoid(x) * (1 + x*(1-sigmoid(x))), where x is limited to [-87, 87]
	VMOVUPS loopConst<>+192(SB), Y1
	VMINPS Y0, Y1, Y1
	VMOVUPS loopConst<>+160(SB), Y2
	VMAXPS Y1, Y2, Y2
	VMOVUPS loopConst<>+0(SB), Y3
	VSUBPS Y7, Y3, Y4
	VFMADD231PS Y4, Y2, Y3
	VMULPS Y3, Y7, Y7
	VMULPS (DX), Y7, Y7
	VMOVUPS Y7, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMOVUPS (SI), X0
	VMOVUPS loopConst<>+128(SB), X2
	VORPS X0, X2, X2
	// r = t - n*log(2), exp(r) is the series up to r^6/720, and n is added to the exponent
	VCMPPS $1, loopConst<>+160(SB), X2, X6
	VMOVUPS loopConst<>+160(SB), X3
	VMAXPS X2, X3, X3
	VMOVAPS X3, X2
	VMULPS loopConst<>+224(SB), X2, X4
	VCVTPS2DQ X4, X4
	VCVTDQ2PS X4, X3
	VFNMADD231PS loopConst<>+256(SB), X3, X2
	VFNMADD231PS loopConst<>+288(SB), X3, X2
	VMOVUPS loopConst<>+416(SB), X5
	VFMADD213PS loopConst<>+384(SB), X2, X5
	VFMADD213PS loopConst<>+352(SB), X2, X5
	VFMADD213PS loopConst<>+320(SB), X2, X5
	VFMADD213PS loopConst<>+32(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VFMADD213PS loopConst<>+0(SB), X2, X5
	VPSLLD $23, X4, X4
	VPADDD X4, X5, X5
	VANDNPS X5, X6, X5
	VADDPS loopConst<>+0(SB), X5, X1
	VDIVPS X1, X5, X5
	VMOVUPS loopConst<>+0(SB), X4
	VSUBPS X5, X4, X4
	VBLENDVPS X0, X5, X4, X7
	// sigmoid(x) * (1 + x*(1-sigmoid(x))), where x is limited to [-87, 87]
	VMOVUPS loopConst<>+192(SB), X1
	VMINPS X0, X1, X1
	VMOVUPS loopConst<>+160(SB), X2
	VMAXPS X1, X2, X2
	VMOVUPS loopConst<>+0(SB), X3
	VSUBPS X7, X3, X4
	VFMADD231PS X4, X2, X3
	VMULPS X3, X7, X7
	VMULPS (DX), X7, X7
	VMOVUPS X7, (DI)

done:
	VZEROUPPER
	RET

// func reluAVX2(n int, out, x *float32)
//
// MAXPS returns its second operand if one of them is NaN, so NaNs are kept.
TEXT ·reluAVX2(SB), NOSPLIT, $0-24
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ x+16(FP), SI
	VXORPS Y8, Y8, Y8

loop32:
	CMPQ CX, $32
	JLT loop8
	VMAXPS 0(SI), Y8, Y0
	VMAXPS 32(SI), Y8, Y1
	VMAXPS 64(SI), Y8, Y2
	VMAXPS 96(SI), Y8, Y3
	VMOVUPS Y0, 0(DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	ADDQ $128, DI
	ADDQ $128, SI
	SUBQ $32, CX
	JMP loop32

loop8:
	CMPQ CX, $8
	JLT loop4
	VMAXPS 0(SI), Y8, Y0
	VMOVUPS Y0, 0(DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMAXPS 0(SI), X8, X0
	VMOVUPS X0, 0(DI)

done:
	VZEROUPPER
	RET

// func addReluAVX2(n int, out, a, b *float32)
TEXT ·addReluAVX2(SB), NOSPLIT, $0-32
	MOVQ n+0(FP), CX
	MOVQ out+8(FP), DI
	MOVQ a+16(FP), SI
	MOVQ b+24(FP), DX
	VXORPS Y8, Y8, Y8

loop32:
	CMPQ CX, $32
	JLT loop8
	VMOVUPS 0(SI), Y0
	VADDPS 0(DX), Y0, Y0
	VMAXPS Y0, Y8, Y0
	VMOVUPS 32(SI), Y1
	VADDPS 32(DX), Y1, Y1
	VMAXPS Y1, Y8, Y1
	VMOVUPS 64(SI), Y2
	VADDPS 64(DX), Y2, Y2
	VMAXPS Y2, Y8, Y2
	VMOVUPS 96(SI), Y3
	VADDPS 96(DX), Y3, Y3
	VMAXPS Y3, Y8, Y3
	VMOVUPS Y0, 0(DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	SUBQ $32, CX
	JMP loop32

loop8:
	CMPQ CX, $8
	JLT loop4
	VMOVUPS 0(SI), Y0
	VADDPS 0(DX), Y0, Y0
	VMAXPS Y0, Y8, Y0
	VMOVUPS Y0, 0(DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP loop8

loop4:
	CMPQ CX, $4
	JLT done
	VMOVUPS 0(SI), X0
	VADDPS 0(DX), X0, X0
	VMAXPS X0, X8, X0
	VMOVUPS X0, 0(DI)

done:
	VZEROUPPER
	RET

// func correlateAVX2(n int, out, in *float32, stride int, w *float32, kh, kw int, init float32)
//
// Blocks of elements of the output are computed at once. The products of the weights with an even and an odd index have sums of
// their own, because an addition has to wait for the one before it in the same sum.
TEXT ·correlateAVX2(SB), NOSPLIT, $0-60
	MOVQ n+0(FP), R8
	MOVQ out+8(FP), DI
	MOVQ in+16(FP), SI
	MOVQ stride+24(FP), R9
	SHLQ $2, R9
	CMPQ R8, $8
	JLT blocks4

blocks32:
	CMPQ R8, $32
	JLT blocks16
	VBROADCASTSS init+56(FP), Y0
	VMOVAPS Y0, Y1
	VMOVAPS Y0, Y2
	VMOVAPS Y0, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row32:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd32
pair32:
	VBROADCASTSS (DX), Y8
	VBROADCASTSS 4(DX), Y9
	VFMADD231PS 0(BX), Y8, Y0
	VFMADD231PS 4(BX), Y9, Y4
	VFMADD231PS 32(BX), Y8, Y1
	VFMADD231PS 36(BX), Y9, Y5
	VFMADD231PS 64(BX), Y8, Y2
	VFMADD231PS 68(BX), Y9, Y6
	VFMADD231PS 96(BX), Y8, Y3
	VFMADD231PS 100(BX), Y9, Y7
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair32
odd32:
	ADDQ $2, CX
	JEQ next32
	VBROADCASTSS (DX), Y8
	VFMADD231PS 0(BX), Y8, Y0
	VFMADD231PS 32(BX), Y8, Y1
	VFMADD231PS 64(BX), Y8, Y2
	VFMADD231PS 96(BX), Y8, Y3
	ADDQ $4, DX
next32:
	ADDQ R9, R10
	DECQ R12
	JNE row32
	VADDPS Y4, Y0, Y0
	VMOVUPS Y0, 0(DI)
	VADDPS Y5, Y1, Y1
	VMOVUPS Y1, 32(DI)
	VADDPS Y6, Y2, Y2
	VMOVUPS Y2, 64(DI)
	VADDPS Y7, Y3, Y3
	VMOVUPS Y3, 96(DI)
	ADDQ $128, SI
	ADDQ $128, DI
	SUBQ $32, R8
	JMP blocks32

blocks16:
	CMPQ R8, $16
	JLT blocks8
	VBROADCASTSS init+56(FP), Y0
	VMOVAPS Y0, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row16:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd16
pair16:
	VBROADCASTSS (DX), Y8
	VBROADCASTSS 4(DX), Y9
	VFMADD231PS 0(BX), Y8, Y0
	VFMADD231PS 4(BX), Y9, Y2
	VFMADD231PS 32(BX), Y8, Y1
	VFMADD231PS 36(BX), Y9, Y3
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair16
odd16:
	ADDQ $2, CX
	JEQ next16
	VBROADCASTSS (DX), Y8
	VFMADD231PS 0(BX), Y8, Y0
	VFMADD231PS 32(BX), Y8, Y1
	ADDQ $4, DX
next16:
	ADDQ R9, R10
	DECQ R12
	JNE row16
	VADDPS Y2, Y0, Y0
	VMOVUPS Y0, 0(DI)
	VADDPS Y3, Y1, Y1
	VMOVUPS Y1, 32(DI)
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $16, R8
	JMP blocks16

blocks8:
	CMPQ R8, $8
	JLT last8
	VBROADCASTSS init+56(FP), Y0
	VXORPS Y1, Y1, Y1
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row8:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd8
pair8:
	VBROADCASTSS (DX), Y8
	VBROADCASTSS 4(DX), Y9
	VFMADD231PS 0(BX), Y8, Y0
	VFMADD231PS 4(BX), Y9, Y1
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair8
odd8:
	ADDQ $2, CX
	JEQ next8
	VBROADCASTSS (DX), Y8
	VFMADD231PS 0(BX), Y8, Y0
	ADDQ $4, DX
next8:
	ADDQ R9, R10
	DECQ R12
	JNE row8
	VADDPS Y1, Y0, Y0
	VMOVUPS Y0, 0(DI)
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, R8
	JMP blocks8

last8:
	TESTQ R8, R8
	JEQ done
	// Go back, such that the last block ends with the last element. Some elements are computed twice.
	LEAQ -32(SI)(R8*4), SI
	LEAQ -32(DI)(R8*4), DI
	MOVQ $8, R8
	JMP blocks8

blocks4:
	CMPQ R8, $4
	JLT last4
	VBROADCASTSS init+56(FP), X0
	VXORPS X1, X1, X1
	MOVQ SI, R10
	MOVQ w+32(FP), DX
	MOVQ kh+40(FP), R12
row4:
	MOVQ R10, BX
	MOVQ kw+48(FP), CX
	SUBQ $2, CX
	JLT odd4
pair4:
	VBROADCASTSS (DX), X8
	VBROADCASTSS 4(DX), X9
	VFMADD231PS 0(BX), X8, X0
	VFMADD231PS 4(BX), X9, X1
	ADDQ $8, BX
	ADDQ $8, DX
	SUBQ $2, CX
	JGE pair4
odd4:
	ADDQ $2, CX
	JEQ next4
	VBROADCASTSS (DX), X8
	VFMADD231PS 0(BX), X8, X0
	ADDQ $4, DX
next4:
	ADDQ R9, R10
	DECQ R12
	JNE row4
	VADDPS X1, X0, X0
	VMOVUPS X0, 0(DI)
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
	VZEROUPPER
	RET

// func dots8AVX2(h, n int, a *float32, strideA int, b *float32, strideB int, sums *[8]float32)
TEXT ·dots8AVX2(SB), NOSPLIT, $0-56
	MOVQ h+0(FP), R8
	MOVQ a+16(FP), SI
	MOVQ strideA+24(FP), R9
	MOVQ b+32(FP), DX
	MOVQ strideB+40(FP), R10
	SHLQ $2, R9
	SHLQ $2, R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
row:
	MOVQ SI, AX
	MOVQ DX, BX
	MOVQ n+8(FP), CX
	SUBQ $8, CX
	JLT tail
loop:
	VMOVUPS (BX), Y8
	VFMADD231PS 0(AX), Y8, Y0
	VFMADD231PS 4(AX), Y8, Y1
	VFMADD231PS 8(AX), Y8, Y2
	VFMADD231PS 12(AX), Y8, Y3
	VFMADD231PS 16(AX), Y8, Y4
	VFMADD231PS 20(AX), Y8, Y5
	VFMADD231PS 24(AX), Y8, Y6
	VFMADD231PS 28(AX), Y8, Y7
	ADDQ $32, AX
	ADDQ $32, BX
	SUBQ $8, CX
	JGE loop
tail:
	ADDQ $8, CX
	JEQ next
	// 4 elements. The upper halves of the vectors are zeros.
	VMOVUPS (BX), X8
	VMOVUPS 0(AX), X9
	VFMADD231PS Y9, Y8, Y0
	VMOVUPS 4(AX), X9
	VFMADD231PS Y9, Y8, Y1
	VMOVUPS 8(AX), X9
	VFMADD231PS Y9, Y8, Y2
	VMOVUPS 12(AX), X9
	VFMADD231PS Y9, Y8, Y3
	VMOVUPS 16(AX), X9
	VFMADD231PS Y9, Y8, Y4
	VMOVUPS 20(AX), X9
	VFMADD231PS Y9, Y8, Y5
	VMOVUPS 24(AX), X9
	VFMADD231PS Y9, Y8, Y6
	VMOVUPS 28(AX), X9
	VFMADD231PS Y9, Y8, Y7
next:
	ADDQ R9, SI
	ADDQ R10, DX
	DECQ R8
	JNE row
	MOVQ sums+48(FP), DI
	VHADDPS Y1, Y0, Y0
	VHADDPS Y3, Y2, Y2
	VHADDPS Y5, Y4, Y4
	VHADDPS Y7, Y6, Y6
	VHADDPS Y2, Y0, Y0
	VHADDPS Y6, Y4, Y4
	VPERM2F128 $0x20, Y4, Y0, Y1
	VPERM2F128 $0x31, Y4, Y0, Y2
	VADDPS Y1, Y2, Y0
	VMOVUPS Y0, (DI)
	VZEROUPPER
	RET

// func dwConvBHWCPixelAVX2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
TEXT ·dwConvBHWCPixelAVX2(SB), NOSPLIT, $0-72
	MOVQ c+0(FP), R11
	MOVQ dst+8(FP), DI
	MOVQ inBase+16(FP), SI
	MOVQ wBase+24(FP), DX
	MOVQ bias+32(FP), R8
	LEAQ (R11*4), AX

channels32:
	CMPQ R11, $32
	JLT channels8
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	TESTQ R8, R8
	JEQ start32
	VMOVUPS 0(R8), Y0
	VMOVUPS 32(R8), Y1
	VMOVUPS 64(R8), Y2
	VMOVUPS 96(R8), Y3
	ADDQ $128, R8
start32:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row32:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap32:
	VMOVUPS 0(BX), Y8
	VFMADD231PS 0(R10), Y8, Y0
	VMOVUPS 32(BX), Y9
	VFMADD231PS 32(R10), Y9, Y1
	VMOVUPS 64(BX), Y10
	VFMADD231PS 64(R10), Y10, Y2
	VMOVUPS 96(BX), Y11
	VFMADD231PS 96(R10), Y11, Y3
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap32
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row32
	VMOVUPS Y0, 0(DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, 64(DI)
	VMOVUPS Y3, 96(DI)
	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	SUBQ $32, R11
	JMP channels32

channels8:
	CMPQ R11, $8
	JLT channels4
	VXORPS Y0, Y0, Y0
	TESTQ R8, R8
	JEQ start8
	VMOVUPS 0(R8), Y0
	ADDQ $32, R8
start8:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row8:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap8:
	VMOVUPS 0(BX), Y8
	VFMADD231PS 0(R10), Y8, Y0
	ADDQ AX, R10
	ADDQ AX, BX
	DECQ CX
	JNE tap8
	MOVQ inRowStride+56(FP), R10
	MOVQ wRowStride+64(FP), BX
	LEAQ (R12)(R10*4), R12
	LEAQ (R13)(BX*4), R13
	DECQ R9
	JNE row8
	VMOVUPS Y0, 0(DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, R11
	JMP channels8

channels4:
	CMPQ R11, $4
	JLT channels1
	VXORPS X0, X0, X0
	TESTQ R8, R8
	JEQ start4
	VMOVUPS 0(R8), X0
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
	VMOVUPS 0(BX), X8
	VFMADD231PS 0(R10), X8, X0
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
	VMOVUPS X0, 0(DI)
	ADDQ $16, DI
	ADDQ $16, SI
	ADDQ $16, DX
	SUBQ $4, R11
	JMP channels4

channels1:
	CMPQ R11, $1
	JLT done
	VXORPS X0, X0, X0
	TESTQ R8, R8
	JEQ start1
	VMOVSS (R8), X0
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
	VMOVSS (BX), X8
	VFMADD231SS (R10), X8, X0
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
	VMOVSS X0, (DI)
	ADDQ $4, DI
	ADDQ $4, SI
	ADDQ $4, DX
	SUBQ $1, R11
	JMP channels1

done:
	VZEROUPPER
	RET

// func dwConvBHWC4Pixels16AVX2(c int, dst, inBase, wBase, bias *float32, kRows, kCols, inRowStride, wRowStride int)
//
// It computes 16 channels of the 4 pixels at once. Y0-Y7 hold the pixels, and Y8-Y9 the weights, which are the same for all of them.
TEXT ·dwConvBHWC4Pixels16AVX2(SB), NOSPLIT, $0-72
	MOVQ dst+8(FP), DI
	MOVQ inBase+16(FP), SI
	MOVQ wBase+24(FP), DX
	MOVQ bias+32(FP), R8
	MOVQ c+0(FP), AX
	SHLQ $2, AX
	LEAQ (AX)(AX*2), R11

channels:
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	TESTQ R8, R8
	JEQ start
	VMOVUPS 0(R8), Y0
	VMOVUPS 32(R8), Y1
	VMOVAPS Y0, Y2
	VMOVAPS Y1, Y3
	VMOVAPS Y0, Y4
	VMOVAPS Y1, Y5
	VMOVAPS Y0, Y6
	VMOVAPS Y1, Y7
	ADDQ $64, R8
start:
	MOVQ SI, R12
	MOVQ DX, R13
	MOVQ kRows+40(FP), R9
row:
	MOVQ R12, R10
	MOVQ R13, BX
	MOVQ kCols+48(FP), CX
tap:
	VMOVUPS (BX), Y8
	VMOVUPS 32(BX), Y9
	VFMADD231PS (R10), Y8, Y0
	VFMADD231PS 32(R10), Y9, Y1
	VFMADD231PS (R10)(AX*1), Y8, Y2
	VFMADD231PS 32(R10)(AX*1), Y9, Y3
	VFMADD231PS (R10)(AX*2), Y8, Y4
	VFMADD231PS 32(R10)(AX*2), Y9, Y5
	VFMADD231PS (R10)(R11*1), Y8, Y6
	VFMADD231PS 32(R10)(R11*1), Y9, Y7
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
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	VMOVUPS Y2, (DI)(AX*1)
	VMOVUPS Y3, 32(DI)(AX*1)
	VMOVUPS Y4, (DI)(AX*2)
	VMOVUPS Y5, 32(DI)(AX*2)
	VMOVUPS Y6, (DI)(R11*1)
	VMOVUPS Y7, 32(DI)(R11*1)
	ADDQ $64, DI
	ADDQ $64, SI
	ADDQ $64, DX
	SUBQ $16, c+0(FP)
	JNE channels
	VZEROUPPER
	RET

// BINARYAVX2 computes rows of n elements, of which each is OP of an element of a and one of b. V in the name is an operand with n elements for a row, and N
// one with a single number for it. After a row, R8 and R9 are added to the pointers to the operands. BX is n for the rest of a row.
// OP works on more elements than there are for the last ones. The others are 0, and are not stored.
#define BINARYAVX2VV(OP) \
row: \
	MOVQ CX, BX \
	SUBQ $32, BX \
	JLT tail8 \
loop32: \
	VMOVUPS 0(SI), Y0 \
	VMOVUPS 0(DX), Y4 \
	OP Y4, Y0, Y0 \
	VMOVUPS 32(SI), Y1 \
	VMOVUPS 32(DX), Y5 \
	OP Y5, Y1, Y1 \
	VMOVUPS 64(SI), Y2 \
	VMOVUPS 64(DX), Y6 \
	OP Y6, Y2, Y2 \
	VMOVUPS 96(SI), Y3 \
	VMOVUPS 96(DX), Y7 \
	OP Y7, Y3, Y3 \
	VMOVUPS Y0, 0(DI) \
	VMOVUPS Y1, 32(DI) \
	VMOVUPS Y2, 64(DI) \
	VMOVUPS Y3, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, DX \
	ADDQ $128, DI \
	SUBQ $32, BX \
	JGE loop32 \
tail8: \
	ADDQ $24, BX \
	JLT tail4 \
loop8: \
	VMOVUPS 0(SI), Y0 \
	VMOVUPS 0(DX), Y4 \
	OP Y4, Y0, Y0 \
	VMOVUPS Y0, 0(DI) \
	ADDQ $32, SI \
	ADDQ $32, DX \
	ADDQ $32, DI \
	SUBQ $8, BX \
	JGE loop8 \
tail4: \
	ADDQ $4, BX \
	JLT tail1 \
	VMOVUPS 0(SI), X0 \
	VMOVUPS 0(DX), X4 \
	OP X4, X0, X0 \
	VMOVUPS X0, 0(DI) \
	ADDQ $16, SI \
	ADDQ $16, DX \
	ADDQ $16, DI \
	SUBQ $4, BX \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	VMOVSS 0(SI), X0 \
	VMOVSS 0(DX), X4 \
	OP X4, X0, X0 \
	VMOVSS X0, 0(DI) \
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
	VZEROUPPER \
	RET

#define BINARYAVX2VN(OP) \
row: \
	MOVQ CX, BX \
	VBROADCASTSS 0(DX), Y8 \
	SUBQ $32, BX \
	JLT tail8 \
loop32: \
	VMOVUPS 0(SI), Y0 \
	OP Y8, Y0, Y0 \
	VMOVUPS 32(SI), Y1 \
	OP Y8, Y1, Y1 \
	VMOVUPS 64(SI), Y2 \
	OP Y8, Y2, Y2 \
	VMOVUPS 96(SI), Y3 \
	OP Y8, Y3, Y3 \
	VMOVUPS Y0, 0(DI) \
	VMOVUPS Y1, 32(DI) \
	VMOVUPS Y2, 64(DI) \
	VMOVUPS Y3, 96(DI) \
	ADDQ $128, SI \
	ADDQ $128, DI \
	SUBQ $32, BX \
	JGE loop32 \
tail8: \
	ADDQ $24, BX \
	JLT tail4 \
loop8: \
	VMOVUPS 0(SI), Y0 \
	OP Y8, Y0, Y0 \
	VMOVUPS Y0, 0(DI) \
	ADDQ $32, SI \
	ADDQ $32, DI \
	SUBQ $8, BX \
	JGE loop8 \
tail4: \
	ADDQ $4, BX \
	JLT tail1 \
	VMOVUPS 0(SI), X0 \
	OP X8, X0, X0 \
	VMOVUPS X0, 0(DI) \
	ADDQ $16, SI \
	ADDQ $16, DI \
	SUBQ $4, BX \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	VMOVSS 0(SI), X0 \
	OP X8, X0, X0 \
	VMOVSS X0, 0(DI) \
	ADDQ $4, SI \
	ADDQ $4, DI \
	SUBQ $1, BX \
	JGT loop1 \
next: \
	ADDQ R8, SI \
	ADDQ R9, DX \
	SUBQ $1, AX \
	JGT row \
	VZEROUPPER \
	RET

#define BINARYAVX2NV(OP) \
row: \
	MOVQ CX, BX \
	VBROADCASTSS 0(SI), Y8 \
	SUBQ $32, BX \
	JLT tail8 \
loop32: \
	VMOVUPS 0(DX), Y0 \
	OP Y0, Y8, Y0 \
	VMOVUPS 32(DX), Y1 \
	OP Y1, Y8, Y1 \
	VMOVUPS 64(DX), Y2 \
	OP Y2, Y8, Y2 \
	VMOVUPS 96(DX), Y3 \
	OP Y3, Y8, Y3 \
	VMOVUPS Y0, 0(DI) \
	VMOVUPS Y1, 32(DI) \
	VMOVUPS Y2, 64(DI) \
	VMOVUPS Y3, 96(DI) \
	ADDQ $128, DX \
	ADDQ $128, DI \
	SUBQ $32, BX \
	JGE loop32 \
tail8: \
	ADDQ $24, BX \
	JLT tail4 \
loop8: \
	VMOVUPS 0(DX), Y0 \
	OP Y0, Y8, Y0 \
	VMOVUPS Y0, 0(DI) \
	ADDQ $32, DX \
	ADDQ $32, DI \
	SUBQ $8, BX \
	JGE loop8 \
tail4: \
	ADDQ $4, BX \
	JLT tail1 \
	VMOVUPS 0(DX), X0 \
	OP X0, X8, X0 \
	VMOVUPS X0, 0(DI) \
	ADDQ $16, DX \
	ADDQ $16, DI \
	SUBQ $4, BX \
tail1: \
	ADDQ $4, BX \
	JZ next \
loop1: \
	VMOVSS 0(DX), X0 \
	OP X0, X8, X0 \
	VMOVSS X0, 0(DI) \
	ADDQ $4, DX \
	ADDQ $4, DI \
	SUBQ $1, BX \
	JGT loop1 \
next: \
	ADDQ R8, SI \
	ADDQ R9, DX \
	SUBQ $1, AX \
	JGT row \
	VZEROUPPER \
	RET

// func addVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VV(VADDPS)

// func addVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·addVNAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VN(VADDPS)

// func mulVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VV(VMULPS)

// func mulVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·mulVNAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VN(VMULPS)

// func subVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VV(VSUBPS)

// func subVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subVNAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VN(VSUBPS)

// func subNVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·subNVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2NV(VSUBPS)

// func divVVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VV(VDIVPS)

// func divVNAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divVNAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2VN(VDIVPS)

// func divNVAVX2(rows, n int, out, a *float32, nextA int, b *float32, nextB int)
TEXT ·divNVAVX2(SB), NOSPLIT, $0-56
	MOVQ rows+0(FP), AX
	MOVQ n+8(FP), CX
	MOVQ out+16(FP), DI
	MOVQ a+24(FP), SI
	MOVQ nextA+32(FP), R8
	MOVQ b+40(FP), DX
	MOVQ nextB+48(FP), R9
	BINARYAVX2NV(VDIVPS)
