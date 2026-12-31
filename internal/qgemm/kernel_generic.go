package qgemm

import "unsafe"

func kernI8(k4 int, a, b *int8, c *int32, ldc int) {
	if HasSDOT {
		kernelI8(k4, a, b, c, ldc)
		return
	}
	kernelI8Generic(k4, a, b, c, ldc)
}

func kernI8Dequant(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int) {
	if HasSDOT {
		kernelI8Dequant(k4, a, b, c, ldc, rowScale, rowBias, relu)
		return
	}
	kernelI8DequantGeneric(k4, a, b, c, ldc, rowScale, rowBias, relu)
}

func kernI8DequantTransOut(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias *float32, relu int) {
	if HasSDOT {
		kernelI8DequantTransOut(k4, a, b, c, ldc, rowScale, rowBias, relu)
		return
	}
	kernelI8DequantTransOutGeneric(k4, a, b, c, ldc, rowScale, rowBias, relu)
}

func kernI8DequantTransOutPerCol(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, colScale *float32, relu int) {
	if HasSDOT {
		kernelI8DequantTransOutPerCol(k4, a, b, c, ldc, rowScale, rowBias, colScale, relu)
		return
	}
	kernelI8DequantTransOutPerColGeneric(k4, a, b, c, ldc, rowScale, rowBias, colScale, relu)
}

func kernI8DequantAddReLU(k4 int, a, b *int8, c *float32, ldc int, rowScale, rowBias, res *float32, ldres int) {
	if HasSDOT {
		kernelI8DequantAddReLU(k4, a, b, c, ldc, rowScale, rowBias, res, ldres)
		return
	}
	kernelI8DequantAddReLUGeneric(k4, a, b, c, ldc, rowScale, rowBias, res, ldres)
}

func kernI8Gemv(k4 int, a, b *int8, c, rowScale, rowBias, colScale *float32, relu int) {
	if HasSDOT {
		kernelI8Gemv(k4, a, b, c, rowScale, rowBias, colScale, relu)
		return
	}
	kernelI8GemvGeneric(k4, a, b, c, rowScale, rowBias, colScale, relu)
}

func kernelI8Generic(k4 int, pa, pb *int8, pc *int32, ldc int) {
	a := unsafe.Slice(pa, k4*mr*4)
	b := unsafe.Slice(pb, k4*nr*4)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	for l := 0; l < k4; l++ {
		ab := a[l*mr*4:]
		bb := b[l*nr*4:]
		for y := 0; y < mr; y++ {
			a0, a1, a2, a3 := int32(ab[y*4]), int32(ab[y*4+1]), int32(ab[y*4+2]), int32(ab[y*4+3])
			row := c[y*ldc : y*ldc+nr]
			for x := 0; x < nr; x++ {
				row[x] += a0*int32(bb[x*4]) + a1*int32(bb[x*4+1]) + a2*int32(bb[x*4+2]) + a3*int32(bb[x*4+3])
			}
		}
	}
}

func kernelI8DequantGeneric(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias *float32, relu int) {
	var acc [mr * nr]int32
	kernelI8Generic(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	for y := 0; y < mr; y++ {
		sc, bi := scales[y], biases[y]
		row := c[y*ldc : y*ldc+nr]
		for x := 0; x < nr; x++ {
			v := float32(acc[y*nr+x])*sc + bi
			if relu != 0 && v < 0 {
				v = 0
			}
			row[x] = v
		}
	}
}

func kernelI8DequantTransOutGeneric(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias *float32, relu int) {
	var acc [mr * nr]int32
	kernelI8Generic(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, (nr-1)*ldc+mr)
	for x := 0; x < nr; x++ {
		dstRow := c[x*ldc : x*ldc+mr]
		for y := 0; y < mr; y++ {
			v := float32(acc[y*nr+x])*scales[y] + biases[y]
			if relu != 0 && v < 0 {
				v = 0
			}
			dstRow[y] = v
		}
	}
}

func kernelI8DequantTransOutPerColGeneric(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias, pColScale *float32, relu int) {
	var acc [mr * nr]int32
	kernelI8Generic(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	colScales := unsafe.Slice(pColScale, nr)
	c := unsafe.Slice(pc, (nr-1)*ldc+mr)
	for x := 0; x < nr; x++ {
		cs := colScales[x]
		dstRow := c[x*ldc : x*ldc+mr]
		for y := 0; y < mr; y++ {
			v := float32(acc[y*nr+x])*cs*scales[y] + biases[y]
			if relu != 0 && v < 0 {
				v = 0
			}
			dstRow[y] = v
		}
	}
}

func kernelI8DequantAddReLUGeneric(k4 int, pa, pb *int8, pc *float32, ldc int, pScale, pBias, pRes *float32, ldres int) {
	var acc [mr * nr]int32
	kernelI8Generic(k4, pa, pb, &acc[0], nr)
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, (mr-1)*ldc+nr)
	res := unsafe.Slice(pRes, (mr-1)*ldres+nr)
	for y := 0; y < mr; y++ {
		sc, bi := scales[y], biases[y]
		row := c[y*ldc : y*ldc+nr]
		rRow := res[y*ldres : y*ldres+nr]
		for x := 0; x < nr; x++ {
			v := float32(acc[y*nr+x])*sc + bi + rRow[x]
			if v < 0 {
				v = 0
			}
			row[x] = v
		}
	}
}

func kernelI8GemvGeneric(k4 int, pa, pb *int8, pc, pScale, pBias, pColScale *float32, relu int) {
	a := unsafe.Slice(pa, k4*mr*4)
	b := unsafe.Slice(pb, k4*4)
	var acc [mr]int32
	for l := 0; l < k4; l++ {
		ab := a[l*mr*4:]
		b0, b1, b2, b3 := int32(b[l*4]), int32(b[l*4+1]), int32(b[l*4+2]), int32(b[l*4+3])
		for y := 0; y < mr; y++ {
			acc[y] += int32(ab[y*4])*b0 + int32(ab[y*4+1])*b1 + int32(ab[y*4+2])*b2 + int32(ab[y*4+3])*b3
		}
	}
	scales := unsafe.Slice(pScale, mr)
	biases := unsafe.Slice(pBias, mr)
	c := unsafe.Slice(pc, mr)
	cs := *pColScale
	for y := 0; y < mr; y++ {
		v := float32(acc[y])*cs*scales[y] + biases[y]
		if relu != 0 && v < 0 {
			v = 0
		}
		c[y] = v
	}
}
