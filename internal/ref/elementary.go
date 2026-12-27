// Derived from the Go standard library (math/log.go, math/sin.go):
//
// Copyright 2009 The Go Authors.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
//    * Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//    * Redistributions in binary form must reproduce the above
// copyright notice, this list of conditions and the following disclaimer
// in the documentation and/or other materials provided with the
// distribution.
//    * Neither the name of Google LLC nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// math/log.go's code is from FreeBSD's e_log.c:
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
//
// math/sin.go's code is from the Cephes Math Library, release 2.8,
// Copyright 1984, 1987, 1989, 1992, 2000 by Stephen L. Moshier.

package ref

import "math"

// The logarithm and cosine of the ports. math.Log is assembly on amd64 and
// s390x and Go elsewhere, and the Go code of math.Log and math.Cos is compiled
// with fused multiply-adds where the processor has them, so both return
// different last bits on different architectures. These are the Go sources
// (FreeBSD's e_log.c and Cephes' cos.c) with every product rounded by an
// explicit conversion, which forbids fusion: the same bits everywhere.
// Asserted against math/big (elementary_oracle_test.go): logE is below 1 ulp;
// cosE is within 2**-52 absolute, and within 2 ulp where |cos x| >= 1/4, but
// not in relative terms next to the zeros of the cosine (about 12 ulp).

// logE is the natural logarithm of x, with math.Log's special cases.
func logE(x float64) float64 {
	const (
		ln2Hi = 6.93147180369123816490e-01 // 3fe62e42 fee00000
		ln2Lo = 1.90821492927058770002e-10 // 3dea39ef 35793c76
		l1    = 6.666666666666735130e-01   // 3FE55555 55555593
		l2    = 3.999999999940941908e-01   // 3FD99999 9997FA04
		l3    = 2.857142874366239149e-01   // 3FD24924 94229359
		l4    = 2.222219843214978396e-01   // 3FCC71C5 1D8E78AF
		l5    = 1.818357216161805012e-01   // 3FC74664 96CB03DE
		l6    = 1.531383769920937332e-01   // 3FC39A09 D078C69F
		l7    = 1.479819860511658591e-01   // 3FC2F112 DF3E5244
	)
	switch {
	case math.IsNaN(x) || math.IsInf(x, 1):
		return x
	case x < 0:
		return math.NaN()
	case x == 0:
		return math.Inf(-1)
	}
	// x = 2**ki * (1+f), sqrt(2)/2 <= 1+f < sqrt(2).
	f1, ki := math.Frexp(x)
	if f1 < math.Sqrt2/2 {
		f1 *= 2
		ki--
	}
	f := f1 - 1
	k := float64(ki)

	s := f / (2 + f)
	s2 := float64(s * s)
	s4 := float64(s2 * s2)
	p := l5 + float64(s4*l7)
	p = l3 + float64(s4*p)
	p = l1 + float64(s4*p)
	t1 := float64(s2 * p)
	q := l4 + float64(s4*l6)
	q = l2 + float64(s4*q)
	t2 := float64(s4 * q)
	r := t1 + t2
	hfsq := float64(float64(0.5*f) * f)
	return float64(k*ln2Hi) - ((hfsq - (float64(s*(hfsq+r)) + float64(k*ln2Lo))) - f)
}

// cosSin and cosCos are Cephes' sine and cosine coefficients.
var (
	cosSin = [...]float64{
		1.58962301576546568060e-10, // 3de5d8fd1fd19ccd
		-2.50507477628578072866e-8, // be5ae5e5a9291f5d
		2.75573136213857245213e-6,  // 3ec71de3567d48a1
		-1.98412698295895385996e-4, // bf2a01a019bfdf03
		8.33333333332211858878e-3,  // 3f8111111110f7d0
		-1.66666666666666307295e-1, // bfc5555555555548
	}
	cosCos = [...]float64{
		-1.13585365213876817300e-11, // bda8fa49a0861a9b
		2.08757008419747316778e-9,   // 3e21ee9d7b4e3f05
		-2.75573141792967388112e-7,  // be927e4f7eac4bc6
		2.48015872888517045348e-5,   // 3efa01a019c844f5
		-1.38888888888730564116e-3,  // bf56c16c16c14f91
		4.16666666666665929218e-2,   // 3fa555555555554b
	}
)

func horner(z float64, c *[6]float64) float64 {
	p := c[0]
	for _, a := range c[1:] {
		p = float64(p*z) + a
	}
	return p
}

// cosE is the cosine of x for |x| < 2**29; Larnv's arguments are at most 2*pi.
// Beyond that range, and for NaN and the infinities, it returns NaN: math.Cos
// computes the finite ones with a reduction that is not ported here.
func cosE(x float64) float64 {
	const (
		pi4A = 7.85398125648498535156e-1  // 3fe921fb40000000, Pi/4 split in three
		pi4B = 3.77489470793079817668e-8  // 3e64442d00000000
		pi4C = 2.69515142907905952645e-15 // 3ce8469898cc5170
	)
	x = math.Abs(x)
	if !(x < 1<<29) {
		return math.NaN()
	}
	// The octant. The product is rounded explicitly: the unsigned conversion
	// subtracts 2**63 on some processors, which would fuse with it.
	j := uint64(float64(x * (4 / math.Pi)))
	y := float64(j)
	if j&1 == 1 { // map zeros to the origin
		j++
		y++
	}
	j &= 7
	z := ((x - float64(y*pi4A)) - float64(y*pi4B)) - float64(y*pi4C)

	neg := false
	if j > 3 {
		j -= 4
		neg = !neg
	}
	if j > 1 {
		neg = !neg
	}
	zz := float64(z * z)
	if j == 1 || j == 2 {
		y = z + float64(float64(z*zz)*horner(zz, &cosSin))
	} else {
		y = 1.0 - float64(0.5*zz) + float64(float64(zz*zz)*horner(zz, &cosCos))
	}
	if neg {
		y = -y
	}
	return y
}
