package ref

import "math"

// The scaling of the default path of Syevr, a departure from dsyevr.f.
//
// dsyevr.f scales a matrix only up to RMIN = SQRT(SMLNUM) (or down to RMAX). The
// split criterion of dstebz.f (line 422) holds an off-diagonal entry e of the
// tridiagonal matrix to be zero when e**2 is below SAFEMN, whatever the diagonal:
// couplings up to sqrt(SAFEMN) are dropped, which is within eps*anrm only when
// anrm >= sqrt(SAFEMN)/eps (2**-459 in float64, 2**-40 in float32), well above
// RMIN. Below it, a subset of the spectrum (Stebz, Stein) is wrong far beyond the
// error bound. So the default path brings anrm into [1, 2) by a power of two,
// which is exact, whenever anrm is below that threshold or above RMAX.
//
// Above that threshold the inverse iteration of dstein.f still depends on the
// scale, block by block; that is dealt with per block, in stein.go.

// syevrScaleExp returns k such that anrm*2**k is in [1, 2) when the default path
// must scale the matrix, and 0 when it need not (or anrm is zero or not finite).
func syevrScaleExp[T Float](anrm, rmax T) int {
	if !(anrm > 0 && anrm-anrm == 0) {
		return 0
	}
	if lo := T(sqrt(SafeMin[T]()) / epsPrec[T]()); anrm >= lo && anrm <= rmax {
		return 0
	}
	return -math.Ilogb(float64(anrm))
}

// ldexpVec multiplies the elements of x by 2**k, exactly unless a result is
// subnormal or overflows. 2**k itself need not be representable.
func ldexpVec[T Float](x []T, k int) {
	for i, v := range x {
		x[i] = T(math.Ldexp(float64(v), k))
	}
}

// syevrScaleInterval scales the interval (vl, vu] by 2**k for a matrix of order n
// whose largest entry is then below 2, so that all its eigenvalues are in (-l, l),
// l = 4n. The ends are clamped beyond that range, where nothing is selected either
// way, so that they neither overflow nor meet; ends that underflow onto each other
// are moved one step apart, since Stebz refuses vl >= vu.
func syevrScaleInterval[T Float](vl, vu T, k, n int) (T, T) {
	l := T(4 * n)
	lo := T(math.Ldexp(float64(vl), k))
	hi := T(math.Ldexp(float64(vu), k))
	lo = max(min(lo, l), -2*l)
	hi = max(min(hi, 2*l), -l)
	if lo >= hi {
		hi = lo + max(T(math.Abs(float64(lo)))*epsPrec[T](), SafeMin[T]()*epsPrec[T]())
	}
	return lo, hi
}
