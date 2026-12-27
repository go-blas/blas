package ref

import "math"

// SyevrOrmNB is the block size DORMQL/DORMQR end with when DSYEVR calls DORMTR on
// ncols columns with the workspace a caller gets from the workspace query,
// LWORK = max((NB+1)*n, 26n), NB = 32 (dsyevr.f:430-432): DORMTR is left
// LLWRKN = LWORK - INDE + 1 = LWORK - 2n of it, and DORMQL lowers NB to
// (LLWRKN-TSIZE)/ncols, TSIZE = 65*64, when that is less than ncols*NB+TSIZE, or
// goes unblocked (NB < 2). n > 1.
func SyevrOrmNB(n, ncols int) int {
	const tsize = 65 * 64
	nb := NBORM
	lwork := max((32+1)*n, 26*n)
	llwrkn := lwork - 2*n
	nw := max(1, ncols)
	if nb > 1 && nb < n-1 && llwrkn < nw*nb+tsize {
		nb = (llwrkn - tsize) / nw
	}
	return nb
}

// Syevr is xSYEVR (dsyevr.f, LAPACK 3.12.0): the selected eigenvalues, and
// optionally the eigenvectors, of the symmetric matrix a. rng is 'A', 'V' (the
// half-open interval (vl, vu]) or 'I' (the indices il..iu, 1-based, increasing
// order). The matrix is reduced to tridiagonal form (Sytrd); all the eigenvalues
// are then found by Sterf (eigenvalues alone) or Stemr (the MRRR algorithm, with
// Ormtr applying the reflectors), a part of them by Stebz and, with the
// eigenvectors, Stein, which is also the fallback when Stemr fails. abstol is the
// absolute error tolerance of Stebz (it also decides, as in the reference,
// whether Stemr tries for relative accuracy). The arguments are valid, as the
// exported routines establish (n >= 1, a, w, z, isuppz long enough). a is
// destroyed; w (n) holds the m eigenvalues found in increasing order; when wantz,
// z (ldz x m) holds the eigenvectors and isuppz (2m) the supports of those Stemr
// computed. info is 0, or > 0 when Stein failed to converge for that many
// eigenvectors.
//
// ormNB(ncols) is the block size handed to Ormtr: the lapack package returns its
// seam, netlib SyevrOrmNB(n, ncols), the size the reference ends with.
//
// refScale keeps the scaling of dsyevr.f, with its domain: a part of the spectrum
// is accurate only when the largest entry of a is at least sqrt(safmin)/eps, and
// even then, with wantz, inverse iteration may fail (info > 0) on a block of the
// tridiagonal matrix whose norm is below 1 (see Stein). It is what netlib asks
// for; otherwise the scaling is that of syevr_scale.go and, in Stein, of each
// block.
func Syevr[T Float](kn *Kern[T], ormNB func(ncols int) int, refScale, wantz bool, rng byte, upper bool, n int, a []T, lda int, vl, vu T, il, iu int, abstol T, w, z []T, ldz int, isuppz []int) (m, info int) {
	alleig := rng == 'A'
	valeig := rng == 'V'
	if n == 1 {
		if alleig || rng == 'I' {
			m = 1
			w[0] = a[0]
		} else if vl < a[0] && vu >= a[0] {
			m = 1
			w[0] = a[0]
		}
		if wantz {
			z[0] = 1
			isuppz[0] = 1
			isuppz[1] = 1
		}
		return m, 0
	}
	// Get the machine constants.
	safmin := SafeMin[T]()
	eps := epsPrec[T]()
	smlnum := T(safmin / eps)
	bignum := T(1 / smlnum)
	rmin := sqrt(smlnum)
	rmax := fminF(sqrt(bignum), T(1/sqrt(sqrt(safmin))))

	// Scale the matrix to the allowable range, if necessary: by sigma as dsyevr.f
	// does (refScale), or by 2**k (syevr_scale.go).
	iscale := false
	abstll := abstol
	vll, vuu := vl, vu
	var sigma T
	k := 0
	anrm := Lansy(upper, n, a, lda)
	switch {
	case !refScale && anrm-anrm == 0:
		k = syevrScaleExp(anrm, rmax)
	case anrm > 0 && anrm < rmin:
		iscale = true
		sigma = T(rmin / anrm)
	case anrm > rmax:
		iscale = true
		sigma = T(rmax / anrm)
	}
	if iscale || k != 0 {
		for j := 1; j <= n; j++ {
			col := a[(j-1)*lda : (j-1)*lda+j] // the upper triangle
			if !upper {
				col = a[(j-1)+(j-1)*lda : (j-1)*lda+n]
			}
			if iscale {
				Scal(len(col), sigma, col, 1)
			} else {
				ldexpVec(col, k)
			}
		}
	}
	if iscale {
		if abstol > 0 {
			abstll = T(abstol * sigma)
		}
		if valeig {
			vll = T(vl * sigma)
			vuu = T(vu * sigma)
		}
	}
	if k != 0 {
		if abstol > 0 {
			abstll = min(T(math.Ldexp(float64(abstol), k)), T(4*n))
		}
		if valeig {
			vll, vuu = syevrScaleInterval(vl, vu, k, n)
		}
	}

	// Reduce the symmetric matrix to tridiagonal form.
	d := make([]T, n)
	e := make([]T, n)
	tau := make([]T, n)
	Sytrd(kn, NBTRD, NXTRD, upper, n, a, lda, d, e, tau)

	done := false
	// All the eigenvalues: Sterf, or Stemr and Ormtr.
	if alleig || (rng == 'I' && il == 1 && iu == n) {
		ee := make([]T, n)
		if !wantz {
			copy(w[:n], d)
			copy(ee[:n-1], e[:n-1])
			info = Sterf(n, w, ee)
		} else {
			copy(ee[:n-1], e[:n-1])
			dd := make([]T, n)
			copy(dd, d)
			tryrac := abstol <= T(T(2*T(n))*eps)
			m, info = Stemr(true, 'A', n, dd, ee, vl, vu, il, iu, w, z, ldz, isuppz, tryrac)
			// Apply the orthogonal matrix of the reduction to the eigenvectors.
			if info == 0 && m > 0 {
				Ormtr(kn, ormNB(m), true, upper, true, n, m, a, lda, tau, z, ldz)
			}
		}
		if info == 0 {
			m = n
			done = true
		} else {
			info = 0
		}
	}
	if !done {
		// Otherwise Stebz and, with the eigenvectors, Stein; also when Stemr
		// fails.
		irange := 1
		switch rng {
		case 'V':
			irange = 2
		case 'I':
			irange = 3
		}
		iblock := make([]int, n)
		isplit := make([]int, n)
		m, _, info = Stebz(irange, wantz, n, vll, vuu, il, iu, abstll, d, e, w, iblock, isplit)
		if wantz {
			ifail := make([]int, n)
			info = stein(!refScale, n, d, e, m, w, iblock, isplit, z, ldz, ifail)
			if info < 0 {
				// A departure: dsyevr.f passes DSTEIN's negative INFO through
				// (after its XERBLA message). Only a non-finite matrix gets
				// here (Stebz then returns blocks out of order); it is reported
				// as the failure of all the m eigenvectors, so that a negative
				// info remains the sign of an illegal argument.
				info = max(m, 1)
			}
			if m > 0 {
				Ormtr(kn, ormNB(m), true, upper, true, n, m, a, lda, tau, z, ldz)
			}
		}
	}
	// If the matrix was scaled, rescale the eigenvalues.
	if iscale {
		imax := m
		if info != 0 {
			// A departure: dsyevr.f has IMAX = INFO - 1, which exceeds m (and
			// w) when Stebz fails with info > m.
			imax = max(0, min(m, info-1))
		}
		Scal(imax, T(1/sigma), w, 1)
	}
	// A departure: all the m eigenvalues are rescaled, also when Stein failed
	// (its failure concerns vectors).
	if k != 0 {
		ldexpVec(w[:m], -k)
	}
	// Sort the eigenvalues, with the eigenvectors, if they are not in order.
	if wantz {
		for j := 1; j <= m-1; j++ {
			i := 0
			tmp1 := w[j-1]
			for jj := j + 1; jj <= m; jj++ {
				if w[jj-1] < tmp1 {
					i = jj
					tmp1 = w[jj-1]
				}
			}
			if i != 0 {
				w[i-1] = w[j-1]
				w[j-1] = tmp1
				Swap(n, z[(i-1)*ldz:], 1, z[(j-1)*ldz:], 1)
			}
		}
	}
	return m, info
}
