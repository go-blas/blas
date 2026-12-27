package ref

// Larra is xLARRA (dlarra.f): the splitting points of the symmetric
// tridiagonal matrix with diagonal d (n) and off-diagonal e (n-1), e2 (n-1)
// being its squares. A negative spltol selects the criterion on the absolute
// off-diagonal value |spltol|*tnrm, otherwise the criterion that guarantees
// relative accuracy. An off-diagonal that splits is set to zero in e and e2.
// isplit (n) receives the last row of each of the nsplit blocks.
func Larra[T Float](n int, d, e, e2 []T, spltol, tnrm T, isplit []int) (nsplit int) {
	nsplit = 1
	if n <= 0 {
		return nsplit
	}
	if spltol < 0 {
		// Criterion based on absolute off-diagonal value.
		tmp1 := T(abs(spltol) * tnrm)
		for i := 1; i <= n-1; i++ {
			if abs(e[i-1]) <= tmp1 {
				e[i-1] = 0
				e2[i-1] = 0
				isplit[nsplit-1] = i
				nsplit++
			}
		}
	} else {
		// Criterion that guarantees relative accuracy.
		for i := 1; i <= n-1; i++ {
			if abs(e[i-1]) <= T(T(spltol*sqrt(abs(d[i-1])))*sqrt(abs(d[i]))) {
				e[i-1] = 0
				e2[i-1] = 0
				isplit[nsplit-1] = i
				nsplit++
			}
		}
	}
	isplit[nsplit-1] = n
	return nsplit
}

// Larrc is xLARRC (dlarrc.f): the number of eigenvalues of the symmetric
// tridiagonal matrix T (matT: diagonal d, off-diagonal e) or of L D L^T (d is
// D, e is L) in the half-open interval (vl, vu], by two Sturm counts; lcnt and
// rcnt are the counts of eigenvalues at most vl and at most vu.
func Larrc[T Float](matT bool, n int, vl, vu T, d, e []T, pivmin T) (eigcnt, lcnt, rcnt int) {
	if n <= 0 {
		return 0, 0, 0
	}
	if matT {
		// Sturm sequence count on T.
		lpivot := d[0] - vl
		rpivot := d[0] - vu
		if lpivot <= 0 {
			lcnt++
		}
		if rpivot <= 0 {
			rcnt++
		}
		for i := 1; i <= n-1; i++ {
			tmp := T(e[i-1] * e[i-1])
			lpivot = T(d[i]-vl) - T(tmp/lpivot)
			rpivot = T(d[i]-vu) - T(tmp/rpivot)
			if lpivot <= 0 {
				lcnt++
			}
			if rpivot <= 0 {
				rcnt++
			}
		}
	} else {
		// Sturm sequence count on L D L^T.
		sl := -vl
		su := -vu
		for i := 1; i <= n-1; i++ {
			lpivot := d[i-1] + sl
			rpivot := d[i-1] + su
			if lpivot <= 0 {
				lcnt++
			}
			if rpivot <= 0 {
				rcnt++
			}
			tmp := T(T(e[i-1]*d[i-1]) * e[i-1])
			tmp2 := T(tmp / lpivot)
			if tmp2 == 0 {
				sl = tmp - vl
			} else {
				sl = T(sl*tmp2) - vl
			}
			tmp2 = T(tmp / rpivot)
			if tmp2 == 0 {
				su = tmp - vu
			} else {
				su = T(su*tmp2) - vu
			}
		}
		lpivot := d[n-1] + sl
		rpivot := d[n-1] + su
		if lpivot <= 0 {
			lcnt++
		}
		if rpivot <= 0 {
			rcnt++
		}
	}
	return rcnt - lcnt, lcnt, rcnt
}

// Larrk is xLARRK (dlarrk.f): the iw-th smallest eigenvalue of the symmetric
// tridiagonal matrix (diagonal d, squared off-diagonal e2) to the relative
// accuracy reltol by bisection on [gl, gu] widened by the fudge factor 2. It
// returns the eigenvalue w, its error bound werr and info = 0 (converged) or
// -1 (the step count was exhausted).
func Larrk[T Float](n, iw int, gl, gu T, d, e2 []T, pivmin, reltol T) (w, werr T, info int) {
	if n <= 0 {
		return 0, 0, 0
	}
	const fudge = 2
	eps := epsPrec[T]()
	tnorm := fmaxF(abs(gl), abs(gu))
	rtoli := reltol
	atoli := T(fudge * 2 * pivmin)
	itmax := itmaxFor(T(tnorm+pivmin), pivmin)
	info = -1
	left := T(gl-T(T(T(fudge*tnorm)*eps)*T(n))) - T(fudge*2*pivmin)
	right := T(gu+T(T(T(fudge*tnorm)*eps)*T(n))) + T(fudge*2*pivmin)
	it := 0
	for {
		// Check if interval converged or maximum number of iterations reached.
		tmp1 := abs(right - left)
		tmp2 := fmaxF(abs(right), abs(left))
		if tmp1 < fmaxF(fmaxF(atoli, pivmin), T(rtoli*tmp2)) {
			info = 0
			break
		}
		if it > itmax {
			break
		}
		// Count number of negative pivots for mid-point.
		it++
		mid := T(T(0.5) * (left + right)) // T(): no FMA in d-mid
		negcnt := 0
		tmp1 = d[0] - mid
		if abs(tmp1) < pivmin {
			tmp1 = -pivmin
		}
		if tmp1 <= 0 {
			negcnt++
		}
		for i := 2; i <= n; i++ {
			tmp1 = T(d[i-1]-T(e2[i-2]/tmp1)) - mid
			if abs(tmp1) < pivmin {
				tmp1 = -pivmin
			}
			if tmp1 <= 0 {
				negcnt++
			}
		}
		if negcnt >= iw {
			right = mid
		} else {
			left = mid
		}
	}
	w = T(0.5) * (left + right)
	werr = T(0.5) * abs(right-left)
	return w, werr, info
}

// Larrr is xLARRR (dlarrr.f): whether the symmetric tridiagonal matrix
// (diagonal d, off-diagonal e) is scaled diagonally dominant enough, with a
// relative condition number of at most 1000, for relative accuracy
// computations. It returns 0 when so and 1 otherwise.
func Larrr[T Float](n int, d, e []T) (info int) {
	if n <= 0 {
		return 0
	}
	const relcond = 0.999
	info = 1
	safmin := SafeMin[T]()
	eps := epsPrec[T]()
	smlnum := T(safmin / eps)
	rmin := sqrt(smlnum)
	offdig := T(0)
	tmp := sqrt(abs(d[0]))
	if tmp < rmin {
		return 1
	}
	for i := 2; i <= n; i++ {
		tmp2 := sqrt(abs(d[i-1]))
		if tmp2 < rmin {
			return 1
		}
		offdig2 := T(abs(e[i-2]) / T(tmp*tmp2))
		if offdig+offdig2 >= relcond {
			return 1
		}
		tmp = tmp2
		offdig = offdig2
	}
	return 0
}
