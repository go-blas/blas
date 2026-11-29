package ref

import "math"

// fminF is the Fortran MIN of two reals as gfortran compiles it: a NaN argument
// is ignored (see fmaxF).
func fminF[T Float](a, b T) T {
	if a != a || b < a {
		return b
	}
	return a
}

// itmaxFor is the reference's INT((LOG(hi)-LOG(lo))/LOG(2)) + 2, the bisection
// step count that halves an interval of width hi down to lo. The reference takes
// INT of whatever the quotient is; a NaN or an infinite one (a NaN or infinite
// matrix entry) is undefined there and a wrapped negative or huge count here, so
// the quotient is clamped to [0, 2200], more steps than any finite interval of
// either precision can need (2**11 > the binary exponent range of float64). It is
// computed in float64 for both precisions: it is a count, and the only values it
// can change are those at an exact power of two.
func itmaxFor[T Float](hi, lo T) int {
	q := (math.Log(float64(hi)) - math.Log(float64(lo))) / math.Log(2)
	if !(q >= 0) { // NaN or negative
		q = 0
	}
	return int(min(q, 2200)) + 2
}

// Laebz is xLAEBZ (dlaebz.f/slaebz.f, 3.12.0) for the serial loop, the only one
// xSTEBZ reaches: ilaenv's block size for it is 1, and xSTEBZ turns a block size
// of at most 1 into 0, so the vectorized loop (nbmin > 0) of the reference is
// dead code and is not ported. ijob is 1 (count the eigenvalues in each of the
// minp starting intervals), 2 (bisect each until it is narrower than
// max(abstol, pivmin, reltol*max|endpoint|) or holds no eigenvalue, appending
// the upper half of a split interval to the queue) or 3 (bisect each towards the
// eigenvalue number nval[i]). d is the diagonal, e2 the squares of the
// off-diagonals (zero where the matrix is split). ab holds the intervals' lower
// ends in ab[0:mmax] and upper ends in ab[mmax:2*mmax], nab the numbers of
// eigenvalues below them likewise, c the midpoints.
//
// It returns mout and info as the reference does: for ijob 1 mout is the number
// of eigenvalues in the intervals; otherwise, with kf the first interval not
// converged and kl the last, mout is kl and info is max(kl+1-kf, 0), the number
// of intervals that did not converge in nitmax steps, or mmax+1 when the queue
// outgrew mmax, which leaves mout at the length it had reached (the reference
// leaves it unset).
func Laebz[T Float](ijob, nitmax, n, mmax, minp int, abstol, reltol, pivmin T, d, e2 []T, nval []int, ab, c []T, nab []int) (mout, info int) {
	if ijob == 1 {
		for ji := 0; ji < minp; ji++ {
			for jp := 0; jp < 2; jp++ {
				tmp1 := d[0] - ab[ji+jp*mmax]
				if abs(tmp1) < pivmin {
					tmp1 = -pivmin
				}
				cnt := 0
				if tmp1 <= 0 {
					cnt = 1
				}
				for j := 1; j < n; j++ {
					tmp1 = T(d[j]-T(e2[j-1]/tmp1)) - ab[ji+jp*mmax]
					if abs(tmp1) < pivmin {
						tmp1 = -pivmin
					}
					if tmp1 <= 0 {
						cnt++
					}
				}
				nab[ji+jp*mmax] = cnt
			}
			mout += nab[ji+mmax] - nab[ji]
		}
		return mout, 0
	}
	// Intervals 0..kf-1 have converged, kf..kl-1 still need refining.
	kf, kl := 0, minp
	if ijob == 2 {
		for ji := 0; ji < minp; ji++ {
			c[ji] = T(0.5 * T(ab[ji]+ab[ji+mmax]))
		}
	}
	for jit := 0; jit < nitmax; jit++ {
		klnew := kl
		for ji := kf; ji < kl; ji++ {
			// Compute N(w), the number of eigenvalues less than w.
			tmp1 := c[ji]
			tmp2 := d[0] - tmp1
			itmp1 := 0
			if tmp2 <= pivmin {
				itmp1 = 1
				tmp2 = fminF(tmp2, -pivmin)
			}
			for j := 1; j < n; j++ {
				tmp2 = T(d[j]-T(e2[j-1]/tmp2)) - tmp1
				if tmp2 <= pivmin {
					itmp1++
					tmp2 = fminF(tmp2, -pivmin)
				}
			}
			if ijob <= 2 {
				// Choose all intervals containing eigenvalues, N(w) kept monotone.
				itmp1 = min(nab[ji+mmax], max(nab[ji], itmp1))
				// Update the queue: add the upper half if both halves hold eigenvalues.
				switch {
				case itmp1 == nab[ji+mmax]:
					ab[ji+mmax] = tmp1
				case itmp1 == nab[ji]:
					ab[ji] = tmp1
				case klnew < mmax:
					ab[klnew+mmax] = ab[ji+mmax]
					nab[klnew+mmax] = nab[ji+mmax]
					ab[klnew] = tmp1
					nab[klnew] = itmp1
					ab[ji+mmax] = tmp1
					nab[ji+mmax] = itmp1
					klnew++
				default:
					return klnew, mmax + 1
				}
			} else {
				// Binary search: keep only the half with N(w) = nval.
				if itmp1 <= nval[ji] {
					ab[ji] = tmp1
					nab[ji] = itmp1
				}
				if itmp1 >= nval[ji] {
					ab[ji+mmax] = tmp1
					nab[ji+mmax] = itmp1
				}
			}
		}
		kl = klnew
		// Check for convergence.
		kfnew := kf
		for ji := kf; ji < kl; ji++ {
			tmp1 := abs(ab[ji+mmax] - ab[ji])
			tmp2 := fmaxF(abs(ab[ji+mmax]), abs(ab[ji]))
			if tmp1 < fmaxF(fmaxF(abstol, pivmin), T(reltol*tmp2)) || nab[ji] >= nab[ji+mmax] {
				// Converged: swap with position kfnew, then increment it.
				if ji > kfnew {
					ab[ji], ab[kfnew] = ab[kfnew], ab[ji]
					ab[ji+mmax], ab[kfnew+mmax] = ab[kfnew+mmax], ab[ji+mmax]
					nab[ji], nab[kfnew] = nab[kfnew], nab[ji]
					nab[ji+mmax], nab[kfnew+mmax] = nab[kfnew+mmax], nab[ji+mmax]
					if ijob == 3 {
						nval[ji], nval[kfnew] = nval[kfnew], nval[ji]
					}
				}
				kfnew++
			}
		}
		kf = kfnew
		// Choose midpoints.
		for ji := kf; ji < kl; ji++ {
			c[ji] = T(0.5 * T(ab[ji]+ab[ji+mmax]))
		}
		// If no more intervals to refine, quit.
		if kf >= kl {
			break
		}
	}
	return kl, max(kl-kf, 0)
}

// Stebz is xSTEBZ (dstebz.f/sstebz.f, 3.12.0): the eigenvalues of the symmetric
// tridiagonal matrix with diagonal d[0:n] and off-diagonal e[0:n-1] by bisection
// on the Sturm count (Laebz). irange is 1 (all), 2 (those in (vl, vu]) or 3
// (the il-th to the iu-th, 1-based, in increasing order); byBlock is ORDER 'B'
// (grouped by the unreduced block they belong to, increasing within a block)
// instead of 'E' (increasing overall). abstol <= 0 means the default
// ulp*||T||. The arguments are valid, as package check establishes for the
// exported routines.
//
// w[0:m] receives the eigenvalues and iblock[0:m] the 1-based number of the
// block of each, negated for one whose bisection did not converge in the
// reference's step limit; isplit[0:nsplit] the 1-based last index of each block.
// w and iblock hold n elements, isplit n. info is 0, 1 (some eigenvalue did not
// converge), 2 (fewer eigenvalues than il..iu asked for were found) or 3 (both),
// or 4 when the index search of irange 3 ended on an impossible interval, in
// which case nothing is returned.
func Stebz[T Float](irange int, byBlock bool, n int, vl, vu T, il, iu int, abstol T, d, e []T, w []T, iblock, isplit []int) (m, nsplit, info int) {
	if n == 0 {
		return 0, 0, 0
	}
	if irange == 3 && il == 1 && iu == n {
		irange = 1
	}
	ulp := epsPrec[T]()
	safemn := SafeMin[T]()
	rtoli := T(ulp * 2)
	if n == 1 {
		isplit[0] = 1
		if irange == 2 && (vl >= d[0] || vu < d[0]) {
			return 0, 1, 0
		}
		w[0] = d[0]
		iblock[0] = 1
		return 1, 1, 0
	}
	// Compute the splitting points.
	var fudge T = 2.1
	work := make([]T, n) // the squares of the off-diagonals, 0 where split
	nsplit = 1
	pivmin := T(1)
	for j := 2; j <= n; j++ {
		tmp1 := T(e[j-2] * e[j-2])
		if T(T(abs(T(d[j-1]*d[j-2]))*T(ulp*ulp))+safemn) > tmp1 {
			isplit[nsplit-1] = j - 1
			nsplit++
			work[j-2] = 0
		} else {
			work[j-2] = tmp1
			pivmin = fmaxF(pivmin, tmp1)
		}
	}
	isplit[nsplit-1] = n
	pivmin = T(pivmin * safemn)

	// The interval and atoli.
	var atoli, wl, wu, wlu, wul T
	var nwl, nwu int
	if irange == 3 {
		// Gershgorin interval of the whole (split) matrix, then a bisection to
		// the interval holding eigenvalues il to iu.
		gu, gl := d[0], d[0]
		tmp1 := T(0)
		for j := 0; j < n-1; j++ {
			tmp2 := sqrt(work[j])
			gu = fmaxF(gu, T(T(d[j]+tmp1)+tmp2))
			gl = fminF(gl, T(T(d[j]-tmp1)-tmp2))
			tmp1 = tmp2
		}
		gu = fmaxF(gu, T(d[n-1]+tmp1))
		gl = fminF(gl, T(d[n-1]-tmp1))
		tnorm := fmaxF(abs(gl), abs(gu))
		gl = T(gl-T(T(T(fudge*tnorm)*ulp)*T(n))) - T(T(fudge*2)*pivmin)
		gu = T(gu+T(T(T(fudge*tnorm)*ulp)*T(n))) + T(fudge*pivmin)
		itmax := itmaxFor(T(tnorm+pivmin), pivmin)
		atoli = abstol
		if abstol <= 0 {
			atoli = T(ulp * tnorm)
		}
		ab := []T{gl, gl, gu, gu}
		c := []T{gl, gu}
		nab := []int{-1, -1, n + 1, n + 1}
		nval := []int{il - 1, iu}
		Laebz(3, itmax, n, 2, 2, atoli, rtoli, pivmin, d, work, nval, ab, c, nab)
		if nval[1] == iu {
			wl, wlu, nwl = ab[0], ab[2], nab[0]
			wu, wul, nwu = ab[3], ab[1], nab[3]
		} else {
			wl, wlu, nwl = ab[1], ab[3], nab[1]
			wu, wul, nwu = ab[2], ab[0], nab[2]
		}
		if nwl < 0 || nwl >= n || nwu < 1 || nwu > n {
			return 0, nsplit, 4
		}
	} else if irange == 2 {
		// The reference also sets atoli here from the norm of T, and sets it again
		// from the block's own Gershgorin interval before any use: not ported.
		wl, wu = vl, vu
	}

	// Find the eigenvalues, block by block, and recompute nwl and nwu: the
	// numbers of eigenvalues <= wl and <= wu.
	nwl, nwu = 0, 0
	ncnvrg, toofew := false, false
	iend := 0
	ab := make([]T, 2*n)
	c := make([]T, n)
	nab := make([]int, 2*n)
	for jb := 1; jb <= nsplit; jb++ {
		ioff := iend
		ibegin := ioff + 1
		iend = isplit[jb-1]
		in := iend - ioff
		if in == 1 {
			// A block of order 1.
			dd := d[ibegin-1]
			if irange == 1 || wl >= dd-pivmin {
				nwl++
			}
			if irange == 1 || wu >= dd-pivmin {
				nwu++
			}
			if irange == 1 || (wl < dd-pivmin && wu >= dd-pivmin) {
				w[m] = dd
				iblock[m] = jb
				m++
			}
			continue
		}
		// The Gershgorin interval of the block is the initial interval.
		gu, gl := d[ibegin-1], d[ibegin-1]
		tmp1 := T(0)
		for j := ibegin; j <= iend-1; j++ {
			tmp2 := abs(e[j-1])
			gu = fmaxF(gu, T(T(d[j-1]+tmp1)+tmp2))
			gl = fminF(gl, T(T(d[j-1]-tmp1)-tmp2))
			tmp1 = tmp2
		}
		gu = fmaxF(gu, T(d[iend-1]+tmp1))
		gl = fminF(gl, T(d[iend-1]-tmp1))
		bnorm := fmaxF(abs(gl), abs(gu))
		gl = T(gl-T(T(T(fudge*bnorm)*ulp)*T(in))) - T(fudge*pivmin)
		gu = T(gu+T(T(T(fudge*bnorm)*ulp)*T(in))) + T(fudge*pivmin)
		if abstol <= 0 {
			atoli = T(ulp * fmaxF(abs(gl), abs(gu)))
		} else {
			atoli = abstol
		}
		if irange > 1 {
			if gu < wl {
				nwl += in
				nwu += in
				continue
			}
			gl = fmaxF(gl, wl)
			gu = fminF(gu, wu)
			if gl >= gu {
				continue
			}
		}
		// Set up the initial interval and count the eigenvalues in it.
		bab, bnab := ab[:2*in], nab[:2*in]
		bab[0], bab[in] = gl, gu
		im, _ := Laebz(1, 0, in, in, 1, atoli, rtoli, pivmin, d[ibegin-1:], work[ibegin-1:], nil, bab, c[:in], bnab)
		nwl += bnab[0]
		nwu += bnab[in]
		iwoff := m - bnab[0]
		// Compute the eigenvalues.
		itmax := itmaxFor(T(T(gu-gl)+pivmin), pivmin)
		iout, iinfo := Laebz(2, itmax, in, in, 1, atoli, rtoli, pivmin, d[ibegin-1:], work[ibegin-1:], nil, bab, c[:in], bnab)
		// Copy the eigenvalues into w and iblock, -jb for unconverged ones.
		for j := 1; j <= iout; j++ {
			mid := T(0.5 * T(bab[j-1]+bab[j-1+in]))
			ib := jb
			if j > iout-iinfo {
				ncnvrg = true
				ib = -jb
			}
			for je := bnab[j-1] + 1 + iwoff; je <= bnab[j-1+in]+iwoff; je++ {
				w[je-1] = mid
				iblock[je-1] = ib
			}
		}
		m += max(im, 0)
	}

	// For irange 3, (wl, wu] holds eigenvalues nwl+1..nwu: discard the extra ones.
	if irange == 3 {
		m, toofew = stebzDiscard(m, w, iblock, il, iu, nwl, nwu, wl, wlu, wul, wu)
	}

	// ORDER 'B' leaves the eigenvalues sorted by block; 'E' sorts them overall.
	if !byBlock && nsplit > 1 {
		for je := 0; je < m-1; je++ {
			ie := -1
			tmp1 := w[je]
			for j := je + 1; j < m; j++ {
				if w[j] < tmp1 {
					ie = j
					tmp1 = w[j]
				}
			}
			if ie >= 0 {
				itmp := iblock[ie]
				w[ie], iblock[ie] = w[je], iblock[je]
				w[je], iblock[je] = tmp1, itmp
			}
		}
	}
	if ncnvrg {
		info++
	}
	if toofew {
		info += 2
	}
	return m, nsplit, info
}

// stebzDiscard drops, for RANGE 'I', the eigenvalues of (wl, wu] beyond il..iu:
// the idiscl lowest (those at or below wlu) and the idiscu highest (at or above
// wul). When the count function was not monotone and too few were found that way,
// it kills the smallest and largest of those left. It returns the new count and
// whether too few eigenvalues remain (INFO += 2).
func stebzDiscard[T Float](m int, w []T, iblock []int, il, iu, nwl, nwu int, wl, wlu, wul, wu T) (int, bool) {
	idiscl := il - 1 - nwl
	idiscu := nwu - iu
	if idiscl > 0 || idiscu > 0 {
		imm := 0
		for je := 0; je < m; je++ {
			switch {
			case w[je] <= wlu && idiscl > 0:
				idiscl--
			case w[je] >= wul && idiscu > 0:
				idiscu--
			default:
				w[imm] = w[je]
				iblock[imm] = iblock[je]
				imm++
			}
		}
		m = imm
	}
	if idiscl > 0 || idiscu > 0 {
		if idiscl > 0 {
			wkill := wu
			for jdisc := 0; jdisc < idiscl; jdisc++ {
				iw := -1
				for je := 0; je < m; je++ {
					if iblock[je] != 0 && (w[je] < wkill || iw < 0) {
						iw = je
						wkill = w[je]
					}
				}
				if iw >= 0 {
					iblock[iw] = 0
				}
			}
		}
		if idiscu > 0 {
			wkill := wl
			for jdisc := 0; jdisc < idiscu; jdisc++ {
				iw := -1
				for je := 0; je < m; je++ {
					if iblock[je] != 0 && (w[je] > wkill || iw < 0) {
						iw = je
						wkill = w[je]
					}
				}
				if iw >= 0 {
					iblock[iw] = 0
				}
			}
		}
		imm := 0
		for je := 0; je < m; je++ {
			if iblock[je] != 0 {
				w[imm] = w[je]
				iblock[imm] = iblock[je]
				imm++
			}
		}
		m = imm
	}
	return m, idiscl < 0 || idiscu < 0
}
