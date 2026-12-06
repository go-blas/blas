package ref

// Larrd is xLARRD (dlarrd.f): the eigenvalues of the symmetric tridiagonal
// matrix (d, e, e2 = squared e, split into nsplit blocks ending at isplit)
// to the relative accuracy reltol by bisection. irange is 1 (all), 2 (the
// half-open interval (vl, vu]) or 3 (the indices il..iu); byBlock selects
// ORDER = 'B' (grouped by block) rather than 'E' (ordered). gers (2n) are the
// Gerschgorin intervals, pivmin the minimum pivot. On exit w (n), werr (n),
// iblock (n; negative for an eigenvalue that did not converge) and indexw
// (n, the index within the block) hold the m eigenvalues found; wl and wu
// bound them (wl < eigenvalues <= wu). work (4n) and iwork (3n) are scratch.
// info is 0, or 1 and 3 (bisection failed to converge), 2 and 3 (fewer
// eigenvalues than asked), 4 (the initial interval for irange 3 was too
// small), or -1..-7 (argument error, numbered as the reference).
func Larrd[T Float](irange int, byBlock bool, n int, vl, vu T, il, iu int, gers []T, reltol T, d, e, e2 []T, pivmin T, nsplit int, isplit []int, w, werr []T, iblock, indexw []int, work []T, iwork []int) (m int, wl, wu T, info int) {
	const (
		fudge  = 2
		allrng = 1
		valrng = 2
		indrng = 3
	)
	if n <= 0 {
		return 0, 0, 0, 0
	}
	switch {
	case irange <= 0 || irange > 3:
		return 0, 0, 0, -1
	case irange == valrng && vl >= vu:
		return 0, 0, 0, -5
	case irange == indrng && (il < 1 || il > max(1, n)):
		return 0, 0, 0, -6
	case irange == indrng && (iu < min(n, il) || iu > n):
		return 0, 0, 0, -7
	}
	toofew := false
	if irange == indrng && il == 1 && iu == n {
		irange = allrng
	}
	eps := epsPrec[T]()
	uflow := SafeMin[T]()
	if n == 1 {
		if irange == allrng || (irange == valrng && d[0] > vl && d[0] <= vu) || (irange == indrng && il == 1 && iu == 1) {
			m = 1
			w[0] = d[0]
			werr[0] = 0
			iblock[0] = 1
			indexw[0] = 1
		}
		return m, 0, 0, 0
	}
	gl := d[0]
	gu := d[0]
	for i := 1; i <= n; i++ {
		gl = fminF(gl, gers[2*i-2])
		gu = fmaxF(gu, gers[2*i-1])
	}
	tnorm := fmaxF(abs(gl), abs(gu))
	gl = T(gl-T(T(T(fudge*tnorm)*eps)*T(n))) - T(fudge*2*pivmin)
	gu = T(gu+T(T(T(fudge*tnorm)*eps)*T(n))) + T(fudge*2*pivmin)
	rtoli := reltol
	atoli := T(fudge*2*uflow) + T(fudge*2*pivmin)
	var wlu, wul T
	var nwl, nwu int
	switch irange {
	case indrng:
		itmax := itmaxFor(T(tnorm+pivmin), pivmin)
		work[n] = gl
		work[n+1] = gl
		work[n+2] = gu
		work[n+3] = gu
		work[n+4] = gl
		work[n+5] = gu
		iwork[0] = -1
		iwork[1] = -1
		iwork[2] = n + 1
		iwork[3] = n + 1
		iwork[4] = il - 1
		iwork[5] = iu
		_, iinfo := Laebz(3, itmax, n, 2, 2, atoli, rtoli, pivmin, d, e2, iwork[4:6], work[n:n+4], work[n+4:n+6], iwork[0:4])
		if failAt("larrd:indrng") {
			iinfo = 1
		}
		if iinfo != 0 {
			return 0, 0, 0, iinfo
		}
		if iwork[5] == iu {
			wl = work[n]
			wlu = work[n+2]
			nwl = iwork[0]
			wu = work[n+3]
			wul = work[n+1]
			nwu = iwork[3]
		} else {
			wl = work[n+1]
			wlu = work[n+3]
			nwl = iwork[1]
			wu = work[n+2]
			wul = work[n]
			nwu = iwork[2]
		}
		if nwl < 0 || nwl >= n || nwu < 1 || nwu > n {
			return 0, 0, 0, 4
		}
	case valrng:
		wl = vl
		wu = vu
	default:
		wl = gl
		wu = gu
	}
	// Loop over the blocks and recompute nwl and nwu.
	m = 0
	iend := 0
	nwl = 0
	nwu = 0
	for jblk := 1; jblk <= nsplit; jblk++ {
		ioff := iend
		ibegin := ioff + 1
		iend = isplit[jblk-1]
		in := iend - ioff
		if in == 1 {
			// 1x1 block.
			if wl >= d[ibegin-1]-pivmin {
				nwl++
			}
			if wu >= d[ibegin-1]-pivmin {
				nwu++
			}
			if irange == allrng || (wl < d[ibegin-1]-pivmin && wu >= d[ibegin-1]-pivmin) {
				m++
				w[m-1] = d[ibegin-1]
				werr[m-1] = 0
				iblock[m-1] = jblk
				indexw[m-1] = 1
			}
			continue
		}
		// General case, block of size in >= 2.
		gu = d[ibegin-1]
		gl = d[ibegin-1]
		for j := ibegin; j <= iend; j++ {
			gl = fminF(gl, gers[2*j-2])
			gu = fmaxF(gu, gers[2*j-1])
		}
		gl = T(gl-T(T(T(fudge*tnorm)*eps)*T(in))) - T(fudge*pivmin)
		gu = T(gu+T(T(T(fudge*tnorm)*eps)*T(in))) + T(fudge*pivmin)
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
		// Negcount of the initial interval boundaries gl and gu.
		work[n] = gl
		work[n+in] = gu
		bd := d[ibegin-1 : iend]
		be2 := e2[ibegin-1 : iend]
		// Laebz job 1 only counts: it cannot fail, so its info (0) is not read
		// (dlarrd.f tests it, dead code there too).
		im, _ := Laebz(1, 0, in, in, 1, atoli, rtoli, pivmin, bd, be2, nil, work[n:n+2*in], work[n+2*in:n+3*in], iwork[0:2*in])
		nwl += iwork[0]
		nwu += iwork[in]
		iwoff := m - iwork[0]
		// Compute the eigenvalues.
		itmax := itmaxFor(T(gu-gl)+pivmin, pivmin)
		iout, iinfo := Laebz(2, itmax, in, in, 1, atoli, rtoli, pivmin, bd, be2, nil, work[n:n+2*in], work[n+2*in:n+3*in], iwork[0:2*in])
		if failAt("larrd:eigenvalues") {
			iinfo = 1
		}
		if iinfo != 0 {
			return 0, 0, 0, iinfo
		}
		// Copy eigenvalues into w and iblock; -jblk marks the unconverged ones.
		for j := 1; j <= iout; j++ {
			tmp1 := T(0.5) * (work[j+n-1] + work[j+in+n-1])
			tmp2 := T(0.5) * abs(work[j+n-1]-work[j+in+n-1])
			// The reference tests j > iout-iinfo here to flag an unconverged
			// interval (-jblk, ncnvrg), but iinfo is 0 after the return above,
			// so the branch is dead and is not ported: the guard is its only trace.
			ib := jblk
			for je := iwork[j-1] + 1 + iwoff; je <= iwork[j+in-1]+iwoff; je++ {
				w[je-1] = tmp1
				werr[je-1] = tmp2
				indexw[je-1] = je - iwoff
				iblock[je-1] = ib
			}
		}
		m += im
	}
	// If irange = 3, (wl, wu) contains eigenvalues nwl+1..nwu; discard extras.
	if irange == indrng {
		idiscl := il - 1 - nwl
		idiscu := nwu - iu
		if idiscl > 0 {
			im := 0
			for je := 1; je <= m; je++ {
				if w[je-1] <= wlu && idiscl > 0 {
					idiscl--
				} else {
					im++
					w[im-1] = w[je-1]
					werr[im-1] = werr[je-1]
					indexw[im-1] = indexw[je-1]
					iblock[im-1] = iblock[je-1]
				}
			}
			m = im
		}
		if idiscu > 0 {
			im := m + 1
			for je := m; je >= 1; je-- {
				if w[je-1] >= wul && idiscu > 0 {
					idiscu--
				} else {
					im--
					w[im-1] = w[je-1]
					werr[im-1] = werr[je-1]
					indexw[im-1] = indexw[je-1]
					iblock[im-1] = iblock[je-1]
				}
			}
			jee := 0
			for je := im; je <= m; je++ {
				jee++
				w[jee-1] = w[je-1]
				werr[jee-1] = werr[je-1]
				indexw[jee-1] = indexw[je-1]
				iblock[jee-1] = iblock[je-1]
			}
			m = m - im + 1
		}
		if failAt("larrd:undiscarded") {
			idiscl, idiscu = 1, 1 // as if the extras had not all been found
		}
		if failAt("larrd:overcount") {
			idiscl = -1 // as if fewer than il-1 eigenvalues lay below wl
		}
		if idiscl > 0 || idiscu > 0 {
			// Bad arithmetic: kill off the smallest idiscl / largest idiscu.
			if idiscl > 0 {
				wkill := wu
				for jdisc := 1; jdisc <= idiscl; jdisc++ {
					iw := 0
					for je := 1; je <= m; je++ {
						if iblock[je-1] != 0 && (w[je-1] < wkill || iw == 0) {
							iw = je
							wkill = w[je-1]
						}
					}
					iblock[iw-1] = 0
				}
			}
			if idiscu > 0 {
				wkill := wl
				for jdisc := 1; jdisc <= idiscu; jdisc++ {
					iw := 0
					for je := 1; je <= m; je++ {
						if iblock[je-1] != 0 && (w[je-1] >= wkill || iw == 0) {
							iw = je
							wkill = w[je-1]
						}
					}
					iblock[iw-1] = 0
				}
			}
			im := 0
			for je := 1; je <= m; je++ {
				if iblock[je-1] != 0 {
					im++
					w[im-1] = w[je-1]
					werr[im-1] = werr[je-1]
					indexw[im-1] = indexw[je-1]
					iblock[im-1] = iblock[je-1]
				}
			}
			m = im
		}
		if idiscl < 0 || idiscu < 0 {
			toofew = true
		}
	}
	if (irange == allrng && m != n) || (irange == indrng && m != iu-il+1) {
		toofew = true
	}
	// ORDER = 'E': sort the eigenvalues from smallest to largest.
	if !byBlock && nsplit > 1 {
		for je := 1; je <= m-1; je++ {
			ie := 0
			tmp1 := w[je-1]
			for j := je + 1; j <= m; j++ {
				if w[j-1] < tmp1 {
					ie = j
					tmp1 = w[j-1]
				}
			}
			if ie != 0 {
				tmp2 := werr[ie-1]
				itmp1 := iblock[ie-1]
				itmp2 := indexw[ie-1]
				w[ie-1] = w[je-1]
				werr[ie-1] = werr[je-1]
				iblock[ie-1] = iblock[je-1]
				indexw[ie-1] = indexw[je-1]
				w[je-1] = tmp1
				werr[je-1] = tmp2
				iblock[je-1] = itmp1
				indexw[je-1] = itmp2
			}
		}
	}
	info = 0
	if toofew {
		info += 2
	}
	return m, wl, wu, info
}
