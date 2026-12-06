package ref

// Stemr is xSTEMR (dstemr.f, LAPACK 3.12.0): the selected eigenvalues, and
// optionally the eigenvectors, of the symmetric tridiagonal matrix with
// diagonal d (n) and off-diagonal e (n; e[0:n-1] is the off-diagonal, the last
// element is scratch) by the MRRR algorithm (Larre, Larrv). rng is 'A', 'V'
// (the half-open interval (vl, vu]) or 'I' (the indices il..iu, 1-based). d and
// e are destroyed. w (n) receives the m eigenvalues in increasing order; when
// wantz, z (ldz x m, ldz >= n) the eigenvectors and isuppz (2m) their
// supports. tryrac asks for eigenvalues of high relative accuracy when the
// matrix warrants it (Larrr).
//
// The arguments are validated by the caller (Syevr); the workspace query and
// the NZC argument of the reference (the number of columns of z the caller
// provides, checked against the number needed) are the caller's concern. info
// is 0, 10+|i| (Larre failed with i), 20+|i| (Larrv failed with i) or 3 (the
// sort failed).
func Stemr[T Float](wantz bool, rng byte, n int, d, e []T, vl, vu T, il, iu int, w []T, z []T, ldz int, isuppz []int, tryrac bool) (m, info int) {
	const minrgp = 1e-3
	alleig := rng == 'A'
	valeig := rng == 'V'
	indeig := rng == 'I'
	var wl, wu T
	var iil, iiu int
	nsplit := 0
	laeswap := false
	if valeig {
		wl = vl
		wu = vu
	} else if indeig {
		iil = il
		iiu = iu
	}
	safmin := SafeMin[T]()
	eps := epsPrec[T]()
	smlnum := T(safmin / eps)
	bignum := T(1 / smlnum)
	rmin := sqrt(smlnum)
	rmax := fminF(sqrt(bignum), T(1/sqrt(sqrt(safmin))))

	// Handle n = 0, 1 and 2 immediately.
	m = 0
	if n == 0 {
		return 0, 0
	}
	if n == 1 {
		if alleig || indeig {
			m = 1
			w[0] = d[0]
		} else if wl < d[0] && wu >= d[0] {
			m = 1
			w[0] = d[0]
		}
		if wantz {
			z[0] = 1
			isuppz[0] = 1
			isuppz[1] = 1
		}
		return m, 0
	}
	if n == 2 {
		var r1, r2, cs, sn T
		if !wantz {
			r1, r2 = Lae2(d[0], e[0], d[1])
		} else {
			r1, r2, cs, sn = Laev2(d[0], e[0], d[1])
		}
		// Lae2 and Laev2 return |r1| >= |r2|; the code below needs r1 >= r2.
		if r1 < r2 {
			e[1] = r1
			r1 = r2
			r2 = e[1]
			laeswap = true
		}
		supp := func(mm int) {
			if sn != 0 {
				if cs != 0 {
					isuppz[2*mm-2] = 1
					isuppz[2*mm-1] = 2
				} else {
					isuppz[2*mm-2] = 1
					isuppz[2*mm-1] = 1
				}
			} else {
				isuppz[2*mm-2] = 2
				isuppz[2*mm-1] = 2
			}
		}
		if alleig || (valeig && r2 > wl && r2 <= wu) || (indeig && iil == 1) {
			m++
			w[m-1] = r2
			if wantz {
				if laeswap {
					z[(m-1)*ldz] = cs
					z[1+(m-1)*ldz] = sn
				} else {
					z[(m-1)*ldz] = -sn
					z[1+(m-1)*ldz] = cs
				}
				supp(m)
			}
		}
		if alleig || (valeig && r1 > wl && r1 <= wu) || (indeig && iiu == 2) {
			m++
			w[m-1] = r1
			if wantz {
				if laeswap {
					z[(m-1)*ldz] = -sn
					z[1+(m-1)*ldz] = cs
				} else {
					z[(m-1)*ldz] = cs
					z[1+(m-1)*ldz] = sn
				}
				supp(m)
			}
		}
	} else {
		// General n.
		work := make([]T, 18*n)
		iwork := make([]int, 10*n)
		indgrs := 1
		inderr := 2*n + 1
		indgp := 3*n + 1
		indd := 4*n + 1
		inde2 := 5*n + 1
		indwrk := 6*n + 1
		iinspl := 1
		iindbl := n + 1
		iindw := 2*n + 1
		iindwk := 3*n + 1

		// Scale the matrix to the range related to PIVMIN, if necessary.
		scale := T(1)
		tnrm := Lanst(n, d, e)
		if tnrm > 0 && tnrm < rmin {
			scale = T(rmin / tnrm)
		} else if tnrm > rmax {
			scale = T(rmax / tnrm)
		}
		if scale != 1 {
			Scal(n, scale, d, 1)
			Scal(n-1, scale, e, 1)
			tnrm = T(tnrm * scale)
			if valeig {
				wl = T(wl * scale)
				wu = T(wu * scale)
			}
		}
		// THRESH is the splitting parameter of Larre: negative forces the
		// absolute criterion, positive the one that preserves relative accuracy.
		iinfo := -1
		if tryrac {
			iinfo = Larrr(n, d, e)
		}
		var thresh T
		if iinfo == 0 {
			thresh = eps
		} else {
			thresh = -eps
			tryrac = false
		}
		if tryrac {
			// Keep the original diagonal, needed for relative accuracy.
			copy(work[indd-1:indd-1+n], d[:n])
		}
		for j := 1; j <= n-1; j++ {
			work[inde2+j-2] = T(e[j-1] * e[j-1])
		}
		var rtol1, rtol2 T
		if !wantz {
			rtol1 = T(4 * eps)
			rtol2 = T(4 * eps)
		} else {
			rtol1 = sqrt(eps)
			rtol2 = fmaxF(T(sqrt(eps)*T(5e-3)), T(4*eps))
		}
		var pivmin T
		var lo, hi T
		nsplit, m, pivmin, lo, hi, iinfo = Larre(rng, n, wl, wu, iil, iiu, d, e, work[inde2-1:inde2-1+n], rtol1, rtol2, thresh, iwork[iinspl-1:iinspl-1+n], w, work[inderr-1:inderr-1+n], work[indgp-1:indgp-1+n], iwork[iindbl-1:iindbl-1+n], iwork[iindw-1:iindw-1+n], work[indgrs-1:indgrs-1+2*n], work[indwrk-1:], iwork[iindwk-1:])
		if iinfo != 0 {
			if iinfo < 0 {
				iinfo = -iinfo
			}
			return m, 10 + iinfo
		}
		// If rng is not 'V', Larre computes the bounds of the desired part of
		// the spectrum; all desired eigenvalues are in (wl, wu].
		wl, wu = lo, hi
		if wantz {
			iinfo = Larrv(n, wl, wu, d, e, pivmin, iwork[iinspl-1:iinspl-1+n], m, 1, m, T(minrgp), rtol1, rtol2, w, work[inderr-1:inderr-1+n], work[indgp-1:indgp-1+n], iwork[iindbl-1:iindbl-1+n], iwork[iindw-1:iindw-1+n], work[indgrs-1:indgrs-1+2*n], z, ldz, isuppz, work[indwrk-1:], iwork[iindwk-1:])
			if iinfo != 0 {
				if iinfo < 0 {
					iinfo = -iinfo
				}
				return m, 20 + iinfo
			}
		} else {
			// Larre returns the eigenvalues of the shifted representation;
			// apply the shifts to get those of the original matrix.
			for j := 1; j <= m; j++ {
				itmp := iwork[iindbl+j-2]
				w[j-1] = w[j-1] + e[iwork[iinspl+itmp-2]-1]
			}
		}
		if tryrac {
			// Refine the eigenvalues so that they are relatively accurate
			// with respect to the original matrix.
			ibegin := 1
			wbegin := 1
			for jblk := 1; jblk <= iwork[iindbl+m-2]; jblk++ {
				iend := iwork[iinspl+jblk-2]
				in := iend - ibegin + 1
				wend := wbegin - 1
				for wend < m && iwork[iindbl+wend-1] == jblk {
					wend++
				}
				if wend < wbegin {
					ibegin = iend + 1
					continue
				}
				offset := iwork[iindw+wbegin-2] - 1
				ifirst := iwork[iindw+wbegin-2]
				ilast := iwork[iindw+wend-2]
				rtol2 = T(4 * eps)
				if Larrj(in, work[indd+ibegin-2:], work[inde2+ibegin-2:], ifirst, ilast, rtol2, offset, w[wbegin-1:], work[inderr+wbegin-2:], work[indwrk-1:], iwork[iindwk-1:], pivmin, tnrm) != 0 {
					return m, 30 // a departure: dlarrj.f cannot fail (see Larrj)
				}
				ibegin = iend + 1
				wbegin = wend + 1
			}
		}
		// If the matrix was scaled, rescale the eigenvalues.
		if scale != 1 {
			Scal(m, T(1/scale), w, 1)
		}
	}

	// Sort the eigenvalues, with the eigenvectors, if they are not increasing.
	if nsplit > 1 || n == 2 {
		if !wantz {
			Lasrt(m, w)
		} else {
			for j := 1; j <= m-1; j++ {
				i := 0
				tmp := w[j-1]
				for jj := j + 1; jj <= m; jj++ {
					if w[jj-1] < tmp {
						i = jj
						tmp = w[jj-1]
					}
				}
				if i != 0 {
					w[i-1] = w[j-1]
					w[j-1] = tmp
					Swap(n, z[(i-1)*ldz:], 1, z[(j-1)*ldz:], 1)
					isuppz[2*i-2], isuppz[2*j-2] = isuppz[2*j-2], isuppz[2*i-2]
					isuppz[2*i-1], isuppz[2*j-1] = isuppz[2*j-1], isuppz[2*i-1]
				}
			}
		}
	}
	return m, 0
}
