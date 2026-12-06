package ref

// Larrf is xLARRF (dlarrf.f): given the representation L D L^T (d, l, ld = L*D)
// and the cluster of eigenvalue approximations w(clstrt..clend) (1-based, with
// gaps wgap and error bounds werr), it finds a shift sigma at one end of the
// cluster such that the shifted representation L+ D+ L+^T = L D L^T - sigma I
// (dplus, lplus) has no excessive element growth. work (2n) is scratch. info
// is 0 or 1 (failure: no representation satisfied the criteria).
func Larrf[T Float](n int, d, l, ld []T, clstrt, clend int, w, wgap, werr []T, spdiam, clgapl, clgapr, pivmin T, dplus, lplus, work []T) (sigma T, info int) {
	const (
		maxgrowth1 = 8
		maxgrowth2 = 8
		ktrymax    = 1
		sleft      = 1
		sright     = 2
	)
	if n <= 0 {
		return 0, 0
	}
	fact := T(2 * ktrymax)
	eps := epsPrec[T]()
	shift := 0
	forcer := false
	nofail := false
	clwdth := T(T(abs(w[clend-1]-w[clstrt-1])+werr[clend-1]) + werr[clstrt-1])
	avgap := T(clwdth / T(clend-clstrt))
	mingap := fminF(clgapl, clgapr)
	lsigma := fminF(w[clstrt-1], w[clend-1]) - werr[clstrt-1]
	rsigma := fmaxF(w[clstrt-1], w[clend-1]) + werr[clend-1]
	lsigma = lsigma - T(T(abs(lsigma)*4)*eps)
	rsigma = rsigma + T(T(abs(rsigma)*4)*eps)
	ldmax := T(T(0.25)*mingap) + T(2*pivmin)
	rdmax := T(T(0.25)*mingap) + T(2*pivmin)
	ldelta := T(fmaxF(avgap, wgap[clstrt-1]) / fact)
	rdelta := T(fmaxF(avgap, wgap[clend-2]) / fact)
	smlgrowth := T(1 / SafeMin[T]())
	fail := T(T(T(n-1)*mingap) / T(spdiam*eps))
	fail2 := T(T(T(n-1)*mingap) / T(spdiam*sqrt(eps)))
	bestshift := lsigma
	ktry := 0
	growthbound := T(maxgrowth1 * spdiam)
	indx := 0

	for {
		sawnan1 := false
		sawnan2 := false
		ldelta = fminF(ldmax, ldelta)
		rdelta = fminF(rdmax, rdelta)
		// Left end.
		s := -lsigma
		dplus[0] = d[0] + s
		if abs(dplus[0]) < pivmin {
			dplus[0] = -pivmin
			sawnan1 = true
		}
		max1 := abs(dplus[0])
		for i := 1; i <= n-1; i++ {
			lplus[i-1] = ld[i-1] / dplus[i-1]
			s = T(T(s*lplus[i-1])*l[i-1]) - lsigma
			dplus[i] = d[i] + s
			if abs(dplus[i]) < pivmin {
				dplus[i] = -pivmin
				sawnan1 = true
			}
			max1 = fmaxF(max1, abs(dplus[i]))
		}
		sawnan1 = sawnan1 || max1 != max1
		if forcer || (max1 <= growthbound && !sawnan1) {
			sigma = lsigma
			shift = sleft
			break
		}
		// Right end.
		s = -rsigma
		work[0] = d[0] + s
		if abs(work[0]) < pivmin {
			work[0] = -pivmin
			sawnan2 = true
		}
		max2 := abs(work[0])
		for i := 1; i <= n-1; i++ {
			work[n+i-1] = ld[i-1] / work[i-1]
			s = T(T(s*work[n+i-1])*l[i-1]) - rsigma
			work[i] = d[i] + s
			if abs(work[i]) < pivmin {
				work[i] = -pivmin
				sawnan2 = true
			}
			max2 = fmaxF(max2, abs(work[i]))
		}
		sawnan2 = sawnan2 || max2 != max2
		if forcer || (max2 <= growthbound && !sawnan2) {
			sigma = rsigma
			shift = sright
			break
		}
		// Both shifts led to too much element growth.
		accepted := false
		if !(sawnan1 && sawnan2) {
			if !sawnan1 {
				indx = 1
				if max1 <= smlgrowth {
					smlgrowth = max1
					bestshift = lsigma
				}
			}
			if !sawnan2 {
				if sawnan1 || max2 <= max1 {
					indx = 2
				}
				if max2 <= smlgrowth {
					smlgrowth = max2
					bestshift = rsigma
				}
			}
			dorrr1 := clwdth < T(mingap/128) && fminF(max1, max2) < fail2 && !sawnan1 && !sawnan2
			if dorrr1 {
				if indx == 1 {
					tmp := abs(dplus[n-1])
					znm2 := T(1)
					prod := T(1)
					oldp := T(1)
					for i := n - 1; i >= 1; i-- {
						if prod <= eps {
							prod = T(T(T(dplus[i]*work[n+i])/T(dplus[i-1]*work[n+i-1])) * oldp)
						} else {
							prod = T(prod * abs(work[n+i-1]))
						}
						oldp = prod
						znm2 = znm2 + T(prod*prod)
						tmp = fmaxF(tmp, abs(T(dplus[i-1]*prod)))
					}
					rrr1 := T(tmp / T(spdiam*sqrt(znm2)))
					if rrr1 <= maxgrowth2 {
						sigma = lsigma
						shift = sleft
						accepted = true
					}
				} else if indx == 2 {
					tmp := abs(work[n-1])
					znm2 := T(1)
					prod := T(1)
					oldp := T(1)
					for i := n - 1; i >= 1; i-- {
						if prod <= eps {
							prod = T(T(T(work[i]*lplus[i])/T(work[i-1]*lplus[i-1])) * oldp)
						} else {
							prod = T(prod * abs(lplus[i-1]))
						}
						oldp = prod
						znm2 = znm2 + T(prod*prod)
						tmp = fmaxF(tmp, abs(T(work[i-1]*prod)))
					}
					rrr2 := T(tmp / T(spdiam*sqrt(znm2)))
					if rrr2 <= maxgrowth2 {
						sigma = rsigma
						shift = sright
						accepted = true
					}
				}
			}
		}
		if accepted {
			break
		}
		if ktry < ktrymax {
			// Back off to the outside.
			lsigma = fmaxF(lsigma-ldelta, lsigma-ldmax)
			rsigma = fminF(rsigma+rdelta, rsigma+rdmax)
			ldelta = T(2 * ldelta)
			rdelta = T(2 * rdelta)
			ktry++
			continue
		}
		// Take the best representation found.
		if smlgrowth < fail || nofail {
			lsigma = bestshift
			rsigma = bestshift
			forcer = true
			continue
		}
		return sigma, 1
	}
	if shift == sright {
		copy(dplus[:n], work[:n])
		copy(lplus[:n-1], work[n:n+n-1])
	}
	return sigma, 0
}
