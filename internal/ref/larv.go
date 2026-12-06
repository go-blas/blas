package ref

// Laneg is xLANEG (dlaneg.f): the number of negative pivots of the twisted
// factorization L D L^T - sigma I = L+ D+ L+^T (rows 1..r-1) joined to
// U- D- U-^T (rows r..n) at twist index r, that is the Sturm count of
// L D L^T at sigma. d (n) is D, lld (n-1) the products L(i)^2 D(i). The count
// is done in blocks of 128 columns, a NaN in a block being redone with 1 for
// the 0/0 and inf/inf quotients (the reference's slow loop). pivmin is unused,
// as in the reference.
func Laneg[T Float](n int, d, lld []T, sigma, pivmin T, r int) int {
	const blklen = 128
	negcnt := 0
	// I) upper part: L D L^T - SIGMA I = L+ D+ L+^T
	t := -sigma
	for bj := 1; bj <= r-1; bj += blklen {
		neg1 := 0
		bsav := t
		hi := min(bj+blklen-1, r-1)
		for j := bj; j <= hi; j++ {
			dplus := d[j-1] + t
			if dplus < 0 {
				neg1++
			}
			tmp := T(t / dplus)
			t = T(T(tmp*lld[j-1]) - sigma)
		}
		if t != t {
			neg1 = 0
			t = bsav
			for j := bj; j <= hi; j++ {
				dplus := d[j-1] + t
				if dplus < 0 {
					neg1++
				}
				tmp := T(t / dplus)
				if tmp != tmp {
					tmp = 1
				}
				t = T(T(tmp*lld[j-1]) - sigma)
			}
		}
		negcnt += neg1
	}
	// II) lower part: L D L^T - SIGMA I = U- D- U-^T
	p := d[n-1] - sigma
	for bj := n - 1; bj >= r; bj -= blklen {
		neg2 := 0
		bsav := p
		lo := max(bj-blklen+1, r)
		for j := bj; j >= lo; j-- {
			dminus := lld[j-1] + p
			if dminus < 0 {
				neg2++
			}
			tmp := T(p / dminus)
			p = T(T(tmp*d[j-1]) - sigma)
		}
		if p != p {
			neg2 = 0
			p = bsav
			for j := bj; j >= lo; j-- {
				dminus := lld[j-1] + p
				if dminus < 0 {
					neg2++
				}
				tmp := T(p / dminus)
				if tmp != tmp {
					tmp = 1
				}
				p = T(T(tmp*d[j-1]) - sigma)
			}
		}
		negcnt += neg2
	}
	// III) Twist index; T was shifted by SIGMA initially.
	gamma := T(t+sigma) + p
	if gamma < 0 {
		negcnt++
	}
	return negcnt
}

// Lar1v is xLAR1V (dlar1v.f): the eigenvector of L D L^T - lambda I (of order
// n, the block b1..bn of it) by the twisted factorization, the twist index r
// being chosen (when r = 0 on entry) where the inverse is largest. z receives
// the vector, indexed 1..n (z[i-1]); isuppz (2) its support. d (n), l (n-1),
// ld (n-1) and lld (n-1) are D, L, L*D and L*L*D. work has 4n elements.
// negcnt is the Sturm count if wantnc, else -1. It returns negcnt, ztz,
// mingma, r, nrminv, resid and rqcorr.
func Lar1v[T Float](n, b1, bn int, lambda T, d, l, ld, lld []T, pivmin, gaptol T, z []T, wantnc bool, isuppz []int, r int, work []T) (negcnt int, ztz, mingma T, rout int, nrminv, resid, rqcorr T) {
	eps := epsPrec[T]()
	r1, r2 := r, r
	if r == 0 {
		r1, r2 = b1, bn
	}
	// Storage: LPLUS at 0, UMINUS at n, S at 2n+1 (1-based), P at 3n+1.
	indlpl := 0
	indumn := n
	inds := 2*n + 1
	indp := 3*n + 1
	// work(k) is work[k-1].
	w := func(k int) *T { return &work[k-1] }
	if b1 == 1 {
		*w(inds) = 0
	} else {
		*w(inds + b1 - 1) = lld[b1-2]
	}
	// Compute the stationary transform (using the differential form) until the
	// index R2.
	neg1 := 0
	s := *w(inds + b1 - 1) - lambda
	for i := b1; i <= r1-1; i++ {
		dplus := d[i-1] + s
		*w(indlpl + i) = ld[i-1] / dplus
		if dplus < 0 {
			neg1++
		}
		*w(inds + i) = T(T(s**w(indlpl + i)) * l[i-1])
		s = *w(inds + i) - lambda
	}
	sawnan1 := s != s
	if !sawnan1 {
		for i := r1; i <= r2-1; i++ {
			dplus := d[i-1] + s
			*w(indlpl + i) = ld[i-1] / dplus
			*w(inds + i) = T(T(s**w(indlpl + i)) * l[i-1])
			s = *w(inds + i) - lambda
		}
		sawnan1 = s != s
	}
	if sawnan1 {
		// Runs a slower version of the above loop if a NaN is detected.
		neg1 = 0
		s = *w(inds + b1 - 1) - lambda
		for i := b1; i <= r1-1; i++ {
			dplus := d[i-1] + s
			if abs(dplus) < pivmin {
				dplus = -pivmin
			}
			*w(indlpl + i) = ld[i-1] / dplus
			if dplus < 0 {
				neg1++
			}
			*w(inds + i) = T(T(s**w(indlpl + i)) * l[i-1])
			if *w(indlpl + i) == 0 {
				*w(inds + i) = lld[i-1]
			}
			s = *w(inds + i) - lambda
		}
		for i := r1; i <= r2-1; i++ {
			dplus := d[i-1] + s
			if abs(dplus) < pivmin {
				dplus = -pivmin
			}
			*w(indlpl + i) = ld[i-1] / dplus
			*w(inds + i) = T(T(s**w(indlpl + i)) * l[i-1])
			if *w(indlpl + i) == 0 {
				*w(inds + i) = lld[i-1]
			}
			s = *w(inds + i) - lambda
		}
	}
	// Compute the progressive transform (using the differential form) until the
	// index R1.
	neg2 := 0
	*w(indp + bn - 1) = d[bn-1] - lambda
	for i := bn - 1; i >= r1; i-- {
		dminus := lld[i-1] + *w(indp + i)
		tmp := T(d[i-1] / dminus)
		if dminus < 0 {
			neg2++
		}
		*w(indumn + i) = T(l[i-1] * tmp)
		*w(indp + i - 1) = T(*w(indp + i)*tmp) - lambda
	}
	tmp := *w(indp + r1 - 1)
	sawnan2 := tmp != tmp
	if sawnan2 {
		// Runs a slower version of the above loop if a NaN is detected.
		neg2 = 0
		for i := bn - 1; i >= r1; i-- {
			dminus := lld[i-1] + *w(indp + i)
			if abs(dminus) < pivmin {
				dminus = -pivmin
			}
			tmp = T(d[i-1] / dminus)
			if dminus < 0 {
				neg2++
			}
			*w(indumn + i) = T(l[i-1] * tmp)
			*w(indp + i - 1) = T(*w(indp + i)*tmp) - lambda
			if tmp == 0 {
				*w(indp + i - 1) = d[i-1] - lambda
			}
		}
	}
	// Find the index (from R1 to R2) of the largest (in magnitude) diagonal
	// element of the inverse.
	mingma = *w(inds + r1 - 1) + *w(indp + r1 - 1)
	if mingma < 0 {
		neg1++
	}
	if wantnc {
		negcnt = neg1 + neg2
	} else {
		negcnt = -1
	}
	if abs(mingma) == 0 {
		mingma = T(eps * *w(inds + r1 - 1))
	}
	r = r1
	for i := r1; i <= r2-1; i++ {
		tmp = *w(inds + i) + *w(indp + i)
		if tmp == 0 {
			tmp = T(eps * *w(inds + i))
		}
		if abs(tmp) <= abs(mingma) {
			mingma = tmp
			r = i + 1
		}
	}
	// Compute the FP vector: solve N^T v = e_r.
	isuppz[0] = b1
	isuppz[1] = bn
	z[r-1] = 1
	ztz = 1
	// Compute the FP vector upwards from R.
	if !sawnan1 && !sawnan2 {
		for i := r - 1; i >= b1; i-- {
			z[i-1] = -T(*w(indlpl + i) * z[i])
			if T(abs(z[i-1])+abs(z[i]))*abs(ld[i-1]) < gaptol {
				z[i-1] = 0
				isuppz[0] = i + 1
				break
			}
			ztz += T(z[i-1] * z[i-1])
		}
	} else {
		// Run slower loop if NaN occurred.
		for i := r - 1; i >= b1; i-- {
			if z[i] == 0 {
				z[i-1] = -T(T(ld[i]/ld[i-1]) * z[i+1])
			} else {
				z[i-1] = -T(*w(indlpl + i) * z[i])
			}
			if T(abs(z[i-1])+abs(z[i]))*abs(ld[i-1]) < gaptol {
				z[i-1] = 0
				isuppz[0] = i + 1
				break
			}
			ztz += T(z[i-1] * z[i-1])
		}
	}
	// Compute the FP vector downwards from R.
	if !sawnan1 && !sawnan2 {
		for i := r; i <= bn-1; i++ {
			z[i] = -T(*w(indumn + i) * z[i-1])
			if T(abs(z[i-1])+abs(z[i]))*abs(ld[i-1]) < gaptol {
				z[i] = 0
				isuppz[1] = i
				break
			}
			ztz += T(z[i] * z[i])
		}
	} else {
		for i := r; i <= bn-1; i++ {
			if z[i-1] == 0 {
				z[i] = -T(T(ld[i-2]/ld[i-1]) * z[i-2])
			} else {
				z[i] = -T(*w(indumn + i) * z[i-1])
			}
			if T(abs(z[i-1])+abs(z[i]))*abs(ld[i-1]) < gaptol {
				z[i] = 0
				isuppz[1] = i
				break
			}
			ztz += T(z[i] * z[i])
		}
	}
	// Compute quantities for convergence test.
	tmp = T(1 / ztz)
	nrminv = sqrt(tmp)
	resid = T(abs(mingma) * nrminv)
	rqcorr = T(mingma * tmp)
	return negcnt, ztz, mingma, r, nrminv, resid, rqcorr
}
