package ref

import "math"

// Larre is xLARRE (dlarre.f): given the symmetric tridiagonal matrix with
// diagonal d (n) and off-diagonal e (n; e[n-1] is scratch), it splits the
// matrix into unreduced blocks, and for each block chooses a shift sigma and
// computes a relatively robust representation L D L^T = T - sigma I, then the
// requested eigenvalues of that representation by dqds (all eigenvalues) or by
// bisection. rng is 'A', 'V' (the half-open interval (vl, vu]) or 'I' (the
// indices il..iu). On exit d and e hold D and L of each block's
// representation (e[iend-1] holds the shift sigma of the block), e2 is
// scratch (n), isplit (n) holds the nsplit block ends, w (n) werr (n) wgap
// (n) iblock (n) indexw (n) describe the m eigenvalue approximations (of the
// shifted representation), gers (2n) holds the Gerschgorin intervals and
// pivmin the minimum pivot. work (6n) and iwork (5n) are scratch. vl, vu are
// replaced by the bounds of the spectrum when rng is 'A'. info is 0, -1
// (Larrd or Larrk failed), -4 (Larrb), -5 (dqds failed), -6 (a dqds
// eigenvalue was negative) or 2 (no base representation found).
//
// DLARNV is called with the fixed seed (1,1,1,1) as the reference does.
func Larre[T Float](rng byte, n int, vl, vu T, il, iu int, d, e, e2 []T, rtol1, rtol2, spltol T, isplit []int, w, werr, wgap []T, iblock, indexw []int, gers []T, work []T, iwork []int) (nsplit, m int, pivmin, vlOut, vuOut T, info int) {
	const (
		fac       = 0.5
		fourth    = 0.25
		fudge     = 2
		hndrd     = 100
		pert      = 8
		maxgrowth = 64
		maxtry    = 6
		allrng    = 1
		indrng    = 2
		valrng    = 3
	)
	if n <= 0 {
		return 0, 0, 0, vl, vu, 0
	}
	var irange, drange int
	switch rng {
	case 'A':
		irange, drange = allrng, 1
	case 'V':
		irange, drange = valrng, 2
	case 'I':
		irange, drange = indrng, 3
	}
	safmin := SafeMin[T]()
	eps := epsPrec[T]()
	rtl := sqrt(eps)
	bsrtol := sqrt(eps)

	if n == 1 {
		if irange == allrng || (irange == valrng && d[0] > vl && d[0] <= vu) || (irange == indrng && il == 1 && iu == 1) {
			m = 1
			w[0] = d[0]
			werr[0] = 0
			wgap[0] = 0
			iblock[0] = 1
			indexw[0] = 1
			gers[0] = d[0]
			gers[1] = d[0]
		}
		e[0] = 0
		return 0, m, 0, vl, vu, 0
	}

	// Gerschgorin intervals, spectral diameter, maximum off-diagonal, pivmin.
	gl := d[0]
	gu := d[0]
	eold := T(0)
	emax := T(0)
	e[n-1] = 0
	for i := 1; i <= n; i++ {
		werr[i-1] = 0
		wgap[i-1] = 0
		eabs := abs(e[i-1])
		if eabs >= emax {
			emax = eabs
		}
		tmp1 := eabs + eold
		gers[2*i-2] = d[i-1] - tmp1
		gl = fminF(gl, gers[2*i-2])
		gers[2*i-1] = d[i-1] + tmp1
		gu = fmaxF(gu, gers[2*i-1])
		eold = eabs
	}
	pivmin = T(safmin * fmaxF(1, T(emax*emax)))
	spdiam := gu - gl

	// Splitting points.
	nsplit = Larra(n, d, e, e2, spltol, spdiam, isplit)

	usedqd := irange == allrng
	mm := 0
	if irange == allrng {
		vl = gl
		vu = gu
	} else {
		var iinfo int
		mm, vl, vu, iinfo = Larrd(drange, true, n, vl, vu, il, iu, gers, bsrtol, d, e, e2, pivmin, nsplit, isplit, w, werr, iblock, indexw, work, iwork)
		if iinfo != 0 {
			return nsplit, 0, pivmin, vl, vu, -1
		}
		for i := mm + 1; i <= n; i++ {
			w[i-1] = 0
			werr[i-1] = 0
			iblock[i-1] = 0
			indexw[i-1] = 0
		}
	}

	// Loop over unreduced blocks.
	ibegin := 1
	wbegin := 1
	var wend, indl, indu, mb int
	for jblk := 1; jblk <= nsplit; jblk++ {
		iend := isplit[jblk-1]
		in := iend - ibegin + 1

		// 1 x 1 block.
		if in == 1 {
			if irange == allrng || (irange == valrng && d[ibegin-1] > vl && d[ibegin-1] <= vu) || (irange == indrng && iblock[wbegin-1] == jblk) {
				m++
				w[m-1] = d[ibegin-1]
				werr[m-1] = 0
				wgap[m-1] = 0
				iblock[m-1] = jblk
				indexw[m-1] = 1
				wbegin++
			}
			e[iend-1] = 0
			ibegin = iend + 1
			continue
		}

		e[iend-1] = 0
		gl = d[ibegin-1]
		gu = d[ibegin-1]
		for i := ibegin; i <= iend; i++ {
			gl = fminF(gers[2*i-2], gl)
			gu = fmaxF(gers[2*i-1], gu)
		}
		spdiam = gu - gl

		if irange != allrng {
			// Count the eigenvalues of the current block.
			mb = 0
			for i := wbegin; i <= mm; i++ {
				if iblock[i-1] == jblk {
					mb++
				} else {
					break
				}
			}
			if mb == 0 {
				e[iend-1] = 0
				ibegin = iend + 1
				continue
			}
			usedqd = T(mb) > T(fac*T(in))
			wend = wbegin + mb - 1
			sigma := T(0)
			for i := wbegin; i <= wend-1; i++ {
				wgap[i-1] = fmaxF(0, T(T(w[i]-werr[i])-T(w[i-1]+werr[i-1])))
			}
			wgap[wend-1] = fmaxF(0, T(T(vu-sigma)-T(w[wend-1]+werr[wend-1])))
			indl = indexw[wbegin-1]
			indu = indexw[wend-1]
		}
		var isleft, isrght T
		if irange == allrng || usedqd {
			// dqds: approximate the extremal eigenvalues of the block.
			tmp, tmp1, iinfo := Larrk(in, 1, gl, gu, d[ibegin-1:], e2[ibegin-1:], pivmin, rtl)
			if failAt("larre:larrk-left") {
				iinfo = 1
			}
			if iinfo != 0 {
				return nsplit, m, pivmin, vl, vu, -1
			}
			isleft = fmaxF(gl, T(tmp-tmp1)-T(T(hndrd*eps)*abs(T(tmp-tmp1))))
			tmp, tmp1, iinfo = Larrk(in, in, gl, gu, d[ibegin-1:], e2[ibegin-1:], pivmin, rtl)
			if failAt("larre:larrk-right") {
				iinfo = 1
			}
			if iinfo != 0 {
				return nsplit, m, pivmin, vl, vu, -1
			}
			isrght = fminF(gu, T(tmp+tmp1)+T(T(hndrd*eps)*abs(T(tmp+tmp1))))
			spdiam = isrght - isleft
		} else {
			// Bisection: approximate the wanted extremal eigenvalues.
			isleft = fmaxF(gl, T(w[wbegin-1]-werr[wbegin-1])-T(T(hndrd*eps)*abs(T(w[wbegin-1]-werr[wbegin-1]))))
			isrght = fminF(gu, T(w[wend-1]+werr[wend-1])+T(T(hndrd*eps)*abs(T(w[wend-1]+werr[wend-1]))))
		}

		// Choose the end of the block carrying the base representation.
		var s1, s2 T
		if irange == allrng {
			usedqd = true
			indl = 1
			indu = in
			mb = in
			wend = wbegin + mb - 1
			s1 = isleft + T(fourth*spdiam)
			s2 = isrght - T(fourth*spdiam)
		} else if usedqd {
			s1 = isleft + T(fourth*spdiam)
			s2 = isrght - T(fourth*spdiam)
		} else {
			tmp := fminF(isrght, vu) - fmaxF(isleft, vl)
			s1 = fmaxF(isleft, vl) + T(fourth*tmp)
			s2 = fminF(isrght, vu) - T(fourth*tmp)
		}
		var cnt1, cnt2 int
		if mb > 1 {
			_, cnt1, cnt2 = Larrc(true, in, s1, s2, d[ibegin-1:], e[ibegin-1:], pivmin)
		}
		var sigma, sgndef T
		switch {
		case mb == 1:
			sigma = gl
			sgndef = 1
		case cnt1-indl >= indu-cnt2:
			switch {
			case irange == allrng:
				sigma = fmaxF(isleft, gl)
			case usedqd:
				sigma = isleft
			default:
				sigma = fmaxF(isleft, vl)
			}
			sgndef = 1
		default:
			switch {
			case irange == allrng:
				sigma = fminF(isrght, gu)
			case usedqd:
				sigma = isrght
			default:
				sigma = fminF(isrght, vu)
			}
			sgndef = -1
		}

		// The increment tau of the shift.
		var tau T
		if usedqd {
			tau = T(T(T(spdiam*eps)*T(n)) + T(2*pivmin))
			tau = fmaxF(tau, T(T(2*eps)*abs(sigma)))
		} else if mb > 1 {
			clwdth := T(T(T(w[wend-1]+werr[wend-1])-w[wbegin-1]) - werr[wbegin-1])
			avgap := abs(T(clwdth / T(wend-wbegin)))
			if sgndef == 1 {
				tau = T(0.5) * fmaxF(wgap[wbegin-1], avgap)
				tau = fmaxF(tau, werr[wbegin-1])
			} else {
				tau = T(0.5) * fmaxF(wgap[wend-2], avgap)
				tau = fmaxF(tau, werr[wend-1])
			}
		} else {
			tau = werr[wbegin-1]
		}

		found := false
		for idum := 1; idum <= maxtry; idum++ {
			// L D L^T of T - sigma I: D in work[0:in], L in work[in:2in],
			// reciprocals of pivots in work[2in:3in].
			dpivot := d[ibegin-1] - sigma
			work[0] = dpivot
			dmax := abs(work[0])
			j := ibegin
			for i := 1; i <= in-1; i++ {
				work[2*in+i-1] = 1 / work[i-1]
				tmp := T(e[j-1] * work[2*in+i-1])
				work[in+i-1] = tmp
				dpivot = T(d[j]-sigma) - T(tmp*e[j-1])
				work[i] = dpivot
				dmax = fmaxF(dmax, abs(dpivot))
				j++
			}
			norep := dmax > T(maxgrowth*spdiam)
			if usedqd && !norep {
				for i := 1; i <= in; i++ {
					if failAt("larre:wrong-sign") {
						work[i-1] = -sgndef // a pivot of the sign the representation must not have
					}
					if T(sgndef*work[i-1]) < 0 {
						norep = true
					}
				}
			}
			if !norep {
				found = true
				break
			}
			if idum == maxtry-1 {
				if sgndef == 1 {
					sigma = T(gl-T(T(T(fudge*spdiam)*eps)*T(n))) - T(fudge*2*pivmin)
				} else {
					sigma = T(gu+T(T(T(fudge*spdiam)*eps)*T(n))) + T(fudge*2*pivmin)
				}
			} else {
				sigma = sigma - T(sgndef*tau)
				tau = T(2 * tau)
			}
		}
		if failAt("larre:no-representation") {
			found = false
		}
		if !found {
			return nsplit, m, pivmin, vl, vu, 2
		}

		// An initial representation is found; store the shift, D and L.
		e[iend-1] = sigma
		copy(d[ibegin-1:ibegin-1+in], work[:in])
		copy(e[ibegin-1:ibegin-1+in-1], work[in:in+in-1])

		if mb > 1 {
			// Perturb each entry by a small random relative amount.
			seed := [4]int{1, 1, 1, 1}
			Larnv(2, &seed, 2*in-1, work)
			for i := 1; i <= in-1; i++ {
				d[ibegin+i-2] = d[ibegin+i-2] * T(1+T(T(eps*pert)*work[i-1]))
				e[ibegin+i-2] = e[ibegin+i-2] * T(1+T(T(eps*pert)*work[in+i-1]))
			}
			d[iend-1] = d[iend-1] * T(1+T(T(eps*4)*work[in-1]))
		}

		if !usedqd {
			// Shift the Larrd approximations to the representation.
			for j := wbegin; j <= wend; j++ {
				w[j-1] = w[j-1] - sigma
				werr[j-1] = werr[j-1] + T(abs(w[j-1])*eps)
			}
			for i := ibegin; i <= iend-1; i++ {
				work[i-1] = T(d[i-1] * T(e[i-1]*e[i-1]))
			}
			iinfo := Larrb(in, d[ibegin-1:], work[ibegin-1:], indl, indu, rtol1, rtol2, indl-1, w[wbegin-1:], wgap[wbegin-1:], werr[wbegin-1:], work[2*n:], iwork, pivmin, spdiam, in)
			if iinfo != 0 {
				return nsplit, m, pivmin, vl, vu, -4
			}
			wgap[wend-1] = fmaxF(0, T(T(vu-sigma)-T(w[wend-1]+werr[wend-1])))
			for i := indl; i <= indu; i++ {
				m++
				iblock[m-1] = jblk
				indexw[m-1] = i
			}
		} else {
			// dqds on the representation.
			rtol := T(T(math.Log(float64(in))) * 4 * eps)
			j := ibegin
			for i := 1; i <= in-1; i++ {
				work[2*i-2] = abs(d[j-1])
				work[2*i-1] = T(T(e[j-1]*e[j-1]) * work[2*i-2])
				j++
			}
			work[2*in-2] = abs(d[iend-1])
			work[2*in-1] = 0
			qinfo := Lasq2(in, work)
			if failAt("larre:dqds") {
				qinfo = 1
			}
			if qinfo != 0 {
				return nsplit, m, pivmin, vl, vu, -5
			}
			for i := 1; i <= in; i++ {
				if failAt("larre:negative-dqds") {
					work[i-1] = -1
				}
				if work[i-1] < 0 {
					return nsplit, m, pivmin, vl, vu, -6
				}
			}
			if sgndef > 0 {
				for i := indl; i <= indu; i++ {
					m++
					w[m-1] = work[in-i]
					iblock[m-1] = jblk
					indexw[m-1] = i
				}
			} else {
				for i := indl; i <= indu; i++ {
					m++
					w[m-1] = -work[i-1]
					iblock[m-1] = jblk
					indexw[m-1] = i
				}
			}
			for i := m - mb + 1; i <= m; i++ {
				werr[i-1] = T(rtol * abs(w[i-1]))
			}
			for i := m - mb + 1; i <= m-1; i++ {
				wgap[i-1] = fmaxF(0, T(T(w[i]-werr[i])-T(w[i-1]+werr[i-1])))
			}
			wgap[m-1] = fmaxF(0, T(T(vu-sigma)-T(w[m-1]+werr[m-1])))
		}
		ibegin = iend + 1
		wbegin = wend + 1
	}
	return nsplit, m, pivmin, vl, vu, 0
}
