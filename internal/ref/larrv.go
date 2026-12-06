package ref

import "math"

// Larrv is xLARRV (dlarrv.f): the eigenvectors of the symmetric tridiagonal
// matrix T = L D L^T + sigma I (one representation per unreduced block, as
// computed by Larre), for the eigenvalue approximations w(dol..dou) of the m
// found by Larre, by the representation-tree algorithm of the MRRR method
// (multiple relatively robust representations, Dhillon and Parlett).
//
// d (n) and l (n) hold D and L of each block's representation, l[iend-1] the
// shift sigma of the block; isplit (n) the block ends; w, werr, wgap (m),
// iblock, indexw (m) and gers (2n) are as Larre left them; minrgp is the
// minimum relative gap for a singleton, rtol1, rtol2 the bisection tolerances.
// z (ldz x m) receives the eigenvectors, isuppz (2m) their supports. work
// (12n) and iwork (7n) are scratch. On exit w holds the eigenvalues of T. info
// is 0, or -1, -2, -3 (a bisection or a representation failed), 5 (the
// Rayleigh quotient iteration did not converge).
func Larrv[T Float](n int, vl, vu T, d, l []T, pivmin T, isplit []int, m, dol, dou int, minrgp, rtol1, rtol2 T, w, werr, wgap []T, iblock, indexw []int, gers []T, z []T, ldz int, isuppz []int, work []T, iwork []int) (info int) {
	const maxitr = 10
	if n <= 0 || m <= 0 {
		return 0
	}
	_ = vu
	// WORK(1:n) holds the eigenvalues of the current representations.
	indld := n + 1
	indlld := 2*n + 1
	indwrk := 3*n + 1
	for i := 0; i < 12*n; i++ {
		work[i] = 0
	}
	// IWORK(iindr+1:iindr+n) are the twist indices; the clusters of the
	// current layer and the one above live at iindc1, iindc2.
	const iindr = 0
	iindc1 := n
	iindc2 := 2 * n
	iindwk := 3*n + 1
	for i := 0; i < 7*n; i++ {
		iwork[i] = 0
	}
	zusedl := 1
	if dol > 1 {
		zusedl = dol - 1
	}
	zusedu := m
	if dou < m {
		zusedu = dou + 1
	}
	for j := zusedl; j <= zusedu; j++ {
		for i := 1; i <= n; i++ {
			z[(i-1)+(j-1)*ldz] = 0
		}
	}
	eps := epsPrec[T]()
	rqtol := T(2 * eps)
	tryrqc := true
	if !(dol == 1 && dou == m) {
		// Only selected eigenpairs: bisection must compute to full accuracy.
		rtol1 = T(4 * eps)
		rtol2 = T(4 * eps)
	}
	full := dol == 1 && dou == m

	done := 0
	_ = done
	ibegin := 1
	wbegin := 1
	for jblk := 1; jblk <= iblock[m-1]; jblk++ {
		iend := isplit[jblk-1]
		sigma := l[iend-1]
		wend := wbegin - 1
		for wend < m && iblock[wend] == jblk {
			wend++
		}
		if wend < wbegin {
			ibegin = iend + 1
			continue
		} else if wend < dol || wbegin > dou {
			ibegin = iend + 1
			wbegin = wend + 1
			continue
		}
		// Local spectral diameter of the block.
		gl := gers[2*ibegin-2]
		gu := gers[2*ibegin-1]
		for i := ibegin + 1; i <= iend; i++ {
			gl = fminF(gers[2*i-2], gl)
			gu = fmaxF(gers[2*i-1], gu)
		}
		spdiam := gu - gl
		oldien := ibegin - 1
		in := iend - ibegin + 1
		im := wend - wbegin + 1

		// 1 x 1 block.
		if ibegin == iend {
			done++
			z[(ibegin-1)+(wbegin-1)*ldz] = 1
			isuppz[2*wbegin-2] = ibegin
			isuppz[2*wbegin-1] = ibegin
			w[wbegin-1] = w[wbegin-1] + sigma
			work[wbegin-1] = w[wbegin-1]
			ibegin = iend + 1
			wbegin++
			continue
		}

		// Keep the shifted approximations in work, the unshifted in w.
		copy(work[wbegin-1:wbegin-1+im], w[wbegin-1:wbegin-1+im])
		for i := 1; i <= im; i++ {
			w[wbegin+i-2] = w[wbegin+i-2] + sigma
		}

		ndepth := 0
		parity := 1
		nclus := 1
		iwork[iindc1] = 1
		iwork[iindc1+1] = im
		idone := 0
		for idone < im {
			// Protection against infinitely deep trees.
			depth := ndepth
			if failAt("larrv:depth") {
				ndepth = m + 1
			}
			if ndepth > m {
				return -2
			}
			ndepth = depth // only the test seam changes it above
			oldncl := nclus
			nclus = 0
			parity = 1 - parity
			var oldcls, newcls int
			if parity == 0 {
				oldcls = iindc1
				newcls = iindc2
			} else {
				oldcls = iindc2
				newcls = iindc1
			}
			// Process the clusters of the current level.
			for i := 1; i <= oldncl; i++ {
				j := oldcls + 2*i
				oldfst := iwork[j-2]
				oldlst := iwork[j-1]
				if ndepth > 0 {
					// Retrieve the RRR of the cluster from Z.
					// The column of the cluster's first eigenvalue, clamped to dol-1..dou
					// (the reference's four-way choice; a cluster beginning after dou
					// is skipped above, so only the lower clamp ever acts).
					j = min(max(wbegin+oldfst-1, dol-1), dou)
					copy(d[ibegin-1:ibegin-1+in], z[(ibegin-1)+(j-1)*ldz:])
					copy(l[ibegin-1:ibegin-1+in-1], z[(ibegin-1)+j*ldz:])
					sigma = z[(iend-1)+j*ldz]
					for r := ibegin; r <= iend; r++ {
						z[(r-1)+(j-1)*ldz] = 0
						z[(r-1)+j*ldz] = 0
					}
				}
				// DL and DLL of the current RRR.
				for jj := ibegin; jj <= iend-1; jj++ {
					tmp := T(d[jj-1] * l[jj-1])
					work[indld-1+jj-1] = tmp
					work[indlld-1+jj-1] = T(tmp * l[jj-1])
				}
				if ndepth > 0 {
					p := indexw[wbegin-1+oldfst-1]
					q := indexw[wbegin-1+oldlst-1]
					offset := indexw[wbegin-1] - 1
					if Larrb(in, d[ibegin-1:], work[indlld+ibegin-2:], p, q, rtol1, rtol2, offset, work[wbegin-1:], wgap[wbegin-1:], werr[wbegin-1:], work[indwrk-1:], iwork[iindwk-1:], pivmin, spdiam, in) != 0 {
						return -1
					}
					// Recompute the extremal gaps from W; they may only grow.
					if oldfst > 1 {
						wgap[wbegin+oldfst-3] = fmaxF(wgap[wbegin+oldfst-3],
							T(T(T(w[wbegin+oldfst-2]-werr[wbegin+oldfst-2])-w[wbegin+oldfst-3])-werr[wbegin+oldfst-3]))
					}
					if wbegin+oldlst-1 < wend {
						wgap[wbegin+oldlst-2] = fmaxF(wgap[wbegin+oldlst-2],
							T(T(T(w[wbegin+oldlst-1]-werr[wbegin+oldlst-1])-w[wbegin+oldlst-2])-werr[wbegin+oldlst-2]))
					}
					for jj := oldfst; jj <= oldlst; jj++ {
						w[wbegin+jj-2] = work[wbegin+jj-2] + sigma
					}
				}

				// Process the current node.
				newfst := oldfst
				for j := oldfst; j <= oldlst; j++ {
					var newlst int
					if j == oldlst {
						newlst = j
					} else if wgap[wbegin+j-2] >= T(minrgp*abs(work[wbegin+j-2])) {
						newlst = j
					} else {
						continue
					}
					newsiz := newlst - newfst + 1
					var newftt int
					if full {
						newftt = wbegin + newfst - 1
					} else if wbegin+newfst-1 < dol {
						newftt = dol - 1
					} else if wbegin+newfst-1 > dou {
						newftt = dou
					} else {
						newftt = wbegin + newfst - 1
					}
					if newsiz > 1 {
						// The child is a cluster: compute and store its RRR.
						var lgap, rgap T
						if newfst == 1 {
							lgap = fmaxF(0, T(w[wbegin-1]-werr[wbegin-1])-vl)
						} else {
							lgap = wgap[wbegin+newfst-3]
						}
						rgap = wgap[wbegin+newlst-2]
						// Left- and rightmost eigenvalue of the child to
						// high precision.
						for k := 1; k <= 2; k++ {
							var p int
							if k == 1 {
								p = indexw[wbegin-1+newfst-1]
							} else {
								p = indexw[wbegin-1+newlst-1]
							}
							offset := indexw[wbegin-1] - 1
							Larrb(in, d[ibegin-1:], work[indlld+ibegin-2:], p, p, rqtol, rqtol, offset, work[wbegin-1:], wgap[wbegin-1:], werr[wbegin-1:], work[indwrk-1:], iwork[iindwk-1:], pivmin, spdiam, in)
						}
						if wbegin+newlst-1 < dol || wbegin+newfst-1 > dou {
							// No desired eigenvalue in the cluster: skip.
							idone += newlst - newfst + 1
							newfst = j + 1
							continue
						}
						// RRR of the child cluster, stored in Z.
						c0 := (ibegin - 1) + (newftt-1)*ldz
						c1 := (ibegin - 1) + newftt*ldz
						tau, iinfo := Larrf(in, d[ibegin-1:], l[ibegin-1:], work[indld+ibegin-2:], newfst, newlst, work[wbegin-1:], wgap[wbegin-1:], werr[wbegin-1:], spdiam, lgap, rgap, pivmin, z[c0:], z[c1:], work[indwrk-1:])
						if iinfo != 0 {
							return -2
						}
						ssigma := sigma + tau
						z[(iend-1)+newftt*ldz] = ssigma
						for k := newfst; k <= newlst; k++ {
							fudge := T(T(3*eps) * abs(work[wbegin+k-2]))
							work[wbegin+k-2] = work[wbegin+k-2] - tau
							fudge = fudge + T(T(4*eps)*abs(work[wbegin+k-2]))
							werr[wbegin+k-2] = werr[wbegin+k-2] + fudge
						}
						nclus++
						k := newcls + 2*nclus
						iwork[k-2] = newfst
						iwork[k-1] = newlst
					} else {
						// Eigenvector of a singleton.
						iter := 0
						tol := T(T(4*T(math.Log(float64(in)))) * eps)
						k := newfst
						windex := wbegin + k - 1
						windmn := max(windex-1, 1)
						windpl := min(windex+1, m)
						lambda := work[windex-1]
						done++
						eskip := windex < dol || windex > dou
						var savgap T
						if !eskip {
							left := work[windex-1] - werr[windex-1]
							right := work[windex-1] + werr[windex-1]
							indeig := indexw[windex-1]
							var lgap, rgap T
							if k == 1 {
								lgap = T(eps * fmaxF(abs(left), abs(right)))
							} else {
								lgap = wgap[windmn-1]
							}
							if k == im {
								rgap = T(eps * fmaxF(abs(left), abs(right)))
							} else {
								rgap = wgap[windex-1]
							}
							gap := fminF(lgap, rgap)
							var gaptol T
							if k == 1 || k == im {
								gaptol = 0
							} else {
								gaptol = T(gap * eps)
							}
							isupmn := in
							isupmx := 1
							// WGAP temporarily holds the minimum gap.
							savgap = wgap[windex-1]
							wgap[windex-1] = gap
							usedbs := false
							usedrq := false
							needbs := !tryrqc || failAt("larrv:bisect-first") // the hook only reaches the Larrb refusal below
							var bstres, bstw T
							for {
								if needbs {
									usedbs = true
									itmp1 := iwork[iindr+windex-1]
									offset := indexw[wbegin-1] - 1
									if Larrb(in, d[ibegin-1:], work[indlld+ibegin-2:], indeig, indeig, 0, T(2*eps), offset, work[wbegin-1:], wgap[wbegin-1:], werr[wbegin-1:], work[indwrk-1:], iwork[iindwk-1:], pivmin, spdiam, itmp1) != 0 {
										return -3
									}
									lambda = work[windex-1]
									iwork[iindr+windex-1] = 0
								}
								zc := z[(ibegin-1)+(windex-1)*ldz:]
								negcnt, _, _, rr, nrminv, resid, rqcorr := Lar1v(in, 1, in, lambda, d[ibegin-1:], l[ibegin-1:], work[indld+ibegin-2:], work[indlld+ibegin-2:], pivmin, gaptol, zc, !usedbs, isuppz[2*windex-2:2*windex], iwork[iindr+windex-1], work[indwrk-1:])
								iwork[iindr+windex-1] = rr
								if iter == 0 {
									bstres = resid
									bstw = lambda
								} else if resid < bstres {
									bstres = resid
									bstw = lambda
								}
								isupmn = min(isupmn, isuppz[2*windex-2])
								isupmx = max(isupmx, isuppz[2*windex-1])
								iter++
								// Convergence test for the Rayleigh quotient
								// iteration (omitted after bisection).
								if resid > T(tol*gap) && abs(rqcorr) > T(rqtol*abs(lambda)) && !usedbs {
									var sgndef T
									if indeig <= negcnt {
										sgndef = -1
									} else {
										sgndef = 1
									}
									if T(rqcorr*sgndef) >= 0 && lambda+rqcorr <= right && lambda+rqcorr >= left {
										usedrq = true
										if sgndef == 1 {
											left = lambda
										} else {
											right = lambda
										}
										work[windex-1] = T(0.5) * (right + left)
										lambda = lambda + rqcorr
										werr[windex-1] = T(0.5) * (right - left)
									} else {
										needbs = true
									}
									if failAt("larrv:maxitr") {
										iter = maxitr + 1 // as if the iteration had run out of tries
									}
									if right-left < T(rqtol*abs(lambda)) {
										usedbs = true
										continue
									} else if iter < maxitr {
										continue
									} else if iter == maxitr {
										needbs = true
										continue
									}
									return 5
								}
								stp2ii := false
								if usedrq && usedbs && bstres <= resid {
									lambda = bstw
									stp2ii = true
								}
								if stp2ii {
									negcnt, _, _, rr, nrminv, resid, rqcorr = Lar1v(in, 1, in, lambda, d[ibegin-1:], l[ibegin-1:], work[indld+ibegin-2:], work[indlld+ibegin-2:], pivmin, gaptol, zc, !usedbs, isuppz[2*windex-2:2*windex], iwork[iindr+windex-1], work[indwrk-1:])
									iwork[iindr+windex-1] = rr
								}
								work[windex-1] = lambda
								// FP-vector support with respect to the whole
								// matrix.
								if failAt("larrv:earlier-wider") {
									isupmn, isupmx = 1, in // as if an earlier iterate had filled the whole block
								}
								isuppz[2*windex-2] += oldien
								isuppz[2*windex-1] += oldien
								zfrom := isuppz[2*windex-2]
								zto := isuppz[2*windex-1]
								isupmn += oldien
								isupmx += oldien
								for ii := isupmn; ii <= zfrom-1; ii++ {
									z[(ii-1)+(windex-1)*ldz] = 0
								}
								for ii := zto + 1; ii <= isupmx; ii++ {
									z[(ii-1)+(windex-1)*ldz] = 0
								}
								Scal(zto-zfrom+1, nrminv, z[(zfrom-1)+(windex-1)*ldz:], 1)
								break
							}
						}
						// Update W.
						w[windex-1] = lambda + sigma
						// Recompute the gaps; they may only grow.
						if !eskip {
							if k > 1 {
								wgap[windmn-1] = fmaxF(wgap[windmn-1],
									T(T(T(w[windex-1]-werr[windex-1])-w[windmn-1])-werr[windmn-1]))
							}
							if windex < wend {
								wgap[windex-1] = fmaxF(savgap,
									T(T(T(w[windpl-1]-werr[windpl-1])-w[windex-1])-werr[windex-1]))
							}
						}
						idone++
					}
					newfst = j + 1
				}
			}
			ndepth++
		}
		ibegin = iend + 1
		wbegin = wend + 1
	}
	return 0
}
