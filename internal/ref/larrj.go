package ref

// larrjCount is the Sturm count of the tridiagonal matrix (d, e2 = squared
// off-diagonal) at s, the number of negative pivots of its LDL^T - s I.
func larrjCount[T Float](n int, d, e2 []T, s T) int {
	cnt := 0
	dplus := d[0] - s
	if dplus < 0 {
		cnt++
	}
	for j := 2; j <= n; j++ {
		dplus = T(d[j-1]-s) - T(e2[j-2]/dplus)
		if dplus < 0 {
			cnt++
		}
	}
	return cnt
}

// Larrj is xLARRJ (dlarrj.f): the eigenvalue approximations w(ifirst-offset ..
// ilast-offset) of the symmetric tridiagonal matrix (d, e2 = squared
// off-diagonal), with error bounds werr, are refined by bisection until their
// relative width is below rtol. work (2n) and iwork (2n) are scratch. info is
// 0, or -1 for a departure from the reference: the two loops that widen
// [left, right] until it holds the wanted eigenvalue are unbounded in
// dlarrj.f and spin forever on a NaN (the Sturm count never reaches the wanted
// side); here they stop after widenMax doublings (see Larrb) and report -1.
func Larrj[T Float](n int, d, e2 []T, ifirst, ilast int, rtol T, offset int, w, werr, work []T, iwork []int, pivmin, spdiam T) (info int) {
	if n <= 0 {
		return 0
	}
	maxitr := itmaxFor(T(spdiam+pivmin), pivmin)
	i1 := ifirst
	i2 := ilast
	nint := 0
	prev := 0
	for i := i1; i <= i2; i++ {
		k := 2 * i
		ii := i - offset
		left := w[ii-1] - werr[ii-1]
		mid := w[ii-1]
		right := w[ii-1] + werr[ii-1]
		width := right - mid
		tmp := fmaxF(abs(left), abs(right))
		if width < T(rtol*tmp) {
			iwork[k-2] = -1
			if i == i1 && i < i2 {
				i1 = i + 1
			}
			if prev >= i1 && i <= i2 {
				iwork[2*prev-2] = i + 1
			}
		} else {
			prev = i
			fac := T(1)
			var cnt int
			widened := true
			for k := 0; k <= widenMax; k++ {
				cnt = larrjCount(n, d, e2, left)
				if cnt <= i-1 {
					break
				}
				left -= T(werr[ii-1] * fac)
				fac = T(2 * fac)
				widened = k < widenMax
			}
			fac = 1
			for k := 0; k <= widenMax; k++ {
				cnt = larrjCount(n, d, e2, right)
				if cnt >= i {
					break
				}
				right += T(werr[ii-1] * fac)
				fac = T(2 * fac)
				widened = widened && k < widenMax
			}
			if failAt("larrj:forced") {
				widened = false
			}
			if !widened {
				return -1
			}
			nint++
			iwork[k-2] = i + 1
			iwork[k-1] = cnt
		}
		work[k-2] = left
		work[k-1] = right
	}
	savi1 := i1
	iter := 0
	for {
		prev = i1 - 1
		i := i1
		olnint := nint
		for p := 1; p <= olnint; p++ {
			k := 2 * i
			next := iwork[k-2]
			left := work[k-2]
			right := work[k-1]
			mid := T(T(0.5) * (left + right)) // T(): no FMA, here or in larrjCount
			width := right - mid
			tmp := fmaxF(abs(left), abs(right))
			if width < T(rtol*tmp) || iter == maxitr {
				nint--
				iwork[k-2] = 0
				if i1 == i {
					i1 = next
				} else if prev >= i1 {
					iwork[2*prev-2] = next
				}
				i = next
				continue
			}
			prev = i
			cnt := larrjCount(n, d, e2, mid)
			if cnt <= i-1 {
				work[k-2] = mid
			} else {
				work[k-1] = mid
			}
			i = next
		}
		iter++
		if !(nint > 0 && iter <= maxitr) {
			break
		}
	}
	for i := savi1; i <= ilast; i++ {
		k := 2 * i
		ii := i - offset
		if iwork[k-2] == 0 {
			w[ii-1] = T(T(0.5) * (work[k-2] + work[k-1]))
			werr[ii-1] = work[k-1] - w[ii-1]
		}
	}
	return 0
}
