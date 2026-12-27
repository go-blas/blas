package ref

// widenMax bounds the interval-widening loops of Larrb (see there).
const widenMax = 4096

// Larrb is xLARRB (dlarrb.f): given the relatively robust representation
// L D L^T (d, lld = L*L*D), the eigenvalue approximations w(ifirst-offset ..
// ilast-offset) with error bounds werr are refined by bisection (with the
// Sturm count Laneg at twist index twist) until their relative width is below
// rtol1*gap or rtol2*|w|; wgap is updated. work (2n) and iwork (2n) are
// scratch. info is 0, or -1 for a departure from the reference: the two loops
// that widen [left, right] until it holds the wanted eigenvalue are unbounded
// in dlarrb.f, and spin forever when the representation holds a NaN (the
// Sturm count then never reaches the wanted side); here they stop after
// widenMax doublings of the step, which a finite representation needs at most
// ~2100 of (exponent range of float64), and report -1.
func Larrb[T Float](n int, d, lld []T, ifirst, ilast int, rtol1, rtol2 T, offset int, w, wgap, werr, work []T, iwork []int, pivmin, spdiam T, twist int) (info int) {
	if n <= 0 {
		return 0
	}
	maxitr := itmaxFor(T(spdiam+pivmin), pivmin)
	mnwdth := T(2 * pivmin)
	r := twist
	if r < 1 || r > n {
		r = n
	}
	// WORK(k) = work[k-1], IWORK(k) = iwork[k-1].
	i1 := ifirst
	nint := 0
	prev := 0
	rgap := wgap[i1-offset-1]
	for i := i1; i <= ilast; i++ {
		k := 2 * i
		ii := i - offset
		left := w[ii-1] - werr[ii-1]
		right := w[ii-1] + werr[ii-1]
		lgap := rgap
		rgap = wgap[ii-1]
		gap := fminF(lgap, rgap)
		// Make sure that [left,right] contains the desired eigenvalue.
		back := werr[ii-1]
		var negcnt int
		widened := true
		for k := 0; k <= widenMax; k++ {
			negcnt = Laneg(n, d, lld, left, pivmin, r)
			if negcnt <= i-1 {
				break
			}
			left -= back
			back = T(2 * back)
			widened = k < widenMax
		}
		back = werr[ii-1]
		for k := 0; k <= widenMax; k++ {
			negcnt = Laneg(n, d, lld, right, pivmin, r)
			if negcnt >= i {
				break
			}
			right += back
			back = T(2 * back)
			widened = widened && k < widenMax
		}
		if failAt("larrb:forced") {
			widened = false
		}
		if !widened {
			return -1
		}
		width := T(0.5) * abs(left-right)
		tmp := fmaxF(abs(left), abs(right))
		cvrgd := fmaxF(T(rtol1*gap), T(rtol2*tmp))
		if width <= cvrgd || width <= mnwdth {
			// Converged: remove it from the list.
			iwork[k-2] = -1
			if i == i1 && i < ilast {
				i1 = i + 1
			}
			if prev >= i1 && i <= ilast {
				iwork[2*prev-2] = i + 1
			}
		} else {
			prev = i
			nint++
			iwork[k-2] = i + 1
			iwork[k-1] = negcnt
		}
		work[k-2] = left
		work[k-1] = right
	}
	// Do while nint > 0 and iter < maxitr.
	iter := 0
	for {
		prev = i1 - 1
		i := i1
		olnint := nint
		for ip := 1; ip <= olnint; ip++ {
			k := 2 * i
			ii := i - offset
			rgap := wgap[ii-1]
			lgap := rgap
			if ii > 1 {
				lgap = wgap[ii-2]
			}
			gap := fminF(lgap, rgap)
			next := iwork[k-2]
			left := work[k-2]
			right := work[k-1]
			mid := T(T(0.5) * (left + right)) // T(): no FMA in right-mid
			width := right - mid
			tmp := fmaxF(abs(left), abs(right))
			cvrgd := fmaxF(T(rtol1*gap), T(rtol2*tmp))
			if width <= cvrgd || width <= mnwdth || iter == maxitr {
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
			negcnt := Laneg(n, d, lld, mid, pivmin, r)
			if negcnt <= i-1 {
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
	for i := ifirst; i <= ilast; i++ {
		k := 2 * i
		ii := i - offset
		if iwork[k-2] == 0 {
			w[ii-1] = T(T(0.5) * (work[k-2] + work[k-1]))
			werr[ii-1] = work[k-1] - w[ii-1]
		}
	}
	for i := ifirst + 1; i <= ilast; i++ {
		ii := i - offset
		wgap[ii-2] = fmaxF(0, T(T(T(w[ii-1]-werr[ii-1])-w[ii-2])-werr[ii-2]))
	}
	return 0
}
