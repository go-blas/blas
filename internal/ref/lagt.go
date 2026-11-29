package ref

// fmaxF is the Fortran MAX of two reals as gfortran compiles it: a NaN argument
// is ignored (Go's max returns NaN), so a NaN pivot ratio cannot hide a small
// one. Both NaN gives NaN.
func fmaxF[T Float](a, b T) T {
	if a != a || b > a {
		return b
	}
	return a
}

// Lagtf is xLAGTF (dlagtf.f/slagtf.f, 3.12.0): the LU factorization with partial
// pivoting of T - lambda*I, T the tridiagonal matrix with diagonal a[0:n], first
// superdiagonal b[0:n-1] and first subdiagonal c[0:n-1]. On return a holds the
// diagonal of U, b and d its two superdiagonals, c the multipliers, and in[k] the
// record of the pivoting (0 no interchange, 1 an interchange of rows k and k+1);
// in[n-1] is 0, or the 1-based index of the first pivot found small against the
// relative threshold max(tol, epsilon), so the factorization is then singular to
// working accuracy. n >= 0; a and in hold n elements, b and c n-1, d n-2 (d is
// untouched for n < 3).
func Lagtf[T Float](n int, a []T, lambda T, b, c []T, tol T, d []T, in []int) {
	if n == 0 {
		return
	}
	a[0] = a[0] - lambda
	in[n-1] = 0
	if n == 1 {
		if a[0] == 0 {
			in[0] = 1
		}
		return
	}
	eps := epsRound[T]()
	tl := fmaxF(tol, eps)
	scale1 := abs(a[0]) + abs(b[0])
	for k := 1; k <= n-1; k++ { // the reference's K, 1-based
		a[k] = a[k] - lambda
		scale2 := abs(c[k-1]) + abs(a[k])
		if k < n-1 {
			scale2 = scale2 + abs(b[k])
		}
		var piv1, piv2 T
		if a[k-1] != 0 {
			piv1 = abs(a[k-1]) / scale1
		}
		if c[k-1] == 0 {
			in[k-1] = 0
			scale1 = scale2
			if k < n-1 {
				d[k-1] = 0
			}
		} else {
			piv2 = abs(c[k-1]) / scale2
			if piv2 <= piv1 {
				in[k-1] = 0
				scale1 = scale2
				c[k-1] = c[k-1] / a[k-1]
				a[k] = a[k] - T(c[k-1]*b[k-1])
				if k < n-1 {
					d[k-1] = 0
				}
			} else {
				in[k-1] = 1
				mult := a[k-1] / c[k-1]
				a[k-1] = c[k-1]
				temp := a[k]
				a[k] = b[k-1] - T(mult*temp)
				if k < n-1 {
					d[k-1] = b[k]
					b[k] = T(-mult * d[k-1])
				}
				b[k-1] = temp
				c[k-1] = mult
			}
		}
		if fmaxF(piv1, piv2) <= tl && in[n-1] == 0 {
			in[n-1] = k
		}
	}
	if abs(a[n-1]) <= T(scale1*tl) && in[n-1] == 0 {
		in[n-1] = n
	}
}

// lagtsDivide is the shared tail of the four loops of dlagts.f: temp/ak with the
// reference's overflow guard. With perturb (the job < 0 forms) a pivot that would
// overflow is moved by pert, doubling it each time; without, that overflow is the
// failure (ok false) and the caller reports the pivot's position.
func lagtsDivide[T Float](temp, ak, pert T, perturb bool) (y T, ok bool) {
	sfmin := SafeMin[T]()
	bignum := 1 / sfmin
	for {
		absak := abs(ak)
		if absak < 1 {
			if absak < sfmin {
				if absak == 0 || T(abs(temp)*sfmin) > absak {
					if !perturb {
						return 0, false
					}
					ak = ak + pert
					pert = 2 * pert
					continue
				}
				temp = T(temp * bignum)
				ak = T(ak * bignum)
			} else if abs(temp) > T(absak*bignum) {
				if !perturb {
					return 0, false
				}
				ak = ak + pert
				pert = 2 * pert
				continue
			}
		}
		return temp / ak, true
	}
}

// Lagts is xLAGTS (dlagts.f/slagts.f, 3.12.0): the solution of (T - lambda*I)*x = y
// or of its transpose from the factorization Lagtf made, x overwriting y[0:n]. job
// is 1 (T - lambda*I), 2 (its transpose), and -1, -2 the same with a tiny pivot
// perturbed by tol instead of failing; a non-positive tol is replaced, for a
// negative job, by the reference's default, which is returned (the caller passes it
// back to the next call, as dstein does). info is 0, or for a positive job the
// 1-based index of the pivot that would overflow, with y partly overwritten.
// n >= 0 and job in {-2,-1,1,2} are the caller's.
func Lagts[T Float](job, n int, a, b, c, d []T, in []int, y []T, tol T) (T, int) {
	if n == 0 {
		return tol, 0
	}
	if job < 0 && tol <= 0 {
		eps := epsRound[T]()
		tol = abs(a[0])
		if n > 1 {
			tol = fmaxF(fmaxF(tol, abs(a[1])), abs(b[0]))
		}
		for k := 3; k <= n; k++ {
			tol = fmaxF(fmaxF(fmaxF(tol, abs(a[k-1])), abs(b[k-2])), abs(d[k-3]))
		}
		tol = T(tol * eps)
		if tol == 0 {
			tol = eps
		}
	}
	if job == 1 || job == -1 {
		for k := 2; k <= n; k++ {
			if in[k-2] == 0 {
				y[k-1] = y[k-1] - T(c[k-2]*y[k-2])
			} else {
				temp := y[k-2]
				y[k-2] = y[k-1]
				y[k-1] = temp - T(c[k-2]*y[k-1])
			}
		}
		for k := n; k >= 1; k-- {
			var temp T
			switch {
			case k <= n-2:
				temp = T(y[k-1]-T(b[k-1]*y[k])) - T(d[k-1]*y[k+1])
			case k == n-1:
				temp = y[k-1] - T(b[k-1]*y[k])
			default:
				temp = y[k-1]
			}
			v, ok := lagtsDivide(temp, a[k-1], sign(tol, a[k-1]), job < 0)
			if !ok {
				return tol, k
			}
			y[k-1] = v
		}
		return tol, 0
	}
	// job = 2 or -2.
	for k := 1; k <= n; k++ {
		var temp T
		switch {
		case k >= 3:
			temp = T(y[k-1]-T(b[k-2]*y[k-2])) - T(d[k-3]*y[k-3])
		case k == 2:
			temp = y[k-1] - T(b[k-2]*y[k-2])
		default:
			temp = y[k-1]
		}
		v, ok := lagtsDivide(temp, a[k-1], sign(tol, a[k-1]), job < 0)
		if !ok {
			return tol, k
		}
		y[k-1] = v
	}
	for k := n; k >= 2; k-- {
		if in[k-2] == 0 {
			y[k-2] = y[k-2] - T(c[k-2]*y[k-1])
		} else {
			temp := y[k-2]
			y[k-2] = y[k-1]
			y[k-1] = temp - T(c[k-2]*y[k-1])
		}
	}
	return tol, 0
}
