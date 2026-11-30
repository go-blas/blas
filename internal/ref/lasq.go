package ref

import "math"

// The dqds algorithm: ports of dlasq2.f, dlasq3.f, dlasq4.f, dlasq5.f and
// dlasq6.f of Reference-LAPACK 3.12.0 (tag v3.12.0, SRC), with their single
// precision twins slasq2.f to slasq6.f. They compute all the eigenvalues of a
// symmetric positive definite tridiagonal matrix, given as its qd array, to
// high RELATIVE accuracy (Fernando and Parlett, 1994; LAPACK Working Notes 162
// and 163), and are the engine of xLARRE for RANGE = 'A' and of xBDSQR without
// vectors.
//
// The Fortran indices are kept in the expressions (z[4*n0-3-1] is Z(4*N0-3)),
// so that each line can be read against the source; only the final -1 is the
// 0-based shift. Same rules as qr.go: no FMA (every product that is added to
// something is wrapped in an explicit conversion), the arguments already
// checked. Deviations from the reference, all in docs/design.md decision 15:
//
//   - IEEE is always true (ILAENV(10) is the constant 1 here, since Go is IEEE),
//     so the non-IEEE branches of DLASQ5 (dlasq5.f:231, 341) are not ported, and
//     the flag argument of DLASQ3 and DLASQ5 does not exist. The two arms of
//     DLASQ5 that differ only by the "d < dthresh" test are one code path.
//   - MIN and MAX are the Go builtins, which return NaN when an argument is NaN.
//     DLASQ3 tests DISNAN(DMIN) (dlasq3.f:378), which only a NaN-propagating MIN
//     in DLASQ5 and DLASQ6 can make true, so this is the intended reading of the
//     reference; the compiled Fortran (gfortran) drops the NaN. Every loop of
//     this file is bounded (the retry loop of DLASQ3, which the reference leaves
//     unbounded, gives up after lasq3MaxTry retries: LasqState.Stuck), so
//     non-finite input terminates either way (INFO 2 or 3, or a NaN in the result).
//   - Negative zero is kept where the reference writes -ZERO (negZero).
//   - DLASQ2 does not store the dead values of its first sweeps (EMIN, QMAX and
//     ZMAX before the first iteration are overwritten before they are read).

// Lasq2NbigPer is the factor of NBIG = 100*(N0-I0+1) (dlasq2.f:459): the number
// of dqds steps one unreduced block may take before Lasq2 gives up with INFO = 2.
// Package variable only so that tests can reach that path; not API.
var Lasq2NbigPer = 100

// Lasq2Outer, when positive, replaces the bound N+1 of the outer loop of Lasq2
// (dlasq2.f:370), so that tests can reach INFO = 3. Not API.
var Lasq2Outer = 0

// lasq2BadSigma makes Lasq2 take the INFO = 1 exit (dlasq2.f:385) that no input
// reaches: the E that holds a block boundary is always <= 0 there.
var lasq2BadSigma = false

// lasqSafminScale multiplies the SAFMIN of the guards against under/overflow of
// Lasq2 and Lasq6, so that tests can take those guards on ordinary data. Not API.
var lasqSafminScale = 1.0

func negZero[T Float]() T { return T(math.Copysign(0, -1)) }

// LasqState is the state DLASQ2 passes through DLASQ3, DLASQ4, DLASQ5 and
// DLASQ6 in scalar arguments (the shift type, the minima of the d's, the last
// three d's, the accumulated shift): the reference saves it between calls.
type LasqState[T Float] struct {
	PP                         int // ping-pong: 0, 1, or 2 after a flip of the array
	Dmin, Sigma, Desig, Qmax   T
	Nfail, Iter, Ndiv, Ttype   int
	Dmin1, Dmin2, Dn, Dn1, Dn2 T
	G, Tau                     T
	// Stuck is set by Lasq3 when the dqds step still failed after lasq3MaxTry
	// retries (the reference loops until it succeeds): the block is unchanged,
	// Lasq2 restores it as for INFO = 2. Not in the reference.
	Stuck bool
}

// lasq3MaxTry is the number of retries of a failed dqds step Lasq3 makes before
// it sets Stuck. A step fails at most about four times (the shift type falls
// below -22, then the shift is 0), so this is never reached on any input but a
// broken Lasq5; a variable only so that tests can reach it. Not API.
var lasq3MaxTry = 20

// Lasq2 is xLASQ2 (dlasq2.f): all the eigenvalues of a symmetric positive
// definite tridiagonal matrix given by its qd array. z holds 4n elements, the
// q's and e's of the Cholesky factor in z(1:2n-1) as q1, e1, q2, e2, ..., q_n
// (z(2k-1) = q_k, z(2k) = e_k, all >= 0); on return z(1:n) is the eigenvalues
// in decreasing order, and z(2n+1:2n+5) the trace, the sum of the eigenvalues,
// the iteration count, 100*ndiv/n^2 and the percentage of failures. info is 0,
// -(200+k) when z(k) is negative (n = 1, 2: -201, -202, -203 for z(1), z(2),
// z(3)), 1 (a negative sigma: unreachable by any input), 2 (a block did not
// converge in NBIG = 100*(n0-i0+1) steps; z is then the qd array of the
// remaining matrix, the eigenvalues not being computed) or 3 (the outer loop
// ran more than n+1 times). n >= 0, len(z) >= 4n (and >= 6 for n = 2).
func Lasq2[T Float](n int, z []T) (info int) {
	eps := epsPrec[T]()
	safmin := T(SafeMin[T]() * T(lasqSafminScale))
	tol := T(eps * 100)
	tol2 := T(tol * tol)

	switch {
	case n < 0:
		return -1
	case n == 0:
		return 0
	case n == 1:
		if z[1-1] < 0 {
			return -201
		}
		return 0
	case n == 2:
		switch {
		case z[1-1] < 0:
			return -201
		case z[2-1] < 0:
			return -202
		case z[3-1] < 0:
			return -203
		case z[3-1] > z[1-1]:
			z[1-1], z[3-1] = z[3-1], z[1-1]
		}
		z[5-1] = z[1-1] + z[2-1] + z[3-1]
		if z[2-1] > T(z[3-1]*tol2) {
			t := T(0.5 * T(T(z[1-1]-z[3-1])+z[2-1]))
			s := T(z[3-1] * T(z[2-1]/t))
			if s <= t {
				s = T(z[3-1] * T(z[2-1]/T(t*T(1+sqrt(T(1+T(s/t)))))))
			} else {
				s = T(z[3-1] * T(z[2-1]/T(t+T(sqrt(t)*sqrt(T(t+s))))))
			}
			t = z[1-1] + T(s+z[2-1])
			z[3-1] = T(z[3-1] * T(z[1-1]/t))
			z[1-1] = t
		}
		z[2-1] = z[3-1]
		z[6-1] = z[2-1] + z[1-1]
		return 0
	}

	// Check for negative data and compute the sums of the q's and e's.
	z[2*n-1] = 0
	var d, e T
	for k := 1; k <= 2*(n-1); k += 2 {
		if z[k-1] < 0 {
			return -(200 + k)
		} else if z[k+1-1] < 0 {
			return -(200 + k + 1)
		}
		d += z[k-1]
		e += z[k+1-1]
	}
	if z[2*n-1-1] < 0 {
		return -(200 + 2*n - 1)
	}
	d += z[2*n-1-1]

	// Check for diagonality.
	if e == 0 {
		for k := 2; k <= n; k++ {
			z[k-1] = z[2*k-1-1]
		}
		LasrtD(n, z)
		z[2*n-1-1] = d
		return 0
	}
	trace := d + e

	// (The reference tests TRACE = 0 here, "zero data"; e = 0 returned above and
	// the data is non-negative, so e > 0 and the trace is positive: it cannot hold.)

	// Rearrange the data for locality: z = (q1, qq1, e1, ee1, q2, qq2, ...).
	for k := 2 * n; k >= 2; k -= 2 {
		z[2*k-1] = 0
		z[2*k-1-1] = z[k-1]
		z[2*k-2-1] = 0
		z[2*k-3-1] = z[k-1-1]
	}

	i0, n0 := 1, n

	// Reverse the qd array, if warranted.
	if T(1.5*z[4*i0-3-1]) < z[4*n0-3-1] {
		ipn4 := 4 * (i0 + n0)
		for i4 := 4 * i0; i4 <= 2*(i0+n0-1); i4 += 4 {
			z[i4-3-1], z[ipn4-i4-3-1] = z[ipn4-i4-3-1], z[i4-3-1]
			z[i4-1-1], z[ipn4-i4-5-1] = z[ipn4-i4-5-1], z[i4-1-1]
		}
	}

	// Initial split checking via dqd and Li's test.
	pp := 0
	for k := 1; k <= 2; k++ {
		d = z[4*n0+pp-3-1]
		for i4 := 4*(n0-1) + pp; i4 >= 4*i0+pp; i4 -= 4 {
			if z[i4-1-1] <= T(tol2*d) {
				z[i4-1-1] = negZero[T]()
				d = z[i4-3-1]
			} else {
				d = T(z[i4-3-1] * T(d/T(d+z[i4-1-1])))
			}
		}

		// dqd maps Z to ZZ plus Li's test.
		d = z[4*i0+pp-3-1]
		for i4 := 4*i0 + pp; i4 <= 4*(n0-1)+pp; i4 += 4 {
			z[i4-2*pp-2-1] = d + z[i4-1-1]
			if z[i4-1-1] <= T(tol2*d) {
				z[i4-1-1] = negZero[T]()
				z[i4-2*pp-2-1] = d
				z[i4-2*pp-1] = 0
				d = z[i4+1-1]
			} else if T(safmin*z[i4+1-1]) < z[i4-2*pp-2-1] && T(safmin*z[i4-2*pp-2-1]) < z[i4+1-1] {
				temp := T(z[i4+1-1] / z[i4-2*pp-2-1])
				z[i4-2*pp-1] = T(z[i4-1-1] * temp)
				d = T(d * temp)
			} else {
				z[i4-2*pp-1] = T(z[i4+1-1] * T(z[i4-1-1]/z[i4-2*pp-2-1]))
				d = T(z[i4+1-1] * T(d/z[i4-2*pp-2-1]))
			}
		}
		z[4*n0-pp-2-1] = d
		// (The reference also computes EMIN and QMAX here; both are reset before
		// they are read.)
		pp = 1 - pp
	}

	// Initialise the variables passed through DLASQ3.
	v := &LasqState[T]{Iter: 2}
	v.Ndiv = 2 * (n0 - i0)

	outer := n + 1
	if Lasq2Outer > 0 {
		outer = Lasq2Outer
	}
	for iwhila := 1; iwhila <= outer; iwhila++ {
		if n0 < 1 {
			// Move the q's to the front.
			for k := 2; k <= n; k++ {
				z[k-1] = z[4*k-3-1]
			}
			// Sort and compute the sum of the eigenvalues.
			LasrtD(n, z)
			e = 0
			for k := n; k >= 1; k-- {
				e += z[k-1]
			}
			// Store the trace, sum(eigenvalues) and the information on performance.
			z[2*n+1-1] = trace
			z[2*n+2-1] = e
			z[2*n+3-1] = T(v.Iter)
			z[2*n+4-1] = T(T(v.Ndiv) / T(float64(n)*float64(n)))
			z[2*n+5-1] = T(T(T(100)*T(v.Nfail)) / T(v.Iter))
			return 0
		}

		// While the array is unfinished. E(N0) holds the value of SIGMA when the
		// submatrix in I0:N0 splits from the rest of the array, but negated.
		v.Desig = 0
		if n0 == n {
			v.Sigma = 0
		} else {
			v.Sigma = -z[4*n0-1-1]
		}
		if v.Sigma < 0 || lasq2BadSigma {
			return 1
		}

		// Find the last unreduced submatrix's top index I0, QMAX and EMIN. Find a
		// Gershgorin-type bound if the q's are much greater than the e's.
		var emax, emin, qmin T
		if n0 > i0 {
			emin = abs(z[4*n0-5-1])
		}
		qmin = z[4*n0-3-1]
		v.Qmax = qmin
		i4 := 4 * n0
		for ; i4 >= 8; i4 -= 4 {
			if z[i4-5-1] <= 0 {
				break
			}
			if qmin >= T(4*emax) {
				qmin = min(qmin, z[i4-3-1])
				emax = max(emax, z[i4-5-1])
			}
			v.Qmax = max(v.Qmax, T(z[i4-7-1]+z[i4-5-1]))
			emin = min(emin, z[i4-5-1])
		}
		if i4 < 8 {
			i4 = 4
		}
		i0 = i4 / 4
		pp = 0

		if n0-i0 > 1 {
			dee := z[4*i0-3-1]
			deemin := dee
			kmin := i0
			for i4 := 4*i0 + 1; i4 <= 4*n0-3; i4 += 4 {
				dee = T(z[i4-1] * T(dee/T(dee+z[i4-2-1])))
				if dee <= deemin {
					deemin = dee
					kmin = (i4 + 3) / 4
				}
			}
			if (kmin-i0)*2 < n0-kmin && deemin <= T(0.5*z[4*n0-3-1]) {
				ipn4 := 4 * (i0 + n0)
				pp = 2
				for i4 := 4 * i0; i4 <= 2*(i0+n0-1); i4 += 4 {
					z[i4-3-1], z[ipn4-i4-3-1] = z[ipn4-i4-3-1], z[i4-3-1]
					z[i4-2-1], z[ipn4-i4-2-1] = z[ipn4-i4-2-1], z[i4-2-1]
					z[i4-1-1], z[ipn4-i4-5-1] = z[ipn4-i4-5-1], z[i4-1-1]
					z[i4-1], z[ipn4-i4-4-1] = z[ipn4-i4-4-1], z[i4-1]
				}
			}
		}

		// Put -(initial shift) into DMIN.
		v.Dmin = -max(0, T(qmin-T(T(2*sqrt(qmin))*sqrt(emax))))

		// Now I0:N0 is unreduced. PP = 0 for ping, 1 for pong, and 2 when the Z
		// array was flipped, in which case the deflation tests on entry to DLASQ3
		// are not performed.
		v.PP = pp
		// NBIG in int64 and clamped, so that it cannot wrap where int is 32 bits.
		nbig := int(min(int64(Lasq2NbigPer)*int64(n0-i0+1), math.MaxInt32))
		done, stuck := false, false
		for iwhilb := 1; iwhilb <= nbig; iwhilb++ {
			if i0 > n0 {
				done = true
				break
			}

			// While the submatrix is unfinished take a good dqds step.
			n0 = Lasq3(i0, n0, z, v)
			if v.Stuck {
				// Lasq3 gave up on its retries: v.PP is still the half that holds the
				// block, which is restored as for INFO = 2.
				stuck = true
				break
			}
			v.PP = 1 - v.PP

			// When EMIN is very small check for splits.
			if v.PP == 0 && n0-i0 >= 3 {
				if z[4*n0-1] <= T(tol2*v.Qmax) || z[4*n0-1-1] <= T(tol2*v.Sigma) {
					splt := i0 - 1
					v.Qmax = z[4*i0-3-1]
					emin = z[4*i0-1-1]
					oldemn := z[4*i0-1]
					for i4 := 4 * i0; i4 <= 4*(n0-3); i4 += 4 {
						if z[i4-1] <= T(tol2*z[i4-3-1]) || z[i4-1-1] <= T(tol2*v.Sigma) {
							z[i4-1-1] = -v.Sigma
							splt = i4 / 4
							v.Qmax = 0
							emin = z[i4+3-1]
							oldemn = z[i4+4-1]
						} else {
							v.Qmax = max(v.Qmax, z[i4+1-1])
							emin = min(emin, z[i4-1-1])
							oldemn = min(oldemn, z[i4-1])
						}
					}
					z[4*n0-1-1] = emin
					z[4*n0-1] = oldemn
					i0 = splt + 1
				}
			}
		}
		// The last allowed step may have deflated the whole block, whose
		// eigenvalues then already hold their shift (Lasq3 adds SIGMA when it
		// deflates): the reference adds SIGMA to them again (dlasq2.f:513).
		if done || (!stuck && i0 > n0) {
			continue
		}

		// Maximum number of iterations exceeded: restore the shift SIGMA and place
		// the new d's and e's in a qd array. This might need to be done for several
		// blocks. Deviations (decision 15): (1) the reference repeats the sweep over
		// I0:N0 and never moves I1 off the boundary it starts on, so it loops
		// forever when I0 > 1 (found by FuzzLasq2); here each block is swept in
		// turn, I1:N1 being the previous block. (2) The block I0:N0 lives in the
		// half of Z selected by PP (q at 4k-2, e at 4k when PP = 1), which the
		// reference's sweep does not read; it is copied to the PP = 0 half first.
		// The blocks before it were never touched and are in the PP = 0 half.
		if v.PP == 1 {
			for k := i0; k <= n0; k++ {
				z[4*k-3-1] = z[4*k-2-1]
				if k < n0 {
					z[4*k-1-1] = z[4*k-1]
				}
			}
		}
		i1, n1 := i0, n0
		for {
			tempq := z[4*i1-3-1]
			z[4*i1-3-1] += v.Sigma
			for k := i1 + 1; k <= n1; k++ {
				tempe := z[4*k-5-1]
				z[4*k-5-1] = T(z[4*k-5-1] * T(tempq/z[4*k-7-1]))
				tempq = z[4*k-3-1]
				z[4*k-3-1] = z[4*k-3-1] + v.Sigma + tempe - z[4*k-5-1]
			}

			// Prepare to do this on the previous block if there is one.
			if i1 <= 1 {
				break
			}
			n1 = i1 - 1
			i1 = n1
			// A block boundary holds -SIGMA, which is -0 when SIGMA = 0: the test is
			// the one of the search for I0 (E <= 0 ends the block).
			for i1 >= 2 && z[4*i1-5-1] > 0 {
				i1--
			}
			v.Sigma = -z[4*n1-1-1]
		}
		for k := 1; k <= n; k++ {
			z[2*k-1-1] = z[4*k-3-1]
			// Only the block 1..N0 is unfinished. The rest of the e's must be
			// essentially zero, although sometimes other data has been stored in
			// them.
			if k < n0 {
				z[2*k-1] = z[4*k-1-1]
			} else {
				z[2*k-1] = 0
			}
		}
		return 2
	}
	return 3
}

// Lasq3 is xLASQ3 (dlasq3.f): one dqds iteration on the unreduced block i0:n0 of
// the qd array z, with the deflation test and the choice and acceptance of the
// shift. The state of the iteration is v (PP is changed: 2 becomes 0). It
// returns the new n0, lowered by the number of eigenvalues deflated. The i0 and
// n0 of the call are 1-based, as in the reference.
func Lasq3[T Float](i0, n0 int, z []T, v *LasqState[T]) int {
	n0in := n0
	eps := epsPrec[T]()
	tol := T(eps * 100)
	tol2 := T(tol * tol)
	pp := v.PP
	sigma := v.Sigma

	// Check for deflation.
	for {
		if n0 < i0 {
			v.PP = pp
			return n0
		}
		if n0 == i0 {
			// 1 eigenvalue.
			z[4*n0-3-1] = z[4*n0+pp-3-1] + sigma
			n0--
			continue
		}
		nn := 4*n0 + pp
		if n0 != i0+1 {
			// Check whether E(N0-1) is negligible, 1 eigenvalue.
			if !(z[nn-5-1] > T(tol2*T(sigma+z[nn-3-1])) && z[nn-2*pp-4-1] > T(tol2*z[nn-7-1])) {
				z[4*n0-3-1] = z[4*n0+pp-3-1] + sigma
				n0--
				continue
			}
			// Check whether E(N0-2) is negligible, 2 eigenvalues.
			if z[nn-9-1] > T(tol2*sigma) && z[nn-2*pp-8-1] > T(tol2*z[nn-11-1]) {
				break
			}
		}
		if z[nn-3-1] > z[nn-7-1] {
			z[nn-3-1], z[nn-7-1] = z[nn-7-1], z[nn-3-1]
		}
		t := T(0.5 * T(T(z[nn-7-1]-z[nn-3-1])+z[nn-5-1]))
		if z[nn-5-1] > T(z[nn-3-1]*tol2) && t != 0 {
			s := T(z[nn-3-1] * T(z[nn-5-1]/t))
			if s <= t {
				s = T(z[nn-3-1] * T(z[nn-5-1]/T(t*T(1+sqrt(T(1+T(s/t)))))))
			} else {
				s = T(z[nn-3-1] * T(z[nn-5-1]/T(t+T(sqrt(t)*sqrt(T(t+s))))))
			}
			t = z[nn-7-1] + T(s+z[nn-5-1])
			z[nn-3-1] = T(z[nn-3-1] * T(z[nn-7-1]/t))
			z[nn-7-1] = t
		}
		z[4*n0-7-1] = z[nn-7-1] + sigma
		z[4*n0-3-1] = z[nn-3-1] + sigma
		n0 -= 2
	}

	if pp == 2 {
		pp = 0
	}
	v.PP = pp

	// Reverse the qd array, if warranted.
	if v.Dmin <= 0 || n0 < n0in {
		if T(1.5*z[4*i0+pp-3-1]) < z[4*n0+pp-3-1] {
			ipn4 := 4 * (i0 + n0)
			for j4 := 4 * i0; j4 <= 2*(i0+n0-1); j4 += 4 {
				z[j4-3-1], z[ipn4-j4-3-1] = z[ipn4-j4-3-1], z[j4-3-1]
				z[j4-2-1], z[ipn4-j4-2-1] = z[ipn4-j4-2-1], z[j4-2-1]
				z[j4-1-1], z[ipn4-j4-5-1] = z[ipn4-j4-5-1], z[j4-1-1]
				z[j4-1], z[ipn4-j4-4-1] = z[ipn4-j4-4-1], z[j4-1]
			}
			if n0-i0 <= 4 {
				z[4*n0+pp-1-1] = z[4*i0+pp-1-1]
				z[4*n0-pp-1] = z[4*i0-pp-1]
			}
			v.Dmin2 = min(v.Dmin2, z[4*n0+pp-1-1])
			z[4*n0+pp-1-1] = min(z[4*n0+pp-1-1], z[4*i0+pp-1-1], z[4*i0+pp+3-1])
			z[4*n0-pp-1] = min(z[4*n0-pp-1], z[4*i0-pp-1], z[4*i0-pp+4-1])
			v.Qmax = max(v.Qmax, z[4*i0+pp-3-1], z[4*i0+pp+1-1])
			v.Dmin = negZero[T]()
		}
	}

	// Choose a shift.
	Lasq4(i0, n0, z, pp, n0in, v)

	// Call dqds until DMIN > 0.
	underflow := false
	for try := 0; ; try++ {
		if try > lasq3MaxTry {
			v.Stuck = true
			return n0
		}
		Lasq5(i0, n0, z, pp, eps, v)
		v.Ndiv += n0 - i0 + 2
		v.Iter++

		// Check the status.
		if v.Dmin >= 0 && v.Dmin1 >= 0 {
			// Success.
			break
		} else if v.Dmin < 0 && v.Dmin1 > 0 && z[4*(n0-1)-pp-1] < T(tol*T(sigma+v.Dn1)) && abs(v.Dn) < T(tol*sigma) {
			// Convergence hidden by a negative DN.
			z[4*(n0-1)-pp+2-1] = 0
			v.Dmin = 0
			break
		} else if v.Dmin < 0 {
			// TAU too big. Select a new TAU and try again.
			v.Nfail++
			if v.Ttype < -22 {
				// Failed twice. Play it safe.
				v.Tau = 0
			} else if v.Dmin1 > 0 {
				// Late failure. Gives an excellent shift.
				v.Tau = T(T(v.Tau+v.Dmin) * T(1-T(2*eps)))
				v.Ttype -= 11
			} else {
				// Early failure. Divide by 4.
				v.Tau = T(0.25 * v.Tau)
				v.Ttype -= 12
			}
		} else if v.Tau == 0 {
			// NaN, or possible underflow: play it safe with the dqd. (The reference
			// has a separate arm for DMIN >= 0 > DMIN1, which the NaN-propagating
			// minima of Lasq5 make impossible: DMIN <= DMIN1 or both are NaN.)
			underflow = true
			break
		} else {
			// NaN with a shift: try again without.
			v.Tau = 0
		}
	}

	if underflow {
		// Risk of underflow.
		Lasq6(i0, n0, z, pp, v)
		v.Ndiv += n0 - i0 + 2
		v.Iter++
		v.Tau = 0
	}

	if v.Tau < sigma {
		v.Desig += v.Tau
		t := sigma + v.Desig
		v.Desig -= T(t - sigma)
		sigma = t
	} else {
		t := sigma + v.Tau
		v.Desig = T(sigma-T(t-v.Tau)) + v.Desig
		sigma = t
	}
	v.Sigma = sigma
	return n0
}

// Lasq4 is xLASQ4 (dlasq4.f): the shift TAU of the next dqds step, from the d's
// the last step left in v and the type of shift it used (TTYPE; -1 for a forced
// shift, -2 to -12 for the others). Like the reference, several tests return
// without setting TAU (it keeps its value) when the q's and e's are out of order.
func Lasq4[T Float](i0, n0 int, z []T, pp, n0in int, v *LasqState[T]) {
	const (
		cnst1 = 0.5630
		cnst2 = 1.010
		cnst3 = 1.050
		third = 0.3330
	)

	// A negative DMIN forces the shift to take that absolute value; TTYPE records
	// the type of shift.
	if v.Dmin <= 0 {
		v.Tau = -v.Dmin
		v.Ttype = -1
		return
	}

	nn := 4*n0 + pp
	var s T
	switch {
	case n0in == n0:
		// No eigenvalues deflated.
		switch {
		case v.Dmin == v.Dn || v.Dmin == v.Dn1:
			b1 := T(sqrt(z[nn-3-1]) * sqrt(z[nn-5-1]))
			b2 := T(sqrt(z[nn-7-1]) * sqrt(z[nn-9-1]))
			a2 := z[nn-7-1] + z[nn-5-1]

			if v.Dmin == v.Dn && v.Dmin1 == v.Dn1 {
				// Cases 2 and 3.
				gap2 := T(v.Dmin2-a2) - T(v.Dmin2*0.25)
				var gap1 T
				if gap2 > 0 && gap2 > b2 {
					gap1 = T(a2-v.Dn) - T(T(b2/gap2)*b2)
				} else {
					gap1 = T(a2-v.Dn) - T(b1+b2)
				}
				if gap1 > 0 && gap1 > b1 {
					s = max(T(v.Dn-T(T(b1/gap1)*b1)), T(0.5*v.Dmin))
					v.Ttype = -2
				} else {
					s = 0
					if v.Dn > b1 {
						s = v.Dn - b1
					}
					if a2 > T(b1+b2) {
						s = min(s, T(a2-T(b1+b2)))
					}
					s = max(s, T(third*v.Dmin))
					v.Ttype = -3
				}
			} else {
				// Case 4.
				v.Ttype = -4
				s = T(0.25 * v.Dmin)
				var gam T
				var np int
				if v.Dmin == v.Dn {
					gam = v.Dn
					a2 = 0
					if z[nn-5-1] > z[nn-7-1] {
						return
					}
					b2 = T(z[nn-5-1] / z[nn-7-1])
					np = nn - 9
				} else {
					np = nn - 2*pp
					gam = v.Dn1
					if z[np-4-1] > z[np-2-1] {
						return
					}
					a2 = T(z[np-4-1] / z[np-2-1])
					if z[nn-9-1] > z[nn-11-1] {
						return
					}
					b2 = T(z[nn-9-1] / z[nn-11-1])
					np = nn - 13
				}

				// Approximate the contribution to the norm squared from I < NN-1.
				a2 += b2
				for i4 := np; i4 >= 4*i0-1+pp; i4 -= 4 {
					if b2 == 0 {
						break
					}
					b1 = b2
					if z[i4-1] > z[i4-2-1] {
						return
					}
					b2 = T(b2 * T(z[i4-1]/z[i4-2-1]))
					a2 += b2
					if T(100*max(b2, b1)) < a2 || cnst1 < a2 {
						break
					}
				}
				a2 = T(cnst3 * a2)

				// Rayleigh quotient residual bound.
				if a2 < cnst1 {
					s = T(T(gam*T(1-sqrt(a2))) / T(1+a2))
				}
			}
		case v.Dmin == v.Dn2:
			// Case 5.
			v.Ttype = -5
			s = T(0.25 * v.Dmin)

			// Compute the contribution to the norm squared from I > NN-2.
			np := nn - 2*pp
			b1 := z[np-2-1]
			b2 := z[np-6-1]
			gam := v.Dn2
			if z[np-8-1] > b2 || z[np-4-1] > b1 {
				return
			}
			a2 := T(T(z[np-8-1]/b2) * T(1+T(z[np-4-1]/b1)))

			// Approximate the contribution to the norm squared from I < NN-2.
			if n0-i0 > 2 {
				b2 = T(z[nn-13-1] / z[nn-15-1])
				a2 += b2
				for i4 := nn - 17; i4 >= 4*i0-1+pp; i4 -= 4 {
					if b2 == 0 {
						break
					}
					b1 = b2
					if z[i4-1] > z[i4-2-1] {
						return
					}
					b2 = T(b2 * T(z[i4-1]/z[i4-2-1]))
					a2 += b2
					if T(100*max(b2, b1)) < a2 || cnst1 < a2 {
						break
					}
				}
				a2 = T(cnst3 * a2)
			}

			if a2 < cnst1 {
				s = T(T(gam*T(1-sqrt(a2))) / T(1+a2))
			}
		default:
			// Case 6, no information to guide us.
			if v.Ttype == -6 {
				v.G += T(third * T(1-v.G))
			} else if v.Ttype == -18 {
				v.G = T(0.25 * third)
			} else {
				v.G = 0.25
			}
			s = T(v.G * v.Dmin)
			v.Ttype = -6
		}

	case n0in == n0+1:
		// One eigenvalue just deflated. Use DMIN1, DN1 for DMIN and DN.
		if v.Dmin1 == v.Dn1 && v.Dmin2 == v.Dn2 {
			// Cases 7 and 8.
			v.Ttype = -7
			s = T(third * v.Dmin1)
			if z[nn-5-1] > z[nn-7-1] {
				return
			}
			b1 := T(z[nn-5-1] / z[nn-7-1])
			b2 := b1
			if b2 != 0 {
				for i4 := 4*n0 - 9 + pp; i4 >= 4*i0-1+pp; i4 -= 4 {
					a2 := b1
					if z[i4-1] > z[i4-2-1] {
						return
					}
					b1 = T(b1 * T(z[i4-1]/z[i4-2-1]))
					b2 += b1
					if T(100*max(b1, a2)) < b2 {
						break
					}
				}
			}
			b2 = sqrt(T(cnst3 * b2))
			a2 := T(v.Dmin1 / T(1+T(b2*b2)))
			gap2 := T(0.5*v.Dmin2) - a2
			if gap2 > 0 && gap2 > T(b2*a2) {
				s = max(s, T(a2*T(1-T(T(T(cnst2*a2)*T(b2/gap2))*b2))))
			} else {
				s = max(s, T(a2*T(1-T(cnst2*b2))))
				v.Ttype = -8
			}
		} else {
			// Case 9.
			s = T(0.25 * v.Dmin1)
			if v.Dmin1 == v.Dn1 {
				s = T(0.5 * v.Dmin1)
			}
			v.Ttype = -9
		}

	case n0in == n0+2:
		// Two eigenvalues deflated. Use DMIN2, DN2 for DMIN and DN.
		// Cases 10 and 11.
		if v.Dmin2 == v.Dn2 && T(2*z[nn-5-1]) < z[nn-7-1] {
			v.Ttype = -10
			s = T(third * v.Dmin2)
			if z[nn-5-1] > z[nn-7-1] {
				return
			}
			b1 := T(z[nn-5-1] / z[nn-7-1])
			b2 := b1
			if b2 != 0 {
				for i4 := 4*n0 - 9 + pp; i4 >= 4*i0-1+pp; i4 -= 4 {
					if z[i4-1] > z[i4-2-1] {
						return
					}
					b1 = T(b1 * T(z[i4-1]/z[i4-2-1]))
					b2 += b1
					if T(100*b1) < b2 {
						break
					}
				}
			}
			b2 = sqrt(T(cnst3 * b2))
			a2 := T(v.Dmin2 / T(1+T(b2*b2)))
			gap2 := T(T(z[nn-7-1]+z[nn-9-1])-T(sqrt(z[nn-11-1])*sqrt(z[nn-9-1]))) - a2
			if gap2 > 0 && gap2 > T(b2*a2) {
				s = max(s, T(a2*T(1-T(T(T(cnst2*a2)*T(b2/gap2))*b2))))
			} else {
				s = max(s, T(a2*T(1-T(cnst2*b2))))
			}
		} else {
			s = T(0.25 * v.Dmin2)
			v.Ttype = -11
		}

	case n0in > n0+2:
		// Case 12, more than two eigenvalues deflated. No information.
		s = 0
		v.Ttype = -12
	}
	v.Tau = s
}

// Lasq5 is xLASQ5 (dlasq5.f), for IEEE arithmetic: one dqds transform of the
// block i0:n0 of z with the shift v.Tau (or, if it is negligible against
// eps*(sigma+tau), with none, flushing to zero the d's below that threshold),
// setting the minimum of the d's (Dmin, Dmin1, Dmin2) and the last three
// (Dn, Dn1, Dn2). Nothing is done on a block of fewer than three.
func Lasq5[T Float](i0, n0 int, z []T, pp int, eps T, v *LasqState[T]) {
	if n0-i0-1 <= 0 {
		return
	}
	dthresh := T(eps * T(v.Sigma+v.Tau))
	if v.Tau < T(dthresh*0.5) {
		v.Tau = 0
	}
	tau := v.Tau
	flush := tau == 0 // the reference's second arm: the same loops, plus d < dthresh -> 0

	j4 := 4*i0 + pp - 3
	emin := z[j4+4-1]
	d := z[j4-1] - tau
	dmin := d
	v.Dmin1 = -z[j4-1]

	if pp == 0 {
		for j4 = 4 * i0; j4 <= 4*(n0-3); j4 += 4 {
			z[j4-2-1] = d + z[j4-1-1]
			temp := T(z[j4+1-1] / z[j4-2-1])
			d = T(d*temp) - tau
			if flush && d < dthresh {
				d = 0
			}
			dmin = min(dmin, d)
			z[j4-1] = T(z[j4-1-1] * temp)
			emin = min(z[j4-1], emin)
		}
	} else {
		for j4 = 4 * i0; j4 <= 4*(n0-3); j4 += 4 {
			z[j4-3-1] = d + z[j4-1]
			temp := T(z[j4+2-1] / z[j4-3-1])
			d = T(d*temp) - tau
			if flush && d < dthresh {
				d = 0
			}
			dmin = min(dmin, d)
			z[j4-1-1] = T(z[j4-1] * temp)
			emin = min(z[j4-1-1], emin)
		}
	}

	// Unroll the last two steps.
	v.Dn2 = d
	v.Dmin2 = dmin
	j4 = 4*(n0-2) - pp
	j4p2 := j4 + 2*pp - 1
	z[j4-2-1] = v.Dn2 + z[j4p2-1]
	z[j4-1] = T(z[j4p2+2-1] * T(z[j4p2-1]/z[j4-2-1]))
	v.Dn1 = T(z[j4p2+2-1]*T(v.Dn2/z[j4-2-1])) - tau
	dmin = min(dmin, v.Dn1)

	v.Dmin1 = dmin
	j4 += 4
	j4p2 = j4 + 2*pp - 1
	z[j4-2-1] = v.Dn1 + z[j4p2-1]
	z[j4-1] = T(z[j4p2+2-1] * T(z[j4p2-1]/z[j4-2-1]))
	v.Dn = T(z[j4p2+2-1]*T(v.Dn1/z[j4-2-1])) - tau
	dmin = min(dmin, v.Dn)
	v.Dmin = dmin

	z[j4+2-1] = v.Dn
	z[4*n0-pp-1] = emin
}

// Lasq6 is xLASQ6 (dlasq6.f): the dqd transform (no shift) of the block i0:n0 of
// z, with a test for division by zero and for under/overflow; Lasq3 calls it when
// Lasq5 left a NaN or possible underflow.
func Lasq6[T Float](i0, n0 int, z []T, pp int, v *LasqState[T]) {
	if n0-i0-1 <= 0 {
		return
	}
	safmin := T(SafeMin[T]() * T(lasqSafminScale))
	j4 := 4*i0 + pp - 3
	emin := z[j4+4-1]
	d := z[j4-1]
	dmin := d

	if pp == 0 {
		for j4 = 4 * i0; j4 <= 4*(n0-3); j4 += 4 {
			z[j4-2-1] = d + z[j4-1-1]
			if z[j4-2-1] == 0 {
				z[j4-1] = 0
				d = z[j4+1-1]
				dmin = d
				emin = 0
			} else if T(safmin*z[j4+1-1]) < z[j4-2-1] && T(safmin*z[j4-2-1]) < z[j4+1-1] {
				temp := T(z[j4+1-1] / z[j4-2-1])
				z[j4-1] = T(z[j4-1-1] * temp)
				d = T(d * temp)
			} else {
				z[j4-1] = T(z[j4+1-1] * T(z[j4-1-1]/z[j4-2-1]))
				d = T(z[j4+1-1] * T(d/z[j4-2-1]))
			}
			dmin = min(dmin, d)
			emin = min(emin, z[j4-1])
		}
	} else {
		for j4 = 4 * i0; j4 <= 4*(n0-3); j4 += 4 {
			z[j4-3-1] = d + z[j4-1]
			if z[j4-3-1] == 0 {
				z[j4-1-1] = 0
				d = z[j4+2-1]
				dmin = d
				emin = 0
			} else if T(safmin*z[j4+2-1]) < z[j4-3-1] && T(safmin*z[j4-3-1]) < z[j4+2-1] {
				temp := T(z[j4+2-1] / z[j4-3-1])
				z[j4-1-1] = T(z[j4-1] * temp)
				d = T(d * temp)
			} else {
				z[j4-1-1] = T(z[j4+2-1] * T(z[j4-1]/z[j4-3-1]))
				d = T(z[j4+2-1] * T(d/z[j4-3-1]))
			}
			dmin = min(dmin, d)
			emin = min(emin, z[j4-1-1])
		}
	}

	// Unroll the last two steps.
	v.Dn2 = d
	v.Dmin2 = dmin
	j4 = 4*(n0-2) - pp
	j4p2 := j4 + 2*pp - 1
	z[j4-2-1] = v.Dn2 + z[j4p2-1]
	if z[j4-2-1] == 0 {
		z[j4-1] = 0
		v.Dn1 = z[j4p2+2-1]
		dmin = v.Dn1
		emin = 0
	} else if T(safmin*z[j4p2+2-1]) < z[j4-2-1] && T(safmin*z[j4-2-1]) < z[j4p2+2-1] {
		temp := T(z[j4p2+2-1] / z[j4-2-1])
		z[j4-1] = T(z[j4p2-1] * temp)
		v.Dn1 = T(v.Dn2 * temp)
	} else {
		z[j4-1] = T(z[j4p2+2-1] * T(z[j4p2-1]/z[j4-2-1]))
		v.Dn1 = T(z[j4p2+2-1] * T(v.Dn2/z[j4-2-1]))
	}
	dmin = min(dmin, v.Dn1)

	v.Dmin1 = dmin
	j4 += 4
	j4p2 = j4 + 2*pp - 1
	z[j4-2-1] = v.Dn1 + z[j4p2-1]
	if z[j4-2-1] == 0 {
		z[j4-1] = 0
		v.Dn = z[j4p2+2-1]
		dmin = v.Dn
		emin = 0
	} else if T(safmin*z[j4p2+2-1]) < z[j4-2-1] && T(safmin*z[j4-2-1]) < z[j4p2+2-1] {
		temp := T(z[j4p2+2-1] / z[j4-2-1])
		z[j4-1] = T(z[j4p2-1] * temp)
		v.Dn = T(v.Dn1 * temp)
	} else {
		z[j4-1] = T(z[j4p2+2-1] * T(z[j4p2-1]/z[j4-2-1]))
		v.Dn = T(z[j4p2+2-1] * T(v.Dn1/z[j4-2-1]))
	}
	dmin = min(dmin, v.Dn)
	v.Dmin = dmin

	z[j4+2-1] = v.Dn
	z[4*n0-pp-1] = emin
}
