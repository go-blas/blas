package ref

import "math"

// The divide and conquer symmetric tridiagonal eigensolver of LAPACK 3.12.0
// (dstedc.f and the DLAED family, dlamrg.f), ported line by line with the
// reference's loop variables (1-based, written i-1 where they index). Arithmetic
// is rounded to T after each operation, as in package ref's other ports: no
// fused multiply-add.

// Lamrg is xLAMRG (dlamrg.f): index (n1+n2) receives the permutation that merges
// the two sorted runs a(1:n1) and a(n1+1:n1+n2), each read forward (dtrd = 1) or
// backward (dtrd = -1), into ascending order. n1, n2 > 0 as the callers have them.
func Lamrg[T Float](n1, n2 int, a []T, dtrd1, dtrd2 int, index []int) {
	n1sv, n2sv := n1, n2
	ind1, ind2 := n1, n1+n2
	if dtrd1 > 0 {
		ind1 = 1
	}
	if dtrd2 > 0 {
		ind2 = 1 + n1
	}
	i := 1
	for n1sv > 0 && n2sv > 0 {
		if a[ind1-1] <= a[ind2-1] {
			index[i-1] = ind1
			i++
			ind1 += dtrd1
			n1sv--
		} else {
			index[i-1] = ind2
			i++
			ind2 += dtrd2
			n2sv--
		}
	}
	if n1sv == 0 {
		for k := 1; k <= n2sv; k++ {
			index[i-1] = ind2
			i++
			ind2 += dtrd2
		}
	} else {
		for k := 1; k <= n1sv; k++ {
			index[i-1] = ind1
			i++
			ind1 += dtrd1
		}
	}
}

// Laed5 is xLAED5 (dlaed5.f): the i-th (1 or 2) eigenvalue dlam of the 2 x 2
// problem diag(d) + rho*z*z**T, d(1) < d(2), and the normalised eigenvector in
// delta.
func Laed5[T Float](i int, d, z, delta []T, rho T) (dlam T) {
	del := T(d[1] - d[0])
	var b, c, tau T
	if i == 1 {
		w := T(1 + T(T(2*rho)*T(T(z[1]*z[1])-T(z[0]*z[0])))/del)
		if w > 0 {
			b = T(del + T(rho*T(T(z[0]*z[0])+T(z[1]*z[1]))))
			c = T(T(T(rho*z[0])*z[0]) * del)
			// B > ZERO, always.
			tau = T(T(2*c) / T(b+sqrt(abs(T(T(b*b)-T(4*c))))))
			dlam = T(d[0] + tau)
			delta[0] = T(-z[0] / tau)
			delta[1] = T(z[1] / T(del-tau))
		} else {
			b = T(-del + T(rho*T(T(z[0]*z[0])+T(z[1]*z[1]))))
			c = T(T(T(rho*z[1])*z[1]) * del)
			if b > 0 {
				tau = T(T(-2*c) / T(b+sqrt(T(T(b*b)+T(4*c)))))
			} else {
				tau = T(T(b-sqrt(T(T(b*b)+T(4*c)))) / 2)
			}
			dlam = T(d[1] + tau)
			delta[0] = T(-z[0] / T(del+tau))
			delta[1] = T(-z[1] / tau)
		}
		temp := sqrt(T(T(delta[0]*delta[0]) + T(delta[1]*delta[1])))
		delta[0] = T(delta[0] / temp)
		delta[1] = T(delta[1] / temp)
		return dlam
	}
	// Now i = 2.
	b = T(-del + T(rho*T(T(z[0]*z[0])+T(z[1]*z[1]))))
	c = T(T(T(rho*z[1])*z[1]) * del)
	if b > 0 {
		tau = T(T(b+sqrt(T(T(b*b)+T(4*c)))) / 2)
	} else {
		tau = T(T(2*c) / T(-b+sqrt(T(T(b*b)+T(4*c)))))
	}
	dlam = T(d[1] + tau)
	delta[0] = T(-z[0] / T(del+tau))
	delta[1] = T(-z[1] / tau)
	temp := sqrt(T(T(delta[0]*delta[0]) + T(delta[1]*delta[1])))
	delta[0] = T(delta[0] / temp)
	delta[1] = T(delta[1] / temp)
	return dlam
}

// MaxItLaed6 is the iteration limit of Laed6 (MAXIT in dlaed6.f).
var MaxItLaed6 = 40

// small1 is SMALL1 of dlaed6.f, BASE**INT(LOG(SAFMIN)/LOG(BASE)/3): the
// exponent of SAFMIN (-126 or -1022) divided by three, truncated.
func small1[T Float]() T {
	_, e := math.Frexp(float64(SafeMin[T]()))
	return T(math.Ldexp(1, (e-1)/3))
}

// Laed6 is xLAED6 (dlaed6.f): the root tau of the cubic-model secular function
// f(tau) = finit + tau*sum z(i)/(d(i)*(d(i)-tau)) over three poles, in the
// interval of d(2), d(3) (orgati) or d(1), d(2), by the Gragg-Thornton-Warner
// iteration. info is 1 when it did not converge in MaxItLaed6 iterations.
func Laed6[T Float](kniter int, orgati bool, rho T, d, z []T, finit T) (tau T, info int) {
	var lbd, ubd T
	if orgati {
		lbd, ubd = d[1], d[2]
	} else {
		lbd, ubd = d[0], d[1]
	}
	if finit < 0 {
		lbd = 0
	} else {
		ubd = 0
	}
	niter := 1
	tau = 0
	if kniter == 2 {
		var a, b, c, temp T
		if orgati {
			temp = T(T(d[2]-d[1]) / 2)
			c = T(rho + T(z[0]/T(T(d[0]-d[1])-temp)))
			a = T(T(c*T(d[1]+d[2])) + z[1] + z[2])
			b = T(T(T(c*d[1])*d[2]) + T(z[1]*d[2]) + T(z[2]*d[1]))
		} else {
			temp = T(T(d[0]-d[1]) / 2)
			c = T(rho + T(z[2]/T(T(d[2]-d[1])-temp)))
			a = T(T(c*T(d[0]+d[1])) + z[0] + z[1])
			b = T(T(T(c*d[0])*d[1]) + T(z[0]*d[1]) + T(z[1]*d[0]))
		}
		temp = max(abs(a), abs(b), abs(c))
		a = T(a / temp)
		b = T(b / temp)
		c = T(c / temp)
		switch {
		case c == 0:
			tau = T(b / a)
		case a <= 0:
			tau = T(T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
		default:
			tau = T(T(2*b) / T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
		}
		if tau < lbd || tau > ubd {
			tau = T(T(lbd+ubd) / 2)
		}
		if d[0] == tau || d[1] == tau || d[2] == tau {
			tau = 0
		} else {
			temp = T(finit + T(T(tau*z[0])/T(d[0]*T(d[0]-tau))) +
				T(T(tau*z[1])/T(d[1]*T(d[1]-tau))) +
				T(T(tau*z[2])/T(d[2]*T(d[2]-tau))))
			if temp <= 0 {
				lbd = tau
			} else {
				ubd = tau
			}
			if abs(finit) <= abs(temp) {
				tau = 0
			}
		}
	}
	// Get machine parameters for possible scaling to avoid overflow.
	eps := epsRound[T]()
	sm1 := small1[T]()
	sminv1 := T(1 / sm1)
	sm2 := T(sm1 * sm1)
	sminv2 := T(sminv1 * sminv1)
	// Determine if scaling of inputs is necessary to avoid overflow when
	// computing 1/TEMP**3.
	var temp T
	if orgati {
		temp = min(abs(T(d[1]-tau)), abs(T(d[2]-tau)))
	} else {
		temp = min(abs(T(d[0]-tau)), abs(T(d[1]-tau)))
	}
	scale := false
	var sclfac, sclinv T
	var dscale, zscale [3]T
	if temp <= sm1 {
		scale = true
		if temp <= sm2 {
			// Scale up by the power of the radix nearest 1/SAFMIN**(2/3).
			sclfac, sclinv = sminv2, sm2
		} else {
			// Scale up by the power of the radix nearest 1/SAFMIN**(1/3).
			sclfac, sclinv = sminv1, sm1
		}
		// Scaling up is safe because D, Z, TAU are scaled elsewhere to be O(1).
		for i := 0; i < 3; i++ {
			dscale[i] = T(d[i] * sclfac)
			zscale[i] = T(z[i] * sclfac)
		}
		tau = T(tau * sclfac)
		lbd = T(lbd * sclfac)
		ubd = T(ubd * sclfac)
	} else {
		for i := 0; i < 3; i++ {
			dscale[i] = d[i]
			zscale[i] = z[i]
		}
	}
	var fc, df, ddf T
	for i := 0; i < 3; i++ {
		temp = T(1 / T(dscale[i]-tau))
		temp1 := T(zscale[i] * temp)
		temp2 := T(temp1 * temp)
		temp3 := T(temp2 * temp)
		fc = T(fc + T(temp1/dscale[i]))
		df = T(df + temp2)
		ddf = T(ddf + temp3)
	}
	f := T(finit + T(tau*fc))
	// dlaed6.f:313 is IF( ABS(F).LE.ZERO ) GO TO 60: written as a negation so
	// that a NaN f iterates (and fails with info 1), as in the reference.
	if !(abs(f) <= 0) {
		if f <= 0 {
			lbd = tau
		} else {
			ubd = tau
		}
		// Iteration begins: the Gragg-Thornton-Warner cubic convergent scheme.
		// Iterations go up monotonically if finit < 0, down if finit > 0.
		iter := niter + 1
		converged := false
	iterate:
		for niter = iter; niter <= MaxItLaed6; niter++ {
			var temp1, temp2 T
			if orgati {
				temp1 = T(dscale[1] - tau)
				temp2 = T(dscale[2] - tau)
			} else {
				temp1 = T(dscale[0] - tau)
				temp2 = T(dscale[1] - tau)
			}
			a := T(T(T(temp1+temp2)*f) - T(T(temp1*temp2)*df))
			b := T(T(temp1*temp2) * f)
			c := T(T(f-T(T(temp1+temp2)*df)) + T(T(temp1*temp2)*ddf))
			temp = max(abs(a), abs(b), abs(c))
			a = T(a / temp)
			b = T(b / temp)
			c = T(c / temp)
			var eta T
			switch {
			case c == 0:
				eta = T(b / a)
			case a <= 0:
				eta = T(T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
			default:
				eta = T(T(2*b) / T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
			}
			if T(f*eta) >= 0 {
				eta = T(-f / df)
			}
			tau = T(tau + eta)
			if tau < lbd || tau > ubd {
				tau = T(T(lbd+ubd) / 2)
			}
			fc, df, ddf = 0, 0, 0
			var erretm T
			for i := 0; i < 3; i++ {
				if T(dscale[i]-tau) == 0 {
					converged = true
					break iterate
				}
				temp = T(1 / T(dscale[i]-tau))
				temp1 = T(zscale[i] * temp)
				temp2 = T(temp1 * temp)
				temp3 := T(temp2 * temp)
				temp4 := T(temp1 / dscale[i])
				fc = T(fc + temp4)
				erretm = T(erretm + abs(temp4))
				df = T(df + temp2)
				ddf = T(ddf + temp3)
			}
			f = T(finit + T(tau*fc))
			erretm = T(T(8*T(abs(finit)+T(abs(tau)*erretm))) + T(abs(tau)*df))
			if abs(f) <= T(T(4*eps)*erretm) || T(ubd-lbd) <= T(T(4*eps)*abs(tau)) {
				converged = true
				break iterate
			}
			if f <= 0 {
				lbd = tau
			} else {
				ubd = tau
			}
		}
		if !converged {
			info = 1
		}
	}
	// Undo scaling.
	if scale {
		tau = T(tau * sclinv)
	}
	return tau, info
}

// laed4A0 is the replacement of A = 0 when C = 0 too, in the first step of Laed4
// (dlaed4.f:631, "IF( A.EQ.ZERO )"): a unchanged when it is not zero. The two
// zeros together need an exact cancellation that no data searched reached (40
// million dyadic and random secular equations, both precisions), so the branch is
// a function that its own test calls, with ZI, ZIP1 the entries i and i+1 of z and
// DELI, DELIP1 those of delta.
func laed4A0[T Float](a T, orgati bool, zi, zip1, deli, delip1, dd T) T {
	switch {
	case a != 0:
		return a
	case orgati:
		return T(T(zi*zi) + T(T(delip1*delip1)*dd))
	}
	return T(T(zip1*zip1) + T(T(deli*deli)*dd))
}

// MaxItLaed4 is the iteration limit of Laed4 (MAXIT in dlaed4.f).
var MaxItLaed4 = 30

// Laed4 is xLAED4 (dlaed4.f): the i-th eigenvalue dlam of the rank-one
// modification diag(d) + rho*z*z**T of a diagonal matrix with d(1) < ... < d(n),
// and in delta the vector d(j) - dlam (the eigenvector, up to the scaling the
// caller applies, is z(j)/delta(j)). rho > 0 and ||z|| = 1. info is 1 when the
// iteration did not converge in MaxItLaed4 steps (dlam is then the last iterate)
// or when Laed6 did not.
func Laed4[T Float](n, i int, d, z, delta []T, rho T) (dlam T, info int) {
	// Quick return for n = 1 and 2.
	if n == 1 {
		// Presumably, i = 1 upon entry.
		dlam = T(d[0] + T(T(rho*z[0])*z[0]))
		delta[0] = 1
		return dlam, 0
	}
	if n == 2 {
		return Laed5(i, d, z, delta, rho), 0
	}
	eps := epsRound[T]()
	rhoinv := T(1 / rho)
	var (
		a, b, c, del, dltlb, dltub, dpsi, dphi, dw, erretm, eta T
		midpt, phi, prew, psi, tau, temp, temp1, w              T
	)
	// psiSum evaluates PSI, its derivative DPSI and the ERRETM sum over
	// j = 1 .. upto (delta is read as is).
	psiSum := func(upto int) {
		dpsi, psi, erretm = 0, 0, 0
		for j := 1; j <= upto; j++ {
			temp = T(z[j-1] / delta[j-1])
			psi = T(psi + T(z[j-1]*temp))
			dpsi = T(dpsi + T(temp*temp))
			erretm = T(erretm + psi)
		}
		erretm = abs(erretm)
	}
	// phiSum evaluates PHI and DPHI over j = n .. from, ERRETM accumulating PHI.
	phiSum := func(from int) {
		dphi, phi = 0, 0
		for j := n; j >= from; j-- {
			temp = T(z[j-1] / delta[j-1])
			phi = T(phi + T(z[j-1]*temp))
			dphi = T(dphi + T(temp*temp))
			erretm = T(erretm + phi)
		}
	}
	if i == n {
		// The case i = n. Initialize some basic variables.
		ii := n - 1
		niter := 1
		// Calculate the initial guess.
		midpt = T(rho / 2)
		// If ||Z||_2 is not one, then TEMP should be set to RHO * ||Z||_2^2 / TWO.
		for j := 1; j <= n; j++ {
			delta[j-1] = T(T(d[j-1]-d[i-1]) - midpt)
		}
		psi = 0
		for j := 1; j <= n-2; j++ {
			psi = T(psi + T(T(z[j-1]*z[j-1])/delta[j-1]))
		}
		c = T(rhoinv + psi)
		w = T(c + T(T(z[ii-1]*z[ii-1])/delta[ii-1]) + T(T(z[n-1]*z[n-1])/delta[n-1]))
		if w <= 0 {
			temp = T(T(T(z[n-2]*z[n-2])/T(T(d[n-1]-d[n-2])+rho)) + T(T(z[n-1]*z[n-1])/rho))
			if c <= temp {
				tau = rho
			} else {
				del = T(d[n-1] - d[n-2])
				a = T(T(T(-c*del)+T(z[n-2]*z[n-2])) + T(z[n-1]*z[n-1]))
				b = T(T(z[n-1]*z[n-1]) * del)
				if a < 0 {
					tau = T(T(2*b) / T(sqrt(T(T(a*a)+T(T(4*b)*c)))-a))
				} else {
					tau = T(T(a+sqrt(T(T(a*a)+T(T(4*b)*c)))) / T(2*c))
				}
			}
			// It can be proved that D(N)+RHO/2 <= LAMBDA(N) < D(N)+TAU <= D(N)+RHO.
			dltlb = midpt
			dltub = rho
		} else {
			del = T(d[n-1] - d[n-2])
			a = T(T(T(-c*del)+T(z[n-2]*z[n-2])) + T(z[n-1]*z[n-1]))
			b = T(T(z[n-1]*z[n-1]) * del)
			if a < 0 {
				tau = T(T(2*b) / T(sqrt(T(T(a*a)+T(T(4*b)*c)))-a))
			} else {
				tau = T(T(a+sqrt(T(T(a*a)+T(T(4*b)*c)))) / T(2*c))
			}
			// It can be proved that D(N) < D(N)+TAU < LAMBDA(N) < D(N)+RHO/2.
			dltlb = 0
			dltub = midpt
		}
		for j := 1; j <= n; j++ {
			delta[j-1] = T(T(d[j-1]-d[i-1]) - tau)
		}
		// Evaluate PSI and the derivative DPSI, then PHI and DPHI.
		evalN := func() {
			psiSum(ii)
			temp = T(z[n-1] / delta[n-1])
			phi = T(z[n-1] * temp)
			dphi = T(temp * temp)
			erretm = T(T(T(T(8*T(-phi-psi))+erretm)-phi)+rhoinv) + T(abs(tau)*T(dpsi+dphi))
			w = T(T(rhoinv+phi) + psi)
		}
		evalN()
		// Test for convergence.
		if abs(w) <= T(eps*erretm) {
			return T(d[i-1] + tau), 0
		}
		if w <= 0 {
			dltlb = max(dltlb, tau)
		} else {
			dltub = min(dltub, tau)
		}
		// Calculate the new step.
		niter++
		c = T(T(w-T(delta[n-2]*dpsi)) - T(delta[n-1]*dphi))
		a = T(T(T(delta[n-2]+delta[n-1])*w) - T(T(delta[n-2]*delta[n-1])*T(dpsi+dphi)))
		b = T(T(delta[n-2]*delta[n-1]) * w)
		if c < 0 {
			c = abs(c)
		}
		switch {
		case c == 0:
			// Update proposed by Li, Ren-Cang.
			eta = T(-w / T(dpsi+dphi))
		case a >= 0:
			eta = T(T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
		default:
			eta = T(T(2*b) / T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
		}
		// eta should be positive if w is negative, and negative otherwise. If
		// roundoff gives eta*w > 0, one Newton step is used instead.
		if T(w*eta) > 0 {
			eta = T(-w / T(dpsi+dphi))
		}
		temp = T(tau + eta)
		if temp > dltub || temp < dltlb {
			if w < 0 {
				eta = T(T(dltub-tau) / 2)
			} else {
				eta = T(T(dltlb-tau) / 2)
			}
		}
		for j := 1; j <= n; j++ {
			delta[j-1] = T(delta[j-1] - eta)
		}
		tau = T(tau + eta)
		evalN()
		// Main loop to update the values of the array delta.
		iter := niter + 1
		for niter = iter; niter <= MaxItLaed4; niter++ {
			// Test for convergence.
			if abs(w) <= T(eps*erretm) {
				return T(d[i-1] + tau), 0
			}
			if w <= 0 {
				dltlb = max(dltlb, tau)
			} else {
				dltub = min(dltub, tau)
			}
			// Calculate the new step.
			c = T(T(w-T(delta[n-2]*dpsi)) - T(delta[n-1]*dphi))
			a = T(T(T(delta[n-2]+delta[n-1])*w) - T(T(delta[n-2]*delta[n-1])*T(dpsi+dphi)))
			b = T(T(delta[n-2]*delta[n-1]) * w)
			if a >= 0 {
				eta = T(T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
			} else {
				eta = T(T(2*b) / T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
			}
			if T(w*eta) > 0 {
				eta = T(-w / T(dpsi+dphi))
			}
			temp = T(tau + eta)
			if temp > dltub || temp < dltlb {
				if w < 0 {
					eta = T(T(dltub-tau) / 2)
				} else {
					eta = T(T(dltlb-tau) / 2)
				}
			}
			for j := 1; j <= n; j++ {
				delta[j-1] = T(delta[j-1] - eta)
			}
			tau = T(tau + eta)
			evalN()
		}
		// Return with info = 1, niter = MaxItLaed4 and not converged.
		return T(d[i-1] + tau), 1
	}
	// The case for i < n.
	niter := 1
	ip1 := i + 1
	// Calculate the initial guess.
	del = T(d[ip1-1] - d[i-1])
	midpt = T(del / 2)
	for j := 1; j <= n; j++ {
		delta[j-1] = T(T(d[j-1]-d[i-1]) - midpt)
	}
	psi = 0
	for j := 1; j <= i-1; j++ {
		psi = T(psi + T(T(z[j-1]*z[j-1])/delta[j-1]))
	}
	phi = 0
	for j := n; j >= i+2; j-- {
		phi = T(phi + T(T(z[j-1]*z[j-1])/delta[j-1]))
	}
	c = T(T(rhoinv+psi) + phi)
	w = T(c + T(T(z[i-1]*z[i-1])/delta[i-1]) + T(T(z[ip1-1]*z[ip1-1])/delta[ip1-1]))
	var orgati bool
	if w > 0 {
		// d(i) < the i-th eigenvalue < (d(i)+d(i+1))/2: d(i) is the origin.
		orgati = true
		a = T(T(c*del) + T(z[i-1]*z[i-1]) + T(z[ip1-1]*z[ip1-1]))
		b = T(T(z[i-1]*z[i-1]) * del)
		if a > 0 {
			tau = T(T(2*b) / T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
		} else {
			tau = T(T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
		}
		dltlb = 0
		dltub = midpt
	} else {
		// (d(i)+d(i+1))/2 <= the i-th eigenvalue < d(i+1): d(i+1) is the origin.
		orgati = false
		a = T(T(c*del) - T(z[i-1]*z[i-1]) - T(z[ip1-1]*z[ip1-1]))
		b = T(T(z[ip1-1]*z[ip1-1]) * del)
		if a < 0 {
			tau = T(T(2*b) / T(a-sqrt(abs(T(T(a*a)+T(T(4*b)*c))))))
		} else {
			tau = T(-T(a+sqrt(abs(T(T(a*a)+T(T(4*b)*c))))) / T(2*c))
		}
		dltlb = -midpt
		dltub = 0
	}
	org := i
	if !orgati {
		org = ip1
	}
	for j := 1; j <= n; j++ {
		delta[j-1] = T(T(d[j-1]-d[org-1]) - tau)
	}
	ii := i
	if !orgati {
		ii = i + 1
	}
	iim1 := ii - 1
	iip1 := ii + 1
	// eval evaluates PSI, DPSI, PHI, DPHI, ERRETM (the sums), then TEMP, DW; the
	// caller finishes ERRETM and W.
	eval := func() {
		psiSum(iim1)
		phiSum(iip1)
	}
	eval()
	w = T(T(rhoinv+phi) + psi)
	// W is the value of the secular function with its ii-th element removed.
	swtch3 := false
	if orgati {
		if w < 0 {
			swtch3 = true
		}
	} else if w > 0 {
		swtch3 = true
	}
	if ii == 1 || ii == n {
		swtch3 = false
	}
	temp = T(z[ii-1] / delta[ii-1])
	dw = T(T(dpsi+dphi) + T(temp*temp))
	temp = T(z[ii-1] * temp)
	w = T(w + temp)
	erretm = T(T(T(T(8*T(phi-psi))+erretm)+T(2*rhoinv))+T(3*abs(temp))) + T(abs(tau)*dw)
	// Test for convergence.
	if abs(w) <= T(eps*erretm) {
		return T(d[org-1] + tau), 0
	}
	if w <= 0 {
		dltlb = max(dltlb, tau)
	} else {
		dltub = min(dltub, tau)
	}
	// Calculate the new step.
	var zz [3]T
	niter++
	if !swtch3 {
		if orgati {
			t := T(z[i-1] / delta[i-1])
			c = T(T(w-T(delta[ip1-1]*dw)) - T(T(d[i-1]-d[ip1-1])*T(t*t)))
		} else {
			t := T(z[ip1-1] / delta[ip1-1])
			c = T(T(w-T(delta[i-1]*dw)) - T(T(d[ip1-1]-d[i-1])*T(t*t)))
		}
		a = T(T(T(delta[i-1]+delta[ip1-1])*w) - T(T(delta[i-1]*delta[ip1-1])*dw))
		b = T(T(delta[i-1]*delta[ip1-1]) * w)
		switch {
		case c == 0:
			a = laed4A0(a, orgati, z[i-1], z[ip1-1], delta[i-1], delta[ip1-1], T(dpsi+dphi))
			eta = T(b / a)
		case a <= 0:
			eta = T(T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
		default:
			eta = T(T(2*b) / T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
		}
	} else {
		// Interpolation using THREE most relevant poles.
		temp = T(T(rhoinv+psi) + phi)
		if orgati {
			temp1 = T(z[iim1-1] / delta[iim1-1])
			temp1 = T(temp1 * temp1)
			c = T(T(temp-T(delta[iip1-1]*T(dpsi+dphi))) - T(T(d[iim1-1]-d[iip1-1])*temp1))
			zz[0] = T(z[iim1-1] * z[iim1-1])
			zz[2] = T(T(delta[iip1-1]*delta[iip1-1]) * T(T(dpsi-temp1)+dphi))
		} else {
			temp1 = T(z[iip1-1] / delta[iip1-1])
			temp1 = T(temp1 * temp1)
			c = T(T(temp-T(delta[iim1-1]*T(dpsi+dphi))) - T(T(d[iip1-1]-d[iim1-1])*temp1))
			zz[0] = T(T(delta[iim1-1]*delta[iim1-1]) * T(dpsi+T(dphi-temp1)))
			zz[2] = T(z[iip1-1] * z[iip1-1])
		}
		zz[1] = T(z[ii-1] * z[ii-1])
		var inf int
		eta, inf = Laed6(niter, orgati, c, delta[iim1-1:], zz[:], w)
		if inf != 0 { // guard
			return T(d[org-1] + tau), inf
		}
	}
	// eta should be positive if w is negative, and negative otherwise.
	if T(w*eta) >= 0 {
		eta = T(-w / dw)
	}
	temp = T(tau + eta)
	if temp > dltub || temp < dltlb {
		if w < 0 {
			eta = T(T(dltub-tau) / 2)
		} else {
			eta = T(T(dltlb-tau) / 2)
		}
	}
	prew = w
	for j := 1; j <= n; j++ {
		delta[j-1] = T(delta[j-1] - eta)
	}
	// Evaluate PSI, DPSI, PHI, DPHI again.
	eval()
	temp = T(z[ii-1] / delta[ii-1])
	dw = T(T(dpsi+dphi) + T(temp*temp))
	temp = T(z[ii-1] * temp)
	w = T(T(T(rhoinv+phi)+psi) + temp)
	erretm = T(T(T(T(8*T(phi-psi))+erretm)+T(2*rhoinv))+T(3*abs(temp))) + T(abs(T(tau+eta))*dw)
	swtch := false
	if orgati {
		if -w > T(abs(prew)/10) {
			swtch = true
		}
	} else if w > T(abs(prew)/10) {
		swtch = true
	}
	tau = T(tau + eta)
	// Main loop to update the values of the array delta.
	iter := niter + 1
	for niter = iter; niter <= MaxItLaed4; niter++ {
		// Test for convergence.
		if abs(w) <= T(eps*erretm) {
			return T(d[org-1] + tau), 0
		}
		if w <= 0 {
			dltlb = max(dltlb, tau)
		} else {
			dltub = min(dltub, tau)
		}
		// Calculate the new step.
		if !swtch3 {
			if !swtch {
				if orgati {
					t := T(z[i-1] / delta[i-1])
					c = T(T(w-T(delta[ip1-1]*dw)) - T(T(d[i-1]-d[ip1-1])*T(t*t)))
				} else {
					t := T(z[ip1-1] / delta[ip1-1])
					c = T(T(w-T(delta[i-1]*dw)) - T(T(d[ip1-1]-d[i-1])*T(t*t)))
				}
			} else {
				temp = T(z[ii-1] / delta[ii-1])
				if orgati {
					dpsi = T(dpsi + T(temp*temp))
				} else {
					dphi = T(dphi + T(temp*temp))
				}
				c = T(T(w-T(delta[i-1]*dpsi)) - T(delta[ip1-1]*dphi))
			}
			a = T(T(T(delta[i-1]+delta[ip1-1])*w) - T(T(delta[i-1]*delta[ip1-1])*dw))
			b = T(T(delta[i-1]*delta[ip1-1]) * w)
			switch {
			case c == 0:
				if a == 0 {
					if !swtch {
						if orgati {
							a = T(T(z[i-1]*z[i-1]) + T(T(T(delta[ip1-1]*delta[ip1-1]))*T(dpsi+dphi)))
						} else {
							a = T(T(z[ip1-1]*z[ip1-1]) + T(T(delta[i-1]*delta[i-1])*T(dpsi+dphi)))
						}
					} else {
						a = T(T(T(delta[i-1]*delta[i-1])*dpsi) + T(T(delta[ip1-1]*delta[ip1-1])*dphi))
					}
				}
				eta = T(b / a)
			case a <= 0:
				eta = T(T(a-sqrt(abs(T(T(a*a)-T(T(4*b)*c))))) / T(2*c))
			default:
				eta = T(T(2*b) / T(a+sqrt(abs(T(T(a*a)-T(T(4*b)*c))))))
			}
		} else {
			// Interpolation using THREE most relevant poles.
			temp = T(T(rhoinv+psi) + phi)
			if swtch {
				c = T(T(temp-T(delta[iim1-1]*dpsi)) - T(delta[iip1-1]*dphi))
				zz[0] = T(T(delta[iim1-1]*delta[iim1-1]) * dpsi)
				zz[2] = T(T(delta[iip1-1]*delta[iip1-1]) * dphi)
			} else if orgati {
				temp1 = T(z[iim1-1] / delta[iim1-1])
				temp1 = T(temp1 * temp1)
				c = T(T(temp-T(delta[iip1-1]*T(dpsi+dphi))) - T(T(d[iim1-1]-d[iip1-1])*temp1))
				zz[0] = T(z[iim1-1] * z[iim1-1])
				zz[2] = T(T(delta[iip1-1]*delta[iip1-1]) * T(T(dpsi-temp1)+dphi))
			} else {
				temp1 = T(z[iip1-1] / delta[iip1-1])
				temp1 = T(temp1 * temp1)
				c = T(T(temp-T(delta[iim1-1]*T(dpsi+dphi))) - T(T(d[iip1-1]-d[iim1-1])*temp1))
				zz[0] = T(T(delta[iim1-1]*delta[iim1-1]) * T(dpsi+T(dphi-temp1)))
				zz[2] = T(z[iip1-1] * z[iip1-1])
			}
			var inf int
			eta, inf = Laed6(niter, orgati, c, delta[iim1-1:], zz[:], w)
			if inf != 0 { // guard
				return T(d[org-1] + tau), inf
			}
		}
		if T(w*eta) >= 0 {
			eta = T(-w / dw)
		}
		temp = T(tau + eta)
		if temp > dltub || temp < dltlb {
			if w < 0 {
				eta = T(T(dltub-tau) / 2)
			} else {
				eta = T(T(dltlb-tau) / 2)
			}
		}
		for j := 1; j <= n; j++ {
			delta[j-1] = T(delta[j-1] - eta)
		}
		tau = T(tau + eta)
		prew = w
		eval()
		temp = T(z[ii-1] / delta[ii-1])
		dw = T(T(dpsi+dphi) + T(temp*temp))
		temp = T(z[ii-1] * temp)
		w = T(T(T(rhoinv+phi)+psi) + temp)
		erretm = T(T(T(T(8*T(phi-psi))+erretm)+T(2*rhoinv))+T(3*abs(temp))) + T(abs(tau)*dw)
		if T(w*prew) > 0 && abs(w) > T(abs(prew)/10) {
			swtch = !swtch
		}
	}
	// Return with info = 1, niter = MaxItLaed4 and not converged.
	return T(d[org-1] + tau), 1
}

// Lacpy is xLACPY('A'): b(1:m,1:n) := a(1:m,1:n).
func Lacpy[T Float](m, n int, a []T, lda int, b []T, ldb int) {
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			b[i+j*ldb] = a[i+j*lda]
		}
	}
}

// Laset is xLASET('A'): the m x n matrix a gets alpha off the diagonal and beta
// on it.
func Laset[T Float](m, n int, alpha, beta T, a []T, lda int) {
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			a[i+j*lda] = alpha
		}
	}
	for i := 0; i < min(m, n); i++ {
		a[i+i*lda] = beta
	}
}

// Laed2 is xLAED2 (dlaed2.f): it merges the two sets of eigenvalues of the two
// halves of a cut tridiagonal matrix (d, with the sorting permutations indxq of
// each half; q holds the eigenvectors of the halves, block diagonal, n x n with
// leading dimension ldq) and deflates: eigenvalues for which the rank-one update
// z changes nothing (a small z component, or two close eigenvalues, which a Givens
// rotation separates) are set aside. It returns k, the number of eigenvalues left
// to the secular equation, and the updated rho; d(1:k) get the eigenvalues
// to be updated (dlambda), w the components of z for them, q2 the columns of q
// permuted by type (coltyp receives the four column counts, for Laed3), indx,
// indxc and indxp the permutations. n >= 1 and n1 = n/2 as Laed1 has them.
func Laed2[T Float](n, n1 int, d, q []T, ldq int, indxq []int, rho T, z, dlambda, w, q2 []T, indx, indxc, indxp, coltyp []int) (k int, rhoOut T) {
	n2 := n - n1
	n1p1 := n1 + 1
	if rho < 0 {
		Scal(n2, -1, z[n1p1-1:], 1)
	}
	// Normalize z so that norm(z) = 1. Since z is the concatenation of two
	// normalized vectors, norm2(z) = sqrt(2).
	tt := T(1 / sqrt(T(2)))
	Scal(n, tt, z, 1)
	// RHO = ABS( norm(z)**2 * RHO ).
	rho = abs(T(2 * rho))
	// Sort the eigenvalues into increasing order.
	for i := n1p1; i <= n; i++ {
		indxq[i-1] += n1
	}
	// Re-integrate the deflated parts from the last pass.
	for i := 1; i <= n; i++ {
		dlambda[i-1] = d[indxq[i-1]-1]
	}
	Lamrg(n1, n2, dlambda, 1, 1, indxc)
	for i := 1; i <= n; i++ {
		indx[i-1] = indxq[indxc[i-1]-1]
	}
	// Calculate the allowable deflation tolerance.
	imax := Iamax(n, z, 1)
	jmax := Iamax(n, d, 1)
	eps := epsRound[T]()
	tol := T(T(8*eps) * max(abs(d[jmax-1]), abs(z[imax-1])))
	// If the rank-1 modifier is small enough, no more needs to be done except to
	// reorganize Q so that its columns correspond with the elements in D.
	if T(rho*abs(z[imax-1])) <= tol {
		iq2 := 1
		for j := 1; j <= n; j++ {
			i := indx[j-1]
			Copy(n, q[(i-1)*ldq:], 1, q2[iq2-1:], 1)
			dlambda[j-1] = d[i-1]
			iq2 += n
		}
		Lacpy(n, n, q2, n, q, ldq)
		Copy(n, dlambda, 1, d, 1)
		return 0, rho
	}
	// If there are multiple eigenvalues then the problem deflates. Here the number
	// of equal eigenvalues are found. As each equal eigenvalue is found, an
	// elementary reflector is computed to rotate the corresponding eigensubspace so
	// that the corresponding components of Z are zero in this new basis.
	for i := 1; i <= n1; i++ {
		coltyp[i-1] = 1
	}
	for i := n1p1; i <= n; i++ {
		coltyp[i-1] = 3
	}
	k = 0
	k2 := n + 1
	pj := 0
	j := 1
	// The first non-deflated component starts the chain (labels 70 to 80).
	for ; j <= n; j++ {
		nj := indx[j-1]
		if T(rho*abs(z[nj-1])) <= tol {
			// Deflate due to small z component.
			k2--
			coltyp[nj-1] = 4
			indxp[k2-1] = nj
		} else {
			pj = nj
			break
		}
	}
	// (j > n is unreachable: the largest component of z is not small, tested above.)
	for {
		j++
		if j > n {
			break
		}
		nj := indx[j-1]
		if T(rho*abs(z[nj-1])) <= tol {
			// Deflate due to small z component.
			k2--
			coltyp[nj-1] = 4
			indxp[k2-1] = nj
			continue
		}
		// Check if eigenvalues are close enough to allow deflation.
		s := z[pj-1]
		c := z[nj-1]
		// Find sqrt(a**2+b**2) without overflow or destructive underflow.
		tau := Lapy2(c, s)
		tt = T(d[nj-1] - d[pj-1])
		c = T(c / tau)
		s = T(-s / tau)
		if abs(T(T(tt*c)*s)) <= tol {
			// Deflation is possible.
			z[nj-1] = tau
			z[pj-1] = 0
			if coltyp[nj-1] != coltyp[pj-1] {
				coltyp[nj-1] = 2
			}
			coltyp[pj-1] = 4
			Rot(n, q[(pj-1)*ldq:], 1, q[(nj-1)*ldq:], 1, c, s)
			tt = T(T(d[pj-1]*T(c*c)) + T(d[nj-1]*T(s*s)))
			d[nj-1] = T(T(d[pj-1]*T(s*s)) + T(d[nj-1]*T(c*c)))
			d[pj-1] = tt
			k2--
			i := 1
			for {
				if k2+i <= n && d[pj-1] < d[indxp[k2+i-1]-1] {
					indxp[k2+i-2] = indxp[k2+i-1]
					indxp[k2+i-1] = pj
					i++
					continue
				}
				indxp[k2+i-2] = pj
				break
			}
			pj = nj
		} else {
			k++
			dlambda[k-1] = d[pj-1]
			w[k-1] = z[pj-1]
			indxp[k-1] = pj
			pj = nj
		}
	}
	// Record the last eigenvalue.
	k++
	dlambda[k-1] = d[pj-1]
	w[k-1] = z[pj-1]
	indxp[k-1] = pj
	// Count up the total number of the various types of columns, then form a
	// permutation which positions the four column types into four uniform groups
	// (although one or more of these groups may be empty).
	var ctot, psm [4]int
	for j := 1; j <= n; j++ {
		ctot[coltyp[j-1]-1]++
	}
	// PSM(*) = Position in SubMatrix (of types 1 through 4).
	psm[0] = 1
	psm[1] = 1 + ctot[0]
	psm[2] = psm[1] + ctot[1]
	psm[3] = psm[2] + ctot[2]
	k = n - ctot[3]
	// Fill out the INDXC array so that the permutation which it induces will place
	// all type-1 columns first, all type-2 columns next, then all type-3's, and
	// finally all type-4's.
	for j := 1; j <= n; j++ {
		js := indxp[j-1]
		ct := coltyp[js-1]
		indx[psm[ct-1]-1] = js
		indxc[psm[ct-1]-1] = j
		psm[ct-1]++
	}
	// Sort the eigenvalues and corresponding eigenvectors into DLAMBDA and Q2
	// respectively. The eigenvalues/vectors which were not deflated go into the
	// first K slots of DLAMBDA and Q2 respectively, while those which were deflated
	// go into the last N - K slots.
	i := 1
	iq1 := 1
	iq2 := 1 + (ctot[0]+ctot[1])*n1
	for j := 1; j <= ctot[0]; j++ {
		js := indx[i-1]
		Copy(n1, q[(js-1)*ldq:], 1, q2[iq1-1:], 1)
		z[i-1] = d[js-1]
		i++
		iq1 += n1
	}
	for j := 1; j <= ctot[1]; j++ {
		js := indx[i-1]
		Copy(n1, q[(js-1)*ldq:], 1, q2[iq1-1:], 1)
		Copy(n2, q[n1+(js-1)*ldq:], 1, q2[iq2-1:], 1)
		z[i-1] = d[js-1]
		i++
		iq1 += n1
		iq2 += n2
	}
	for j := 1; j <= ctot[2]; j++ {
		js := indx[i-1]
		Copy(n2, q[n1+(js-1)*ldq:], 1, q2[iq2-1:], 1)
		z[i-1] = d[js-1]
		i++
		iq2 += n2
	}
	iq1 = iq2
	for j := 1; j <= ctot[3]; j++ {
		js := indx[i-1]
		Copy(n, q[(js-1)*ldq:], 1, q2[iq2-1:], 1)
		iq2 += n
		z[i-1] = d[js-1]
		i++
	}
	// The deflated eigenvalues and their corresponding vectors go back into the
	// last N - K slots of D and Q respectively.
	if k < n {
		Lacpy(n, ctot[3], q2[iq1-1:], n, q[k*ldq:], ldq)
		Copy(n-k, z[k:], 1, d[k:], 1)
	}
	// Copy CTOT into COLTYP for referencing in DLAED3.
	for j := 1; j <= 4; j++ {
		coltyp[j-1] = ctot[j-1]
	}
	return k, rho
}

// RecomputeW says whether Laed3 recomputes the components of z from the computed
// eigenvalues (the Gu-Eisenstat device of dlaed3.f:259-275, which makes the
// computed eigenvectors orthogonal to working accuracy when eigenvalues are
// close). It is a variable only so that a test can show what dropping it costs.
var RecomputeW = true

// Laed3 is xLAED3 (dlaed3.f): it finds the k roots of the secular equation
// 1 + rho*sum z(i)**2/(dlambda(i) - lambda) = 0 (Laed4), with d(1:k) receiving them
// and, in q(:,1:k), the eigenvectors of the rank-one modification of
// diag(dlambda) normalised from the recomputed z (w, destroyed), and then
// multiplies them into the eigenvectors of the merged problem, q2 being the
// permuted eigenvectors of the two halves as Laed2 left them (ctot its column
// counts by type, indx its permutation). s is a k*max(n12, n23) work array. n1 is
// the order of the first half. info is the Laed4 failure, 1, and no more is done.
func Laed3[T Float](kn *Kern[T], k, n, n1 int, d, q []T, ldq int, rho T, dlambda, q2 []T, indx, ctot []int, w, s []T) (info int) {
	if k == 0 {
		return 0
	}
	for j := 1; j <= k; j++ {
		d[j-1], info = Laed4(k, j, dlambda, w, q[(j-1)*ldq:], rho)
		// If the zero finder fails, the computation is terminated.
		if info != 0 { // guard
			return info
		}
	}
	if k > 1 { // guard
		if k == 2 {
			for j := 1; j <= k; j++ {
				w[0] = q[(j-1)*ldq]
				w[1] = q[1+(j-1)*ldq]
				q[(j-1)*ldq] = w[indx[0]-1]
				q[1+(j-1)*ldq] = w[indx[1]-1]
			}
		} else {
			// Compute updated W.
			Copy(k, w, 1, s, 1)
			if RecomputeW { // guard
				// Initialize W(I) = Q(I,I).
				Copy(k, q, ldq+1, w, 1)
				for j := 1; j <= k; j++ {
					for i := 1; i <= j-1; i++ {
						w[i-1] = T(w[i-1] * T(q[(i-1)+(j-1)*ldq]/T(dlambda[i-1]-dlambda[j-1])))
					}
					for i := j + 1; i <= k; i++ {
						w[i-1] = T(w[i-1] * T(q[(i-1)+(j-1)*ldq]/T(dlambda[i-1]-dlambda[j-1])))
					}
				}
				for i := 1; i <= k; i++ {
					w[i-1] = sign(sqrt(-w[i-1]), s[i-1])
				}
			}
			// Compute eigenvectors of the modified rank-1 modification.
			for j := 1; j <= k; j++ {
				for i := 1; i <= k; i++ {
					s[i-1] = T(w[i-1] / q[(i-1)+(j-1)*ldq])
				}
				temp := Nrm2(k, s, 1)
				for i := 1; i <= k; i++ {
					ii := indx[i-1]
					q[(i-1)+(j-1)*ldq] = T(s[ii-1] / temp)
				}
			}
		}
	}
	// Compute the updated eigenvectors.
	n2 := n - n1
	n12 := ctot[0] + ctot[1]
	n23 := ctot[1] + ctot[2]
	Lacpy(n23, k, q[ctot[0]:], ldq, s, n23)
	iq2 := n1*n12 + 1
	if n23 != 0 {
		kn.gemm(true, true, n2, k, n23, 1, q2[iq2-1:], n2, s, n23, 0, q[n1:], ldq)
	} else {
		Laset(n2, k, 0, 0, q[n1:], ldq)
	}
	Lacpy(n12, k, q, ldq, s, n12)
	if n12 != 0 {
		kn.gemm(true, true, n1, k, n12, 1, q2, n1, s, n12, 0, q, ldq)
	} else {
		Laset(n1, k, 0, 0, q, ldq)
	}
	return 0
}

// Laed1 is xLAED1 (dlaed1.f): the eigensystem of the symmetric tridiagonal
// matrix that is the sum of two such blocks of orders cutpnt and n-cutpnt and of
// the rank-one matrix rho*v*v**T joining them (v the last row of the first
// block's eigenvector matrix and the first row of the second's, in q, and d their
// eigenvalues, with the permutations indxq that sort each half), by deflation
// (Laed2) and the secular equation (Laed3). On exit d holds the eigenvalues in
// increasing order, q the eigenvectors (n x n, leading dimension ldq), indxq the
// sorting permutation. work has 3n+2n*n elements and iwork 4n. info = 1: Laed4
// failed. n >= 1, 1 <= cutpnt <= n/2 as Laed0 has them.
func Laed1[T Float](kn *Kern[T], n int, d, q []T, ldq int, indxq []int, rho T, cutpnt int, work []T, iwork []int) (info int) {
	// The portions of the workspace used by Laed2 and Laed3.
	iz := 1
	idlmda := iz + n
	iw := idlmda + n
	iq2 := iw + n
	indx := 1
	indxc := indx + n
	coltyp := indxc + n
	indxp := coltyp + n
	// Form the z-vector which consists of the last row of Q_1 and the first row
	// of Q_2.
	Copy(cutpnt, q[cutpnt-1:], ldq, work[iz-1:], 1)
	zpp1 := cutpnt + 1
	Copy(n-cutpnt, q[(zpp1-1)+(zpp1-1)*ldq:], ldq, work[iz+cutpnt-1:], 1)
	// Deflate eigenvalues.
	k, rhoN := Laed2(n, cutpnt, d, q, ldq, indxq, rho, work[iz-1:], work[idlmda-1:], work[iw-1:], work[iq2-1:],
		iwork[indx-1:], iwork[indxc-1:], iwork[indxp-1:], iwork[coltyp-1:])
	rho = rhoN
	if k != 0 {
		// Solve the secular equation.
		is := (iwork[coltyp-1]+iwork[coltyp])*cutpnt + (iwork[coltyp]+iwork[coltyp+1])*(n-cutpnt) + iq2
		info = Laed3(kn, k, n, cutpnt, d, q, ldq, rho, work[idlmda-1:], work[iq2-1:], iwork[indxc-1:], iwork[coltyp-1:], work[iw-1:], work[is-1:])
		if info != 0 { // guard
			return info
		}
		// Prepare the INDXQ sorting permutation.
		Lamrg(k, n-k, d, 1, -1, indxq)
	} else {
		for i := 1; i <= n; i++ {
			indxq[i-1] = i
		}
	}
	return 0
}

// Smlsiz is the crossover of the divide and conquer: ILAENV(9, ...) of the
// reference, 25 for DLAED0 and DSTEDC alike. A variable only so that a test can
// make small matrices divide deeply.
var Smlsiz = 25

// Laed0 is xLAED0 (dlaed0.f) for ICOMPQ = 2: the eigensystem of the n x n
// symmetric tridiagonal matrix (d, e), n >= 1, by cutting it into blocks of at
// most Smlsiz+1 (the cuts' rank-one terms subtracted from d), solving each by
// Steqr, and merging them pairwise with Laed1. On exit d holds the eigenvalues in
// increasing order and q (n x n, leading dimension ldq) the eigenvectors of the
// tridiagonal matrix. info is 0 or, when a block or a merge failed, as dlaed0.f
// builds it from the block's start and order.
func Laed0[T Float](kn *Kern[T], n int, d, e, q []T, ldq int) (info int) {
	iwork := make([]int, 5*n+4)
	work := make([]T, 3*n+2*n*n)
	// Determine the size and placement of the submatrices, and save in the
	// leading elements of IWORK.
	iwork[0] = n
	subpbs := 1
	for iwork[subpbs-1] > Smlsiz {
		for j := subpbs; j >= 1; j-- {
			iwork[2*j-1] = (iwork[j-1] + 1) / 2
			iwork[2*j-2] = iwork[j-1] / 2
		}
		subpbs *= 2
	}
	for j := 2; j <= subpbs; j++ {
		iwork[j-1] += iwork[j-2]
	}
	// Divide the matrix into SUBPBS submatrices of size at most SMLSIZ+1 using
	// rank-1 modifications (cuts).
	spm1 := subpbs - 1
	for i := 1; i <= spm1; i++ {
		submat := iwork[i-1] + 1
		smm1 := submat - 1
		d[smm1-1] = T(d[smm1-1] - abs(e[smm1-1]))
		d[submat-1] = T(d[submat-1] - abs(e[smm1-1]))
	}
	indxq := 4*n + 3
	fail := func(submat, matsiz int) int { return submat*(n+1) + submat + matsiz - 1 }
	// Solve each submatrix eigenproblem at the bottom of the divide and conquer
	// tree.
	for i := 0; i <= spm1; i++ {
		var submat, matsiz int
		if i == 0 {
			submat = 1
			matsiz = iwork[0]
		} else {
			submat = iwork[i-1] + 1
			matsiz = iwork[i] - iwork[i-1]
		}
		if inf := Steqr(2, matsiz, d[submat-1:], e[submat-1:], q[(submat-1)+(submat-1)*ldq:], ldq); inf != 0 { // guard
			return fail(submat, matsiz)
		}
		k := 1
		for j := submat; j <= iwork[i]; j++ {
			iwork[indxq+j-1] = k
			k++
		}
	}
	// Successively merge eigensystems of adjacent submatrices into the eigensystem
	// for the corresponding larger matrix.
	for subpbs > 1 {
		spm2 := subpbs - 2
		for i := 0; i <= spm2; i += 2 {
			var submat, matsiz, msd2 int
			if i == 0 {
				submat = 1
				matsiz = iwork[1]
				msd2 = iwork[0]
			} else {
				submat = iwork[i-1] + 1
				matsiz = iwork[i+1] - iwork[i-1]
				msd2 = matsiz / 2
			}
			// Merge lower order eigensystems (of size MSD2 and MATSIZ - MSD2) into an
			// eigensystem of size MATSIZ.
			if inf := Laed1(kn, matsiz, d[submat-1:], q[(submat-1)+(submat-1)*ldq:], ldq, iwork[indxq+submat-1:], e[submat+msd2-2], msd2, work, iwork[subpbs:]); inf != 0 { // guard
				return fail(submat, matsiz)
			}
			iwork[i/2] = iwork[i+1]
		}
		subpbs /= 2
	}
	// Re-merge the eigenvalues/vectors which were deflated at the final merge step.
	for i := 1; i <= n; i++ {
		j := iwork[indxq+i-1]
		work[i-1] = d[j-1]
		Copy(n, q[(j-1)*ldq:], 1, work[n*i:], 1)
	}
	Copy(n, work, 1, d, 1)
	Lacpy(n, n, work[n:], n, q, ldq)
	return 0
}

// Stedc is xSTEDC (dstedc.f) for COMPZ = 'N' (icompz 0: Sterf) and 'I' (icompz 2:
// z, n x n with leading dimension ldz, is set to the identity and returns the
// eigenvectors of the tridiagonal matrix), the two the symmetric driver calls;
// 'V' needs Laed7, not ported. The matrix is split where e is negligible, each
// block larger than Smlsiz is scaled to unit max norm and solved by Laed0, the
// others by Steqr. On exit d holds the eigenvalues in increasing order, e is
// destroyed. info > 0 is built as dstedc.f does, from the start and the end of the
// block that failed. n >= 0.
func Stedc[T Float](kn *Kern[T], icompz, n int, d, e, z []T, ldz int) (info int) {
	// dstedc.f returns at once for n = 0 and sets z = 1 for n = 1; Sterf and Steqr do
	// the same (n <= Smlsiz below), so those two quick returns are not repeated.
	// For the eigenvalues alone, Sterf is much faster than the divide and conquer.
	if icompz == 0 {
		return Sterf(n, d, e)
	}
	// If n is smaller than the minimum divide size (SMLSIZ+1), solve the problem
	// with another solver.
	if n <= Smlsiz {
		return Steqr(icompz, n, d, e, z, ldz)
	}
	Laset(n, n, 0, 1, z, ldz)
	// dstedc.f returns here when the matrix is zero (norm 0); then every e is below
	// its tiny, every block is of order 1 and the loop below does nothing, so the
	// test is not repeated.
	var orgnrm T
	eps := epsRound[T]()
	start := 1
	for start <= n {
		// Let finish be the position of the next subdiagonal entry such that
		// e(finish) <= tiny or finish = n if no such subdiagonal exists. The matrix
		// identified by the elements between start and finish constitutes an
		// independent sub-problem.
		finish := start
		for finish < n {
			tiny := T(T(eps*sqrt(abs(d[finish-1]))) * sqrt(abs(d[finish])))
			if !(abs(e[finish-1]) > tiny) {
				break
			}
			finish++
		}
		// (Sub) Problem determined. Compute its size and solve it.
		m := finish - start + 1
		if m == 1 {
			start = finish + 1
			continue
		}
		if m > Smlsiz {
			// Scale.
			orgnrm = Lanst(m, d[start-1:], e[start-1:])
			Lascl('G', orgnrm, 1, m, 1, d[start-1:], m)
			Lascl('G', orgnrm, 1, m-1, 1, e[start-1:], m-1)
			info = Laed0(kn, m, d[start-1:], e[start-1:], z[(start-1)+(start-1)*ldz:], ldz)
			if info != 0 { // guard
				return (info/(m+1)+start-1)*(n+1) + info%(m+1) + start - 1
			}
			// Scale back.
			Lascl('G', 1, orgnrm, m, 1, d[start-1:], m)
		} else {
			info = Steqr(2, m, d[start-1:], e[start-1:], z[(start-1)+(start-1)*ldz:], ldz)
			if info != 0 { // guard
				return start*(n+1) + finish
			}
		}
		start = finish + 1
	}
	// Use selection sort to minimize swaps of eigenvectors.
	for ii := 2; ii <= n; ii++ {
		i := ii - 1
		k := i
		p := d[i-1]
		for j := ii; j <= n; j++ {
			if d[j-1] < p {
				k = j
				p = d[j-1]
			}
		}
		if k != i {
			d[k-1] = d[i-1]
			d[i-1] = p
			Swap(n, z[(i-1)*ldz:], 1, z[(k-1)*ldz:], 1)
		}
	}
	return 0
}
