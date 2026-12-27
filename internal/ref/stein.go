package ref

import "math"

// MaxItsStein is MAXITS of dstein.f/sstein.f, the number of inverse iterations
// tried per eigenvector before the iterate is accepted as it stands and reported
// in ifail. A variable so that a test can force the failure path; the reference's
// value is 5.
var MaxItsStein = 5

// Stein is xSTEIN (dstein.f/sstein.f, 3.12.0): the eigenvectors of the symmetric
// tridiagonal matrix with diagonal d[0:n] and off-diagonal e[0:n-1] belonging to
// the m eigenvalues w[0:m] (as Stebz returns them, with their block numbers
// iblock and the block ends isplit), by inverse iteration with Lagtf and Lagts
// and, within clusters, modified Gram-Schmidt. z (ldz >= max(1, n)) receives the
// eigenvectors in its first m columns, zero outside their block. ifail[0:m] is
// zeroed, then holds the 1-based numbers of the eigenvectors that failed to
// converge, in order; info is their count. Arguments the reference rejects return
// its negative info: -1 n < 0, -4 m outside [0,n], -9 ldz < max(1, n), -6 iblock
// not nondecreasing, -5 w not nondecreasing within a block; ifail is zeroed first
// as in the reference.
//
// The starting vectors are random, drawn from Larnv with the fixed seed
// (1,1,1,1), so the result is deterministic.
//
// The stopping criterion depends on the scale of T: the right-hand side is
// normalised to blksiz*onenrm*max(eps, |u_nn|) (dstein.f:371, sstein.f:371),
// whose floor eps is absolute, so for a block whose one-norm onenrm is below 1
// the iterate may never reach the norm asked of it (:407) and info > 0.
func Stein[T Float](n int, d, e []T, m int, w []T, iblock, isplit []int, z []T, ldz int, ifail []int) int {
	return stein(false, n, d, e, m, w, iblock, isplit, z, ldz, ifail)
}

// stein is Stein; with scaleBlocks, a departure from the reference, each block
// whose one-norm is below 1 is iterated on multiplied by the power of two that
// brings that norm to [1, 2), its eigenvalues with it. The multiplication is
// exact, the eigenvectors are those of the block itself, and a block of norm 1
// or more is treated as in the reference.
func stein[T Float](scaleBlocks bool, n int, d, e []T, m int, w []T, iblock, isplit []int, z []T, ldz int, ifail []int) int {
	for i := 0; i < m; i++ {
		ifail[i] = 0
	}
	switch {
	case n < 0:
		return -1
	case m < 0 || m > n:
		return -4
	case ldz < max(1, n):
		return -9
	}
	for j := 1; j < m; j++ {
		if iblock[j] < iblock[j-1] {
			return -6
		}
		if iblock[j] == iblock[j-1] && w[j] < w[j-1] {
			return -5
		}
	}
	if n == 0 || m == 0 {
		return 0
	}
	// n == 1 needs no case of its own: the one block has blksiz 1, which sets
	// z[0] = 1 below, as dstein.f does after its own early return.
	const extra = 2 // iterations after the norm reaches the stopping criterion
	eps := epsPrec[T]()
	seed := [4]int{1, 1, 1, 1}
	// The work space of the reference: the iterate, the two off-diagonals and the
	// diagonal of the factor (its second superdiagonal in indrv5).
	v := make([]T, n)
	sup := make([]T, n)
	sub := make([]T, n)
	dia := make([]T, n)
	sup2 := make([]T, n)
	piv := make([]int, n)

	info := 0
	j1 := 1
	for nblk := 1; nblk <= iblock[m-1]; nblk++ {
		// Find the starting and ending indices of block nblk.
		b1 := 1
		if nblk > 1 {
			b1 = isplit[nblk-2] + 1
		}
		bn := isplit[nblk-1]
		blksiz := bn - b1 + 1
		var onenrm, ortol, dtpcrt T
		gpind := j1
		k := 0 // the block is iterated on multiplied by 2^k
		if blksiz != 1 {
			// The reorthogonalization criterion and the stopping criterion.
			onenrm = T(abs(d[b1-1]) + abs(e[b1-1]))
			onenrm = fmaxF(onenrm, T(abs(d[bn-1])+abs(e[bn-2])))
			for i := b1 + 1; i <= bn-1; i++ {
				onenrm = fmaxF(onenrm, T(T(abs(d[i-1])+abs(e[i-2]))+abs(e[i-1])))
			}
			if scaleBlocks {
				// A block of zeros (which Stebz splits) is NaN with or without.
				k = max(0, -math.Ilogb(float64(onenrm)))
				onenrm = T(math.Ldexp(float64(onenrm), k))
			}
			ortol = T(T(1e-3) * onenrm)
			dtpcrt = sqrt(T(T(0.1) / T(blksiz)))
		}
		// Loop through the eigenvalues of block nblk.
		jblk := 0
		var xj, xjm T
		for j := j1; j <= m; j++ {
			if iblock[j-1] != nblk {
				j1 = j
				break
			}
			jblk++
			xj = T(math.Ldexp(float64(w[j-1]), k))
			x := v[:blksiz]
			if blksiz == 1 {
				// Skip all the work if the block size is one.
				x[0] = 1
			} else {
				// If eigenvalues j and j-1 are too close, add a relatively small
				// perturbation.
				if jblk > 1 {
					pertol := T(10 * abs(T(eps*xj)))
					// Ported as it stands. Without it the bounds of TestStein and
					// TestSteinGap still hold (measured, with pairs of computed
					// eigenvalues 1e-15 apart): the two factorizations of the same
					// shift get different random starts, and the Gram-Schmidt step
					// below separates the two vectors either way; the shift only
					// changes the rate of convergence by about 10 eps, so no
					// assertion on the output can tell the two apart.
					if T(xj-xjm) < pertol {
						xj = T(xjm + pertol)
					}
				}
				its, nrmchk := 0, 0
				// A random starting vector, and a copy of T to factor.
				Larnv(2, &seed, blksiz, x)
				copy(dia[:blksiz], d[b1-1:bn])
				copy(sup[:blksiz-1], e[b1-1:bn-1])
				copy(sub[:blksiz-1], e[b1-1:bn-1])
				ldexpVec(dia[:blksiz], k)
				ldexpVec(sup[:blksiz-1], k)
				ldexpVec(sub[:blksiz-1], k)
				// The LU factors with partial pivoting (PT = LU).
				var tol T
				Lagtf(blksiz, dia, xj, sup, sub, tol, sup2, piv)
				failed := false
				for {
					its++
					if its > MaxItsStein {
						failed = true
						break
					}
					// Normalize and scale the right-hand side vector Pb.
					jmax := Iamax(blksiz, x, 1) - 1
					scl := T(T(T(T(blksiz)*onenrm)*fmaxF(eps, abs(dia[blksiz-1]))) / abs(x[jmax]))
					Scal(blksiz, scl, x, 1)
					// Solve the system LU = Pb.
					tol, _ = Lagts(-1, blksiz, dia, sup, sub, sup2, piv, x, tol)
					// Reorthogonalize by modified Gram-Schmidt if the eigenvalues
					// are close enough.
					if jblk > 1 {
						if abs(T(xj-xjm)) > ortol {
							gpind = j
						}
						if gpind != j {
							for i := gpind; i <= j-1; i++ {
								zi := z[b1-1+(i-1)*ldz : b1-1+(i-1)*ldz+blksiz]
								ztr := -Dot(blksiz, x, 1, zi, 1)
								// Axpy's quick return for a zero multiplier is the
								// caller's, as DAXPY's is (a zero here may be -0).
								if ztr != 0 {
									Axpy(blksiz, ztr, zi, 1, x, 1)
								}
							}
						}
					}
					// Check the infinity norm of the iterate; go on for further
					// iterations once it has reached the stopping criterion.
					nrm := abs(x[Iamax(blksiz, x, 1)-1])
					if nrm < dtpcrt {
						continue
					}
					nrmchk++
					if nrmchk < extra+1 {
						continue
					}
					break
				}
				if failed {
					// The stopping criterion was not satisfied: record it and accept
					// the iterate as it stands.
					info++
					ifail[info-1] = j
				}
				// Accept the iterate as the j-th eigenvector.
				scl := 1 / Nrm2(blksiz, x, 1)
				if x[Iamax(blksiz, x, 1)-1] < 0 {
					scl = -scl
				}
				Scal(blksiz, scl, x, 1)
			}
			col := z[(j-1)*ldz : (j-1)*ldz+n]
			clear(col)
			copy(col[b1-1:], x)
			// Save the shift, to check the eigenvalue spacing at the next one.
			xjm = xj
		}
	}
	return info
}
