package lapack

import (
	"github.com/go-blas/blas"
	"github.com/go-blas/blas/internal/check"
	"github.com/go-blas/blas/internal/ref"
)

// Jobz says whether Syev computes the eigenvectors, as the JOBZ flag of DSYEV.
type Jobz byte

const (
	// EigenvaluesOnly is JOBZ = 'N'.
	EigenvaluesOnly Jobz = 'N'
	// EigenvaluesAndVectors is JOBZ = 'V'.
	EigenvaluesAndVectors Jobz = 'V'
)

// Compz is the COMPZ flag of DSTEQR: what Steqr does with Z.
type Compz byte

const (
	// CompzNone is COMPZ = 'N': only the eigenvalues are computed, Z is not
	// referenced.
	CompzNone Compz = 'N'
	// CompzOriginal is COMPZ = 'V': Z holds, on entry, the orthogonal matrix that
	// reduced a symmetric matrix to this tridiagonal one (Dorgtr's output), and
	// returns the eigenvectors of that matrix.
	CompzOriginal Compz = 'V'
	// CompzIdentity is COMPZ = 'I': Z is set to the identity first, and returns the
	// eigenvectors of the tridiagonal matrix.
	CompzIdentity Compz = 'I'
)

// Dsytrd reduces the n x n symmetric column-major matrix a, of which only the
// triangle uplo names is referenced, to symmetric tridiagonal form T = Q**T*A*Q,
// as DSYTRD: d (n) receives the diagonal of T and e (n-1) its off-diagonal; Q =
// H(n-1) ... H(2) H(1) (Upper) or H(1) H(2) ... H(n-1) (Lower), a product of
// elementary reflectors H(i) = I - tau(i)*v*v**T, is stored in the triangle
// opposite to the one e and d replace (Lower: v(i+2:n) in A(i+2:n, i), with
// v(i+1) = 1; Upper: v(1:i-1) in A(1:i-1, i+1), with v(i) = 1) and tau (n-1).
// Parameters, numbered as in the reference (which has WORK and LWORK as 8 and 9;
// here the workspace is allocated): uplo 1, n 2, a 3, lda 4, d 5, e 6, tau 7. a is
// checked against lda*(n-1)+n, d against n, e and tau against n-1, after the quick
// return n = 0. See the package comment for the bound.
func Dsytrd(uplo blas.Uplo, n int, a []float64, lda int, d, e, tau []float64) error {
	return sytrd("DSYTRD", dKern, uplo, n, a, lda, d, e, tau)
}

// Ssytrd is Dsytrd in single precision (SSYTRD).
func Ssytrd(uplo blas.Uplo, n int, a []float32, lda int, d, e, tau []float32) error {
	return sytrd("SSYTRD", sKern, uplo, n, a, lda, d, e, tau)
}

func sytrd[T real](name string, kn *ref.Kern[T], up blas.Uplo, n int, a []T, lda int, d, e, tau []T) error {
	up = blas.Uplo(check.Upper(byte(up)))           // LSAME ignores case
	if p := check.Sytrd(byte(up), n, lda); p != 0 { // guard
		return argErr(name, p)
	}
	if n == 0 { // guard
		return nil
	}
	if p := check.SytrdLens(n, lda, len(a), len(d), len(e), len(tau)); p != 0 { // guard
		return argErr(name, p)
	}
	ref.Sytrd(kn, ref.NBTRD, ref.NXTRD, up == blas.Upper, n, a, lda, d, e, tau)
	return nil
}

// Dorgtr generates the n x n orthogonal matrix Q that Dsytrd defined as a product
// of n-1 elementary reflectors, in place (DORGTR): uplo is the one Dsytrd was
// called with, a and tau its output. Parameters: uplo 1, n 2, a 3, lda 4, tau 5. a
// is checked against lda*(n-1)+n and tau against n-1, after the quick return n =
// 0. See the package comment for the bound.
func Dorgtr(uplo blas.Uplo, n int, a []float64, lda int, tau []float64) error {
	return orgtr("DORGTR", dKern, uplo, n, a, lda, tau)
}

// Sorgtr is Dorgtr in single precision (SORGTR).
func Sorgtr(uplo blas.Uplo, n int, a []float32, lda int, tau []float32) error {
	return orgtr("SORGTR", sKern, uplo, n, a, lda, tau)
}

func orgtr[T real](name string, kn *ref.Kern[T], up blas.Uplo, n int, a []T, lda int, tau []T) error {
	up = blas.Uplo(check.Upper(byte(up)))           // LSAME ignores case
	if p := check.Orgtr(byte(up), n, lda); p != 0 { // guard
		return argErr(name, p)
	}
	if n == 0 { // guard
		return nil
	}
	if p := check.OrgtrLens(n, lda, len(a), len(tau)); p != 0 { // guard
		return argErr(name, p)
	}
	ref.Orgtr(kn, ref.NBQL, ref.NXQL, qrNB, qrNX, up == blas.Upper, n, a, lda, tau)
	return nil
}

// Dsteqr computes all the eigenvalues, and optionally the eigenvectors, of the n x
// n symmetric tridiagonal matrix with diagonal d (n) and off-diagonal e (n-1) by
// the implicit QL or QR method, as DSTEQR. compz is CompzNone, CompzOriginal (z
// holds Dorgtr's Q on entry and returns the eigenvectors of the original matrix)
// or CompzIdentity (z returns those of the tridiagonal matrix). On exit d holds
// the eigenvalues in increasing order and e is destroyed. Parameters: compz 1, n
// 2, d 3, e 4, z 5, ldz 6 (the reference's WORK is 7, allocated). info is 0, i > 0
// when the algorithm did not converge in 30*n iterations (i is the number of
// off-diagonal elements not converged to zero: the eigenvalues in d are then those
// of a nearby problem and not sorted), or -p for an illegal parameter p, with err
// the *blas.ArgError. z is checked against ldz*(n-1)+n unless compz is CompzNone,
// after the quick return n = 0. See the package comment for the bound.
func Dsteqr(compz Compz, n int, d, e, z []float64, ldz int) (info int, err error) {
	return steqr("DSTEQR", compz, n, d, e, z, ldz)
}

// Ssteqr is Dsteqr in single precision (SSTEQR).
func Ssteqr(compz Compz, n int, d, e, z []float32, ldz int) (info int, err error) {
	return steqr("SSTEQR", compz, n, d, e, z, ldz)
}

func steqr[T real](name string, compz Compz, n int, d, e, z []T, ldz int) (int, error) {
	compz = Compz(check.Upper(byte(compz)))            // LSAME ignores case
	if p := check.Steqr(byte(compz), n, ldz); p != 0 { // guard
		return -p, argErr(name, p)
	}
	// n = 0 needs no quick return: the length checks ask for nothing and
	// ref.Steqr does no work (TestSteqrEmpty).
	if p := check.SteqrLens(byte(compz), n, ldz, len(d), len(e), len(z)); p != 0 { // guard
		return -p, argErr(name, p)
	}
	return ref.Steqr(compzCode(compz), n, d, e, z, ldz), nil
}

// compzCode is the ICOMPZ of DSTEQR: 0 for 'N', 1 for 'V', 2 for 'I'.
func compzCode(c Compz) int {
	switch c {
	case CompzOriginal:
		return 1
	case CompzIdentity:
		return 2
	}
	return 0
}

// Dsterf computes all the eigenvalues of the n x n symmetric tridiagonal matrix
// with diagonal d (n) and off-diagonal e (n-1) by the Pal-Walker-Kahan variant of
// the QL or QR algorithm, as DSTERF. On exit d holds the eigenvalues in
// increasing order and e is destroyed. Parameters: n 1, d 2, e 3. info is 0, i > 0
// when the algorithm did not converge in 30*n iterations (i is the number of
// off-diagonal elements not converged to zero), or -p for an illegal parameter p,
// with err the *blas.ArgError. d is checked against n and e against n-1, after the
// quick return n <= 1. See the package comment for the bound.
func Dsterf(n int, d, e []float64) (info int, err error) {
	return sterf("DSTERF", n, d, e)
}

// Ssterf is Dsterf in single precision (SSTERF).
func Ssterf(n int, d, e []float32) (info int, err error) {
	return sterf("SSTERF", n, d, e)
}

func sterf[T real](name string, n int, d, e []T) (int, error) {
	if p := check.Sterf(n); p != 0 { // guard
		return -p, argErr(name, p)
	}
	if n <= 1 { // guard
		return 0, nil
	}
	if p := check.SterfLens(n, len(d), len(e)); p != 0 { // guard
		return -p, argErr(name, p)
	}
	return ref.Sterf(n, d, e), nil
}

// Dsyev computes all the eigenvalues, and optionally the eigenvectors, of the n x
// n symmetric column-major matrix a, of which only the triangle uplo names is
// referenced, as DSYEV: the reduction to tridiagonal form (Dsytrd), then Dsterf
// for the eigenvalues alone or Dorgtr and Dsteqr for the eigenvectors. The matrix
// is scaled when its largest element is outside [sqrt(safmin/eps),
// sqrt(eps/safmin)], and the eigenvalues unscaled. On exit w (n) holds the
// eigenvalues in increasing order; with EigenvaluesAndVectors, a holds the
// orthonormal eigenvectors, column j for w(j); otherwise the triangle uplo names
// of a is destroyed. Parameters: jobz 1, uplo 2, n 3, a 4, lda 5, w 6 (the
// reference's WORK and LWORK, 7 and 8, are allocated). info is 0, i > 0 when the
// tridiagonal eigensolver did not converge (i off-diagonal elements not having
// converged to zero; the eigenvalues w(1:i) are then not reliable), or -p for an
// illegal parameter p, with err the *blas.ArgError. a is checked against
// lda*(n-1)+n and w against n, after the quick return n = 0. See the package
// comment for the bound.
func Dsyev(jobz Jobz, uplo blas.Uplo, n int, a []float64, lda int, w []float64) (info int, err error) {
	return syev("DSYEV", dKern, jobz, uplo, n, a, lda, w)
}

// Ssyev is Dsyev in single precision (SSYEV).
func Ssyev(jobz Jobz, uplo blas.Uplo, n int, a []float32, lda int, w []float32) (info int, err error) {
	return syev("SSYEV", sKern, jobz, uplo, n, a, lda, w)
}

func syev[T real](name string, kn *ref.Kern[T], jobz Jobz, up blas.Uplo, n int, a []T, lda int, w []T) (int, error) {
	jobz = Jobz(check.Upper(byte(jobz)))                       // LSAME ignores case
	up = blas.Uplo(check.Upper(byte(up)))                      // LSAME ignores case
	if p := check.Syev(byte(jobz), byte(up), n, lda); p != 0 { // guard
		return -p, argErr(name, p)
	}
	if n == 0 { // guard
		return 0, nil
	}
	if p := check.SyevLens(n, lda, len(a), len(w)); p != 0 { // guard
		return -p, argErr(name, p)
	}
	return ref.Syev(kn, jobz == EigenvaluesAndVectors, up == blas.Upper, n, a, lda, w), nil
}

// Dsyevd is Dsyev with the divide and conquer eigensolver, as DSYEVD: the
// reduction to tridiagonal form (Dsytrd), then Dsterf for the eigenvalues alone, or
// the divide and conquer of the tridiagonal matrix (DSTEDC, blocks of at most 25
// solved by the QL or QR method) and Dormtr to apply the reflectors to its
// eigenvectors. The scaling, the output and the argument numbering are Dsyev's
// (jobz 1, uplo 2, n 3, a 4, lda 5, w 6; the reference's WORK, LWORK, IWORK and
// LIWORK, 7 to 10, are allocated, about 3 n^2 elements for the eigenvectors). info
// is 0, i > 0 when the tridiagonal eigensolver did not converge (for the divide and
// conquer, DSTEDC's code: (r/(m+1)+s-1)*(n+1) + mod(r, m+1) + s-1 for a failure r
// in the block of order m starting at row s, or s*(n+1)+f for a QL block s..f), or
// -p for an illegal parameter p, with err the *blas.ArgError. a is checked against
// lda*(n-1)+n and w against n, after the quick return n = 0.
func Dsyevd(jobz Jobz, uplo blas.Uplo, n int, a []float64, lda int, w []float64) (info int, err error) {
	return syevd("DSYEVD", dKern, jobz, uplo, n, a, lda, w)
}

// Ssyevd is Dsyevd in single precision (SSYEVD).
func Ssyevd(jobz Jobz, uplo blas.Uplo, n int, a []float32, lda int, w []float32) (info int, err error) {
	return syevd("SSYEVD", sKern, jobz, uplo, n, a, lda, w)
}

func syevd[T real](name string, kn *ref.Kern[T], jobz Jobz, up blas.Uplo, n int, a []T, lda int, w []T) (int, error) {
	jobz = Jobz(check.Upper(byte(jobz)))                       // LSAME ignores case
	up = blas.Uplo(check.Upper(byte(up)))                      // LSAME ignores case
	if p := check.Syev(byte(jobz), byte(up), n, lda); p != 0 { // guard
		return -p, argErr(name, p)
	}
	if n == 0 { // guard
		return 0, nil
	}
	if p := check.SyevLens(n, lda, len(a), len(w)); p != 0 { // guard
		return -p, argErr(name, p)
	}
	return ref.Syevd(kn, ormNB, jobz == EigenvaluesAndVectors, up == blas.Upper, n, a, lda, w), nil
}

// Range selects the eigenvalues Dsyevr finds, as the RANGE flag of DSYEVR.
type Range byte

const (
	// AllEigenvalues is RANGE = 'A'.
	AllEigenvalues Range = 'A'
	// ValueRange is RANGE = 'V': the eigenvalues in the half-open interval (vl, vu].
	ValueRange Range = 'V'
	// IndexRange is RANGE = 'I': the il-th to the iu-th eigenvalues, 1-based, in
	// increasing order.
	IndexRange Range = 'I'
)

// Dsyevr computes the selected eigenvalues, and optionally the eigenvectors, of the
// symmetric matrix a, as DSYEVR: the reduction to tridiagonal form (Dsytrd), then
// for all of them Dsterf (eigenvalues alone) or the MRRR algorithm (DSTEMR, with
// Dormtr applying the reflectors), for a part of them bisection (DSTEBZ) and, with
// the eigenvectors, inverse iteration (DSTEIN), which is also the fallback when
// DSTEMR fails. abstol is the absolute tolerance of the bisection. a is destroyed.
//
// A departure from DSYEVR: a matrix whose largest |a(i,j)| is below
// sqrt(safmin)/eps (2**-459 in float64, 2**-40 in float32) or above the
// reference's RMAX is brought into [1, 2) by a power of two, where DSYEVR scales
// only to sqrt(safmin/eps) and then loses the accuracy of a part of the spectrum
// (netlib.Dsyevr keeps that behaviour). All the m eigenvalues are scaled back,
// also when info > 0. And DSTEIN's iteration runs on each block of norm below 1
// scaled the same way, its stopping test having an absolute floor (dstein.f:371).
// m is the number of eigenvalues found, w (n) holds them in increasing order, z
// (ldz x m, ldz >= n) the eigenvectors, and isuppz (2 m) the support of those the
// MRRR algorithm computed (the indices of the first and last nonzero components of
// each, 1-based). info is 0, i > 0 when inverse iteration failed to converge for i
// eigenvectors, or -p for an illegal parameter p, with err the *blas.ArgError.
// Parameters: jobz 1, rng 2, uplo 3, n 4, a 5, lda 6, vl 7, vu 8, il 9, iu 10,
// abstol 11, m 12 (the result), w 13, z 14, ldz 15, isuppz 16 (the reference's WORK,
// LWORK, IWORK and LIWORK are allocated). vl and vu, for ValueRange, must satisfy
// vu > vl (a NaN is refused); z and isuppz are checked, after the quick return
// n = 0, against ldz*(cols-1)+n and 2 cols, cols = n (AllEigenvalues, ValueRange,
// whose count is not known in advance) or iu-il+1 (IndexRange).
//
// ValueRange near an end: an eigenvalue within rounding of vl or vu may be
// counted in or out. When a is scaled down and vl and vu then underflow to the
// same number, the interval becomes one step wide above it, so an eigenvalue
// equal to that number is left out even if vl < it <= vu: diag(0, 2^600) on
// (-2^-800, 2^-800] gives m = 0. (DSTEBZ refuses the collapsed interval;
// netlib.Dsyevr returns the same m = 0.)
func Dsyevr(jobz Jobz, rng Range, uplo blas.Uplo, n int, a []float64, lda int, vl, vu float64, il, iu int, abstol float64, w, z []float64, ldz int, isuppz []int) (m, info int, err error) {
	return syevr("DSYEVR", dKern, jobz, rng, uplo, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
}

// Ssyevr is Dsyevr in single precision (SSYEVR).
func Ssyevr(jobz Jobz, rng Range, uplo blas.Uplo, n int, a []float32, lda int, vl, vu float32, il, iu int, abstol float32, w, z []float32, ldz int, isuppz []int) (m, info int, err error) {
	return syevr("SSYEVR", sKern, jobz, rng, uplo, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
}

func syevr[T real](name string, kn *ref.Kern[T], jobz Jobz, rng Range, up blas.Uplo, n int, a []T, lda int, vl, vu T, il, iu int, abstol T, w, z []T, ldz int, isuppz []int) (int, int, error) {
	jobz = Jobz(check.Upper(byte(jobz)))
	rng = Range(check.Upper(byte(rng)))
	up = blas.Uplo(check.Upper(byte(up)))
	if p := check.Syevr(byte(jobz), byte(rng), byte(up), n, lda, float64(vl), float64(vu), il, iu, ldz); p != 0 { // guard
		return 0, -p, argErr(name, p)
	}
	if n == 0 { // guard
		return 0, 0, nil
	}
	wantz := jobz == EigenvaluesAndVectors
	if p := check.SyevrLens(wantz, byte(rng), n, lda, il, iu, ldz, len(a), len(w), len(z), len(isuppz)); p != 0 { // guard
		return 0, -p, argErr(name, p)
	}
	m, info := ref.Syevr(kn, func(int) int { return ormNB }, false, wantz, byte(rng), up == blas.Upper, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
	return m, info, nil
}

// Dormtr overwrites the m x n matrix c with Q*C (side Left, trans NoTrans), Q**T*C
// (Left, Trans), C*Q (Right, NoTrans) or C*Q**T (Right, Trans), as DORMTR, where Q
// is the orthogonal matrix of order nq (m for Left, n for Right) that Dsytrd
// (called with the same uplo) represents by its nq-1 reflectors in a and tau.
// Parameters: side 1, uplo 2, trans 3, m 4, n 5, a 6, lda 7, tau 8, c 9, ldc 10
// (the reference's WORK and LWORK, 11 and 12, are allocated). trans is NoTrans or
// Trans only. a is checked against lda*(nq-1)+nq, tau against nq-1 and c against
// ldc*(n-1)+m, after the quick return m = 0, n = 0 or nq = 1. a is used in place:
// the reflector entries are set to 1 during the call and restored, so a must not be
// read by another goroutine meanwhile.
func Dormtr(side blas.Side, uplo blas.Uplo, trans blas.Transpose, m, n int, a []float64, lda int, tau []float64, c []float64, ldc int) error {
	return ormtr("DORMTR", dKern, side, uplo, trans, m, n, a, lda, tau, c, ldc)
}

// Sormtr is Dormtr in single precision (SORMTR).
func Sormtr(side blas.Side, uplo blas.Uplo, trans blas.Transpose, m, n int, a []float32, lda int, tau []float32, c []float32, ldc int) error {
	return ormtr("SORMTR", sKern, side, uplo, trans, m, n, a, lda, tau, c, ldc)
}

func ormtr[T real](name string, kn *ref.Kern[T], sd blas.Side, up blas.Uplo, trans blas.Transpose, m, n int, a []T, lda int, tau []T, c []T, ldc int) error {
	sd = blas.Side(check.Upper(byte(sd)))                                          // LSAME ignores case
	up = blas.Uplo(check.Upper(byte(up)))                                          // LSAME ignores case
	trans = blas.Transpose(check.Upper(byte(trans)))                               // LSAME ignores case
	if p := check.Ormtr(byte(sd), byte(up), byte(trans), m, n, lda, ldc); p != 0 { // guard
		return argErr(name, p)
	}
	nq := n
	if sd == blas.Left {
		nq = m
	}
	if m == 0 || n == 0 || nq == 1 { // guard
		return nil
	}
	if p := check.OrmtrLens(byte(sd), m, n, lda, ldc, len(a), len(tau), len(c)); p != 0 { // guard
		return argErr(name, p)
	}
	ref.Ormtr(kn, ormNB, sd == blas.Left, up == blas.Upper, trans == blas.NoTrans, m, n, a, lda, tau, c, ldc)
	return nil
}
