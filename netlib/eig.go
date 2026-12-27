package netlib

import (
	"github.com/go-blas/blas"
	"github.com/go-blas/blas/internal/check"
	"github.com/go-blas/blas/internal/ref"
	"github.com/go-blas/blas/lapack"
)

// The symmetric eigensolver, as plain-Go ports of Reference-LAPACK 3.12.0 (tag
// v3.12.0, SRC): dsyev.f, dsytrd.f, dsytd2.f, dlatrd.f, dorgtr.f, dorgql.f,
// dorg2l.f, dsteqr.f, dsterf.f and what they call (dlartg.f90, dlae2.f, dlaev2.f,
// dlasr.f, dlasrt.f, dlascl.f, dlanst.f, dlansy.f, and the level 1 and 2 BLAS of
// this package), and the single precision twins, with the signatures and the
// conventions of package lapack, which documents them. The block sizes are the
// reference's (ilaenv.f): 32 and 32 for Sytrd, 32 and 128 for Orgql, 32 and 128
// for Orgqr.

// Dsyev is DSYEV: the eigenvalues and optionally the eigenvectors of a symmetric
// matrix. See lapack.Dsyev.
func Dsyev(jobz lapack.Jobz, uplo blas.Uplo, n int, a []float64, lda int, w []float64) (info int, err error) {
	return syev("DSYEV", jobz, uplo, n, a, lda, w)
}

// Ssyev is SSYEV (ssyev.f), Dsyev in single precision.
func Ssyev(jobz lapack.Jobz, uplo blas.Uplo, n int, a []float32, lda int, w []float32) (info int, err error) {
	return syev("SSYEV", jobz, uplo, n, a, lda, w)
}

func syev[T ref.Float](name string, jobz lapack.Jobz, up blas.Uplo, n int, a []T, lda int, w []T) (int, error) {
	jobz = lapack.Jobz(check.Upper(byte(jobz)))                // LSAME ignores case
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
	return ref.Syev(ref.RefKern[T](), jobz == lapack.EigenvaluesAndVectors, up == blas.Upper, n, a, lda, w), nil
}

// Dsytrd is DSYTRD: the reduction of a symmetric matrix to tridiagonal form. See
// lapack.Dsytrd.
func Dsytrd(uplo blas.Uplo, n int, a []float64, lda int, d, e, tau []float64) error {
	return sytrd("DSYTRD", uplo, n, a, lda, d, e, tau)
}

// Ssytrd is SSYTRD (ssytrd.f), Dsytrd in single precision.
func Ssytrd(uplo blas.Uplo, n int, a []float32, lda int, d, e, tau []float32) error {
	return sytrd("SSYTRD", uplo, n, a, lda, d, e, tau)
}

func sytrd[T ref.Float](name string, up blas.Uplo, n int, a []T, lda int, d, e, tau []T) error {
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
	ref.Sytrd(ref.RefKern[T](), ref.NBTRD, ref.NXTRD, up == blas.Upper, n, a, lda, d, e, tau)
	return nil
}

// Dorgtr is DORGTR: the orthogonal matrix of the reduction Dsytrd made. See
// lapack.Dorgtr.
func Dorgtr(uplo blas.Uplo, n int, a []float64, lda int, tau []float64) error {
	return orgtr("DORGTR", uplo, n, a, lda, tau)
}

// Sorgtr is SORGTR (sorgtr.f), Dorgtr in single precision.
func Sorgtr(uplo blas.Uplo, n int, a []float32, lda int, tau []float32) error {
	return orgtr("SORGTR", uplo, n, a, lda, tau)
}

func orgtr[T ref.Float](name string, up blas.Uplo, n int, a []T, lda int, tau []T) error {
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
	ref.Orgtr(ref.RefKern[T](), ref.NBQL, ref.NXQL, ref.NBQR, ref.NXQR, up == blas.Upper, n, a, lda, tau)
	return nil
}

// Dsteqr is DSTEQR: the eigenvalues and optionally the eigenvectors of a symmetric
// tridiagonal matrix by the implicit QL or QR method. See lapack.Dsteqr.
func Dsteqr(compz lapack.Compz, n int, d, e, z []float64, ldz int) (info int, err error) {
	return steqr("DSTEQR", compz, n, d, e, z, ldz)
}

// Ssteqr is SSTEQR (ssteqr.f), Dsteqr in single precision.
func Ssteqr(compz lapack.Compz, n int, d, e, z []float32, ldz int) (info int, err error) {
	return steqr("SSTEQR", compz, n, d, e, z, ldz)
}

func steqr[T ref.Float](name string, compz lapack.Compz, n int, d, e, z []T, ldz int) (int, error) {
	compz = lapack.Compz(check.Upper(byte(compz)))     // LSAME ignores case
	if p := check.Steqr(byte(compz), n, ldz); p != 0 { // guard
		return -p, argErr(name, p)
	}
	// n = 0 needs no quick return (see lapack.steqr, TestSteqrEmpty).
	if p := check.SteqrLens(byte(compz), n, ldz, len(d), len(e), len(z)); p != 0 { // guard
		return -p, argErr(name, p)
	}
	code := 0
	switch compz {
	case lapack.CompzOriginal:
		code = 1
	case lapack.CompzIdentity:
		code = 2
	}
	return ref.Steqr(code, n, d, e, z, ldz), nil
}

// Dsterf is DSTERF: the eigenvalues of a symmetric tridiagonal matrix by the
// Pal-Walker-Kahan variant of the QL or QR algorithm. See lapack.Dsterf.
func Dsterf(n int, d, e []float64) (info int, err error) {
	return sterf("DSTERF", n, d, e)
}

// Ssterf is SSTERF (ssterf.f), Dsterf in single precision.
func Ssterf(n int, d, e []float32) (info int, err error) {
	return sterf("SSTERF", n, d, e)
}

func sterf[T ref.Float](name string, n int, d, e []T) (int, error) {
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

// Dsyevd is DSYEVD: Dsyev with the divide and conquer eigensolver. See
// lapack.Dsyevd.
func Dsyevd(jobz lapack.Jobz, uplo blas.Uplo, n int, a []float64, lda int, w []float64) (info int, err error) {
	return syevd("DSYEVD", jobz, uplo, n, a, lda, w)
}

// Ssyevd is SSYEVD (ssyevd.f), Dsyevd in single precision.
func Ssyevd(jobz lapack.Jobz, uplo blas.Uplo, n int, a []float32, lda int, w []float32) (info int, err error) {
	return syevd("SSYEVD", jobz, uplo, n, a, lda, w)
}

func syevd[T ref.Float](name string, jobz lapack.Jobz, up blas.Uplo, n int, a []T, lda int, w []T) (int, error) {
	jobz = lapack.Jobz(check.Upper(byte(jobz)))                // LSAME ignores case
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
	return ref.Syevd(ref.RefKern[T](), ref.SyevdOrmNB(n), jobz == lapack.EigenvaluesAndVectors, up == blas.Upper, n, a, lda, w), nil
}

// Dsyevr is DSYEVR: the selected eigenvalues, and optionally the eigenvectors, of a
// symmetric matrix, by the MRRR algorithm or bisection and inverse iteration. See
// lapack.Dsyevr for the arguments.
//
// The scaling is the reference's, and so is its domain. For a part of the
// spectrum (ValueRange, or IndexRange short of 1..n) it is necessary that the
// largest |a(i,j)| be at least sqrt(safmin)/eps, 2**-459 (about 6.7e-139) in
// float64 and 2**-40 (about 9.1e-13) in float32. Below it the split criterion of
// DSTEBZ (dstebz.f:422) drops couplings that matter: an eigenvalue can be wrong
// by orders of magnitude more than the error bound, and a ValueRange can return
// another number of them, with info = 0, as Reference-LAPACK 3.12.0 does. That
// condition is not sufficient for eigenvectors: the stopping test of DSTEIN has
// an absolute floor (dstein.f:371), so inverse iteration can fail to converge
// (info > 0) on a tridiagonal block of norm below 1, far above the threshold
// too, as SSYEVR 3.12.0 does. lapack.Dsyevr has neither limit.
func Dsyevr(jobz lapack.Jobz, rng lapack.Range, uplo blas.Uplo, n int, a []float64, lda int, vl, vu float64, il, iu int, abstol float64, w, z []float64, ldz int, isuppz []int) (m, info int, err error) {
	return syevr("DSYEVR", jobz, rng, uplo, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
}

// Ssyevr is Dsyevr in single precision (SSYEVR).
func Ssyevr(jobz lapack.Jobz, rng lapack.Range, uplo blas.Uplo, n int, a []float32, lda int, vl, vu float32, il, iu int, abstol float32, w, z []float32, ldz int, isuppz []int) (m, info int, err error) {
	return syevr("SSYEVR", jobz, rng, uplo, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
}

func syevr[T ref.Float](name string, jobz lapack.Jobz, rng lapack.Range, up blas.Uplo, n int, a []T, lda int, vl, vu T, il, iu int, abstol T, w, z []T, ldz int, isuppz []int) (int, int, error) {
	jobz = lapack.Jobz(check.Upper(byte(jobz)))
	rng = lapack.Range(check.Upper(byte(rng)))
	up = blas.Uplo(check.Upper(byte(up)))
	if p := check.Syevr(byte(jobz), byte(rng), byte(up), n, lda, float64(vl), float64(vu), il, iu, ldz); p != 0 { // guard
		return 0, -p, argErr(name, p)
	}
	if n == 0 { // guard
		return 0, 0, nil
	}
	wantz := jobz == lapack.EigenvaluesAndVectors
	if p := check.SyevrLens(wantz, byte(rng), n, lda, il, iu, ldz, len(a), len(w), len(z), len(isuppz)); p != 0 { // guard
		return 0, -p, argErr(name, p)
	}
	m, info := ref.Syevr(ref.RefKern[T](), func(ncols int) int { return ref.SyevrOrmNB(n, ncols) }, true, wantz, byte(rng), up == blas.Upper, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
	return m, info, nil
}

// Dormtr is DORMTR: Q*C, Q**T*C, C*Q or C*Q**T for the Q of Dsytrd. See
// lapack.Dormtr.
func Dormtr(side blas.Side, uplo blas.Uplo, trans blas.Transpose, m, n int, a []float64, lda int, tau []float64, c []float64, ldc int) error {
	return ormtr("DORMTR", side, uplo, trans, m, n, a, lda, tau, c, ldc)
}

// Sormtr is SORMTR (sormtr.f), Dormtr in single precision.
func Sormtr(side blas.Side, uplo blas.Uplo, trans blas.Transpose, m, n int, a []float32, lda int, tau []float32, c []float32, ldc int) error {
	return ormtr("SORMTR", side, uplo, trans, m, n, a, lda, tau, c, ldc)
}

func ormtr[T ref.Float](name string, sd blas.Side, up blas.Uplo, trans blas.Transpose, m, n int, a []T, lda int, tau []T, c []T, ldc int) error {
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
	ref.Ormtr(ref.RefKern[T](), ref.NBORM, sd == blas.Left, up == blas.Upper, trans == blas.NoTrans, m, n, a, lda, tau, c, ldc)
	return nil
}
