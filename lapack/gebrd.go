package lapack

import (
	"github.com/go-blas/blas/internal/check"
	"github.com/go-blas/blas/internal/ref"
)

// brdNB and brdNX are the block size and the crossover of Gebrd: the values
// ILAENV answers in the reference (32, 128). Variables only so that the tests can
// make small matrices span many panels.
var (
	brdNB = ref.NBBRD
	brdNX = ref.NXBRD
)

// Dgebrd reduces the m x n column-major matrix a to bidiagonal form B by an
// orthogonal transformation, Q**T*A*P = B, as DGEBRD: B is upper bidiagonal if
// m >= n and lower bidiagonal if m < n. The diagonal of B is returned in d
// (min(m, n) elements) and its off-diagonal in e (min(m, n)-1), and both are also
// written over the diagonal and off-diagonal of a.
//
// Q = H(1) H(2) ... and P = G(1) G(2) ..., products of min(m, n) elementary
// reflectors H(i) = I - tauq(i)*v*v**T and G(i) = I - taup(i)*u*u**T. With
// 1-based indices, for m >= n: v(1:i-1) = 0, v(i) = 1, v(i+1:m) in A(i+1:m, i);
// u(1:i) = 0, u(i+1) = 1, u(i+2:n) in A(i, i+2:n) (G(n) = I, taup(n) = 0). For
// m < n: v(1:i) = 0, v(i+1) = 1, v(i+2:m) in A(i+2:m, i) (H(m) = I, tauq(m) =
// 0); u(1:i-1) = 0, u(i) = 1, u(i+1:n) in A(i, i+1:n).
//
// Parameters, numbered as in the reference (whose WORK and LWORK, after taup,
// have no counterpart here: the workspace is allocated): m 1, n 2, a 3, lda 4,
// d 5, e 6, tauq 7, taup 8. a is checked against lda*(n-1)+m and the others
// against the lengths above, after the quick return min(m, n) = 0. See the
// package comment for the bound.
func Dgebrd(m, n int, a []float64, lda int, d, e, tauq, taup []float64) error {
	return gebrd("DGEBRD", dKern, m, n, a, lda, d, e, tauq, taup)
}

// Sgebrd is Dgebrd in single precision (SGEBRD).
func Sgebrd(m, n int, a []float32, lda int, d, e, tauq, taup []float32) error {
	return gebrd("SGEBRD", sKern, m, n, a, lda, d, e, tauq, taup)
}

func gebrd[T real](name string, kn *ref.Kern[T], m, n int, a []T, lda int, d, e, tauq, taup []T) error {
	if p := check.Gebrd(m, n, lda); p != 0 { // guard
		return argErr(name, p)
	}
	// Without the marker: with min(m, n) = 0 GebrdLens asks for nothing and
	// ref.Gebrd does nothing but allocate, so no test can tell this return from
	// its absence.
	if min(m, n) == 0 {
		return nil
	}
	if p := check.GebrdLens(m, n, lda, len(a), len(d), len(e), len(tauq), len(taup)); p != 0 { // guard
		return argErr(name, p)
	}
	ref.Gebrd(kn, brdNB, brdNX, m, n, a, lda, d, e, tauq, taup)
	return nil
}
