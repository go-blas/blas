package netlib

import (
	"github.com/go-blas/blas/internal/check"
	"github.com/go-blas/blas/internal/ref"
)

// Dgebrd is DGEBRD: the reduction of the m x n column-major matrix a to
// bidiagonal form, as a plain-Go port of Reference-LAPACK 3.12.0 (dgebrd.f,
// dgebd2.f, dlabrd.f), with the reference's block size 32 and crossover 128. See
// lapack.Dgebrd.
func Dgebrd(m, n int, a []float64, lda int, d, e, tauq, taup []float64) error {
	return gebrd("DGEBRD", m, n, a, lda, d, e, tauq, taup)
}

// Sgebrd is SGEBRD (sgebrd.f), Dgebrd in single precision.
func Sgebrd(m, n int, a []float32, lda int, d, e, tauq, taup []float32) error {
	return gebrd("SGEBRD", m, n, a, lda, d, e, tauq, taup)
}

func gebrd[T ref.Float](name string, m, n int, a []T, lda int, d, e, tauq, taup []T) error {
	if p := check.Gebrd(m, n, lda); p != 0 { // guard
		return argErr(name, p)
	}
	// Without the marker: see lapack's gebrd.
	if min(m, n) == 0 {
		return nil
	}
	if p := check.GebrdLens(m, n, lda, len(a), len(d), len(e), len(tauq), len(taup)); p != 0 { // guard
		return argErr(name, p)
	}
	ref.Gebrd(ref.RefKern[T](), ref.NBBRD, ref.NXBRD, m, n, a, lda, d, e, tauq, taup)
	return nil
}
