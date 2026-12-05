package lapack_test

import (
	"math"
	"testing"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/lapack"
)

// TestSyevdParallelGemm runs Dsyevd at n = 129 in every mode, -short and -race
// included. Under -short the eigen and syevd sizes stop at 33, where no GEMM
// result reaches GemmThreshold (6000); at 129 the Laed3 products (about 64 x
// 129) and the blocked Ormtr update ((m-k) x n, about 97 x 129) take the
// parallel path of the packed GEMM, on in-place submatrices, so the race
// detector sees them. The check is a plain float64 residual, cheap enough for
// the race lanes; the exact oracles of TestSyevd cover the accuracy.
func TestSyevdParallelGemm(t *testing.T) {
	const n = 129
	rng := newRNG(129)
	for _, up := range []bool{true, false} {
		lda := n + 3
		a0 := make([]float64, lda*n)
		for j := 0; j < n; j++ {
			a0[j+j*lda] = rng.Float64()*2 - 1
			for i := 0; i < j; i++ { // the triangle not named holds NaN: it must not be read
				v := rng.Float64()*2 - 1
				if up {
					a0[i+j*lda], a0[j+i*lda] = v, math.NaN()
				} else {
					a0[j+i*lda], a0[i+j*lda] = v, math.NaN()
				}
			}
		}
		full := func(i, j int) float64 {
			if (up && i > j) || (!up && i < j) {
				i, j = j, i
			}
			return a0[i+j*lda]
		}
		a := append([]float64(nil), a0...)
		w := make([]float64, n)
		uplo := blas.Lower
		if up {
			uplo = blas.Upper
		}
		if info, err := lapack.Dsyevd(lapack.EigenvaluesAndVectors, uplo, n, a, lda, w); err != nil || info != 0 {
			t.Fatalf("up=%v: info %d, err %v", up, info, err)
		}
		for j := 0; j < n; j++ {
			if j > 0 && w[j] < w[j-1] {
				t.Fatalf("up=%v: eigenvalues not ascending at %d", up, j)
			}
			worst := 0.0
			for i := 0; i < n; i++ {
				s := -w[j] * a[i+j*lda]
				for l := 0; l < n; l++ {
					s += full(i, l) * a[l+j*lda]
				}
				worst = math.Max(worst, math.Abs(s))
			}
			if !(worst < 1e-10) {
				t.Fatalf("up=%v: column %d residual %g", up, j, worst)
			}
		}
	}
}
