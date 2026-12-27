package lapack_test

import (
	"math"
	"testing"

	"github.com/go-blas/blas/internal/ref"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// TestSyevrOracleBand is TestSyevrOracle between the threshold sqrt(safmin)/eps,
// below which the reference's scaling drops couplings, and 1, below which its
// inverse iteration may not converge (dstein.f:371): around the threshold and
// inside the band, with abstol 0 and with a nonzero abstol scaled like the
// matrix. netlib is held to its domain: eigenvalues only.
func TestSyevrOracleBand(t *testing.T) {
	defer reportCalib(t)
	both := []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors}
	run := func(s []float64, jobzs []lapack.Jobz) syevrRun {
		return syevrRun{
			sizes:        []int{3, 24},
			kinds:        func(int) []string { return []string{"dense/clustered", "dense/random", "trid/random"} },
			scales:       s,
			jobzs:        jobzs,
			scaledAbstol: true,
		}
	}
	f64 := []float64{0x1p-484, 0x1p-470, 0x1p-459, 0x1p-20}
	f32 := []float64{0x1p-40, 0x1p-39, 0x1p-20, 0x1p-5}
	for _, s := range f64 {
		t.Run("float64/lapack", func(t *testing.T) { syevrOracleRun[float64](t, lapack.Dsyevr, 0, run([]float64{s}, both)) })
		t.Run("float64/netlib", func(t *testing.T) {
			syevrOracleRun[float64](t, netlib.Dsyevr, syevrNetlibFloor[float64](), run([]float64{s}, both[:1]))
		})
	}
	for _, s := range f32 {
		t.Run("float32/lapack", func(t *testing.T) { syevrOracleRun[float32](t, lapack.Ssyevr, 0, run([]float64{s}, both)) })
		t.Run("float32/netlib", func(t *testing.T) {
			syevrOracleRun[float32](t, netlib.Ssyevr, syevrNetlibFloor[float32](), run([]float64{s}, both[:1]))
		})
	}
}

// TestSyevrNetlibSteinLimit asserts that sqrt(safmin)/eps is necessary for netlib
// but not sufficient with eigenvectors: above it, the reference's inverse
// iteration fails to converge (info > 0) on a block of norm below 1, whether the
// whole matrix is that small or the block sits beside an entry 1. lapack, which
// scales each block, succeeds within the bounds. ssyevr of Reference-LAPACK
// 3.12.0 (gfortran 16.2, -ffp-contract=off) returns the same info = 2 as netlib
// on the two uniform matrices.
func TestSyevrNetlibSteinLimit(t *testing.T) {
	const n = 24
	for _, s := range []float64{0x1p-20, 0x1p-5} {
		small := denseSym[float32]("dense/clustered", n, n, true, s, newRNG(43))
		// block is diag(small, 1): Sytrd of the upper triangle starts from the
		// last column, so the two blocks stay apart.
		block := make([]float32, (n+1)*(n+1))
		for j := 0; j < n; j++ {
			copy(block[j*(n+1):], small[j*n:(j+1)*n])
		}
		block[n+n*(n+1)] = 1
		for _, m := range []struct {
			name string
			a    []float32
			n    int
		}{{"uniform", small, n}, {"block", block, n + 1}} {
			for _, f := range []struct {
				name  string
				fn    syevrFn[float32]
				fails bool
			}{{"lapack", lapack.Ssyevr, false}, {"netlib", netlib.Ssyevr, true}} {
				a := clone(m.a)
				w, z := make([]float32, m.n), make([]float32, m.n*m.n)
				k, info, err := f.fn(lapack.EigenvaluesAndVectors, lapack.IndexRange, uploOf(true), m.n, a, m.n, 0, 0, 2, n-1, 0, w, z, m.n, make([]int, 2*m.n))
				if err != nil || k != n-2 || info < 0 || (info > 0) != f.fails {
					t.Errorf("%s %s s=%g: m = %d, info = %d, err %v, want failure %v", f.name, m.name, s, k, info, err, f.fails)
					continue
				}
				if f.fails {
					continue
				}
				zb := toBM(z, m.n, k, m.n)
				ab := symFull(m.a, m.n, m.n, true)
				lam := newBM(m.n, k)
				for j := 0; j < k; j++ {
					for i := 0; i < m.n; i++ {
						lam.at(i, j).Mul(zb.at(i, j), bf().SetFloat64(float64(w[j])))
					}
				}
				resid := ratio[float32](fro(sub(mul(ab, zb), lam)), fro(ab), kSyevr(m.n))
				orth := ratio[float32](fro(sub(mul(zb.T(), zb), identityBM(k))), bf().Sqrt(bf().SetInt64(int64(k))), kSyevr(m.n))
				if !(resid <= 1 && orth <= 1) {
					t.Errorf("%s %s s=%g: value/bound: AZ-ZL %g, Z'Z-I %g", f.name, m.name, s, resid, orth)
				}
			}
		}
	}
}

// TestSyevrRescaleOnFailure forces inverse iteration to fail on a matrix that
// lapack scales: the eigenvalues are still returned in the scale of the input.
func TestSyevrRescaleOnFailure(t *testing.T) {
	defer func(v int) { ref.MaxItsStein = v }(ref.MaxItsStein)
	ref.MaxItsStein = 0
	const s = 0x1p-600
	// diag(1, 2, 3, 4)*s, the second and third eigenvalues.
	a := make([]float64, 16)
	for i := 0; i < 4; i++ {
		a[i+i*4] = float64(i+1) * s
	}
	a[1], a[4] = s/8, s/8
	w, z := make([]float64, 4), make([]float64, 16)
	m, info, err := lapack.Dsyevr(lapack.EigenvaluesAndVectors, lapack.IndexRange, uploOf(true), 4, a, 4, 0, 0, 2, 3, 0, w, z, 4, make([]int, 8))
	if err != nil || info <= 0 || m != 2 {
		t.Fatalf("m = %d, info = %d, err %v, want 2 and a failure", m, info, err)
	}
	// The block [1 1/8; 1/8 2] has the eigenvalues (3 -+ sqrt(1+1/16))/2.
	for i, want := range []float64{(3 + math.Sqrt(1+1.0/16)) / 2, 3} {
		if got := w[i] / s; math.Abs(got-want) > 1e-12 {
			t.Errorf("w[%d]/s = %g, want %g", i, got, want)
		}
	}
}
