package lapack_test

import (
	"math"
	"runtime"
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
// iteration fails to converge (info > 0) on a block of norm below 1. In float32
// that is shown with the whole matrix that small and with the block beside an
// entry 1, in float64 with the whole matrix only. lapack, which
// scales each block, succeeds within the bounds. ssyevr of Reference-LAPACK
// 3.12.0 (gfortran 16.2, -ffp-contract=off) returns the same info = 2 as netlib
// on the float32 uniform matrices at 2^-20 and 2^-5.
//
// The failure is not monotonic in the scale, and it does not reach down to every
// scale: on the float32 block matrix (the small block beside an entry 1) netlib
// returns info = 0 at 2^-60 and at 2^-100.
func TestSyevrNetlibSteinLimit(t *testing.T) {
	t.Run("float32", func(t *testing.T) {
		for _, s := range []float64{0x1p-20, 0x1p-5} {
			syevrSteinLimit(t, lapack.Ssyevr, netlib.Ssyevr, "dense/clustered", 24, 43, s, steinUniformFails|steinBlockFails)
		}
		for _, s := range []float64{0x1p-60, 0x1p-100} {
			syevrSteinLimit(t, lapack.Ssyevr, netlib.Ssyevr, "dense/clustered", 24, 43, s, steinBlockOnly)
		}
	})
	// In float64 the failure is shown on uniform matrices only, and which matrix
	// fails depends on the platform: (n = 50, seed 13) returns info > 0 on arm64,
	// loong64 and riscv64, and info = 0 on amd64, 386 and arm, where
	// (n = 100, seed 404) fails; on ppc64le and s390x neither does. One of the two
	// must fail where one was seen to; elsewhere only the success and the bounds
	// are asserted.
	t.Run("float64", func(t *testing.T) {
		for _, s := range []float64{0x1p-400, 0x1p-20} {
			a := syevrSteinLimit(t, lapack.Dsyevr, netlib.Dsyevr, "dense/repeated", 50, 13, s, steinAnyOutcome)
			b := syevrSteinLimit(t, lapack.Dsyevr, netlib.Dsyevr, "dense/repeated", 100, 404, s, steinAnyOutcome)
			switch runtime.GOARCH {
			case "amd64", "arm64", "386", "arm", "loong64", "riscv64":
				if !a && !b {
					t.Errorf("netlib s=%g: info = 0 on both matrices, want a failure on one", s)
				}
			default:
				t.Logf("netlib s=%g: failed %v (n=50), %v (n=100)", s, a, b)
			}
		}
	})
}

// What netlib does in a syevrSteinLimit run: where it must report a failure,
// whether the uniform matrix is left out, and whether netlib's outcome is left
// to the caller (the uniform matrix only).
const (
	steinUniformFails = 1 << iota
	steinBlockFails
	steinBlockOnly
	steinAnyOutcome
)

// syevrSteinLimit runs both packages, for the eigenpairs 2 to n-1, on the matrix
// of order n of kind scaled by s (unless steinBlockOnly) and on the block matrix
// diag of it and 1. netlib must report a failure where expect says so, and
// success elsewhere; lapack must succeed within the bounds. It reports whether
// netlib failed on any matrix.
func syevrSteinLimit[T float](t *testing.T, def, netl syevrFn[T], kind string, n int, seed uint64, s float64, expect int) (netlibFailed bool) {
	t.Helper()
	small := denseSym[T](kind, n, n, true, s, newRNG(seed))
	// Sytrd of the upper triangle starts from the last column, so the two blocks
	// stay apart.
	block := make([]T, (n+1)*(n+1))
	for j := 0; j < n; j++ {
		copy(block[j*(n+1):], small[j*n:(j+1)*n])
	}
	block[n+n*(n+1)] = 1
	for _, m := range []struct {
		name  string
		a     []T
		n     int
		run   bool
		fails bool // netlib's expected outcome
	}{
		{"uniform", small, n, expect&steinBlockOnly == 0, expect&steinUniformFails != 0},
		{"block", block, n + 1, expect&steinAnyOutcome == 0, expect&steinBlockFails != 0},
	} {
		if !m.run {
			continue
		}
		for _, f := range []struct {
			name  string
			fn    syevrFn[T]
			fails bool
		}{{"lapack", def, false}, {"netlib", netl, m.fails}} {
			a := clone(m.a)
			w, z := make([]T, m.n), make([]T, m.n*m.n)
			k, info, err := f.fn(lapack.EigenvaluesAndVectors, lapack.IndexRange, uploOf(true), m.n, a, m.n, 0, 0, 2, n-1, 0, w, z, m.n, make([]int, 2*m.n))
			if f.name == "netlib" {
				netlibFailed = netlibFailed || info > 0
				if expect&steinAnyOutcome != 0 {
					f.fails = info > 0
				}
			}
			if err != nil || k != n-2 || info < 0 || (info > 0) != f.fails {
				t.Errorf("%s %s s=%g: m = %d, info = %d, err %v, want failure %v", f.name, m.name, s, k, info, err, f.fails)
				continue
			}
			if f.name != "lapack" {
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
			resid := ratio[T](fro(sub(mul(ab, zb), lam)), fro(ab), kSyevr(m.n))
			orth := ratio[T](fro(sub(mul(zb.T(), zb), identityBM(k))), bf().Sqrt(bf().SetInt64(int64(k))), kSyevr(m.n))
			if !(resid <= 1 && orth <= 1) {
				t.Errorf("%s %s s=%g: value/bound: AZ-ZL %g, Z'Z-I %g", f.name, m.name, s, resid, orth)
			}
		}
	}
	return netlibFailed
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
