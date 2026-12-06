package lapack_test

import (
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// watchdog runs f and fails the test, naming what, if f has not returned in
// time (a hang is a defect, not a slow test); a panic in f fails it too.
func watchdog(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan any, 1)
	go func() {
		defer func() { done <- recover() }()
		f()
	}()
	select {
	case r := <-done:
		if r != nil {
			t.Errorf("%s: panicked: %v", what, r)
		}
	case <-time.After(20 * time.Second):
		t.Fatalf("%s: no return in 20 s", what)
	}
}

type syevrF64 func(lapack.Jobz, lapack.Range, blas.Uplo, int, []float64, int, float64, float64, int, int, float64, []float64, []float64, int, []int) (int, int, error)
type syevrF32 func(lapack.Jobz, lapack.Range, blas.Uplo, int, []float32, int, float32, float32, int, int, float32, []float32, []float32, int, []int) (int, int, error)

// TestSyevrNonFiniteGrid feeds NaN and +-Inf on the diagonal and off-diagonal, with
// abstol 0 (Stemr tries for relative accuracy) and > 0, every range, both
// triangles, to Dsyevr and Ssyevr of both packages: each call returns, however
// it answers, and never panics.
func TestSyevrNonFiniteGrid(t *testing.T) {
	const n = 3
	bad := []float64{math.NaN(), math.Inf(1), math.Inf(-1)}
	type call struct {
		name string
		d    syevrF64
		s    syevrF32
	}
	calls := []call{{"lapack", lapack.Dsyevr, lapack.Ssyevr}, {"netlib", netlib.Dsyevr, netlib.Ssyevr}}
	for _, c := range calls {
		for bi, b := range bad {
			for pos := 0; pos < 2; pos++ { // 0: diagonal, 1: off-diagonal
				for _, upper := range []blas.Uplo{blas.Upper, blas.Lower} {
					for _, abstol := range []float64{0, 1e-3} {
						type rg struct {
							r      lapack.Range
							il, iu int
						}
						rgs := []rg{{'A', 1, n}}
						for k := 1; k <= n; k++ {
							rgs = append(rgs, rg{'I', k, k}, rg{'I', 1, k})
						}
						rgs = append(rgs, rg{'V', 0, 0})
						for _, r := range rgs {
							for _, jobz := range []lapack.Jobz{'V', 'N'} {
								// diag(1, 2, 3) with the bad value in place, or the
								// off-diagonal (0, 1) entry.
								mk := func() []float64 {
									a := []float64{1, 0, 0, 0, 2, 0, 0, 0, 3}
									if pos == 0 {
										a[8] = b
									} else if upper == blas.Upper {
										a[3] = b
									} else {
										a[1] = b
									}
									return a
								}
								what := fmt.Sprintf("%s bad %d pos %d uplo %c abstol %g range %c %d..%d jobz %c", c.name, bi, pos, upper, abstol, r.r, r.il, r.iu, jobz)
								watchdog(t, "Dsyevr "+what, func() {
									w := make([]float64, n)
									z := make([]float64, n*n)
									c.d(jobz, r.r, upper, n, mk(), n, -5, 5, r.il, r.iu, abstol, w, z, n, make([]int, 2*n))
								})
								watchdog(t, "Ssyevr "+what, func() {
									a := mk()
									a32 := make([]float32, len(a))
									for i := range a {
										a32[i] = float32(a[i])
									}
									w := make([]float32, n)
									z := make([]float32, n*n)
									c.s(jobz, r.r, upper, n, a32, n, -5, 5, r.il, r.iu, float32(abstol), w, z, n, make([]int, 2*n))
								})
							}
						}
					}
				}
			}
		}
	}
}

// TestSyevrIndexOutOfRange: a failing Stebz (here +Inf, which no bisection
// brackets) leaves info > m, and the rescale of the eigenvalues once indexed w
// by info-1.
func TestSyevrIndexOutOfRange(t *testing.T) {
	for _, c := range []struct {
		name string
		f    syevrF64
	}{{"lapack", lapack.Dsyevr}, {"netlib", netlib.Dsyevr}} {
		watchdog(t, c.name+" Dsyevr +Inf", func() {
			a := []float64{1, 0, 0, math.Inf(1)}
			w := make([]float64, 2)
			c.f('N', 'I', 'U', 2, a, 2, 0, 0, 2, 2, 1e-3, w, nil, 1, nil)
		})
	}
}

// TestSyevrHugeFloat32: a finite float32 matrix beyond the safe range is scaled
// down, and the eigenvalues scaled back, without panicking.
func TestSyevrHugeFloat32(t *testing.T) {
	for _, c := range []struct {
		name string
		f    syevrF32
	}{{"lapack", lapack.Ssyevr}, {"netlib", netlib.Ssyevr}} {
		for _, abstol := range []float32{0, 1e-3} {
			big := 1e307 // converts to +Inf in float32, as the fuzzer feeds it
			for _, a := range [][]float32{{3e38, 1e38, 0, 2e38}, {float32(big), 0, 0, 1}, {1, 0.5, 0, float32(big)}} {
				for _, jobz := range []lapack.Jobz{'V', 'N'} {
					watchdog(t, c.name+" Ssyevr huge", func() {
						w := make([]float32, 2)
						z := make([]float32, 4)
						c.f(jobz, 'A', 'U', 2, append([]float32(nil), a...), 2, 0, 0, 1, 2, abstol, w, z, 2, make([]int, 4))
					})
				}
			}
		}
	}
}
