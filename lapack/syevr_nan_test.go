package lapack_test

import (
	"math"
	"testing"
	"time"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// TestSyevrNonFinite: a symmetric matrix holding a NaN or an infinity must not
// hang Dsyevr/Ssyevr (lapack and netlib), whatever the range and jobz. The
// answer is not pinned (the eigenvalues of such a matrix mean nothing), only that
// the call returns without panicking. dlarrb.f's widening loops, and the Stebz +
// Stein fallback behind a failed Stemr, are bounded here; a loop that does not end
// is a resource defect, and the watchdog turns it into a failure.
func TestSyevrNonFinite(t *testing.T) {
	const n = 6
	nan, inf := math.NaN(), math.Inf(1)
	for _, mat := range []struct {
		name string
		i, j int
		v    float64
	}{
		{"nan diag", 2, 2, nan},
		{"nan first", 0, 0, nan},
		{"nan last", n - 1, n - 1, nan},
		{"nan off", 3, 2, nan},
		{"inf diag", 2, 2, inf},
		{"inf off", 4, 3, inf},
	} {
		for _, rng := range []lapack.Range{lapack.AllEigenvalues, lapack.ValueRange, lapack.IndexRange} {
			for _, jobz := range []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors} {
				for _, impl := range []string{"lapack64", "netlib64", "lapack32", "netlib32"} {
					done := make(chan struct{})
					go func() {
						defer close(done)
						isuppz := make([]int, 2*n)
						a := make([]float64, n*n)
						for i := 0; i < n; i++ {
							a[i*n+i] = float64(i + 1)
							if i > 0 {
								a[i*n+i-1], a[(i-1)*n+i] = 0.5, 0.5
							}
						}
						a[mat.i*n+mat.j] = mat.v
						a[mat.j*n+mat.i] = mat.v
						switch impl {
						case "lapack64", "netlib64":
							f := lapack.Dsyevr
							if impl == "netlib64" {
								f = netlib.Dsyevr
							}
							f(jobz, rng, blas.Upper, n, a, n, -10, 10, 2, 4, 0, make([]float64, n), make([]float64, n*n), n, isuppz)
						default:
							f := lapack.Ssyevr
							if impl == "netlib32" {
								f = netlib.Ssyevr
							}
							a32 := make([]float32, n*n)
							for k, x := range a {
								a32[k] = float32(x)
							}
							f(jobz, rng, blas.Upper, n, a32, n, -10, 10, 2, 4, 0, make([]float32, n), make([]float32, n*n), n, isuppz)
						}
					}()
					select {
					case <-done:
					case <-time.After(60 * time.Second):
						t.Fatalf("%s %c %c %s: no answer within 60 s", mat.name, rng, jobz, impl)
					}
				}
			}
		}
	}
}
