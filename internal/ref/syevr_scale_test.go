package ref

import (
	"math"
	"testing"
)

// TestSyevrScaling runs Syevr on a matrix scaled below the safe range and above
// it, in both triangles, with and without abstol and with a value interval, so
// the scaling of the matrix and of abstol, vl and vu is exercised: the
// eigenvalues must be those of the unscaled matrix times the scale.
func TestSyevrScaling(t *testing.T) {
	t.Run("float64", syevrScaleT[float64](1e-200, 1e200, 1e-9))
	t.Run("float32", syevrScaleT[float32](1e-20, 1e25, 1e-3))
}

func syevrScaleT[T Float](small, big float64, tol float64) func(*testing.T) {
	return func(t *testing.T) {
		const n = 3
		base := [n * n]float64{2, 1, 0.5, 1, 3, 1, 0.5, 1, 4}
		eig := func(upper bool, s float64, rng byte, abstol float64) ([]float64, int, int) {
			a := make([]T, n*n)
			for i := range a {
				a[i] = T(base[i] * s)
			}
			w := make([]T, n)
			z := make([]T, n*n)
			m, info := Syevr(RefKern[T](), func(int) int { return NBORM }, true, rng, upper, n, a, n, T(0), T(10*s), 1, n, T(abstol*s), w, z, n, make([]int, 2*n))
			out := make([]float64, n)
			for i := range out {
				out[i] = float64(w[i]) / s
			}
			return out, m, info
		}
		want, _, _ := eig(true, 1, 'A', 0)
		for _, s := range []float64{1, small, big} {
			for _, upper := range []bool{true, false} {
				for _, rng := range []byte{'A', 'V'} {
					for _, abstol := range []float64{0, tol} {
						got, m, info := eig(upper, s, rng, abstol)
						if rng == 'V' && abstol > 0 && s == small {
							// Stebz + Stein at a coarse tolerance: the reference
							// DSYEVR itself returns m = 3 and info = 3 here, as Stein
							// (dstein.f:371,407) tests its pivot against an absolute
							// bound that a matrix this small is below, so no
							// eigenvector converges. The rescale then stops at
							// IMAX = INFO - 1 (dsyevr.f), so w[info-1:] stays scaled by
							// sigma, as in the reference, and only w[:info-1] is compared.
							if m != n || info != n {
								t.Errorf("scale %g upper %v rng %c abstol %g: m %d info %d, want m %d info %d", s, upper, rng, abstol, m, info, n, n)
							}
						} else if info != 0 || m != n {
							t.Fatalf("scale %g upper %v rng %c abstol %g: m %d info %d", s, upper, rng, abstol, m, info)
						}
						for i := range got {
							if info > 0 && i >= info-1 {
								break
							}
							if math.Abs(got[i]-want[i]) > 1e3*tol*math.Abs(want[i]) && math.Abs(got[i]-want[i]) > 1e-5 {
								t.Errorf("scale %g upper %v rng %c abstol %g: w[%d] = %v, want %v", s, upper, rng, abstol, i, got[i], want[i])
							}
						}
					}
				}
			}
		}
	}
}
