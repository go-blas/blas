package ref

import (
	"math"
	"testing"
)

// TestSyevrScaling runs Syevr on a matrix scaled below the safe range and above
// it, in both triangles, with and without abstol and with a value interval, so
// the scaling of the matrix and of abstol, vl and vu is exercised, with the
// scaling of the reference and with that of the default path: the eigenvalues
// must be those of the unscaled matrix times the scale.
func TestSyevrScaling(t *testing.T) {
	t.Run("float64/reference", syevrScaleT[float64](true, 1e-200, 1e200, 1e-9))
	t.Run("float32/reference", syevrScaleT[float32](true, 1e-20, 1e25, 1e-3))
	t.Run("float64/default", syevrScaleT[float64](false, 1e-200, 1e200, 1e-9))
	t.Run("float32/default", syevrScaleT[float32](false, 1e-20, 1e25, 1e-3))
}

func syevrScaleT[T Float](refScale bool, small, big float64, tol float64) func(*testing.T) {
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
			m, info := Syevr(RefKern[T](), func(int) int { return NBORM }, refScale, true, rng, upper, n, a, n, T(0), T(10*s), 1, n, T(abstol*s), w, z, n, make([]int, 2*n))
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
						if refScale && rng == 'V' && abstol > 0 && s == small {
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

// TestSyevrScaleExp: the default path scales below sqrt(safmin)/eps and above
// rmax only, to [1, 2), and never a zero or non-finite matrix.
func TestSyevrScaleExp(t *testing.T) {
	lo, rmax := math.Ldexp(1, -459), math.Ldexp(1, 255)
	for _, c := range []struct {
		anrm float64
		k    int
	}{
		{0, 0}, {math.Inf(1), 0}, {math.NaN(), 0},
		{lo, 0}, {1, 0}, {rmax, 0},
		{lo / 2, 460}, {3 * rmax, -256}, {5e-324, 1074}, {math.MaxFloat64, -1023},
	} {
		if k := syevrScaleExp(c.anrm, rmax); k != c.k {
			t.Errorf("float64 anrm %g: k = %d, want %d", c.anrm, k, c.k)
		}
	}
	lo32 := float32(math.Ldexp(1, -40))
	for _, c := range []struct {
		anrm float32
		k    int
	}{{lo32, 0}, {lo32 / 2, 41}, {math.SmallestNonzeroFloat32, 149}} {
		if k := syevrScaleExp(c.anrm, float32(1e18)); k != c.k {
			t.Errorf("float32 anrm %g: k = %d, want %d", c.anrm, k, c.k)
		}
	}
}

// TestSyevrScaleInterval: the scaled ends stay finite and ordered, keep what is
// inside (-l, l) and never meet.
func TestSyevrScaleInterval(t *testing.T) {
	const n = 3
	const l = 4 * n
	inf := math.Inf(1)
	for _, c := range []struct {
		vl, vu float64
		k      int
		lo, hi float64
	}{
		{1, 2, 1, 2, 4},
		{1, 1, 0, 1, 1 + 0x1p-52},
		{-inf, inf, 0, -2 * l, 2 * l},
		{1e300, 2e300, 100, l, 2 * l},
		{-2e300, -1e300, 100, -2 * l, -l},
		{-1, 1, 2000, -2 * l, 2 * l},
		{1, 2, -2000, 0, math.SmallestNonzeroFloat64},
		{1, 1 + 0x1p-52, -1074, 0x1p-1074, 0x1p-1073},
		{-2, -1, -1100, 0, math.SmallestNonzeroFloat64},
	} {
		lo, hi := syevrScaleInterval(c.vl, c.vu, c.k, n)
		if lo != c.lo || hi != c.hi {
			t.Errorf("(%g, %g] by 2^%d: (%g, %g], want (%g, %g]", c.vl, c.vu, c.k, lo, hi, c.lo, c.hi)
		}
	}
	lo, hi := syevrScaleInterval(float32(-1), float32(1), -200, n)
	if !(lo == 0 && hi == math.SmallestNonzeroFloat32) {
		t.Errorf("float32 collapsed interval: (%g, %g]", lo, hi)
	}
}
