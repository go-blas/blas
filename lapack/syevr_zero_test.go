package lapack_test

import (
	"math"
	"testing"

	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// TestSyevrZeroAtUnderflowedInterval settles what a ValueRange selects when both
// ends of (vl, vu] underflow as the matrix is scaled down (its largest entry is
// above rmax): the interval becomes one step wide at zero, and an eigenvalue 0 of
// a diagonal matrix is not selected, even when vl < 0 <= vu.
//
// This is the behaviour Dsyevr documents ("ValueRange near an end"): an
// eigenvalue may be counted either way when it is within rounding of an end, and
// here both ends are within 2^-800 (float32, 2^-100) of 0, for a norm of 2^600
// (2^100). It is also below the resolution of DSTEBZ, which compares an end with
// d - pivmin (dstebz.f:555).
// The reference gives no answer to differ from: its VL*SIGMA and VU*SIGMA are
// both 0, which DSTEBZ refuses (dstebz.f:356). netlib returns m = 0 and info = 0.
func TestSyevrZeroAtUnderflowedInterval(t *testing.T) {
	t.Run("float64/lapack", func(t *testing.T) { syevrZeroT[float64](t, lapack.Dsyevr, 0x1p600, 0x1p-800) })
	t.Run("float64/netlib", func(t *testing.T) { syevrZeroT[float64](t, netlib.Dsyevr, 0x1p600, 0x1p-800) })
	t.Run("float32/lapack", func(t *testing.T) { syevrZeroT[float32](t, lapack.Ssyevr, 0x1p100, 0x1p-100) })
	t.Run("float32/netlib", func(t *testing.T) { syevrZeroT[float32](t, netlib.Ssyevr, 0x1p100, 0x1p-100) })
}

func syevrZeroT[T float](t *testing.T, syevr syevrFn[T], big, tiny float64) {
	b, e := T(big), T(tiny)
	for _, iv := range []struct{ vl, vu T }{{-e, e}, {-e, 0}, {0, e}} {
		for _, jobz := range []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors} {
			call := func(a []T) ([]T, int, int) {
				w, z := make([]T, 2), make([]T, 4)
				m, info, err := syevr(jobz, lapack.ValueRange, uploOf(true), 2, a, 2, iv.vl, iv.vu, 0, 0, 0, w, z, 2, make([]int, 4))
				if err != nil {
					t.Fatal(err)
				}
				return w, m, info
			}
			// diag(0, big): the eigenvalue 0 is exact and not selected.
			if _, m, info := call([]T{0, 0, 0, b}); m != 0 || info != 0 {
				t.Errorf("diagonal (%g, %g] %c: m = %d, info = %d, want 0 and 0", iv.vl, iv.vu, jobz, m, info)
			}
			// [big big; big big]: the computed eigenvalue 0 is a rounding error,
			// and may fall on either side; what is selected is within the bound
			// of the interval.
			w, m, info := call([]T{b, b, b, b})
			if info != 0 || m > 1 {
				t.Errorf("ones (%g, %g] %c: m = %d, info = %d", iv.vl, iv.vu, jobz, m, info)
			}
			var u T = 0x1p-52
			if _, single := any(u).(float32); single {
				u = 0x1p-23
			}
			for _, v := range w[:m] {
				if bound := float64(u) * float64(kSyevr(2)) * 2 * big; math.Abs(float64(v)) > bound {
					t.Errorf("ones (%g, %g] %c: w = %g, more than %g from the interval", iv.vl, iv.vu, jobz, v, bound)
				}
			}
		}
	}
}
