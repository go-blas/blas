package ref

import "testing"

// TestSyevrOrderOne: for n = 1 the eigenvalue is the matrix entry itself,
// returned exactly (dsyevr.f's own quick return), whatever its magnitude: the
// general path would scale a tiny or huge entry into the safe range and back,
// which does not return it bit for bit, and a (vl, vu] interval that excludes
// it finds none.
func TestSyevrOrderOne(t *testing.T) {
	t.Run("float64", syevrOrderOneT[float64](1e-300, 1e300))
	t.Run("float32", syevrOrderOneT[float32](1e-40, 3e38))
}

func syevrOrderOneT[T Float](tiny, huge float64) func(*testing.T) {
	return func(t *testing.T) {
		for _, x := range []float64{tiny, -tiny, huge, -huge, 3, 0, 1.0000001} {
			for _, c := range []struct {
				rng    byte
				vl, vu float64
				m      int
			}{{'A', 0, 0, 1}, {'I', 0, 0, 1}, {'V', x - 1, x, 1}, {'V', x, x + 1, 0}, {'V', x + 1, x + 2, 0}} {
				for _, wantz := range []bool{true, false} {
					a := []T{T(x)}
					w := make([]T, 1)
					z := make([]T, 1)
					isuppz := make([]int, 2)
					lo, hi := T(c.vl), T(c.vu)
					if c.rng == 'V' && !(hi > lo) {
						continue // the interval collapsed in this precision
					}
					m, info := Syevr(RefKern[T](), func(int) int { return NBORM }, false, wantz, c.rng, true, 1, a, 1, lo, hi, 1, 1, 0, w, z, 1, isuppz)
					if m != c.m || info != 0 {
						t.Errorf("x %g range %c [%g,%g] wantz %v: m %d info %d, want m %d", x, c.rng, c.vl, c.vu, wantz, m, info, c.m)
						continue
					}
					if c.m == 1 && w[0] != T(x) {
						t.Errorf("x %g range %c wantz %v: w %g, want it exactly", x, c.rng, wantz, w[0])
					}
					if c.m == 1 && wantz && (z[0] != 1 || isuppz[0] != 1 || isuppz[1] != 1) {
						t.Errorf("x %g range %c: z %g isuppz %v, want 1 and [1 1]", x, c.rng, z[0], isuppz)
					}
				}
			}
		}
	}
}
