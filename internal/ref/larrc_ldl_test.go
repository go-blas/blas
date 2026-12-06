package ref

import (
	"math/rand/v2"
	"testing"
)

// TestLarrcLDL checks the Sturm count of L D L^T (the branch with matT false)
// against the count of the tridiagonal matrix T = L D L^T it represents
// (diagonal D[i] + L[i-1]^2 D[i-1], off-diagonal L[i] D[i]), on random positive
// and indefinite D, with L = 0 entries (the quotient that underflows to zero) and
// intervals that put the pivots on either side of zero.
func TestLarrcLDL(t *testing.T) {
	t.Run("float64", larrcLDLT[float64])
	t.Run("float32", larrcLDLT[float32])
}

func larrcLDLT[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	pivmin := SafeMin[T]()
	for trial := 0; trial < 400; trial++ {
		n := 1 + rng.IntN(7)
		dd := make([]T, n)
		l := make([]T, n)
		for i := range dd {
			dd[i] = T(0.5 + 2*rng.Float64())
			if trial%3 == 0 && rng.IntN(2) == 0 {
				dd[i] = -dd[i]
			}
			if rng.IntN(4) != 0 {
				l[i] = T(rng.Float64() - 0.5)
			}
		}
		dt := make([]T, n)
		et := make([]T, n)
		for i := range dt {
			dt[i] = dd[i]
			if i > 0 {
				dt[i] += T(l[i-1]*l[i-1]) * dd[i-1]
			}
			et[i] = T(l[i] * dd[i])
		}
		vl := T(-3 + 6*rng.Float64())
		vu := vl + T(6*rng.Float64())
		if trial%5 == 0 {
			vl, vu = 0, 1 // a pivot exactly at the interval end for L = 0
		}
		_, lt, rt := Larrc(true, n, vl, vu, dt, et, pivmin)
		eig, lc, rc := Larrc(false, n, vl, vu, dd, l, pivmin)
		if eig != rc-lc {
			t.Fatalf("trial %d: eigcnt %d, want rcnt-lcnt = %d", trial, eig, rc-lc)
		}
		if trial%5 != 0 && (lc != lt || rc != rt) {
			t.Errorf("trial %d (n=%d): LDL counts (%d, %d), T counts (%d, %d)", trial, n, lc, rc, lt, rt)
		}
	}
}

// TestLarrkNotConverging gives Larrk an interval that cannot shrink (a NaN end):
// the step count runs out and info is -1.
func TestLarrkNotConverging(t *testing.T) {
	nan := func() float64 { var z float64; return z / z }()
	_, _, info := Larrk(2, 1, nan, 1, []float64{1, 2}, []float64{0, 0}, SafeMin[float64](), 1e-3)
	if info != -1 {
		t.Errorf("Larrk with a NaN bound: info %d, want -1", info)
	}
}
