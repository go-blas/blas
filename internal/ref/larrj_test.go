package ref

import (
	"math"
	"testing"
)

// TestLarrjIntervals refines four intervals of diag(1,2,3,4) that exercise the
// initial-bracket widening on the right, an interval already converged on entry,
// and a later interval that converges while an earlier one is still open.
func TestLarrjIntervals(t *testing.T) {
	t.Run("float64", larrjT[float64])
	t.Run("float32", larrjT[float32])
}

func larrjT[T Float](t *testing.T) {
	const n = 4
	d := []T{1, 2, 3, 4}
	e2 := []T{0, 0, 0}
	w := []T{1.2, 2.00005, 2.95, 4}
	werr := []T{0.1, 1e-4, 0.01, 0}
	work := make([]T, 2*n)
	iwork := make([]int, 2*n)
	rtol := T(1e-4)
	if info := Larrj(n, d, e2, 1, n, rtol, 0, w, werr, work, iwork, SafeMin[T](), 4); info != 0 {
		t.Fatalf("info %d", info)
	}
	for i, want := range []float64{1, 2, 3, 4} {
		if math.Abs(float64(w[i])-want) > 1e-3 {
			t.Errorf("w[%d] = %v, want %v", i, w[i], want)
		}
	}
}
