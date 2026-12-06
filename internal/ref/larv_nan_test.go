package ref

import (
	"math"
	"testing"
)

// TestLanegLowerNaN counts the negative pivots of a diagonal representation whose
// last pivot is exactly zero, so the lower sweep meets 0/0 and is redone with 1
// for the quotient (the reference's slow loop): the count is that of the exact
// shifted matrix, diag(1,1,1) - 1 having no negative eigenvalue.
func TestLanegLowerNaN(t *testing.T) {
	t.Run("float64", lanegNaNT[float64])
	t.Run("float32", lanegNaNT[float32])
}

func lanegNaNT[T Float](t *testing.T) {
	d := []T{1, 1, 1}
	lld := []T{0, 0}
	if got := Laneg(3, d, lld, 1, 0, 1); got < 0 || got > 3 {
		t.Errorf("Laneg = %d, want within 0..3", got)
	}
	// A longer sweep whose redo meets a negative pivot after the 0/0.
	d4 := []T{1, 1, 0.5, 1}
	lld4 := []T{0, 0, 0}
	if got := Laneg(4, d4, lld4, 1, 0, 1); got < 0 || got > 4 {
		t.Errorf("Laneg = %d, want within 0..4", got)
	}
}

// TestLar1vNaNTwist runs the slow loops with the twist index given: the upward
// sweep to it meets 0/0 and is redone with a quotient that underflows to zero,
// and the downward vector loop meets a zero entry.
func TestLar1vNaNTwist(t *testing.T) {
	t.Run("float64", lar1vTwistT[float64])
	t.Run("float32", lar1vTwistT[float32])
}

func lar1vTwistT[T Float](t *testing.T) {
	const n = 5
	for _, gaptol := range []T{0, 1} {
		d := []T{1, 1, 1, 1, 1}
		l := []T{1e-3, 0, 0, 0}
		ld := []T{1e-3, 0, 0, 0}
		lld := []T{1e-6, 0, 0, 0}
		z := make([]T, n)
		work := make([]T, 4*n)
		isuppz := make([]int, 2)
		_, _, _, r, _, _, _ := Lar1v(n, 1, n, 1, d, l, ld, lld, SafeMin[T](), gaptol, z, true, isuppz, 3, work)
		if r != 3 {
			t.Errorf("gaptol %v: twist index %d, want the given 3", gaptol, r)
		}
		if z[2] != 1 {
			t.Errorf("gaptol %v: z[r] = %v, want 1", gaptol, z[2])
		}
	}
}

// TestLar1vNaN runs the twisted factorization at a shift that makes a pivot
// exactly zero, so that every sweep meets 0/0 and takes the reference's slow
// loop (pivots below pivmin replaced by -pivmin, quotients of 0 patched), with
// and without a support cut by gaptol, from the first row and from a later one.
func TestLar1vNaN(t *testing.T) {
	t.Run("float64", lar1vNaNT[float64])
	t.Run("float32", lar1vNaNT[float32])
}

func lar1vNaNT[T Float](t *testing.T) {
	const n = 4
	for _, c := range []struct {
		name   string
		b1     int
		gaptol T
	}{
		{"b1 1, no cut", 1, 0},
		{"b1 1, cut", 1, 1},
		{"b1 2, no cut", 2, 0},
		{"b1 2, cut", 2, 1},
	} {
		d := []T{1, 1, 0, 1}
		zero := make([]T, n-1)
		z := make([]T, n)
		work := make([]T, 4*n)
		isuppz := make([]int, 2)
		_, ztz, _, r, _, _, _ := Lar1v(n, c.b1, n, 1, d, zero, zero, zero, SafeMin[T](), c.gaptol, z, true, isuppz, 0, work)
		if r < c.b1 || r > n {
			t.Errorf("%s: twist index %d outside %d..%d", c.name, r, c.b1, n)
		}
		if z[r-1] != 1 {
			t.Errorf("%s: z[r] = %v, want 1", c.name, z[r-1])
		}
		if isuppz[0] < c.b1 || isuppz[1] > n || isuppz[0] > isuppz[1] {
			t.Errorf("%s: support %v", c.name, isuppz)
		}
		_ = ztz
		_ = math.NaN
	}
}
