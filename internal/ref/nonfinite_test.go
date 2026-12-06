package ref

import (
	"math"
	"testing"
	"time"
)

// TestStemrNonFinite feeds Stemr a tridiagonal matrix holding a NaN or an
// infinity. dlarrb.f widens its bracketing interval in two unbounded loops, so
// the reference spins forever on a NaN; here the call must come back (with the
// answers pinned below, the same in both precisions) within the watchdog.
func TestStemrNonFinite(t *testing.T) {
	t.Run("float64", stemrNonFiniteT[float64])
	t.Run("float32", stemrNonFiniteT[float32])
}

func stemrNonFiniteT[T Float](t *testing.T) {
	nan := T(math.NaN())
	inf := T(math.Inf(1))
	mats := map[string]struct{ d, e []T }{
		"nan_mid":   {[]T{1, nan, 2, 3}, []T{0.5, 0.5, 0.5, 0}},
		"nan_e":     {[]T{1, 2, 3, 4}, []T{0.5, nan, 0.5, 0}},
		"inf_d":     {[]T{1, inf, 3, 4}, []T{0.5, 0.5, 0.5, 0}},
		"inf_e":     {[]T{1, 2, 3, 4}, []T{0.5, inf, 0.5, 0}},
		"nan_first": {[]T{nan, 2, 3, 4}, []T{0.5, 0.5, 0.5, 0}},
	}
	for _, c := range []struct {
		name  string
		rng   byte
		wantz bool
		m     int
		info  int
	}{
		{"nan_mid", 'A', true, 4, 22},
		{"nan_mid", 'A', false, 4, 0},
		{"nan_mid", 'V', true, 1, 0},
		{"nan_mid", 'I', true, 0, 11},
		{"nan_e", 'A', true, 4, 21},
		{"nan_e", 'A', false, 4, 0},
		{"nan_e", 'V', true, 2, 0},
		{"nan_e", 'I', true, 2, 0},
		{"inf_d", 'A', true, 4, 0},
		{"inf_d", 'V', true, 0, 11},
		{"inf_d", 'I', true, 0, 11},
		{"inf_e", 'A', true, 4, 0},
		{"inf_e", 'V', true, 0, 11},
		{"inf_e", 'I', true, 2, 0},
		{"nan_first", 'A', true, 4, 22},
		{"nan_first", 'A', false, 4, 0},
		{"nan_first", 'V', true, 0, 0},
		{"nan_first", 'I', true, 0, 11},
	} {
		mat := mats[c.name]
		n := len(mat.d)
		d := append([]T(nil), mat.d...)
		e := append([]T(nil), mat.e...)
		w := make([]T, n)
		z := make([]T, n*n)
		isuppz := make([]int, 2*n)
		type res struct{ m, info int }
		done := make(chan res, 1)
		go func() {
			m, info := Stemr(c.wantz, c.rng, n, d, e, -10, 10, 1, 2, w, z, n, isuppz, false)
			done <- res{m, info}
		}()
		select {
		case r := <-done:
			if r.m != c.m || r.info != c.info {
				t.Errorf("%s %c wantz=%v: m %d info %d, want %d %d", c.name, c.rng, c.wantz, r.m, r.info, c.m, c.info)
			}
		case <-time.After(60 * time.Second):
			t.Fatalf("%s %c wantz=%v: no answer within 60 s (a loop that does not end on non-finite input)", c.name, c.rng, c.wantz)
		}
	}
}

// TestLarrbWidenBound: a NaN in the representation makes the Sturm count
// useless; Larrb refuses with -1 once its widening loops have run widenMax
// steps, where dlarrb.f would loop forever. A finite one still answers 0.
func TestLarrbWidenBound(t *testing.T) {
	t.Run("float64", larrbWidenT[float64])
	t.Run("float32", larrbWidenT[float32])
}

func larrbWidenT[T Float](t *testing.T) {
	nan := T(math.NaN())
	for _, c := range []struct {
		name     string
		d, lld   []T
		ifirst   int
		wantInfo int
	}{
		{"finite", []T{1, 2}, []T{0.25, 0}, 1, 0},
		// The count of a NaN representation is 0: wanted eigenvalue 1 is bracketed
		// (nothing to widen), wanted eigenvalue 2 never is.
		{"nan lld ifirst 1", []T{1, 2}, []T{nan, 0}, 1, 0},
		{"nan lld ifirst 2", []T{1, 2}, []T{nan, 0}, 2, -1},
		{"nan d0 ifirst 1", []T{nan, 2}, []T{0.25, 0}, 1, 0},
		{"nan d0 ifirst 2", []T{nan, 2}, []T{0.25, 0}, 2, -1},
		{"nan d1 ifirst 1", []T{1, nan}, []T{0.25, 0}, 1, 0},
		{"nan d1 ifirst 2", []T{1, nan}, []T{0.25, 0}, 2, -1},
	} {
		done := make(chan int, 1)
		go func() {
			// One eigenvalue approximation w(i) = 1 with error 1e-3, gaps 1.
			w, wgap, werr := []T{1, 2}, []T{1, 1}, []T{1e-3, 1e-3}
			info := Larrb(2, c.d, c.lld, c.ifirst, c.ifirst, 1e-3, 1e-3, 0, w, wgap, werr, make([]T, 4), make([]int, 4), SafeMin[T](), 4, 2)
			done <- info
		}()
		select {
		case info := <-done:
			if info != c.wantInfo {
				t.Errorf("Larrb %s: info %d, want %d", c.name, info, c.wantInfo)
			}
		case <-time.After(60 * time.Second):
			t.Fatalf("Larrb %s: no answer within 60 s", c.name)
		}
	}
}
