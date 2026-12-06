package ref

import "testing"

// setFailHook installs failHook for the test and restores it when the test
// ends, however it ends (see failHook for the no-parallel rule).
func setFailHook(t *testing.T, f func(site string) bool) {
	old := failHook
	failHook = f
	t.Cleanup(func() { failHook = old })
}

// TestStemrLarrjRefusal: the widening of Larrj failing (forced) makes Stemr
// return info 30, which Syevr answers with the Stebz + Stein fallback; unforced,
// the same call (tryrac, so that Larrj runs) succeeds.
func TestStemrLarrjRefusal(t *testing.T) {
	t.Run("float64", stemrLarrjT[float64])
	t.Run("float32", stemrLarrjT[float32])
}

func stemrLarrjT[T Float](t *testing.T) {
	const n = 8
	run := func(force bool) (info int, seen bool) {
		setFailHook(t, func(site string) bool {
			if site == "larrj:forced" {
				seen = true
				return force
			}
			return false
		})
		d := make([]T, n)
		e := make([]T, n)
		for i := range d {
			d[i] = T(i + 1)
			e[i] = 0.5
		}
		e[n-1] = 0
		w := make([]T, n)
		z := make([]T, n*n)
		_, info = Stemr(true, 'A', n, d, e, 0, 0, 1, n, w, z, n, make([]int, 2*n), true)
		return
	}
	if info, seen := run(false); !seen || info != 0 {
		t.Errorf("unforced: info %d (Larrj widened %v), want 0 and true", info, seen)
	}
	if info, _ := run(true); info != 30 {
		t.Errorf("forced: info %d, want 30", info)
	}
}

// TestStemrForcedRefusals forces each refusal guard of the MRRR core in turn and
// asserts the code Stemr then returns; without the force the same call
// succeeds, so each guard is the only cause of the refusal.
func TestStemrForcedRefusals(t *testing.T) {
	t.Run("float64", stemrForcedT[float64])
	t.Run("float32", stemrForcedT[float32])
}

func stemrForcedT[T Float](t *testing.T) {
	const n = 8
	for _, c := range []struct {
		site  string
		also  string // a second site forced on, to reach site
		rng   byte
		wantz bool
		info  int
	}{
		{"larrd:indrng", "", 'I', true, 11},
		{"larrd:eigenvalues", "", 'V', true, 11},
		{"larre:larrk-left", "", 'A', true, 11},
		{"larre:larrk-right", "", 'A', true, 11},
		{"larre:no-representation", "", 'A', true, 12},
		{"larrb:forced", "", 'I', true, 14},
		{"larre:negative-dqds", "", 'A', true, 16},
		{"larrv:depth", "", 'A', true, 22},
		{"larrb:forced", "larrv:bisect-first", 'A', true, 23},
	} {
		run := func(force bool) (info int, seen bool) {
			setFailHook(t, func(site string) bool {
				if site == c.site {
					// One shot: a refusal removed from the code must end in a wrong
					// answer, never in a loop that the forcing keeps feeding.
					first := !seen
					seen = true
					return force && first
				}
				return site == c.also
			})
			d := make([]T, n)
			e := make([]T, n)
			for i := range d {
				d[i] = 2
				e[i] = -1
			}
			e[n-1] = 0
			w := make([]T, n)
			z := make([]T, n*n)
			isuppz := make([]int, 2*n)
			_, info = Stemr(c.wantz, c.rng, n, d, e, -10, 10, 3, 5, w, z, n, isuppz, false)
			return
		}
		if info, seen := run(false); !seen || info != 0 {
			t.Errorf("%s: unforced info %d (guard consulted %v), want 0 and true", c.site, info, seen)
		}
		if info, _ := run(true); info != c.info {
			t.Errorf("%s: forced info %d, want %d", c.site, info, c.info)
		}
	}
}
