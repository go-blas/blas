package check

import "testing"

// TestSyevrLensErrors pins every slice-length refusal of SyevrLens at the
// exact boundary: one element short is refused with the parameter's number, the
// exact length is accepted. (A guard whose only witness is an out-of-range
// panic downstream is not covered. The name ends in "Errors": the fast phase of
// cmd/guardmut selects the argument-check tests by that suffix.)
func TestSyevrLensErrors(t *testing.T) {
	const n, lda, ldz = 4, 5, 6
	needA := lda*(n-1) + n
	needZ := func(cols int) int { return ldz*(cols-1) + n }
	for _, c := range []struct {
		name                        string
		wantz                       bool
		rng                         byte
		il, iu                      int
		lenA, lenW, lenZ, lenIsuppz int
		want                        int
	}{
		{"ok all", true, 'A', 1, n, needA, n, needZ(n), 2 * n, 0},
		{"A short", true, 'A', 1, n, needA - 1, n, needZ(n), 2 * n, 5},
		{"W short", true, 'A', 1, n, needA, n - 1, needZ(n), 2 * n, 13},
		{"no vectors ignores z", false, 'A', 1, n, needA, n, 0, 0, 0},
		{"Z short all", true, 'A', 1, n, needA, n, needZ(n) - 1, 2 * n, 14},
		{"isuppz short all", true, 'A', 1, n, needA, n, needZ(n), 2*n - 1, 16},
		{"ok index", true, 'I', 2, 3, needA, n, needZ(2), 4, 0},
		{"Z short index", true, 'I', 2, 3, needA, n, needZ(2) - 1, 4, 14},
		{"isuppz short index", true, 'I', 2, 3, needA, n, needZ(2), 3, 16},
		{"Z of all columns not needed for index", true, 'I', 2, 3, needA, n, needZ(2), 4, 0},
	} {
		if got := SyevrLens(c.wantz, c.rng, n, lda, c.il, c.iu, ldz, c.lenA, c.lenW, c.lenZ, c.lenIsuppz); got != c.want {
			t.Errorf("%s: SyevrLens = %d, want %d", c.name, got, c.want)
		}
	}
}
