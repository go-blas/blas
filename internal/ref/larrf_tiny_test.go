package ref

import "testing"

// TestLarrfTinyPivots builds representations whose shifted pivot at the left end
// (then at the right end) is exactly zero, so the pivot is replaced by -pivmin
// and the end is rejected (the reference's NaN guard). When only one end is
// rejected Larrf must still end with a shift and a representation free of zero
// pivots; when both are, the retry budget runs out and info is 1.
func TestLarrfTinyPivots(t *testing.T) {
	t.Run("float64", larrfTinyT[float64])
	t.Run("float32", larrfTinyT[float32])
}

func larrfTinyT[T Float](t *testing.T) {
	eps := epsPrec[T]()
	ls := T(1) - T(T(1*4)*eps) // lsigma for w = {1, 1}, werr = 0
	rs := T(1) + T(T(1*4)*eps)
	for _, c := range []struct {
		name string
		d    []T
		info int
	}{
		{"both ends rejected, row 0 left and row 1 right", []T{ls, rs}, 1},
		{"both ends rejected, row 1 left and row 0 right", []T{rs, ls}, 1},
		{"left pivot 0 of row 0 only", []T{ls, 1}, 0},
		{"left pivot 0 of row 1 only", []T{1, ls}, 0},
	} {
		const n = 2
		dplus := make([]T, n)
		lplus := make([]T, n)
		work := make([]T, 2*n)
		sigma, info := Larrf(n, c.d, []T{0, 0}, []T{0, 0}, 1, 2, []T{1, 1}, []T{0, 0}, []T{0, 0}, 1, 1, 1, SafeMin[T](), dplus, lplus, work)
		if info != c.info {
			t.Errorf("%s: info %d, want %d", c.name, info, c.info)
		}
		if c.info != 0 {
			continue
		}
		if sigma == 0 {
			t.Errorf("%s: sigma 0", c.name)
		}
		for i, v := range dplus {
			if v == 0 {
				t.Errorf("%s: dplus[%d] = 0", c.name, i)
			}
		}
	}
}
