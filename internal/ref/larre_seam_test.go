package ref

import "testing"

// TestLarreRepresentation drives the loop that looks for a definite
// representation: with a pivot of the wrong sign forced at every try it must run
// out of tries and refuse (info 12), whichever sign the matrix is definite with,
// after the last-but-one try has moved the shift to the matrix boundary; and a
// failing dqds is refused (info 15).
func TestLarreRepresentation(t *testing.T) {
	t.Run("float64", larreRepT[float64])
	t.Run("float32", larreRepT[float32])
}

func larreRepT[T Float](t *testing.T) {
	const n = 8
	// Variant 0 is the Toeplitz matrix 2, -1; variant 1 has its spectrum
	// crowded to one end, which makes the other shift direction the cheaper one.
	build := func(sign T, variant int) (d, e []T) {
		d = make([]T, n)
		e = make([]T, n)
		for i := range d {
			d[i] = 2 * sign
			e[i] = -1
			if variant == 1 {
				d[i] = sign * T(1+i*i*i)
				e[i] = 0.1
			}
		}
		e[n-1] = 0
		return
	}
	run := func(sign T, variant int) int {
		d, e := build(sign, variant)
		w := make([]T, n)
		z := make([]T, n*n)
		_, info := Stemr(true, 'A', n, d, e, 0, 0, 0, 0, w, z, n, make([]int, 2*n), false)
		return info
	}
	for _, sign := range []T{1, -1} {
		for variant := 0; variant < 2; variant++ {
			setFailHook(t, func(site string) bool { return site == "larre:wrong-sign" })
			if info := run(sign, variant); info != 12 {
				t.Errorf("sign %v variant %d: info %d, want 12", sign, variant, info)
			}
		}
	}
	seen := false
	setFailHook(t, func(site string) bool {
		if site != "larre:dqds" {
			return false
		}
		first := !seen
		seen = true
		return first
	})
	if info := run(1, 0); info != 15 {
		t.Errorf("dqds: info %d, want 15", info)
	}
}
