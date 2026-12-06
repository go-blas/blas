package ref

import (
	"fmt"
	"testing"
)

// TestLarrGuards calls the MRRR building blocks directly on the degenerate
// inputs their refusal guards are there for (order 0, order 1, an argument the
// reference rejects), and asserts the values returned and that nothing else is
// written. Deleting a guard must change one of these answers, not crash by luck.
func TestLarrGuards(t *testing.T) {
	t.Run("float64", larrGuardsT[float64])
	t.Run("float32", larrGuardsT[float32])
}

// sqrtEdge returns a value d with sqrt(d) == r exactly (or d = r*r when no
// neighbour does), the boundary of a "sqrt(|d|) < r" refusal.
func sqrtEdge[T Float](r T) T {
	d := T(r * r)
	for k := 0; k < 8; k++ {
		for _, c := range []T{d * T(1+T(k)*epsPrec[T]()), d * T(1-T(k)*epsPrec[T]())} {
			if sqrt(abs(c)) == r {
				return c
			}
		}
	}
	return d
}

func larrGuardsT[T Float](t *testing.T) {
	const sent = 7777
	pivmin := SafeMin[T]()

	// Larra, order 0: isplit is not touched, nsplit is 1.
	noPanic(t, "Larra n=0", func() {
		isplit := []int{-sent}
		if ns := Larra[T](0, nil, nil, nil, 0, 1, isplit); ns != 1 || isplit[0] != -sent {
			t.Errorf("Larra n=0: nsplit %d isplit %v", ns, isplit)
		}
	})

	// Larrc, order 0: no eigenvalue counted although d would count one.
	noPanic(t, "Larrc n=0", func() {
		d := []T{1}
		for _, matT := range []bool{true, false} {
			if a, b, c := Larrc(matT, 0, 2, 3, d, []T{0}, pivmin); a != 0 || b != 0 || c != 0 {
				t.Errorf("Larrc matT=%v n=0: %d %d %d", matT, a, b, c)
			}
		}
	})

	// Larrk, order 0.
	noPanic(t, "Larrk n=0", func() {
		if w, we, info := Larrk(0, 1, T(-1), T(1), []T{0}, []T{0}, pivmin, T(1e-3)); w != 0 || we != 0 || info != 0 {
			t.Errorf("Larrk n=0: %v %v %d", w, we, info)
		}
	})

	// Larrr: order 0 answers 0 even for a tiny d[0]; a diagonal below the
	// threshold sqrt(safmin/eps) answers 1 at either end of the loop; an
	// off-diagonal pair at the condition limit answers 1.
	eps := epsPrec[T]()
	rmin := sqrt(T(SafeMin[T]() / eps))
	edge := sqrtEdge(rmin)
	if sqrt(abs(edge)) != rmin {
		t.Fatalf("no d with sqrt(d) == rmin found")
	}
	for _, c := range []struct {
		name string
		n    int
		d, e []T
		want int
	}{
		{"n=0", 0, []T{0}, nil, 0},
		{"d0 tiny", 2, []T{0, 1}, []T{0}, 1},
		{"d1 tiny", 2, []T{1, 0}, []T{0}, 1},
		{"d0 at the edge", 2, []T{edge, 1}, []T{0}, 0},
		{"d1 at the edge", 2, []T{1, edge}, []T{0}, 0},
		{"offdiag 0.998", 2, []T{1, 1}, []T{0.998}, 0},
		{"offdiag 0.999", 2, []T{1, 1}, []T{0.999}, 1},
		{"offdiag 2", 2, []T{1, 1}, []T{2}, 1},
		{"offdiag sums to 1", 3, []T{1, 1, 1}, []T{0.5, 0.5}, 1},
		{"offdiag sums to 0.9", 3, []T{1, 1, 1}, []T{0.45, 0.45}, 0},
	} {
		noPanic(t, "Larrr "+c.name, func() {
			if got := Larrr(c.n, c.d, c.e); got != c.want {
				t.Errorf("Larrr %s: %d, want %d", c.name, got, c.want)
			}
		})
	}

	// Larrb, Larrf, Larrj, Larrv: order 0 returns before reading anything.
	noPanic(t, "Larrb n=0", func() {
		if info := Larrb(0, nil, nil, 1, 1, 0, 0, 0, nil, nil, nil, nil, nil, pivmin, 1, 1); info != 0 {
			t.Errorf("Larrb n=0: %d", info)
		}
	})
	noPanic(t, "Larrf n=0", func() {
		if s, info := Larrf(0, nil, nil, nil, 1, 1, nil, nil, nil, 1, 0, 0, pivmin, nil, nil, nil); s != 0 || info != 0 {
			t.Errorf("Larrf n=0: %v %d", s, info)
		}
	})
	noPanic(t, "Larrj n=0", func() {
		if info := Larrj(0, nil, nil, 1, 1, 0, 0, nil, nil, nil, nil, pivmin, 1); info != 0 {
			t.Errorf("Larrj n=0: %d", info)
		}
	})
	for _, c := range []struct{ n, m int }{{0, 1}, {1, 0}} {
		noPanic(t, "Larrv n or m = 0", func() {
			z := []T{T(sent)}
			info := Larrv(c.n, 0, 1, []T{1}, []T{0}, pivmin, []int{1}, c.m, 1, 1, 0, 0, 0, []T{1}, []T{0}, []T{0}, []int{1}, []int{1}, []T{0, 0}, z, 1, []int{0, 0}, []T{0, 0, 0, 0, 0, 0, 0, 0}, []int{0, 0, 0, 0, 0, 0, 0, 0})
			if info != 0 || z[0] != T(sent) {
				t.Errorf("Larrv n=%d m=%d: info %d z %v", c.n, c.m, info, z)
			}
		})
	}

	// Order 1 selections: all, value interval (vl, vu], index range.
	type sel struct {
		name   string
		rng    byte
		vl, vu T
		il, iu int
		in     bool
	}
	sels := []sel{
		{"A", 'A', 0, 0, 0, 0, true},
		{"V inside", 'V', 3, 4, 0, 0, true},
		{"V vu = d", 'V', 3, 3.5, 0, 0, true},
		{"V vl = d", 'V', 3.5, 4, 0, 0, false},
		{"V below", 'V', 0, 3.4, 0, 0, false},
		{"V above", 'V', 3.6, 4, 0, 0, false},
		{"I 1..1", 'I', 0, 0, 1, 1, true},
	}
	for _, s := range sels {
		irange := map[byte]int{'A': 1, 'V': 2, 'I': 3}[s.rng]
		// Larrd (its own numbering: 1 all, 2 values, 3 indices).
		noPanic(t, "Larrd n=1 "+s.name, func() {
			w, we, ib, ix := []T{T(sent)}, []T{T(sent)}, []int{sent}, []int{sent}
			m, _, _, info := Larrd(irange, true, 1, s.vl, s.vu, s.il, s.iu, []T{3.5, 3.5}, 1e-3, []T{3.5}, []T{0}, []T{0}, pivmin, 1, []int{1}, w, we, ib, ix, make([]T, 4), make([]int, 3))
			if info != 0 || (m == 1) != s.in {
				t.Errorf("Larrd n=1 %s: m %d info %d", s.name, m, info)
			}
			if s.in && (w[0] != 3.5 || we[0] != 0 || ib[0] != 1 || ix[0] != 1) {
				t.Errorf("Larrd n=1 %s: w %v werr %v iblock %v indexw %v", s.name, w, we, ib, ix)
			}
			if !s.in && (w[0] != T(sent) || ib[0] != sent) {
				t.Errorf("Larrd n=1 %s: wrote w %v iblock %v", s.name, w, ib)
			}
		})
		// Larre (rng letter), the same.
		noPanic(t, "Larre n=1 "+s.name, func() {
			w, we, wg := []T{T(sent)}, []T{T(sent)}, []T{T(sent)}
			ib, ix := []int{sent}, []int{sent}
			gers := []T{T(sent), T(sent)}
			e := []T{T(sent)}
			ns, m, _, vl, vu, info := Larre(s.rng, 1, s.vl, s.vu, s.il, s.iu, []T{3.5}, e, []T{0}, 1e-3, 1e-3, 1e-3, []int{sent}, w, we, wg, ib, ix, gers, make([]T, 8), make([]int, 8))
			if info != 0 || ns != 0 || (m == 1) != s.in || e[0] != 0 || vl != s.vl || vu != s.vu {
				t.Errorf("Larre n=1 %s: nsplit %d m %d info %d e %v vl %v vu %v", s.name, ns, m, info, e, vl, vu)
			}
			if s.in && (w[0] != 3.5 || we[0] != 0 || wg[0] != 0 || ib[0] != 1 || ix[0] != 1 || gers[0] != 3.5 || gers[1] != 3.5) {
				t.Errorf("Larre n=1 %s: w %v werr %v wgap %v iblock %v indexw %v gers %v", s.name, w, we, wg, ib, ix, gers)
			}
			if !s.in && (w[0] != T(sent) || ib[0] != sent || gers[0] != T(sent)) {
				t.Errorf("Larre n=1 %s: wrote w %v iblock %v gers %v", s.name, w, ib, gers)
			}
		})
		// Stemr, with and without vectors.
		for _, wantz := range []bool{true, false} {
			noPanic(t, "Stemr n=1 "+s.name, func() {
				w, z, isuppz := []T{T(sent)}, []T{T(sent)}, []int{-sent, -sent}
				m, info := Stemr(wantz, s.rng, 1, []T{3.5}, []T{0}, s.vl, s.vu, s.il, s.iu, w, z, 1, isuppz, false)
				if info != 0 || (m == 1) != s.in {
					t.Errorf("Stemr n=1 %s wantz=%v: m %d info %d", s.name, wantz, m, info)
				}
				if s.in && w[0] != 3.5 || !s.in && w[0] != T(sent) {
					t.Errorf("Stemr n=1 %s wantz=%v: w %v", s.name, wantz, w)
				}
				if wantz && (z[0] != 1 || isuppz[0] != 1 || isuppz[1] != 1) || !wantz && (z[0] != T(sent) || isuppz[0] != -sent) {
					t.Errorf("Stemr n=1 %s wantz=%v: z %v isuppz %v", s.name, wantz, z, isuppz)
				}
			})
		}
	}

	// Order 1 with an eigenvalue of the size of pivmin (or zero): the answer is the
	// interval test d > vl && d <= vu exactly, with no tolerance, as the reference's
	// order-1 branch has it.
	for _, d := range []T{pivmin / 2, -pivmin / 2, pivmin, -pivmin, 0, 2 * pivmin} {
		for _, win := range [][2]T{{-1, 0}, {0, 1}, {-1, 1}, {d, 1}, {-1, d}, {d - pivmin/4, d + pivmin/4}, {d + pivmin/4, 1}, {-1, d - pivmin/4}} {
			in := d > win[0] && d <= win[1]
			name := fmt.Sprintf("d %g window %g", d, win)
			noPanic(t, "Larrd tiny "+name, func() {
				w, we, ib, ix := []T{T(sent)}, []T{T(sent)}, []int{sent}, []int{sent}
				m, _, _, info := Larrd(2, true, 1, win[0], win[1], 0, 0, []T{d, d}, 1e-3, []T{d}, []T{0}, []T{0}, pivmin, 1, []int{1}, w, we, ib, ix, make([]T, 4), make([]int, 3))
				if info != 0 || (m == 1) != in || in && w[0] != d || !in && w[0] != T(sent) {
					t.Errorf("Larrd tiny %s: m %d info %d w %v", name, m, info, w)
				}
			})
			noPanic(t, "Larre tiny "+name, func() {
				w, we, wg := []T{T(sent)}, []T{T(sent)}, []T{T(sent)}
				ib, ix := []int{sent}, []int{sent}
				_, m, _, _, _, info := Larre('V', 1, win[0], win[1], 0, 0, []T{d}, []T{T(sent)}, []T{0}, 1e-3, 1e-3, 1e-3, []int{sent}, w, we, wg, ib, ix, []T{T(sent), T(sent)}, make([]T, 8), make([]int, 8))
				if info != 0 || (m == 1) != in || in && w[0] != d || !in && w[0] != T(sent) {
					t.Errorf("Larre tiny %s: m %d info %d w %v", name, m, info, w)
				}
			})
			for _, wantz := range []bool{true, false} {
				noPanic(t, "Stemr tiny "+name, func() {
					w, z, isuppz := []T{T(sent)}, []T{T(sent)}, []int{-sent, -sent}
					m, info := Stemr(wantz, 'V', 1, []T{d}, []T{0}, win[0], win[1], 0, 0, w, z, 1, isuppz, false)
					if info != 0 || (m == 1) != in || in && w[0] != d || !in && w[0] != T(sent) {
						t.Errorf("Stemr tiny %s wantz=%v: m %d info %d w %v", name, wantz, m, info, w)
					}
				})
			}
		}
	}

	// Larrd: order 0 answers (0, 0, 0, 0) even for an invalid irange.
	noPanic(t, "Larrd n=0", func() {
		if m, wl, wu, info := Larrd(0, true, 0, 0, 0, 0, 0, nil, 0, nil, nil, nil, pivmin, 0, nil, nil, nil, nil, nil, nil, nil); m != 0 || wl != 0 || wu != 0 || info != 0 {
			t.Errorf("Larrd n=0: %d %v %v %d", m, wl, wu, info)
		}
	})

	// Larre: order 0 hands vl, vu back; an empty value interval is refused by
	// Larrd and Larre answers -1.
	noPanic(t, "Larre n=0", func() {
		ns, m, pm, vl, vu, info := Larre[T]('V', 0, 3, 4, 0, 0, nil, nil, nil, 0, 0, 0, nil, nil, nil, nil, nil, nil, nil, nil, nil)
		if ns != 0 || m != 0 || pm != 0 || vl != 3 || vu != 4 || info != 0 {
			t.Errorf("Larre n=0: %d %d %v %v %v %d", ns, m, pm, vl, vu, info)
		}
	})
	noPanic(t, "Larre empty interval", func() {
		d, e := []T{1, 2}, []T{0.5, 0}
		_, m, _, _, _, info := Larre('V', 2, 1, 1, 0, 0, d, e, make([]T, 2), 1e-3, 1e-3, 1e-3, make([]int, 2), make([]T, 2), make([]T, 2), make([]T, 2), make([]int, 2), make([]int, 2), make([]T, 4), make([]T, 12), make([]int, 12))
		if info != -1 || m != 0 {
			t.Errorf("Larre vl=vu: m %d info %d", m, info)
		}
	})

	// Stemr: order 0 is empty; an empty value interval is Larre's -1, 11.
	noPanic(t, "Stemr n=0", func() {
		if m, info := Stemr[T](true, 'A', 0, nil, nil, 0, 0, 0, 0, nil, nil, 1, nil, false); m != 0 || info != 0 {
			t.Errorf("Stemr n=0: %d %d", m, info)
		}
	})
	noPanic(t, "Stemr empty interval", func() {
		n := 3
		d, e := []T{1, 2, 3}, []T{0.5, 0.5, 0}
		m, info := Stemr(true, 'V', n, d, e, 1, 1, 0, 0, make([]T, n), make([]T, n*n), n, make([]int, 2*n), false)
		if info != 11 || m != 0 {
			t.Errorf("Stemr vl=vu: m %d info %d", m, info)
		}
	})
}
