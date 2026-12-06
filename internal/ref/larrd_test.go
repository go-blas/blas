package ref

import (
	"math"
	"slices"
	"testing"
)

// larrdCase is a split symmetric tridiagonal matrix with known eigenvalues.
type larrdCase[T Float] struct {
	name     string
	d, e, e2 []T
	gers     []T
	isplit   []int
	exact    []float64 // ascending
	pivmin   T
}

func larrdBuild[T Float](name string, d, e []float64, exact []float64) larrdCase[T] {
	n := len(d)
	c := larrdCase[T]{name: name, d: make([]T, n), e: make([]T, n), e2: make([]T, n), gers: make([]T, 2*n), exact: slices.Clone(exact)}
	slices.Sort(c.exact)
	emax := 1.0
	for i := range d {
		c.d[i] = T(d[i])
		if i < len(e) {
			c.e[i] = T(e[i])
			c.e2[i] = T(e[i] * e[i])
			emax = math.Max(emax, e[i]*e[i])
		}
	}
	for i := 0; i < n; i++ {
		r := abs(c.e[i])
		if i > 0 {
			r += abs(c.e[i-1])
		}
		c.gers[2*i] = c.d[i] - r
		c.gers[2*i+1] = c.d[i] + r
		if i == n-1 || c.e[i] == 0 {
			c.isplit = append(c.isplit, i+1)
		}
	}
	c.pivmin = T(float64(SafeMin[T]()) * emax)
	return c
}

func larrdCases[T Float]() []larrdCase[T] {
	var toepD, toepE, toepX []float64
	const nt = 10
	for k := 1; k <= nt; k++ {
		toepD = append(toepD, 2)
		toepE = append(toepE, -1)
		toepX = append(toepX, 2-2*math.Cos(float64(k)*math.Pi/(nt+1)))
	}
	toepE[nt-1] = 0
	blk := func(a, b, c float64) []float64 {
		m, r := (a+c)/2, math.Hypot((a-c)/2, b)
		return []float64{m - r, m + r}
	}
	var bx []float64
	bx = append(bx, 3)
	bx = append(bx, blk(1, .5, 4)...)
	bx = append(bx, blk(2, .7, 5)...)
	bx = append(bx, 0)
	bx = append(bx, blk(-1, .3, 3.5)...)
	return []larrdCase[T]{
		larrdBuild[T]("toeplitz", toepD, toepE, toepX),
		larrdBuild[T]("blocks", []float64{3, 1, 4, 2, 5, 0, -1, 3.5}, []float64{0, .5, 0, .7, 0, 0, .3, 0}, bx),
	}
}

func TestLarrdRanges(t *testing.T) {
	t.Run("float64", larrdRangesT[float64])
	t.Run("float32", larrdRangesT[float32])
}

func larrdRangesT[T Float](t *testing.T) {
	eps := float64(epsPrec[T]())
	for _, c := range larrdCases[T]() {
		n := len(c.d)
		tol := 100 * float64(n) * eps * 6
		run := func(irange int, byBlock bool, vl, vu T, il, iu int, reltol T) (int, []T, []T, int) {
			w := make([]T, n)
			werr := make([]T, n)
			iblock := make([]int, n)
			indexw := make([]int, n)
			work := make([]T, 5*n+8)
			iwork := make([]int, 3*n+8)
			m, _, _, info := Larrd(irange, byBlock, n, vl, vu, il, iu, c.gers, reltol, c.d, c.e, c.e2, c.pivmin, len(c.isplit), c.isplit, w, werr, iblock, indexw, work, iwork)
			return m, w[:max(m, 0)], werr[:max(m, 0)], info
		}
		check := func(what string, byBlock bool, m int, w, werr []T, info int, lo, hi int, tight bool) {
			if !tight {
				return
			}
			if info != 0 || m != hi-lo {
				t.Errorf("%s %s: m %d info %d, want m %d info 0", c.name, what, m, info, hi-lo)
				return
			}
			got := make([]float64, m)
			for i := range got {
				got[i] = float64(w[i])
			}
			if byBlock {
				slices.Sort(got)
			}
			for i := range got {
				if math.Abs(got[i]-c.exact[lo+i]) > tol {
					t.Errorf("%s %s: w[%d] = %v, want %v", c.name, what, i, got[i], c.exact[lo+i])
				}
			}
		}
		rt := T(4 * eps)
		for _, byBlock := range []bool{false, true} {
			m, w, we, info := run(1, byBlock, 0, 0, 0, 0, rt)
			check("all", byBlock, m, w, we, info, 0, n, true)
			// Value ranges between midpoints of consecutive eigenvalues.
			cuts := []float64{-100}
			for i := 0; i+1 < n; i++ {
				cuts = append(cuts, (c.exact[i]+c.exact[i+1])/2)
			}
			cuts = append(cuts, 100)
			for a := 0; a < len(cuts); a++ {
				for b := a + 1; b < len(cuts); b++ {
					m, w, we, info := run(2, byBlock, T(cuts[a]), T(cuts[b]), 0, 0, rt)
					check("value", byBlock, m, w, we, info, a, b, true)
				}
			}
			// Index ranges, tight then loose tolerances.
			for _, rtol := range []T{rt, 1e-3, 0.1, 0.5, 0.9} {
				for il := 1; il <= n; il++ {
					for iu := il; iu <= n; iu++ {
						m, w, we, info := run(3, byBlock, 0, 0, il, iu, rtol)
						check("index", byBlock, m, w, we, info, il-1, iu, rtol == rt)
						if info == 0 && m != iu-il+1 {
							t.Errorf("%s index %d..%d rtol %v: m %d with info 0", c.name, il, iu, rtol, m)
						}
					}
				}
			}
		}
	}
}

func TestLarrdArgErrors(t *testing.T) {
	c := larrdCases[float64]()[1]
	n := len(c.d)
	for _, a := range []struct {
		name         string
		irange       int
		vl, vu       float64
		il, iu, want int
	}{
		{"irange 0", 0, 0, 0, 0, 0, -1},
		{"irange 4", 4, 0, 0, 0, 0, -1},
		{"vl >= vu", 2, 1, 1, 0, 0, -5},
		{"il 0", 3, 0, 0, 0, 3, -6},
		{"il > n", 3, 0, 0, n + 1, n + 1, -6},
		{"iu < il", 3, 0, 0, 3, 2, -7},
		{"iu > n", 3, 0, 0, 3, n + 1, -7},
	} {
		w := make([]float64, n)
		werr := make([]float64, n)
		_, _, _, info := Larrd(a.irange, false, n, a.vl, a.vu, a.il, a.iu, c.gers, 1e-12, c.d, c.e, c.e2, c.pivmin, len(c.isplit), c.isplit, w, werr, make([]int, n), make([]int, n), make([]float64, 5*n+8), make([]int, 3*n+8))
		if info != a.want {
			t.Errorf("%s: info %d, want %d", a.name, info, a.want)
		}
	}
}

// TestLarrdBisectionFailure takes the refusal of the two Laebz calls.
func TestLarrdBisectionFailure(t *testing.T) {
	for _, site := range []string{"larrd:indrng", "larrd:eigenvalues"} {
		c := larrdCases[float64]()[1]
		n := len(c.d)
		setFailHook(t, func(s string) bool { return s == site })
		irange, il, iu := 3, 2, 5
		w := make([]float64, n)
		werr := make([]float64, n)
		_, _, _, info := Larrd(irange, false, n, 0, 0, il, iu, c.gers, 1e-12, c.d, c.e, c.e2, c.pivmin, len(c.isplit), c.isplit, w, werr, make([]int, n), make([]int, n), make([]float64, 5*n+8), make([]int, 3*n+8))
		if info != 1 {
			t.Errorf("%s: info %d, want 1", site, info)
		}
	}
}

// TestLarrdBadArithmetic forces the reference's "bad arithmetic" paths: the
// extras of an index range not all discarded (the smallest and largest are
// killed, and fewer eigenvalues than asked come back), and a count that puts
// more eigenvalues below wl than asked.
func TestLarrdBadArithmetic(t *testing.T) {
	for _, c := range []struct {
		site     string
		wantInfo int
	}{
		{"larrd:undiscarded", 2},
		{"larrd:overcount", 2},
	} {
		d := larrdCases[float64]()[1]
		n := len(d.d)
		setFailHook(t, func(s string) bool { return s == c.site })
		w := make([]float64, n)
		werr := make([]float64, n)
		m, _, _, info := Larrd(3, false, n, 0, 0, 2, 5, d.gers, 1e-12, d.d, d.e, d.e2, d.pivmin, len(d.isplit), d.isplit, w, werr, make([]int, n), make([]int, n), make([]float64, 5*n+8), make([]int, 3*n+8))
		if info != c.wantInfo || (c.site == "larrd:undiscarded" && m != 2) {
			t.Errorf("%s: m %d info %d, want info %d", c.site, m, info, c.wantInfo)
		}
	}
}
