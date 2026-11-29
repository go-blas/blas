package ref

import (
	"fmt"
	"math"
	"math/big"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
)

// stebzK is the constant of the eigenvalue error of Stebz: for abstol = 0,
//
//	|w_i - lambda_i| <= stebzK * ulp * max(|gl|, |gu|)
//
// with lambda the exact eigenvalues of the (split) matrix and gl, gu the
// Gershgorin bounds, ulp = epsPrec. The worst ratio measured (TestStebz logs it)
// is in docs/design.md, decision 14; the constant is at least four times it.
const stebzK = 8

// stebzKDefault is a tighter pin than the stated bound, on the same quantity: the
// eigenvalues Stebz returns for abstol = 0 are measured well inside it (the worst
// ratio is logged by TestStebz), and a default tolerance several times looser
// than ulp*norm would leave stebzK untouched but not this.
const stebzKDefault = 2

// sturmCount is O-sturm: the number of eigenvalues of the tridiagonal matrix
// (d, e) below x, as the negative pivots of T - x I, in 256 bits.
func sturmCount[T Float](d, e []T, x *big.Float) int {
	tiny := bg().SetMantExp(bg().SetInt64(1), -300)
	cnt := 0
	q := bg()
	for i := range d {
		q2 := bg().Sub(oracle.B(d[i]), x)
		if i > 0 {
			ee := oracle.B(e[i-1])
			ee.Mul(ee, ee)
			q2.Sub(q2, ee.Quo(ee, q))
		}
		if q2.Sign() == 0 {
			q2 = bg().Neg(tiny)
		}
		if q2.Sign() < 0 {
			cnt++
		}
		q = q2
	}
	return cnt
}

// trueEigs is the exact eigenvalues, ascending, by 200 bisection steps in 256 bits
// of the Sturm count; it also returns the Gershgorin norm.
func trueEigs[T Float](d, e []T) (lam []*big.Float, norm float64) {
	n := len(d)
	r := bg()
	for i := 0; i < n; i++ {
		s := absBig(oracle.B(d[i]))
		if i > 0 {
			s.Add(s, absBig(oracle.B(e[i-1])))
		}
		if i < n-1 {
			s.Add(s, absBig(oracle.B(e[i])))
		}
		if s.Cmp(r) > 0 {
			r = s
		}
	}
	norm, _ = r.Float64()
	r = bg().Add(r, bg().SetFloat64(1e-300))
	for k := 1; k <= n; k++ {
		lo, hi := bg().Neg(r), bg().Set(r)
		for it := 0; it < 200; it++ {
			mid := bg().Quo(bg().Add(lo, hi), bg().SetInt64(2))
			if sturmCount(d, e, mid) < k {
				lo = mid
			} else {
				hi = mid
			}
		}
		lam = append(lam, bg().Quo(bg().Add(lo, hi), bg().SetInt64(2)))
	}
	return lam, norm
}

// blockwise is the exact eigenvalues of every unreduced block of (d, e), as
// Stebz splits it, all ascending, each with the scale max(|gl|, |gu|) of its own
// block's Gershgorin interval: the quantity the bound of Stebz is stated in.
func blockwise[T Float](t *testing.T, d, e []T) (lam []*big.Float, scale []float64) {
	t.Helper()
	n := len(d)
	w, ib, is := make([]T, n), make([]int, n), make([]int, n)
	_, ns, info := Stebz(1, true, n, 0, 0, 0, 0, 0, d, e, w, ib, is)
	if info != 0 {
		t.Fatalf("blockwise: stebz info %d", info)
	}
	type pair struct {
		l *big.Float
		s float64
	}
	var all []pair
	b0 := 0
	for k := 0; k < ns; k++ {
		b1 := is[k]
		bd, be := d[b0:b1], e[b0:max(b1-1, b0)]
		l, _ := trueEigs(bd, be)
		gl, gu := math.Inf(1), math.Inf(-1)
		for i := range bd {
			r := 0.0
			if i > 0 {
				r += math.Abs(float64(be[i-1]))
			}
			if i < len(bd)-1 {
				r += math.Abs(float64(be[i]))
			}
			gl, gu = min(gl, float64(bd[i])-r), max(gu, float64(bd[i])+r)
		}
		s := max(math.Abs(gl), math.Abs(gu), 1e-300)
		for _, x := range l {
			all = append(all, pair{x, s})
		}
		b0 = b1
	}
	slices.SortFunc(all, func(a, b pair) int { return a.l.Cmp(b.l) })
	for _, p := range all {
		lam, scale = append(lam, p.l), append(scale, p.s)
	}
	return lam, scale
}

func errOf[T Float](w T, l *big.Float) float64 {
	v, _ := bg().Abs(bg().Sub(oracle.B(w), l)).Float64()
	return v
}

// stebzMatrix is a test matrix of order n: the stedc families, plus "split" (some
// off-diagonals exactly 0), "tiny" (some of 1e-30, which Stebz splits at) and
// "wilk" (W_n+, whose eigenvalues pair up).
func stebzMatrix[T Float](kind string, n int, rng *rand.Rand) (d, e []T) {
	switch kind {
	case "split", "tiny":
		d, e = stedcMatrix[T]("random", n, rng)
		for i := range e {
			if rng.IntN(3) == 0 {
				e[i] = 0
				if kind == "tiny" {
					e[i] = 1e-30
				}
			}
		}
	case "wilk":
		d, e = make([]T, n), make([]T, max(n-1, 0))
		for i := range d {
			d[i] = T(math.Abs(float64(i) - float64(n-1)/2))
		}
		for i := range e {
			e[i] = 1
		}
	default:
		d, e = stedcMatrix[T](kind, n, rng)
	}
	if n <= 1 {
		e = nil
	}
	return d, e
}

func TestStebz(t *testing.T) {
	t.Run("float64", stebzRun[float64])
	t.Run("float32", stebzRun[float32])
}

func stebzRun[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	ulp := float64(epsPrec[T]())
	worst, count := 0.0, 0
	for _, kind := range []string{"random", "split", "tiny", "wilk", "glued", "clustered", "graded"} {
		for _, n := range []int{2, 3, 5, 8, 13, 21, 42} {
			if n < 21 && (kind == "glued") || kind == "wilk" && n > 21 {
				continue
			}
			d, e := stebzMatrix[T](kind, n, rng)
			n = len(d)
			_, norm := trueEigs(d, e)
			lam, scale := blockwise(t, d, e)
			check := func(what string, got []T, first int) {
				t.Helper()
				for i, w := range got {
					r := errOf(w, lam[first+i]) / (ulp * scale[first+i])
					if !(r <= stebzK) {
						t.Fatalf("%s %s n=%d: w[%d]=%v, eigenvalue %v, error/(ulp*block norm) = %.3g", kind, what, n, i, w, lam[first+i], r)
					}
					if !(r <= stebzKDefault) {
						t.Fatalf("%s %s n=%d: w[%d]=%v, error/(ulp*block norm) = %.3g, above the pinned %d", kind, what, n, i, w, r, stebzKDefault)
					}
					worst = max(worst, r)
				}
				count += len(got)
			}
			for _, byBlock := range []bool{false, true} {
				for _, abstol := range []T{0, T(1e-3 * norm)} {
					w, ib, is := make([]T, n), make([]int, n), make([]int, n)
					m, ns, info := Stebz(1, byBlock, n, 0, 0, 0, 0, abstol, d, e, w, ib, is)
					if info != 0 || m != n {
						t.Fatalf("%s n=%d: m %d info %d", kind, n, m, info)
					}
					stebzCheckBlocks(t, byBlock, n, ns, w[:m], ib[:m], is, e)
					got := append([]T(nil), w[:m]...)
					slices.Sort(got)
					if abstol == 0 {
						check("all", got, 0)
					} else {
						for i := range got { // a given abstol is the error bound
							if r := errOf(got[i], lam[i]); r > float64(abstol)+tolOf(ulp, norm) {
								t.Fatalf("%s n=%d abstol: error %v", kind, n, r)
							}
						}
					}
					// RANGE 'V' between two clean cuts.
					for rep := 0; rep < 3; rep++ {
						ci, cj := cleanCut(rng, lam, norm, ulp), cleanCut(rng, lam, norm, ulp)
						ci, cj = min(ci, cj), max(ci, cj)
						vl, vu := cutValue[T](lam, ci, norm), cutValue[T](lam, cj, norm)
						m, ns, info := Stebz(2, byBlock, n, vl, vu, 0, 0, 0, d, e, w, ib, is)
						if info != 0 || m != cj-ci {
							t.Fatalf("%s n=%d V (%v,%v]: m %d, want %d, info %d", kind, n, vl, vu, m, cj-ci, info)
						}
						stebzCheckBlocks(t, byBlock, n, ns, w[:m], ib[:m], is, e)
						got := append([]T(nil), w[:m]...)
						slices.Sort(got)
						check("V", got, ci)
					}
					// RANGE 'I'.
					for rep := 0; rep < 3; rep++ {
						il := 1 + rng.IntN(n)
						iu := il + rng.IntN(n-il+1)
						m, ns, info := Stebz(3, byBlock, n, 0, 0, il, iu, 0, d, e, w, ib, is)
						if info != 0 || m != iu-il+1 {
							t.Fatalf("%s n=%d I %d..%d: m %d info %d", kind, n, il, iu, m, info)
						}
						stebzCheckBlocks(t, byBlock, n, ns, w[:m], ib[:m], is, e)
						got := append([]T(nil), w[:m]...)
						slices.Sort(got)
						check("I", got, il-1)
					}
				}
			}
		}
	}
	t.Logf("worst eigenvalue error/(ulp*norm) %.3g over %d eigenvalues, stebzK = %d", worst, count, stebzK)
}

func tolOf(ulp, norm float64) float64 { return stebzK * ulp * norm }

// cleanCut picks a cut index c in 0..n (c eigenvalues below it) whose neighbouring
// eigenvalues are far from the cut value.
func cleanCut(rng *rand.Rand, lam []*big.Float, norm, ulp float64) int {
	n := len(lam)
	for try := 0; try < 20; try++ {
		c := rng.IntN(n + 1)
		if c == 0 || c == n {
			return c
		}
		a, _ := lam[c-1].Float64()
		b, _ := lam[c].Float64()
		if b-a > 64*stebzK*ulp*norm {
			return c
		}
	}
	return 0
}

// cutValue is a value of T between eigenvalues c-1 and c (below or above all of
// them for c = 0 or n).
func cutValue[T Float](lam []*big.Float, c int, norm float64) T {
	n := len(lam)
	switch c {
	case 0:
		a, _ := lam[0].Float64()
		return T(a - 1 - norm)
	case n:
		a, _ := lam[n-1].Float64()
		return T(a + 1 + norm)
	}
	a, _ := lam[c-1].Float64()
	b, _ := lam[c].Float64()
	return T(a/2 + b/2)
}

// stebzCheckBlocks asserts the structure of what Stebz returns: isplit ascends to
// n, every iblock is a positive block number within nsplit and, for ORDER 'B',
// iblock does not decrease and w ascends within a block; for ORDER 'E' w ascends.
func stebzCheckBlocks[T Float](t *testing.T, byBlock bool, n, nsplit int, w []T, iblock, isplit []int, e []T) {
	t.Helper()
	if nsplit < 1 || isplit[nsplit-1] != n {
		t.Fatalf("isplit %v, nsplit %d, n %d", isplit[:nsplit], nsplit, n)
	}
	for j := 1; j < nsplit; j++ {
		if isplit[j] <= isplit[j-1] {
			t.Fatalf("isplit not increasing: %v", isplit[:nsplit])
		}
	}
	for j := range w {
		if iblock[j] < 1 || iblock[j] > nsplit {
			t.Fatalf("iblock[%d] = %d, nsplit %d", j, iblock[j], nsplit)
		}
		if j == 0 {
			continue
		}
		switch {
		case !byBlock && w[j] < w[j-1]:
			t.Fatalf("ORDER E: w[%d] < w[%d]", j, j-1)
		case byBlock && iblock[j] < iblock[j-1]:
			t.Fatalf("ORDER B: iblock decreases at %d", j)
		case byBlock && iblock[j] == iblock[j-1] && w[j] < w[j-1]:
			t.Fatalf("ORDER B: w decreases inside block at %d", j)
		}
	}
}

func TestStebzTiny(t *testing.T) {
	t.Run("float64", stebzTiny[float64])
	t.Run("float32", stebzTiny[float32])
}

func stebzTiny[T Float](t *testing.T) {
	w, ib, is := make([]T, 2), make([]int, 2), make([]int, 2)
	// n = 0 touches nothing.
	if m, ns, info := Stebz[T](1, false, 0, 0, 0, 0, 0, 0, nil, nil, nil, nil, nil); m|ns|info != 0 {
		t.Fatalf("n=0: %d %d %d", m, ns, info)
	}
	// n = 1: RANGE V keeps the eigenvalue d in (vl, vu] only.
	for _, c := range []struct {
		irange int
		vl, vu T
		want   int
	}{{1, 0, 0, 1}, {2, 1, 3, 1}, {2, 3, 4, 0}, {2, 0, 1, 0}, {2, 2, 2, 0}, {3, 0, 0, 1}} {
		m, ns, info := Stebz(c.irange, false, 1, c.vl, c.vu, 1, 1, 0, []T{2}, nil, w, ib, is)
		if m != c.want || ns != 1 || info != 0 || is[0] != 1 || (m == 1 && (w[0] != 2 || ib[0] != 1)) {
			t.Fatalf("n=1 %+v: m %d ns %d info %d", c, m, ns, info)
		}
	}
	// il = 1, iu = n is RANGE A.
	m, _, _ := Stebz(3, false, 2, 0, 0, 1, 2, 0, []T{1, 2}, []T{0.5}, w, ib, is)
	if m != 2 {
		t.Fatalf("I 1..n: m %d", m)
	}
	// Two blocks of order one (split by a zero off-diagonal): RANGE V cuts between
	// them, a block above the interval (gu < wl) and the gl >= gu skip.
	d, e := []T{1, 5, 9}, []T{0, 0}
	w3, ib3, is3 := make([]T, 3), make([]int, 3), make([]int, 3)
	for _, c := range []struct {
		vl, vu T
		want   []T
	}{{3, 7, []T{5}}, {0, 2, []T{1}}, {6, 10, []T{9}}, {10, 20, nil}, {-5, -3, nil}} {
		m, ns, info := Stebz(2, false, 3, c.vl, c.vu, 0, 0, 0, d, e, w3, ib3, is3)
		if info != 0 || ns != 3 || !slices.Equal(w3[:m], c.want) {
			t.Fatalf("order-1 blocks (%v,%v]: %v ns %d info %d", c.vl, c.vu, w3[:m], ns, info)
		}
	}
	// A block of order > 1 entirely above the interval (a gu < wl skip) and one
	// whose Gershgorin interval meets it only in a point (gl >= gu).
	d, e = []T{0, 0, 10, 10}, []T{1, 0, 1}
	w4, ib4, is4 := make([]T, 4), make([]int, 4), make([]int, 4)
	m, ns, info := Stebz(2, false, 4, 5, 20, 0, 0, 0, d, e, w4, ib4, is4)
	if info != 0 || ns != 2 || m != 2 || math.Abs(float64(w4[0])-9) > 1e-5 || math.Abs(float64(w4[1])-11) > 1e-5 {
		t.Fatalf("two blocks, V(5,20]: %v ns %d info %d", w4[:m], ns, info)
	}
	m, _, info = Stebz(2, false, 4, 11.5, 20, 0, 0, 0, d, e, w4, ib4, is4)
	if info != 0 || m != 0 {
		t.Fatalf("two blocks, V(11.5,20]: %v info %d", w4[:m], info)
	}
	m, _, info = Stebz(2, false, 4, -20, -5, 0, 0, 0, d, e, w4, ib4, is4)
	if info != 0 || m != 0 {
		t.Fatalf("two blocks, V(-20,-5]: %v info %d", w4[:m], info)
	}
	// Empty RANGE V on one block: gl >= gu after the clamp.
	m, _, info = Stebz(2, false, 2, 7, 7.5, 0, 0, 0, []T{0, 0}, []T{1}, w, ib, is)
	if info != 0 || m != 0 {
		t.Fatalf("empty V: m %d info %d", m, info)
	}
}

// TestStebzNaN: a NaN entry makes the Sturm counts meaningless; the reference
// would take INT of NaN (undefined) for the step limit. Here it must terminate
// within the step clamp and report, never panic or loop.
func TestStebzNaN(t *testing.T) {
	t.Run("float64", stebzNaN[float64])
	t.Run("float32", stebzNaN[float32])
}

func stebzNaN[T Float](t *testing.T) {
	nan, inf := T(math.NaN()), T(math.Inf(1))
	for _, c := range []struct {
		name string
		d, e []T
	}{
		{"nan d", []T{1, nan, 3, 4}, []T{1, 1, 1}},
		{"nan e", []T{1, 2, 3, 4}, []T{1, nan, 1}},
		{"inf d", []T{1, inf, 3, 4}, []T{1, 1, 1}},
		{"inf e", []T{1, 2, 3, 4}, []T{1, inf, 1}},
	} {
		for irange := 1; irange <= 3; irange++ {
			w, ib, is := make([]T, 4), make([]int, 4), make([]int, 4)
			Stebz(irange, false, 4, -100, 100, 2, 3, 0, c.d, c.e, w, ib, is)
		}
	}
	// INFO = 4: the index search of RANGE I ended on an impossible interval.
	w, ib, is := make([]T, 4), make([]int, 4), make([]int, 4)
	m, _, info := Stebz(3, false, 4, 0, 0, 2, 3, 0, []T{1, nan, 3, 4}, []T{1, 1, 1}, w, ib, is)
	if info != 4 || m != 0 {
		t.Fatalf("nan d, RANGE I: m %d info %d", m, info)
	}
	// INFO = 2: fewer eigenvalues than asked for were found (found by a search over
	// matrices with one infinite entry).
	w, ib, is = make([]T, 3), make([]int, 3), make([]int, 3)
	m, _, info = Stebz(3, false, 3, 0, 0, 1, 2, 0, []T{-0.08424283704339625, 0.962036520484576, -inf}, []T{1.0731418545953995, -0.4351610762790923}, w, ib, is)
	if info != 2 {
		t.Fatalf("inf d, RANGE I: m %d info %d", m, info)
	}
}

// TestLaebz: the direct cases of the three jobs.
func TestLaebz(t *testing.T) {
	t.Run("float64", laebzCases[float64])
	t.Run("float32", laebzCases[float32])
}

func laebzCases[T Float](t *testing.T) {
	d, e2 := []T{-1, 0, 1}, []T{0, 0}
	pivmin := SafeMin[T]()
	// Job 1: the counts below each end, and the eigenvalues between them.
	ab := []T{-2, 0.5, 2, 2}
	nab := make([]int, 4)
	mout, info := Laebz(1, 0, 3, 2, 2, 0, 0, pivmin, d, e2, nil, ab, nil, nab)
	if mout != (3-0)+(3-2) || info != 0 || nab[0] != 0 || nab[1] != 2 || nab[2] != 3 || nab[3] != 3 {
		t.Fatalf("job 1: mout %d info %d nab %v", mout, info, nab)
	}
	// Job 2 with a queue too short for the splits: info = mmax + 1.
	ab, nab, c := []T{-2, 2}, []int{0, 3}, make([]T, 1)
	mout, info = Laebz(2, 50, 3, 1, 1, 0, 1e-6, pivmin, d, e2, nil, ab, c, nab)
	if info != 2 || mout != 1 {
		t.Fatalf("job 2 overflow: mout %d info %d", mout, info)
	}
	// Job 2 with room: three intervals, one per eigenvalue, each narrow.
	ab, nab, c = make([]T, 8), make([]int, 8), make([]T, 4)
	ab[0], ab[4], nab[0], nab[4] = -2, 2, 0, 3
	mout, info = Laebz(2, 60, 3, 4, 1, 1e-6, 1e-6, pivmin, d, e2, nil, ab, c, nab)
	if info != 0 || mout != 3 {
		t.Fatalf("job 2: mout %d info %d", mout, info)
	}
	var mids []float64
	for j := 0; j < mout; j++ {
		mids = append(mids, float64(ab[j]+ab[j+4])/2)
	}
	slices.Sort(mids)
	for j, want := range []float64{-1, 0, 1} {
		if math.Abs(mids[j]-want) > 1e-4 {
			t.Fatalf("job 2: eigenvalues %v", mids)
		}
	}
	// Job 2 stopped early: the intervals not converged are counted in info.
	ab, nab, c = make([]T, 8), make([]int, 8), make([]T, 4)
	ab[0], ab[4], nab[0], nab[4] = -2, 2, 0, 3
	mout, info = Laebz(2, 2, 3, 4, 1, 0, 1e-9, pivmin, d, e2, nil, ab, c, nab)
	if info < 1 || mout < 1 {
		t.Fatalf("job 2 early: mout %d info %d", mout, info)
	}
	// Job 3: the intervals home in on the eigenvalue numbered nval.
	for _, k := range []int{1, 2, 3} {
		ab, nab, c = []T{-2, -2, 2, 2}, []int{0, 0, 3, 3}, []T{0, 0}
		nval := []int{k - 1, k}
		mout, info = Laebz(3, 60, 3, 2, 2, 1e-6, 1e-6, pivmin, d, e2, nval, ab, c, nab)
		if info != 0 {
			t.Fatalf("job 3 k=%d: info %d", k, info)
		}
		// The interval of nval = k holds eigenvalue k.
		j := 0
		if nval[0] != k {
			j = 1
		}
		mid := float64(ab[j]+ab[j+2]) / 2
		if math.Abs(mid-float64(k-2)) > 1e-4 {
			t.Fatalf("job 3 k=%d: %v nval %v", k, mid, nval)
		}
	}
}

// TestStebzDiscard: the clean-up of RANGE I when the count function was not
// monotone, on crafted inputs (the numbers are those of a case the reference
// documents in its comments).
func TestStebzDiscard(t *testing.T) {
	t.Run("float64", stebzDiscard0[float64])
	t.Run("float32", stebzDiscard0[float32])
}

func stebzDiscard0[T Float](t *testing.T) {
	run := func(w []T, il, iu, nwl, nwu int, wl, wlu, wul, wu T) ([]T, bool) {
		ib := make([]int, len(w))
		for i := range ib {
			ib[i] = 1
		}
		m, toofew := stebzDiscard(len(w), w, ib, il, iu, nwl, nwu, wl, wlu, wul, wu)
		return w[:m], toofew
	}
	// The ones to discard are found at the ends of the interval.
	if got, tf := run([]T{1, 2, 3, 4}, 2, 3, 0, 4, 0, 1.5, 3.5, 5); !slices.Equal(got, []T{2, 3}) || tf {
		t.Fatalf("ends: %v %v", got, tf)
	}
	// None found there: the smallest and the largest of those left are killed.
	if got, tf := run([]T{1, 2, 3}, 2, 2, 0, 3, 0, -1, 10, 5); !slices.Equal(got, []T{2}) || tf {
		t.Fatalf("killed: %v %v", got, tf)
	}
	// More to kill than left: nothing is left to kill, and nothing panics.
	if got, tf := run([]T{1}, 4, 3, 0, 3, 0, -1, 10, 5); len(got) != 0 || tf {
		t.Fatalf("overkill: %v %v", got, tf)
	}
	if got, tf := run([]T{1}, 1, 1, 0, 3, 0, -1, 10, 5); len(got) != 0 || tf {
		t.Fatalf("overkill upper: %v %v", got, tf)
	}
	// Too few eigenvalues in (wl, wu]: reported.
	if got, tf := run([]T{1, 2}, 1, 3, 2, 3, 0, -1, 10, 5); len(got) != 2 || !tf {
		t.Fatalf("too few: %v %v", got, tf)
	}
	if got, tf := run([]T{1, 2}, 1, 1, 0, 0, 0, -1, 10, 5); len(got) != 2 || !tf {
		t.Fatalf("too few upper: %v %v", got, tf)
	}
	// A value exactly on wlu (wul) is discarded too: "at or below", "at or above".
	// The order of w is the order of the blocks, so a smaller value follows it.
	if got, tf := run([]T{5, 2, 1}, 2, 3, 0, 3, 0, 2, 100, 200); !slices.Equal(got, []T{5, 1}) || tf {
		t.Fatalf("on wlu: %v %v", got, tf)
	}
	if got, tf := run([]T{1, 4, 5}, 1, 2, 0, 3, 0, -100, 4, 200); !slices.Equal(got, []T{1, 5}) || tf {
		t.Fatalf("on wul: %v %v", got, tf)
	}
	_ = fmt.Sprint
}
