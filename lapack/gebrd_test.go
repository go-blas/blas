package lapack_test

import (
	"math"
	"math/big"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// bimpl is one implementation of the bidiagonal reduction of one element type.
type bimpl[T float] struct {
	name  string
	gebrd func(m, n int, a []T, lda int, d, e, tauq, taup []T) error
}

var bimpls64 = []bimpl[float64]{{"lapack", lapack.Dgebrd}, {"netlib", netlib.Dgebrd}}

var bimpls32 = []bimpl[float32]{{"lapack", lapack.Sgebrd}, {"netlib", netlib.Sgebrd}}

// brdConfig is a block size and a crossover of Gebrd. The small ones make small
// matrices span many panels; the zero value is the reference's.
type brdConfig struct{ nb, nx int }

func brdConfigs(name string) []brdConfig {
	if name == "netlib" {
		return []brdConfig{{}} // netlib has the reference's block size only
	}
	if testing.Short() {
		return []brdConfig{{3, 2}, {}}
	}
	return []brdConfig{{2, 0}, {3, 2}, {4, 5}, {8, 0}, {}}
}

func setBrd(t *testing.T, c brdConfig) {
	t.Helper()
	if c != (brdConfig{}) {
		lapack.SetBrd(t, c.nb, c.nx)
	}
}

func (c brdConfig) String() string {
	if c == (brdConfig{}) {
		return ""
	}
	return "/nb" + itoa(c.nb) + "nx" + itoa(c.nx)
}

// eachB runs a test for both element types, both implementations and every
// block configuration.
func eachB(t *testing.T, f64 func(t *testing.T, im bimpl[float64]), f32 func(t *testing.T, im bimpl[float32])) {
	t.Helper()
	for _, im := range bimpls64 {
		for _, c := range brdConfigs(im.name) {
			t.Run("float64/"+im.name+c.String(), func(t *testing.T) { defer noPanic(t); setBrd(t, c); f64(t, im) })
		}
	}
	for _, im := range bimpls32 {
		for _, c := range brdConfigs(im.name) {
			t.Run("float32/"+im.name+c.String(), func(t *testing.T) { defer noPanic(t); setBrd(t, c); f32(t, im) })
		}
	}
}

// ---- exact arithmetic ----

// exactRefl is the product H(1) ... H(len(tau)) of the reflectors H(i) = I -
// tau(i) v v**T of order nq, v zero above i+off, 1 at i+off and entry(r, i)
// below, in exact arithmetic.
func exactRefl[T float](nq, off int, tau []T, entry func(r, i int) T) bm {
	q := newBM(nq, nq)
	for i := 0; i < nq; i++ {
		q.at(i, i).SetInt64(1)
	}
	t, w := bf(), bf()
	for i := len(tau) - 1; i >= 0; i-- {
		first := i + off
		if first >= nq {
			continue // an empty v: the caller has checked tau(i) = 0
		}
		v := make([]*big.Float, nq)
		v[first] = bf().SetInt64(1)
		for r := first + 1; r < nq; r++ {
			v[r] = oracle.B(entry(r, i))
		}
		tb := oracle.B(tau[i])
		for j := 0; j < nq; j++ {
			w.SetInt64(0)
			for r := first; r < nq; r++ {
				w.Add(w, t.Mul(v[r], q.at(r, j)))
			}
			w.Mul(w, tb)
			for r := first; r < nq; r++ {
				q.at(r, j).Sub(q.at(r, j), t.Mul(v[r], w))
			}
		}
	}
	return q
}

// brdFactors forms Q (m x m), B (m x n) and P (n x n) from what Gebrd stored.
func brdFactors[T float](a []T, m, n, lda int, d, e, tauq, taup []T) (q, b, p bm) {
	qoff, poff := 0, 1
	if m < n {
		qoff, poff = 1, 0
	}
	q = exactRefl(m, qoff, tauq, func(r, i int) T { return a[r+i*lda] })
	p = exactRefl(n, poff, taup, func(c, i int) T { return a[i+c*lda] })
	b = newBM(m, n)
	for i := range d {
		b.at(i, i).Set(oracle.B(d[i]))
	}
	for i := range e {
		if m >= n {
			b.at(i, i+1).Set(oracle.B(e[i]))
		} else {
			b.at(i+1, i).Set(oracle.B(e[i]))
		}
	}
	return q, b, p
}

// brdRatio is what a residual uses of the bound g*scale.
func brdRatio(res bm, scale, g *big.Float) float64 {
	l := bf().Mul(g, scale)
	if l.Sign() == 0 {
		return 0
	}
	r, _ := bf().Quo(fro(res), l).Float64()
	return r
}

func offIdentity(q bm) bm {
	p := mul(q.T(), q)
	for i := 0; i < p.r; i++ {
		p.at(i, i).Sub(p.at(i, i), bf().SetInt64(1))
	}
	return p
}

// checkBrdLayout asserts the reference's layout of the result: d and e are the
// diagonals of a, and the reflector with an empty vector is the identity.
func checkBrdLayout[T float](t *testing.T, a []T, m, n, lda int, d, e, tauq, taup []T) {
	t.Helper()
	k := min(m, n)
	for i := 0; i < k; i++ {
		if a[i+i*lda] != d[i] {
			t.Fatalf("%dx%d: A(%d,%d) = %g, d = %g", m, n, i, i, a[i+i*lda], d[i])
		}
	}
	for i := 0; i < k-1; i++ {
		at := i + (i+1)*lda
		if m < n {
			at = i + 1 + i*lda
		}
		if a[at] != e[i] {
			t.Fatalf("%dx%d: off-diagonal %d of A = %g, e = %g", m, n, i, a[at], e[i])
		}
	}
	if m >= n && taup[n-1] != 0 {
		t.Fatalf("%dx%d: taup(n) = %g, want 0", m, n, taup[n-1])
	}
	if m < n && tauq[m-1] != 0 {
		t.Fatalf("%dx%d: tauq(m) = %g, want 0", m, n, tauq[m-1])
	}
}

// checkBrd asserts, for the result (a, d, e, tauq, taup) of the reduction of a0:
// the reference's layout, ||A - Q B P**T||_F <= g ||A||_F + slack,
// ||Q**T Q - I||_F <= g and ||P**T P - I||_F <= g, with g = qrGamma(m, n) and
// slack 0 unless given. It returns the largest share of its bound that one of
// the three used.
//
// What g is: Higham, Accuracy and Stability of Numerical Algorithms, ch. 19,
// bounds the backward error of r Householder reflectors of length p by a term of
// order r gamma_{cp}, c a small unspecified integer. The reduction applies
// min(m, n) reflectors from each side, so that worst case grows like
// min(m, n) (m + n) u. The linear gamma_{8(m+n)+16} asserted here does not follow
// from it: it is the tested constant of the QR tests (see qrGamma), below the
// worst case in large dimensions, so asserting it claims more than the theorem
// does, on the matrices tested.
func checkBrd[T float](t *testing.T, a0, a []T, m, n, lda int, d, e, tauq, taup []T, slack ...*big.Float) float64 {
	t.Helper()
	checkBrdLayout(t, a, m, n, lda, d, e, tauq, taup)
	q, b, p := brdFactors(a, m, n, lda, d, e, tauq, taup)
	g := qrGamma[T](m, n)
	a0b := toBM(a0, m, n, lda)
	res := sub(a0b, mul(mul(q, b), p.T()))
	limit := bf().Mul(g, fro(a0b))
	for _, s := range slack {
		limit.Add(limit, s)
	}
	if r := fro(res); r.Cmp(limit) > 0 {
		t.Fatalf("%dx%d: ||A - Q B P'||_F = %s exceeds the bound %s", m, n, r.Text('g', 5), limit.Text('g', 5))
	}
	orthBound(t, "Q", q, g)
	orthBound(t, "P", p, g)
	ratio := 0.0
	if limit.Sign() != 0 {
		ratio, _ = bf().Quo(fro(res), limit).Float64()
	}
	one := bf().SetInt64(1)
	return max(ratio, brdRatio(offIdentity(q), one, g), brdRatio(offIdentity(p), one, g))
}

// brdShapes are qrShapes and, under the reference's block size only, a tall and a
// wide shape with min(m, n) = 140 above the crossover 128, so that the blocked
// path runs there.
func brdShapes() [][2]int {
	if nb, nx := lapack.Brd(); nb == 32 && nx == 128 && !testing.Short() {
		return append(append([][2]int(nil), qrShapes...), [2]int{160, 140}, [2]int{140, 160})
	}
	return qrShapes
}

// reduce runs one implementation on a copy of a0, sentinels in every output.
func reduce[T float](t *testing.T, im bimpl[T], a0 []T, m, n, lda int) (a, d, e, tauq, taup []T) {
	t.Helper()
	k := min(m, n)
	a = clone(a0)
	out := [4][]T{make([]T, k), make([]T, k-1), make([]T, k), make([]T, k)}
	for _, v := range out {
		for i := range v {
			v[i] = sentinel
		}
	}
	d, e, tauq, taup = out[0], out[1], out[2], out[3]
	if err := im.gebrd(m, n, a, lda, d, e, tauq, taup); err != nil {
		t.Fatalf("%dx%d: %v", m, n, err)
	}
	return a, d, e, tauq, taup
}

func TestGebrdBound(t *testing.T) { eachB(t, gebrdBoundT[float64], gebrdBoundT[float32]) }

func gebrdBoundT[T float](t *testing.T, im bimpl[T]) {
	slack := T(1e-14)
	if _, single := any(T(0)).(float32); single {
		slack = 1e-6
	}
	worst := 0.0
	for si, sh := range brdShapes() {
		m, n := sh[0], sh[1]
		lda := m + si%3
		a0 := general[T](newRNG(uint64(700+si)), m, n, lda)
		a, d, e, tauq, taup := reduce(t, im, a0, m, n, lda)
		// The contract of xLARFG: tau is 0 (H = I) or in [1, 2] (up to rounding).
		for _, v := range append(clone(tauq), taup...) {
			if v != 0 && (v < 1-slack || v > 2+slack) {
				t.Fatalf("%dx%d: tau = %g, outside {0} and [1, 2]", m, n, v)
			}
		}
		padUntouched(t, "gebrd", a, m, lda)
		worst = max(worst, checkBrd(t, a0, a, m, n, lda, d, e, tauq, taup))
	}
	t.Logf("worst residual/bound: %.3g", worst)
}

// DLABRD may be asked for every column (row, for m < n) of the matrix, which
// Gebrd never does: its panels stop before the crossover. The last reflector
// then has no trailing part to prepare.
func TestGebrdFullPanel(t *testing.T) {
	for si, sh := range [][2]int{{1, 1}, {9, 5}, {5, 9}, {7, 7}} {
		m, n := sh[0], sh[1]
		a0 := general[float64](newRNG(uint64(900+si)), m, n, m)
		a := clone(a0)
		k := min(m, n)
		d, e := make([]float64, k), make([]float64, k-1)
		tauq, taup := make([]float64, k), make([]float64, k)
		for i := range k {
			tauq[i], taup[i] = sentinel, sentinel
		}
		lapack.LabrdFull(m, n, a, m, d, e, tauq, taup)
		// dlabrd.f leaves the scalar of the empty reflector unreferenced (TAUP(N)
		// for m >= n, TAUQ(M) for m < n): it must still be the sentinel, and every
		// other one must have been written.
		empty, other := taup, tauq
		if m < n {
			empty, other = tauq, taup
		}
		if empty[k-1] != sentinel {
			t.Fatalf("%dx%d: DLABRD wrote %g for the empty reflector", m, n, empty[k-1])
		}
		for i := range k {
			if other[i] == sentinel || (i < k-1 && empty[i] == sentinel) {
				t.Fatalf("%dx%d: scalar %d not written", m, n, i)
			}
		}
		empty[k-1] = 0 // the identity, for the factors
		// Labrd leaves the unit elements of the reflectors in a.
		for i := range k {
			a[i+i*m] = d[i]
			if i == k-1 {
				break
			}
			if m >= n {
				a[i+(i+1)*m] = e[i]
			} else {
				a[i+1+i*m] = e[i]
			}
		}
		checkBrd(t, a0, a, m, n, m, d, e, tauq, taup)
	}
}

// A zero matrix has every reflector the identity and B = 0.
func TestGebrdZero(t *testing.T) { eachB(t, gebrdZeroT[float64], gebrdZeroT[float32]) }

func gebrdZeroT[T float](t *testing.T, im bimpl[T]) {
	for _, sh := range [][2]int{{9, 5}, {5, 9}} {
		m, n := sh[0], sh[1]
		a, d, e, tauq, taup := reduce(t, im, make([]T, m*n), m, n, m)
		for _, v := range [][]T{a, d, e, tauq, taup} {
			for i, x := range v {
				if x != 0 {
					t.Fatalf("%dx%d: element %d is %g, want 0", m, n, i, x)
				}
			}
		}
	}
}

// Magnitudes whose squares underflow or overflow still reduce, as DLARFG
// rescales; the bound holds relative to the matrix.
func TestGebrdExtremeScale(t *testing.T) { eachB(t, gebrdScaleT[float64], gebrdScaleT[float32]) }

func gebrdScaleT[T float](t *testing.T, im bimpl[T]) {
	lo, hi := 1e-36, math.MaxFloat32/1024
	if _, ok := any(T(0)).(float64); ok {
		lo, hi = 1e-300, 1e300
	}
	for _, s := range []T{T(lo), T(hi)} {
		for _, sh := range [][2]int{{6, 3}, {3, 6}, {12, 12}} {
			m, n := sh[0], sh[1]
			a0 := general[T](newRNG(11), m, n, m)
			for i := range a0 {
				a0[i] = T(float64(i%7)-3.5) * s / 4
			}
			a, d, e, tauq, taup := reduce(t, im, a0, m, n, m)
			for _, v := range [][]T{a, d, e, tauq, taup} {
				for _, x := range v {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("scale %g: a non finite value %g", s, x)
					}
				}
			}
			checkBrd(t, a0, a, m, n, m, d, e, tauq, taup)
		}
	}
}

// NaN and Inf travel as in the reference: lapack and netlib return results of the
// same class at every element, under the default block size.
func TestGebrdNaNInf(t *testing.T) {
	t.Run("float64", func(t *testing.T) { defer noPanic(t); gebrdNaNT(t, bimpls64) })
	t.Run("float32", func(t *testing.T) { defer noPanic(t); gebrdNaNT(t, bimpls32) })
}

func gebrdNaNT[T float](t *testing.T, ims []bimpl[T]) {
	inf := T(math.Inf(1))
	for si, sh := range [][2]int{{5, 3}, {3, 5}, {9, 9}, {20, 7}, {7, 20}, {150, 135}, {135, 150}} {
		m, n := sh[0], sh[1]
		for _, bad := range []T{nan[T](), inf, -inf} {
			for _, pos := range []int{0, (m*n - 1) / 2, m*n - 1} {
				a0 := general[T](newRNG(uint64(800+si)), m, n, m)
				a0[pos] = bad
				a1, d1, e1, q1, p1 := reduce(t, ims[0], a0, m, n, m)
				a2, d2, e2, q2, p2 := reduce(t, ims[1], a0, m, n, m)
				classSame(t, "a", a1, a2)
				classSame(t, "d", d1, d2)
				classSame(t, "e", e1, e2)
				classSame(t, "tauq", q1, q2)
				classSame(t, "taup", p1, p2)
			}
		}
	}
}

// ---- arguments ----

func TestGebrdArgErrors(t *testing.T) { eachB(t, gebrdArgT[float64], gebrdArgT[float32]) }

func gebrdArgT[T float](t *testing.T, im bimpl[T]) {
	a9, a8 := make([]T, 9), make([]T, 8)
	v3, v2, v1 := make([]T, 3), make([]T, 2), make([]T, 1)

	bad := func(what string, p, m, n int, a []T, lda int, d, e, tauq, taup []T) {
		t.Helper()
		wantArg(t, "gebrd "+what, im.gebrd(m, n, a, lda, d, e, tauq, taup), p, nil)
	}
	bad("m", 1, -1, 3, a9, 3, v3, v2, v3, v3)
	bad("n", 2, 3, -1, a9, 3, v3, v2, v3, v3)
	bad("lda", 4, 3, 3, a9, 2, v3, v2, v3, v3)
	bad("lda zero", 4, 0, 3, a9, 0, v3, v2, v3, v3)
	bad("a short", 3, 3, 3, a8, 3, v3, v2, v3, v3)
	bad("d short", 5, 3, 3, a9, 3, v2, v2, v3, v3)
	bad("e short", 6, 3, 3, a9, 3, v3, v1, v3, v3)
	bad("tauq short", 7, 3, 3, a9, 3, v3, v2, v2, v3)
	bad("taup short", 8, 3, 3, a9, 3, v3, v2, v3, v2)

	// The quick return of the reference comes before the slice lengths.
	for _, c := range [][2]int{{0, 3}, {3, 0}, {0, 0}} {
		wantNone(t, "gebrd quick", im.gebrd(c[0], c[1], nil, max(1, c[0]), nil, nil, nil, nil), 0)
	}
	// min(m, n) = 1 needs no e; the other slices are exactly as long as asked.
	for _, c := range [][2]int{{1, 1}, {1, 3}, {3, 1}} {
		a := make([]T, c[0]*c[1])
		wantNone(t, "gebrd nil e", im.gebrd(c[0], c[1], a, c[0], v1, nil, v1, v1), 0)
	}
}

// The quick return comes before the workspace, which is sized by the dimension
// that is not zero.
func TestGebrdQuickReturnAllocatesNothing(t *testing.T) {
	const big = 1 << 16
	for _, c := range [][2]int{{0, big}, {big, 0}} {
		m, n := c[0], c[1]
		lda := max(1, m)
		for name, f := range map[string]func() error{
			"Dgebrd":        func() error { return lapack.Dgebrd(m, n, nil, lda, nil, nil, nil, nil) },
			"Sgebrd":        func() error { return lapack.Sgebrd(m, n, nil, lda, nil, nil, nil, nil) },
			"netlib.Dgebrd": func() error { return netlib.Dgebrd(m, n, nil, lda, nil, nil, nil, nil) },
			"netlib.Sgebrd": func() error { return netlib.Sgebrd(m, n, nil, lda, nil, nil, nil, nil) },
		} {
			var err error
			if got := testing.AllocsPerRun(10, func() { err = f() }); got != 0 || err != nil {
				t.Errorf("%s(%d, %d): %v allocations, error %v; want none", name, m, n, got, err)
			}
		}
	}
}

// An error leaves every output as it was.
func TestGebrdErrorLeavesData(t *testing.T) { eachB(t, gebrdErrDataT[float64], gebrdErrDataT[float32]) }

func gebrdErrDataT[T float](t *testing.T, im bimpl[T]) {
	a := general[T](newRNG(5), 4, 4, 4)
	a0 := clone(a)
	d, e, q, p := general[T](newRNG(6), 4, 1, 4), general[T](newRNG(7), 3, 1, 3), general[T](newRNG(8), 4, 1, 4), general[T](newRNG(9), 3, 1, 3)
	d0, e0, q0, p0 := clone(d), clone(e), clone(q), clone(p)
	if im.gebrd(4, 4, a, 4, d, e, q, p) == nil {
		t.Fatal("gebrd with a short taup did not fail")
	}
	if !same(a, a0) || !same(d, d0) || !same(e, e0) || !same(q, q0) || !same(p, p0) {
		t.Fatal("gebrd with a short taup changed its arguments")
	}
}
