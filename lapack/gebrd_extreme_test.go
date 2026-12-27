package lapack_test

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
)

// brdInput fills an m x n matrix with random entries u * 2^x, u uniform in
// (-1, 1): x = scale for every entry, or, graded, uniform in [lo, scale].
func brdInput[T float](rng *rand.Rand, m, n, lo, scale int, graded bool) []T {
	a := make([]T, m*n)
	for i := range a {
		x := scale
		if graded {
			x = lo + rng.IntN(scale-lo+1)
		}
		a[i] = T(math.Ldexp(2*rng.Float64()-1, x))
	}
	return a
}

// Subnormal matrices, and random ones at random extreme magnitudes, uniform or
// graded over the whole range of the type.
func TestGebrdRandomScale(t *testing.T) { eachB(t, gebrdRandomT[float64], gebrdRandomT[float32]) }

func gebrdRandomT[T float](t *testing.T, im bimpl[T]) {
	// eta is the smallest subnormal, tiny and huge the exponents of the extreme
	// magnitudes (huge leaves room for the norms), sub the exponent of a matrix
	// whose every entry is subnormal yet has bits enough to be reduced.
	eta, tiny, huge, sub := float64(math.SmallestNonzeroFloat32), -149, 117, -129
	if _, ok := any(T(0)).(float64); ok {
		eta, tiny, huge, sub = math.SmallestNonzeroFloat64, -1074, 1013, -1026
	}
	rng := newRNG(1200)
	worst := 0.0
	for _, sh := range [][2]int{{9, 5}, {5, 9}, {12, 12}} {
		m, n := sh[0], sh[1]
		// Underflow is absolute: each of the O(m+n) operations on an element
		// may lose eta/2, over the mn elements.
		slack := bf().SetFloat64(float64(8*(m+n)+16) * math.Sqrt(float64(m*n)))
		slack.Mul(slack, bf().SetFloat64(eta))
		inputs := [][]T{brdInput[T](rng, m, n, 0, sub, false), brdInput[T](rng, m, n, tiny, huge, true)}
		for range 4 {
			inputs = append(inputs,
				brdInput[T](rng, m, n, 0, tiny+25+rng.IntN(40), false),
				brdInput[T](rng, m, n, 0, huge-rng.IntN(40), false))
		}
		for _, a0 := range inputs {
			a, d, e, tauq, taup := reduce(t, im, a0, m, n, m)
			for _, v := range [][]T{a, d, e, tauq, taup} {
				for _, x := range v {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("%dx%d: a non finite value %g", m, n, x)
					}
				}
			}
			worst = max(worst, checkBrd(t, a0, a, m, n, m, d, e, tauq, taup, slack))
		}
	}
	t.Logf("worst residual/bound: %.3g", worst)
}

// reflect applies H = I - tau v v**T to x, v zero above first, 1 at first and
// entry(r) below, in exact arithmetic.
func reflect[T float](x []*big.Float, first int, tau T, entry func(r int) T) {
	if first >= len(x) {
		return
	}
	w, z := bf().Set(x[first]), bf()
	for r := first + 1; r < len(x); r++ {
		w.Add(w, z.Mul(oracle.B(entry(r)), x[r]))
	}
	w.Mul(w, oracle.B(tau))
	x[first].Sub(x[first], w)
	for r := first + 1; r < len(x); r++ {
		x[r].Sub(x[r], z.Mul(oracle.B(entry(r)), w))
	}
}

func norm2(x []*big.Float) *big.Float {
	s, z := bf(), bf()
	for _, v := range x {
		s.Add(s, z.Mul(v, v))
	}
	return s.Sqrt(s)
}

// The reference's block size only takes a second panel when min(m, n) > NX + NB
// = 160, where forming the exact factors as checkBrd does costs minutes under
// the race detector. The same bounds hold applied to a vector x, in O(mn) exact
// operations: ||(A - Q B P**T) x|| <= g ||A||_F ||x|| and, for Q and for P,
// ||(Q**T Q - I) x|| <= g ||x||. This runs under -short, on both paths.
func TestGebrdMultiPanel(t *testing.T) {
	t.Run("float64", func(t *testing.T) { gebrdPanelsT(t, bimpls64) })
	t.Run("float32", func(t *testing.T) { gebrdPanelsT(t, bimpls32) })
}

func gebrdPanelsT[T float](t *testing.T, ims []bimpl[T]) {
	for si, sh := range [][2]int{{200, 170}, {170, 200}} {
		m, n := sh[0], sh[1]
		a0 := general[T](newRNG(uint64(1100+si)), m, n, m)
		na := bf()
		for _, v := range a0 {
			na.Add(na, bf().Mul(oracle.B(v), oracle.B(v)))
		}
		na.Sqrt(na)
		// Entries of magnitude 1, so that no column of an error weighs less.
		x := make([]float64, n)
		sign := newRNG(uint64(1150 + si))
		for i := range x {
			x[i] = float64(1 - 2*sign.IntN(2))
		}
		for _, im := range ims {
			t.Run(im.name+"/"+itoa(m)+"x"+itoa(n), func(t *testing.T) {
				defer noPanic(t)
				a, d, e, tauq, taup := reduce(t, im, a0, m, n, m)
				checkBrdProbe(t, a0, a, m, n, d, e, tauq, taup, na, x)
			})
		}
	}
}

// checkBrdProbe is checkBrd applied to the vector x (n elements), na = ||a0||_F.
func checkBrdProbe[T float](t *testing.T, a0, a []T, m, n int, d, e, tauq, taup []T, na *big.Float, x []float64) {
	t.Helper()
	checkBrdLayout(t, a, m, n, m, d, e, tauq, taup)
	qoff, poff := 0, 1
	if m < n {
		qoff, poff = 1, 0
	}
	applyQ := func(y []*big.Float, i int) {
		reflect(y, i+qoff, tauq[i], func(r int) T { return a[r+i*m] })
	}
	applyP := func(y []*big.Float, i int) {
		reflect(y, i+poff, taup[i], func(c int) T { return a[i+c*m] })
	}
	// vec is x repeated over size elements, exactly.
	vec := func(size int) []*big.Float {
		y := make([]*big.Float, size)
		for i := range y {
			y[i] = oracle.B(x[i%n])
		}
		return y
	}
	k := len(d)
	g := qrGamma[T](m, n)
	within := func(what string, r, scale *big.Float) {
		t.Helper()
		l := bf().Mul(g, scale)
		ratio, _ := bf().Quo(r, l).Float64()
		t.Logf("%s: %.3g of the bound", what, ratio)
		if r.Cmp(l) > 0 {
			t.Fatalf("%s: %s exceeds the bound %s", what, r.Text('g', 5), l.Text('g', 5))
		}
	}

	// z = P**T x: P = G(1) ... G(k), so G(1) applies first.
	z := vec(n)
	for i := range k {
		applyP(z, i)
	}
	y := make([]*big.Float, m)
	for i := range y {
		y[i] = bf()
	}
	w := bf()
	for i := range k {
		y[i].Add(y[i], w.Mul(oracle.B(d[i]), z[i]))
	}
	for i := range e {
		if m >= n {
			y[i].Add(y[i], w.Mul(oracle.B(e[i]), z[i+1]))
		} else {
			y[i+1].Add(y[i+1], w.Mul(oracle.B(e[i]), z[i]))
		}
	}
	for i := k - 1; i >= 0; i-- {
		applyQ(y, i)
	}
	for i := range m {
		for j := range n {
			y[i].Sub(y[i], w.Mul(oracle.B(a0[i+j*m]), oracle.B(x[j])))
		}
	}
	within("(A - Q B P') x", norm2(y), bf().Mul(na, norm2(vec(n))))

	// Q**T Q v - v and P**T P v - v.
	for _, side := range []struct {
		name  string
		size  int
		apply func([]*big.Float, int)
	}{{"Q", m, applyQ}, {"P", n, applyP}} {
		v := vec(side.size)
		for i := k - 1; i >= 0; i-- {
			side.apply(v, i)
		}
		for i := range k {
			side.apply(v, i)
		}
		for i, o := range vec(side.size) {
			v[i].Sub(v[i], o)
		}
		within(side.name+"'"+side.name+" v - v", norm2(v), norm2(vec(side.size)))
	}
}
