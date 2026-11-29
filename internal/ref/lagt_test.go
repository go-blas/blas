package ref

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/go-blas/blas/internal/oracle"
)

// lagtK is the constant of the solve residual of Lagtf+Lagts: for the system
// (T - lambda*I) x = y or its transpose,
//
//	max_i |r_i| <= gamma_lagtK * ||T - lambda*I||_inf * ||x||_inf
//
// in 256 bits. The worst ratio measured (TestLagtResidual logs it) is in
// docs/design.md, decision 14; the constant is at least four times it.
const lagtK = 12

func absBig(x *big.Float) *big.Float { return bg().Abs(x) }

// lagtResidual returns max|r| / (gamma_k ||M||_inf ||x||_inf) for M x = y, M the
// tridiagonal matrix with diagonal a-lambda, superdiagonal b, subdiagonal c (or
// its transpose), all exact.
func lagtResidual[T Float](trans bool, a []T, lambda T, b, c []T, x, y []T, k int) float64 {
	n := len(a)
	dg := func(i int) *big.Float { return bg().Sub(oracle.B(a[i]), oracle.B(lambda)) }
	up, lo := func(i int) *big.Float { return oracle.B(b[i]) }, func(i int) *big.Float { return oracle.B(c[i]) }
	if trans {
		up, lo = lo, up
	}
	var rmax, mnorm, xnorm = bg(), bg(), bg()
	for i := 0; i < n; i++ {
		s := bg().Mul(dg(i), oracle.B(x[i]))
		rs := absBig(dg(i))
		if i > 0 {
			s.Add(s, bg().Mul(lo(i-1), oracle.B(x[i-1])))
			rs.Add(rs, absBig(lo(i-1)))
		}
		if i < n-1 {
			s.Add(s, bg().Mul(up(i), oracle.B(x[i+1])))
			rs.Add(rs, absBig(up(i)))
		}
		s.Sub(s, oracle.B(y[i]))
		if r := absBig(s); r.Cmp(rmax) > 0 {
			rmax = r
		}
		if rs.Cmp(mnorm) > 0 {
			mnorm = rs
		}
		if v := absBig(oracle.B(x[i])); v.Cmp(xnorm) > 0 {
			xnorm = v
		}
	}
	den := bg().Mul(oracle.Gamma[T](k), bg().Mul(mnorm, xnorm))
	if den.Sign() == 0 {
		if rmax.Sign() == 0 {
			return 0
		}
		return math.Inf(1)
	}
	r, _ := bg().Quo(rmax, den).Float64()
	return r
}

func lagtMatrix[T Float](rng *rand.Rand, n int, kind int) (a, b, c []T, lambda T) {
	u := func() T { return T(2*rng.Float64() - 1) }
	a, b, c = make([]T, n), make([]T, max(n-1, 0)), make([]T, max(n-1, 0))
	for i := range a {
		a[i] = u()
	}
	for i := range b {
		b[i], c[i] = u(), u()
		switch kind {
		case 1: // small diagonal, large subdiagonal: forces interchanges
			a[i] *= 1e-3
			c[i] *= 10
		case 2: // some zero subdiagonal entries: the unpivoted, no-elimination step
			if rng.IntN(3) == 0 {
				c[i] = 0
			}
		}
	}
	return a, b, c, u()
}

func TestLagtResidual(t *testing.T) {
	t.Run("float64", lagtResidualRun[float64])
	t.Run("float32", lagtResidualRun[float32])
}

func lagtResidualRun[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(31, 41))
	worst, solved, tolSeen := 0.0, 0, 0
	for it := 0; it < 1500; it++ {
		n := 1 + rng.IntN(14)
		a0, b0, c0, lambda := lagtMatrix[T](rng, n, it%3)
		for _, job := range []int{1, 2, -1, -2} {
			a, b, c := append([]T(nil), a0...), append([]T(nil), b0...), append([]T(nil), c0...)
			d := make([]T, max(n, 2))
			in := make([]int, n)
			noPanic(t, "Lagtf", func() { Lagtf(n, a, lambda, b, c, 0, d, in) })
			if in[n-1] != 0 {
				continue // singular to working accuracy: no residual statement
			}
			y0 := make([]T, n)
			for i := range y0 {
				y0[i] = T(2*rng.Float64() - 1)
			}
			y := append([]T(nil), y0...)
			tol, info := Lagts(job, n, a, b, c, d, in, y, 0)
			if info != 0 {
				t.Fatalf("n=%d job=%d: info %d", n, job, info)
			}
			if job < 0 {
				// The default tolerance: eps times the largest entry of the factor.
				want := a[0]
				for _, v := range a {
					want = max(want, abs(v))
				}
				for _, v := range b[:max(n-1, 0)] {
					want = max(want, abs(v))
				}
				for _, v := range d[:max(n-2, 0)] {
					want = max(want, abs(v))
				}
				want = T(want * epsRound[T]())
				if want == 0 {
					want = epsRound[T]()
				}
				if tol != want {
					t.Fatalf("n=%d job=%d: tol %v, want %v", n, job, tol, want)
				}
				tolSeen++
			}
			solved++
			r := lagtResidual(job == 2 || job == -2, a0, lambda, b0, c0, y, y0, lagtK)
			if !(r <= 1) {
				t.Fatalf("n=%d job=%d kind=%d: residual/bound %.3g", n, job, it%3, r)
			}
			worst = max(worst, r)
		}
	}
	if solved < 2000 || tolSeen < 1000 {
		t.Fatalf("only %d systems solved (%d with a default tol)", solved, tolSeen)
	}
	t.Logf("worst residual/gamma_%d bound %.3g over %d systems", lagtK, worst, solved)
}

func TestLagtfCases(t *testing.T) {
	t.Run("float64", lagtfCases[float64])
	t.Run("float32", lagtfCases[float32])
}

func lagtfCases[T Float](t *testing.T) {
	// n = 0: nothing is touched.
	Lagtf(0, []T(nil), 1, nil, nil, 0, nil, nil)
	if tol, info := Lagts[T](1, 0, nil, nil, nil, nil, nil, nil, 5); tol != 5 || info != 0 {
		t.Fatalf("Lagts n=0: %v %d", tol, info)
	}
	// ... and a default tolerance is not computed from an empty factor.
	if tol, info := Lagts[T](-1, 0, nil, nil, nil, nil, nil, nil, 0); tol != 0 || info != 0 {
		t.Fatalf("Lagts n=0, job -1: %v %d", tol, info)
	}
	// n = 1: a - lambda, flagged when it is exactly zero.
	a, in := []T{3}, []int{9}
	noPanic(t, "Lagtf n=1", func() { Lagtf(1, a, 1, nil, nil, 0, nil, in) })
	if a[0] != 2 || in[0] != 0 {
		t.Fatalf("n=1: %v %v", a, in)
	}
	a = []T{1}
	noPanic(t, "Lagtf n=1 singular", func() { Lagtf(1, a, 1, nil, nil, 0, nil, in) })
	if a[0] != 0 || in[0] != 1 {
		t.Fatalf("n=1 singular: %v %v", a, in)
	}
	// A zero first diagonal and no coupling: a small pivot at k = 1 is recorded
	// in in[n-1] as 1, and only the first one.
	a, b, c, d, in3 := []T{0, 1, 1}, []T{0, 0}, []T{0, 0}, make([]T, 1), make([]int, 3)
	Lagtf(3, a, 0, b, c, 0, d, in3)
	if in3[2] != 1 || in3[0] != 0 || in3[1] != 0 {
		t.Fatalf("zero pivot at 1: %v", in3)
	}
	// [[1 1][1 1]] is singular: the last pivot is zero, in[n-1] = n.
	a, b, c, in2 := []T{1, 1}, []T{1}, []T{1}, make([]int, 2)
	Lagtf(2, a, 0, b, c, 0, nil, in2)
	if in2[1] != 2 || a[1] != 0 {
		t.Fatalf("singular 2x2: a=%v in=%v", a, in2)
	}
	// ... and Lagts reports the zero pivot (info = 2) for job 1, 2, perturbs it for -1, -2.
	for _, job := range []int{1, 2} {
		y := []T{1, 1}
		var info int
		within(t, func() { _, info = Lagts(job, 2, a, b, c, nil, in2, y, 0) })
		if info != 2 {
			t.Fatalf("job %d: info %d", job, info)
		}
	}
	for _, job := range []int{-1, -2} {
		y := []T{1, 2}
		var tol T
		var info int
		within(t, func() { tol, info = Lagts(job, 2, a, b, c, nil, in2, y, 0) })
		if info != 0 || tol != epsRound[T]() || math.IsInf(float64(y[1]), 0) || y[1] == 0 {
			t.Fatalf("job %d: tol %v info %d y %v", job, tol, info, y)
		}
	}
	// An interchange: a tiny diagonal under a large subdiagonal.
	a, b, c, in2 = []T{1e-3, 1}, []T{1}, []T{5}, make([]int, 2)
	Lagtf(2, a, 0, b, c, 0, nil, in2)
	if in2[0] != 1 {
		t.Fatalf("no interchange: %v", in2)
	}
	// A subdiagonal entry larger than its pivot interchanges even at the last step.
	a3, b3, c3, d3, in4 := []T{1e-3, 1, 1}, []T{1, 1}, []T{5, 5}, make([]T, 1), make([]int, 3)
	Lagtf(3, a3, 0, b3, c3, 0, d3, in4)
	if in4[0] != 1 || d3[0] != 1 {
		t.Fatalf("3x3 interchange: in %v d %v", in4, d3)
	}
}

// TestLagtsPivots: the pivot guards of dlagts.f on a 1x1 system, where the solve
// is temp/a: an overflow is a failure for job > 0 and is perturbed away, doubling
// the perturbation each time, for job < 0; a denormal pivot is scaled instead.
func TestLagtsPivots(t *testing.T) {
	t.Run("float64", lagtsPivots[float64])
	t.Run("float32", lagtsPivots[float32])
}

// lagtsWithin is Lagts on the 1x1 system a*x = y, failing the test, rather than
// hanging it, when the call does not return: a pivot that cannot be perturbed
// (job > 0) must be reported, and without that refusal the loop of lagtsDivide
// adds a zero perturbation for ever.
func lagtsWithin[T Float](t *testing.T, job int, a T, y []T) (tol T, info int) {
	t.Helper()
	within(t, func() { tol, info = Lagts(job, 1, []T{a}, nil, nil, nil, nil, y, 0) })
	return tol, info
}

// within runs f and fails the test, rather than hanging it, when f does not
// return in time.
func within(t *testing.T, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		f()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatalf("a call did not return")
	}
}

func lagtsPivots[T Float](t *testing.T) {
	sfmin := SafeMin[T]()
	den := sfmin / 2 // denormal in float32 too? sfmin is normal; half of it is denormal
	huge := T(1e30)
	if bits64[T]() {
		huge = T(math.Pow(10, 300))
	}
	type tc struct {
		a, y T
		fail bool // fails for job > 0
	}
	for _, c := range []tc{
		{2, 1, false},
		{den, sfmin * 4, false}, // scaled by bignum, finite quotient
		{0, 1, true},
		{den, 1, true},         // temp*sfmin > |a|
		{T(1e-20), huge, true}, // |temp| > |a|*bignum
		{T(-1e-20), huge, true},
	} {
		for _, job := range []int{1, 2, -1, -2} {
			y := []T{c.y}
			tol, info := lagtsWithin(t, job, c.a, y)
			if job > 0 {
				if (info != 0) != c.fail || (info != 0 && info != 1) {
					t.Fatalf("a=%v y=%v job=%d: info %d", c.a, c.y, job, info)
				}
				if tol != 0 {
					t.Fatalf("job %d changed tol to %v", job, tol)
				}
				continue
			}
			if info != 0 || math.IsNaN(float64(y[0])) || math.IsInf(float64(y[0]), 0) {
				t.Fatalf("a=%v y=%v job=%d: info %d y %v", c.a, c.y, job, info, y[0])
			}
			if !c.fail && c.a != 0 {
				// No perturbation: the plain quotient (the scaled one for a denormal
				// pivot, equal up to rounding).
				want := float64(c.y) / float64(c.a)
				if math.Abs(float64(y[0])-want) > 1e-6*math.Abs(want) {
					t.Fatalf("a=%v y=%v job=%d: %v, want %v", c.a, c.y, job, y[0], want)
				}
			} else if c.a < 0 && y[0] > 0 {
				// The perturbation has the sign of the pivot.
				t.Fatalf("a=%v y=%v job=%d: perturbation lost the sign: %v", c.a, c.y, job, y[0])
			}
		}
	}
	// A given positive tol is used as it is, and returned.
	y := []T{1}
	if tol, _ := Lagts(-1, 1, []T{0}, nil, nil, nil, nil, y, 0.5); tol != 0.5 || y[0] != 1/T(0.5) {
		t.Fatalf("tol 0.5: %v %v", tol, y)
	}
	// An all-zero factor has tol = eps.
	y = []T{1}
	if tol, _ := Lagts(-2, 1, []T{0}, nil, nil, nil, nil, y, 0); tol != epsRound[T]() {
		t.Fatalf("zero factor: tol %v", tol)
	}
}
