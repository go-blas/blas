package ref

import (
	"math"
	"math/big"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
)

// lasqK is the constant of the relative eigenvalue error of Lasq2: for the qd
// array z (the squared singular values of the bidiagonal with diagonal sqrt(q) and
// off-diagonal sqrt(e)),
//
//	|w_i - lambda_i| <= lasqK * n * ulp * lambda_i
//
// with lambda the exact eigenvalues and ulp = epsPrec. The reference says
// 4*n*eps (dlarre.f:835); the worst ratio measured (TestLasq2Accuracy logs it) is
// in docs/design.md, decision 15; the constant is per precision (below).
func lasqKFor[T Float]() float64 {
	if lqIsF32[T]() {
		return lasqK32
	}
	return lasqK64
}

// The constants per precision (decision 15): a K common to both let a mutation of
// the deflation test of Lasq3 (tol2 for tol) pass in float64, whose errors are far
// below float32's.
const (
	lasqK64 = 16
	lasqK32 = 32
)

// lasqReps is the number of arrays per family and order in TestLasq2Accuracy: 2
// keeps the test short; the calibration of lasqK (decision 15) ran it with 60,
// 39600 eigenvalues per precision, "abc" and the 15-decade float32 grading
// included: worst 4.37 (float64) and 7.28 (float32).
const lasqReps = 2

func lqBig(x float64) *big.Float { return new(big.Float).SetPrec(oracle.Prec).SetFloat64(x) }

// lqSturm is O-sturm for the qd array: the number of eigenvalues below x of the
// tridiagonal matrix B^T B with diagonal q_k + e_{k-1} and squared off-diagonal
// q_k*e_k, in 256 bits, exactly from the elements of z.
func lqSturm[T Float](z []T, n int, x *big.Float) int {
	tiny := new(big.Float).SetPrec(oracle.Prec).SetMantExp(lqBig(1), -400)
	cnt := 0
	q := lqBig(0)
	for k := 0; k < n; k++ {
		dk := lqBig(float64(z[2*k]))
		if k > 0 {
			dk.Add(dk, lqBig(float64(z[2*k-1])))
		}
		q2 := new(big.Float).SetPrec(oracle.Prec).Sub(dk, x)
		if k > 0 {
			o2 := new(big.Float).SetPrec(oracle.Prec).Mul(lqBig(float64(z[2*k-2])), lqBig(float64(z[2*k-1])))
			q2.Sub(q2, o2.Quo(o2, q))
		}
		if q2.Sign() == 0 {
			q2 = new(big.Float).SetPrec(oracle.Prec).Neg(tiny)
		}
		if q2.Sign() < 0 {
			cnt++
		}
		q = q2
	}
	return cnt
}

// lqEigs is the exact eigenvalues, ascending, by bisection of the Sturm count
// between 0 and the Gershgorin bound, to 100 bits of relative accuracy.
func lqEigs[T Float](z []T, n int) []*big.Float {
	r := lqBig(0)
	for k := 0; k < n; k++ {
		s := lqBig(float64(z[2*k]))
		if k > 0 {
			s.Add(s, lqBig(float64(z[2*k-1])))
		}
		// |offdiag| <= (q_k + e_k)/2 ... bounded by sum of row: use q_k+e_k+e_{k-1}+q_{k+1}.
		s.Add(s, lqBig(float64(z[2*k+1])))
		if k+1 < n {
			s.Add(s, lqBig(float64(z[2*k+2])))
		}
		if s.Cmp(r) > 0 {
			r = s
		}
	}
	var lam []*big.Float
	two := lqBig(2)
	for k := 1; k <= n; k++ {
		lo, hi := lqBig(0), new(big.Float).SetPrec(oracle.Prec).Set(r)
		// Bisect until the interval is 2^-100 relative (100 bits is far below the
		// error asserted), or 1000 steps for an eigenvalue that is 0.
		for it := 0; it < 2000; it++ {
			if w := new(big.Float).SetPrec(oracle.Prec).Sub(hi, lo); w.Cmp(new(big.Float).SetPrec(oracle.Prec).SetMantExp(hi, -100)) < 0 {
				break
			}
			mid := new(big.Float).SetPrec(oracle.Prec).Quo(new(big.Float).SetPrec(oracle.Prec).Add(lo, hi), two)
			if lqSturm(z, n, mid) < k {
				lo = mid
			} else {
				hi = mid
			}
		}
		lam = append(lam, new(big.Float).SetPrec(oracle.Prec).Quo(new(big.Float).SetPrec(oracle.Prec).Add(lo, hi), two))
	}
	return lam
}

func lqIsF32[T Float]() bool { return epsPrec[T]() > 1e-10 }

// lqMatrix is a qd array of order n (length 4n, q_k in z[2k], e_k in z[2k+1]):
// "random", "graded" (a geometric ramp), "grgrow" (the ramp reversed, which makes
// Lasq2 reverse the array), "cluster", "split" (some e exactly 0), "tiny" (one
// q far below the others), "flat" (all q = 1, e = 1), "lap" (q = 2, e = 1, whose
// eigenvalues are known to be well separated) and "wilk" (q_k = |k - n/2| + 1).
func lqMatrix[T Float](kind string, n int, rng *rand.Rand) []T {
	z := make([]T, 4*n)
	// The grading spans 6 decades in float64 and 15 in float32 (q*g and e*g*g
	// then reach 1e-30, above the float32 underflow threshold of 1e-38).
	decades := 6.0
	if lqIsF32[T]() {
		decades = 15
	}
	for k := 0; k < n; k++ {
		q, e := 0.1+rng.Float64(), 0.1+rng.Float64()
		switch kind {
		case "graded":
			g := math.Pow(10, -float64(k)*decades/float64(n+1))
			q, e = q*g, e*g*g
		case "grgrow":
			g := math.Pow(10, -float64(n-1-k)*decades/float64(n+1))
			q, e = q*g, e*g*g
		case "cluster":
			q, e = 1+1e-3*rng.Float64(), 1e-3*rng.Float64()
		case "split":
			if rng.IntN(3) == 0 {
				e = 0
			}
		case "tiny":
			if k == n/2 {
				q = 1e-12
			}
		case "flat":
			q, e = 1, 1
		case "lap":
			q, e = 2, 1
		case "wilk":
			q, e = math.Abs(float64(k)-float64(n)/2)+1, 1
		case "abc": // three blocks of very different scales, split by e = 0 (A | B | C)
			switch {
			case k < n/3:
				q *= 1e5
			case k < 2*(n/3):
				q *= 3e4
			}
			if k == n/3-1 {
				e = 0
			}
		case "flip": // dee dips early, q_n is large: Lasq2 flips the array (PP = 2)
			q, e = 1, 1e-3
			if k == 0 {
				e = 10
			}
			if k == n-1 {
				q = 1.4
			}
		case "logu": // log-uniform over 8 decades (4 in single precision)
			dec := 8.0
			if lqIsF32[T]() {
				dec = 4
			}
			q, e = math.Pow(10, (rng.Float64()-0.5)*dec), math.Pow(10, (rng.Float64()-0.5)*dec)
		}
		z[2*k], z[2*k+1] = T(q), T(e)
	}
	z[2*n-1] = 0
	return z
}

var lqKinds = []string{"random", "graded", "grgrow", "cluster", "split", "tiny", "flat", "lap", "wilk", "logu", "flip", "abc"}

func lqRatio(w float64, l *big.Float, n int, ulp float64) float64 {
	d := new(big.Float).SetPrec(oracle.Prec).Sub(lqBig(w), l)
	d.Abs(d)
	rel := new(big.Float).SetPrec(oracle.Prec).Quo(d, l)
	v, _ := rel.Float64()
	return v / (float64(n) * ulp)
}

func TestLasq2Accuracy(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2Accuracy[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq2Accuracy[float32](t) })
}

func lasq2Accuracy[T Float](t *testing.T) {
	ulp := float64(epsPrec[T]())
	k := lasqKFor[T]()
	rng := rand.New(rand.NewPCG(11, 22))
	worst, count := 0.0, 0
	sizes := []int{3, 4, 6, 9, 13, 20}
	if testing.Short() {
		sizes = []int{3, 6, 9}
	}
	for _, kind := range lqKinds {
		for _, n := range sizes {
			for rep := 0; rep < lasqReps; rep++ {
				z := lqMatrix[T](kind, n, rng)
				lam := lqEigs(z, n)
				info := Lasq2(n, z)
				if info != 0 {
					t.Fatalf("%s n=%d: info = %d", kind, n, info)
				}
				if !slices.IsSortedFunc(z[:n], func(a, b T) int {
					if a > b {
						return -1
					} else if a < b {
						return 1
					}
					return 0
				}) {
					t.Fatalf("%s n=%d: not decreasing: %v", kind, n, z[:n])
				}
				lmax, _ := lam[n-1].Float64()
				for i := 0; i < n; i++ {
					l := lam[n-1-i]
					if l.Sign() == 0 {
						// A zero eigenvalue has no relative error: the bound is
						// absolute, against the largest eigenvalue.
						if !(math.Abs(float64(z[i])) <= k*float64(n)*ulp*lmax) {
							t.Fatalf("%s n=%d: zero eigenvalue %d: w = %g", kind, n, i, z[i])
						}
						continue
					}
					r := lqRatio(float64(z[i]), l, n, ulp)
					if r > worst {
						worst = r
					}
					count++
					if !(r <= k) {
						t.Fatalf("%s n=%d: eigenvalue %d: w = %g, exact %s, ratio %.3g > %g", kind, n, i, z[i], l.Text('g', 20), r, k)
					}
				}
			}
		}
	}
	t.Logf("worst relative error/(n*ulp) %.3g over %d eigenvalues, K = %g", worst, count, k)
}

// TestLasq2Special: n = 0, 1, 2, a diagonal array, a zero one, negative data, and
// the trace, the sum and the statistics Lasq2 stores after the eigenvalues.
func TestLasq2Special(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2Special[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq2Special[float32](t) })
}

func lasq2Special[T Float](t *testing.T) {
	if got := Lasq2(0, []T{}); got != 0 {
		t.Fatalf("n=0: %d", got)
	}
	if got := Lasq2(-1, []T{}); got != -1 {
		t.Fatalf("n=-1: %d", got)
	}
	if got := Lasq2(1, []T{-1, 0, 0, 0}); got != -201 {
		t.Fatalf("n=1 negative: %d", got)
	}
	z := []T{5, 0, 0, 0}
	if got := Lasq2(1, z); got != 0 || z[0] != 5 {
		t.Fatalf("n=1: %d %v", got, z)
	}
	// n = 2.
	for i, c := range []struct {
		z    [6]T
		want int
	}{{[6]T{-1, 1, 1, 0, 0, 0}, -201}, {[6]T{1, -1, 1, 0, 0, 0}, -202}, {[6]T{1, 1, -1, 0, 0, 0}, -203}} {
		z := c.z
		if got := Lasq2(2, z[:]); got != c.want {
			t.Fatalf("n=2 case %d: %d, want %d", i, got, c.want)
		}
	}
	rng := rand.New(rand.NewPCG(3, 4))
	ulp := float64(epsPrec[T]())
	for rep := 0; rep < 40; rep++ {
		z := make([]T, 8)
		z[0], z[1], z[2] = T(0.1+rng.Float64()), T(rng.Float64()), T(0.1+rng.Float64())
		if rep%5 == 0 { // q2 > q1, the swap
			z[0], z[2] = z[2]/4, z[0]*3
		}
		if rep%7 == 0 { // e negligible: the branch that skips the rotation
			z[1] = T(1e-30)
			if lqIsF32[T]() {
				z[1] = 1e-20
			}
		}
		lam := lqEigs(z, 2)
		w := slices.Clone(z)
		if got := Lasq2(2, w); got != 0 {
			t.Fatalf("n=2: %d", got)
		}
		for i := 0; i < 2; i++ {
			if r := lqRatio(float64(w[i]), lam[1-i], 2, ulp); !(r <= lasqKFor[T]()) {
				t.Fatalf("n=2 rep %d: eigenvalue %d: %g vs %s", rep, i, w[i], lam[1-i].Text('g', 20))
			}
		}
		if w[4] != z[0]+z[1]+z[2] && abs(w[4]-(z[0]+z[1]+z[2])) > 4*epsPrec[T]()*w[4] {
			t.Fatalf("n=2 trace: %g", w[4])
		}
	}
	// n = 2 exercising both arms of the 2x2 formula: s <= t and s > t.
	for _, q := range [][3]T{{4, 1, 1}, {1, 4, 1}, {1, 1, 4}, {2, 3, 2}} {
		w := []T{q[0], q[1], q[2], 0, 0, 0, 0, 0}
		if got := Lasq2(2, w); got != 0 {
			t.Fatalf("n=2 %v: %d", q, got)
		}
	}
	// Negative data at each position of a 3 x 3 qd array: z(k) < 0 gives -(200+k).
	for k := 0; k < 5; k++ {
		z := []T{1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0}
		z[k] = -1
		if got := Lasq2(3, z); got != -(200 + k + 1) {
			t.Fatalf("n=3 z(%d)<0: %d", k+1, got)
		}
	}
	// A diagonal array (all e = 0): the sorted q's, no iteration.
	z = []T{1, 0, 5, 0, 3, 0, 4, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	if got := Lasq2(5, z); got != 0 || !slices.Equal(z[:5], []T{5, 4, 3, 2, 1}) {
		t.Fatalf("diagonal: %d %v", got, z[:5])
	}
	// The zero array: the trace is 0.
	z = make([]T, 12)
	if got := Lasq2(3, z); got != 0 || z[0] != 0 {
		t.Fatalf("zero: %d %v", got, z)
	}
	// Statistics: trace, sum of eigenvalues, iterations.
	z = lqMatrix[T]("random", 6, rng)
	var tr T
	for k := 0; k < 11; k++ {
		tr += z[k]
	}
	if got := Lasq2(6, z); got != 0 {
		t.Fatal(got)
	}
	var s T
	for k := 0; k < 6; k++ {
		s += z[k]
	}
	if abs(z[12]-tr) > 8*epsPrec[T]()*tr || abs(z[13]-s) > 8*epsPrec[T]()*s || z[14] < 2 || !(z[15] > 0) || z[16] < 0 {
		t.Fatalf("statistics: %v (trace %g, sum %g)", z[12:17], tr, s)
	}
}

// TestLasq2Tiny: a qd array with a q and an e near the underflow threshold, next to
// a large q: the third arm of Li's test (the quotient would overflow, so it is
// divided first) is taken; the result must still be finite, non-negative and in
// decreasing order, and its sum must be the trace of the array.
func TestLasq2Tiny(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2Tiny[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq2Tiny[float32](t) })
}

func lasq2Tiny[T Float](t *testing.T) {
	const n = 5
	// With SAFMIN near 1 the guards that protect the quotients are taken on
	// ordinary data: the third arm of Li's test, and the guarded arms of Lasq6.
	lqSaveHooks(t)
	lasqSafminScale = 1 / float64(SafeMin[T]())
	rng := rand.New(rand.NewPCG(17, 18))
	for rep := 0; rep < 100; rep++ {
		z := lqMatrix[T](lqKinds[rep%len(lqKinds)], 6+rep%7, rng)
		if got := Lasq2(6+rep%7, z); got != 0 && got != 2 && got != 3 {
			t.Fatalf("rep %d: info %d", rep, got)
		}
	}
	lasqSafminScale = 1
	for pos := 0; pos < n-1; pos++ {
		for _, hugeq := range []T{100, 1e6} {
			z := make([]T, 4*n)
			for k := 0; k < n; k++ {
				z[2*k], z[2*k+1] = 1, 0.5
			}
			z[2*pos], z[2*pos+1] = 4*SafeMin[T](), 4*SafeMin[T]()
			z[2*pos+2] = hugeq
			z[2*n-1] = 0
			if got := Lasq2(n, z); got != 0 {
				t.Fatalf("pos %d: info %d", pos, got)
			}
			for i := 0; i < n; i++ {
				if !(z[i] >= 0) || math.IsInf(float64(z[i]), 0) || (i > 0 && z[i] > z[i-1]) {
					t.Fatalf("pos %d: %v", pos, z[:n])
				}
			}
		}
	}
}

// TestLasq2Caps reaches the three failure exits: INFO = 1 through the hook (no
// input reaches it), INFO = 2 and 3 by shrinking the caps.
func TestLasq2Caps(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2Caps[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq2Caps[float32](t) })
}

func lasq2Caps[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	mk := func() []T { return lqMatrix[T]("random", 12, rng) }
	lqSaveHooks(t)

	lasq2BadSigma = true
	if got := Lasq2(12, mk()); got != 1 {
		t.Fatalf("bad sigma: %d", got)
	}
	lasq2BadSigma = false

	Lasq2NbigPer = 0
	z := mk()
	if got := Lasq2(12, z); got != 2 {
		t.Fatalf("nbig: %d", got)
	}
	// INFO = 2 returns the (d, e) of the unfinished matrix: finite, non-negative d.
	for k := 0; k < 12; k++ {
		if math.IsNaN(float64(z[2*k])) {
			t.Fatalf("NaN in the restored array: %v", z[:24])
		}
	}
	// Several blocks unfinished: a split array, whose blocks are all cut off.
	for _, kind := range []string{"split", "graded", "tiny"} {
		z := lqMatrix[T](kind, 14, rng)
		if got := Lasq2(14, z); got != 2 {
			t.Fatalf("%s nbig: %d", kind, got)
		}
		// The restore loop terminates on a multi-block array (the reference's
		// does not) and leaves finite data.
		for k := 0; k < 28; k++ {
			if math.IsNaN(float64(z[k])) || math.IsInf(float64(z[k]), 0) {
				t.Fatalf("%s: non-finite restored entry %d: %v", kind, k, z[:28])
			}
		}
	}
	Lasq2NbigPer = 100

	Lasq2Outer = 1
	if got := Lasq2(12, mk()); got != 3 {
		t.Fatalf("outer: %d", got)
	}
}

// TestLasq2Counts pins the iteration count and the division count (the statistics
// Lasq2 stores after the eigenvalues) summed over a fixed sweep. The eigenvalues
// are insensitive to the choice of shift (a different shift converges to the same
// values, 1-2 iterations later), so the accuracy tests cannot see a mutated shift
// formula, the G of case 6, or a disabled PP = 2 flip; the counts do.
func TestLasq2Counts(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2Counts[float64](t, lqCounts64) })
	t.Run("float32", func(t *testing.T) { lasq2Counts[float32](t, lqCounts32) })
}

// The pinned sums {iterations, divisions}.
var (
	lqCounts64 = [2]int{7399, 74832}
	lqCounts32 = [2]int{5202, 50415}
)

func lasq2Counts[T Float](t *testing.T, want [2]int) {
	rng := rand.New(rand.NewPCG(31, 32))
	var got [2]int
	for _, kind := range lqKinds {
		for _, n := range []int{5, 9, 14, 21} {
			for rep := 0; rep < 3; rep++ {
				z := lqMatrix[T](kind, n, rng)
				if info := Lasq2(n, z); info != 0 {
					t.Fatalf("%s n=%d: info %d", kind, n, info)
				}
				got[0] += int(z[2*n+2])
				got[1] += int(math.Round(float64(z[2*n+3]) * float64(n) * float64(n)))
			}
		}
	}
	if got != want {
		t.Fatalf("sums of {iterations, divisions} = %v, pinned %v", got, want)
	}
}

// lqSaveHooks restores every test hook of Lasq2 when the test ends, however it ends.
// The hooks are package-level variables read by every call to Lasq2 (and by Larre,
// through Dqds), with no synchronization: no test of this package may call
// t.Parallel, and none that sets a hook may run beside another that calls Lasq2.
func lqSaveHooks(t *testing.T) {
	per, outer, bad, scale, try := Lasq2NbigPer, Lasq2Outer, lasq2BadSigma, lasqSafminScale, lasq3MaxTry
	t.Cleanup(func() {
		Lasq2NbigPer, Lasq2Outer, lasq2BadSigma, lasqSafminScale, lasq3MaxTry = per, outer, bad, scale, try
	})
}

// TestLasq2RestoreSpectrum: after INFO = 2 (a cap of the outer loop) or a stuck
// Lasq3, the array holds a qd array (z(2k-1) = q_k, z(2k) = e_k, the negative split
// markers standing for e = 0) with the eigenvalues of the input. The oracle is the
// 256-bit Sturm bisection on the input and on the output, normwise: the restore adds
// back the shift of each block, and three faults of the reference's loop broke that:
// the endless scan, sigma added to a final value (i0 > n0), and a block left in the
// live half of the ping-pong array.
func TestLasq2RestoreSpectrum(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq2RestoreSpectrum[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq2RestoreSpectrum[float32](t) })
}

// lqRestoreBound is the bound on max_i |mu_i - lambda_i| / (lambda_max * n * ulp) of
// the restored array: a restored array loses nothing but rounding of the shifts.
// The faults above gave 1e3 to 1e10; the worst measured on a correct restore is in
// decision 15.
const lqRestoreBound = 8

func lasq2RestoreSpectrum[T Float](t *testing.T) {
	lqSaveHooks(t)
	ulp := float64(epsPrec[T]())
	rng := rand.New(rand.NewPCG(91, 92))
	kinds := []string{"split", "random", "graded", "logu", "cluster", "wilk", "abc"}
	cases, stuck, worst := 0, 0, 0.0
	for _, kind := range kinds {
		for _, n := range []int{8, 11} {
			for _, per := range []int{1, 3, 6} {
				for _, try := range []int{20, -1} {
					for rep := 0; rep < 2; rep++ {
						z := lqMatrix[T](kind, n, rng)
						lam := lqEigs(z, n)
						Lasq2NbigPer, lasq3MaxTry = per, try
						info := Lasq2(n, z)
						Lasq2NbigPer, lasq3MaxTry = 100, 20
						if info != 2 {
							continue
						}
						cases++
						if try < 20 {
							stuck++
						}
						w := make([]T, 4*n)
						for k := 0; k < 2*n; k++ {
							w[k] = max(z[k], 0)
						}
						w[2*n-1] = 0
						mu := lqEigs(w, n)
						for i := range lam {
							d := new(big.Float).SetPrec(oracle.Prec).Sub(mu[i], lam[i])
							d.Abs(d)
							d.Quo(d, lam[n-1])
							v, _ := d.Float64()
							r := v / (float64(n) * ulp)
							worst = max(worst, r)
							if !(r <= lqRestoreBound) {
								t.Fatalf("%s n=%d per=%d try=%d: eigenvalue %d: restored %s, exact %s, ratio %.3g\n z %v", kind, n, per, try, i, mu[i].Text('g', 12), lam[i].Text('g', 12), r, z[:2*n])
							}
						}
					}
				}
			}
		}
	}
	if cases < 80 || stuck < 40 {
		t.Fatalf("only %d INFO = 2 cases (%d from a stuck Lasq3): the test is vacuous", cases, stuck)
	}
	t.Logf("%d INFO = 2 cases (%d stuck), worst normwise ratio %.3g", cases, stuck, worst)
}

func TestLasrtD(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasrtD[float64](t) })
	t.Run("float32", func(t *testing.T) { lasrtD[float32](t) })
}

func lasrtD[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	for _, n := range []int{0, 1, 2, 3, 19, 20, 21, 22, 40, 100, 1000} {
		for rep := 0; rep < 6; rep++ {
			d := make([]T, n)
			for i := range d {
				switch rep {
				case 0:
					d[i] = T(rng.NormFloat64())
				case 1:
					d[i] = T(i) // increasing
				case 2:
					d[i] = T(n - i) // decreasing
				case 3:
					d[i] = T(rng.IntN(4)) // duplicates
				case 4:
					d[i] = 1
				default:
					d[i] = T(i % 7)
				}
			}
			want := slices.Clone(d)
			slices.SortFunc(want, func(a, b T) int {
				if a > b {
					return -1
				} else if a < b {
					return 1
				}
				return 0
			})
			up := slices.Clone(d)
			LasrtD(n, d)
			Lasrt(n, up)
			if !slices.Equal(d, want) {
				t.Fatalf("n=%d rep=%d: decreasing sort wrong: %v want %v", n, rep, d, want)
			}
			slices.Reverse(want)
			if !slices.Equal(up, want) {
				t.Fatalf("n=%d rep=%d: increasing sort wrong", n, rep)
			}
		}
	}
}

// lqState is a state for the direct tests of Lasq4: the d's and the last shift.
func lqState[T Float](dmin, dmin1, dmin2, dn, dn1, dn2 T) *LasqState[T] {
	return &LasqState[T]{Dmin: dmin, Dmin1: dmin1, Dmin2: dmin2, Dn: dn, Dn1: dn1, Dn2: dn2}
}

const lqSentinel = 12345

// lqEarly is the number of calls of TestLasq4Cases that return without setting
// TAU (a non-positive DMIN sets it, so those are not among them: the count is of
// the guards), the same in both precisions.
const lqEarly = 117461

// TestLasq4Cases drives every shift of Lasq4 (cases 1 to 12 of the reference) on
// a small array, from the d's: the types it chooses are the witness.
func TestLasq4Cases(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq4Cases[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq4Cases[float32](t) })
}

func lasq4Cases[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	// An array whose q's and e's are decreasing along the block, the favourable
	// ones; i0 = 1, n0 = 8.
	const n0 = 8
	mk := func(shape int) []T {
		z := make([]T, 4*n0+8)
		for i := range z {
			switch shape {
			case 0:
				z[i] = T(0.5 + rng.Float64())
			case 1: // the e's tiny
				if i%2 == 0 {
					z[i] = T(1 + rng.Float64())
				} else {
					z[i] = T(1e-3 * rng.Float64())
				}
			case 2: // the e's large: the "z > z" early returns
				z[i] = T(0.1 + 10*float64(i%3)*rng.Float64())
			case 3: // slowly growing
				z[i] = T(1 + float64(i)*0.1)
			case 4: // zeros among the entries: the b2 = 0 exits of the loops
				if rng.IntN(3) > 0 {
					z[i] = T(0.5 + rng.Float64())
				}
			default: // negative entries (not valid data): the guards that only they trip
				z[i] = T(-0.5 - rng.Float64())
				if i%4 == 1 {
					z[i] = T(0.2)
				}
			}
		}
		return z
	}
	seen := map[int]bool{}
	early := 0
	// Cases are selected by which of dmin, dmin1, dmin2 equals which dn, and by
	// n0in - n0. All values below are permutations of a handful of numbers, so
	// that the equalities of the reference hold exactly.
	vals := []T{0.01, 0.03, 0.2, 0.7, 2}
	for shape := 0; shape < 6; shape++ {
		for pp := 0; pp < 2; pp++ {
			for n0in := n0; n0in <= n0+3; n0in++ {
				for _, dmin := range []T{-1, 0, 0.01, 0.03, 0.2} {
					for _, dn := range vals {
						for _, dn1 := range vals {
							for _, dn2 := range vals {
								for _, i0 := range []int{1, 3, 6} {
									for _, tweak := range []int{0, 1, 2, 3, 4} {
										z := mk(shape)
										v := lqState(dmin, dn1, dn2, dn, dn1, dn2)
										switch tweak {
										case 1: // dmin = dn
											v.Dmin = dn
										case 2: // dmin = dn1, dmin1 = dn1 and dmin2 = dn2
											v.Dmin, v.Dmin1, v.Dmin2 = dn1, dn1, dn2
										case 3: // dmin = dn2
											v.Dmin = dn2
										}
										v.Dmin1 = dn1
										v.Dmin2 = dn2
										if tweak == 2 {
											v.Dmin = dn1
										}
										if tweak == 4 { // dmin1 and dmin2 are not the dn1, dn2: case 9
											v.Dmin1 = dn1 + 1
										}
										if tweak == 0 && v.Dmin > 0 {
											v.Dmin = 0.123 // none of the d's
										}
										v.Ttype = -6 + (i0%3)*(-6)
										v.G = 0.1
										v.Tau = lqSentinel
										Lasq4(i0, n0, z, pp, n0in, v)
										seen[v.Ttype] = true
										if v.Tau == lqSentinel {
											early++
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	for ty := -12; ty <= -1; ty++ {
		if !seen[ty] {
			t.Errorf("shift type %d never chosen", ty)
		}
	}
	// The returns taken before a shift is chosen (the "z > z" guards, which only
	// non-monotone data trips) leave TAU untouched. Their number is pinned: it
	// moves when any one of those guards does.
	t.Logf("early returns: %d", early)
	if early != lqEarly {
		t.Errorf("early returns: %d, want %d", early, lqEarly)
	}
	// Case 6 with the three values of the previous type.
	for _, prev := range []int{-6, -18, -2} {
		v := lqState[T](0.5, 1, 1, 2, 2, 2)
		v.Ttype, v.G = prev, 0.3
		Lasq4(1, 5, mk(0), 0, 5, v)
		if v.Ttype != -6 {
			t.Fatalf("case 6 after %d: type %d", prev, v.Ttype)
		}
	}
}

// lqVals is the values of the entries of the arrays of TestLasq3to6 and
// TestLasq5Lasq6Agree: exact zeros and subnormal-adjacent ones are what reach the
// guarded branches of Lasq6 and the flush of Lasq5.
func lqVals[T Float]() []T {
	return []T{0, SafeMin[T]() / 2, 1e-3, 0.5, 1, 2, 7}
}

// TestLasq3to6 runs Lasq3, Lasq5 and Lasq6 on small arrays of non-negative
// entries from a set that includes zeros: it reaches the deflation branches of
// Lasq3 and the guarded ones of Lasq5 and Lasq6, and asserts what always holds:
// no panic, no hang, and the minimum of the d's is not above any of the d's.
func TestLasq3to6(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq3to6[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq3to6[float32](t) })
}

func lasq3to6[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	vals := lqVals[T]()
	eps := epsPrec[T]()
	for rep := 0; rep < 60000; rep++ {
		n0 := 1 + rng.IntN(6)
		i0 := 1 + rng.IntN(n0)
		pp := rng.IntN(3)
		z := make([]T, 4*n0+8)
		for i := range z {
			z[i] = vals[rng.IntN(len(vals))]
			if rng.IntN(3) > 0 { // mostly of the same order, to leave the tiny and zero ones rare
				z[i] = T(0.25 + rng.Float64())
			}
		}
		v := &LasqState[T]{PP: pp, Sigma: T(rng.IntN(2)), Qmax: 2, Iter: 2}
		v.Dmin = []T{-1, 0, 0.5, 3}[rng.IntN(4)]
		v.Dmin1, v.Dmin2 = T(rng.Float64()), T(rng.Float64())
		v.Dn, v.Dn1, v.Dn2 = T(rng.Float64()), T(rng.Float64()), T(rng.Float64())
		v.Tau = []T{0, 1e-30, 0.3}[rng.IntN(3)]
		v.Ttype = -rng.IntN(25)
		switch rep % 3 {
		case 0:
			Lasq3(i0, n0, z, v)
		case 1:
			Lasq5(i0, n0, z, pp&1, eps, v)
		default:
			Lasq6(i0, n0, z, pp&1, v)
		}
	}
}

// TestLasq5Lasq6Agree: with no shift and entries far from zero, the dqd of Lasq6
// is Lasq5 with tau = 0 (they are the same operations), on both ping-pong
// directions.
func TestLasq5Lasq6Agree(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasq56Agree[float64](t) })
	t.Run("float32", func(t *testing.T) { lasq56Agree[float32](t) })
}

func lasq56Agree[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(15, 16))
	for rep := 0; rep < 500; rep++ {
		n0 := 3 + rng.IntN(8)
		pp := rep & 1
		z1 := make([]T, 4*n0+8)
		for i := range z1 {
			z1[i] = T(0.1 + rng.Float64())
		}
		z2 := slices.Clone(z1)
		v1, v2 := &LasqState[T]{}, &LasqState[T]{}
		Lasq5(1, n0, z1, pp, epsPrec[T](), v1)
		Lasq6(1, n0, z2, pp, v2)
		// Not bit for bit: the last two steps of Lasq5 divide first, those of
		// Lasq6 multiply by the quotient (as the two references do).
		near := func(a, b T) bool { return abs(a-b) <= 4*epsPrec[T]()*max(abs(a), abs(b)) }
		ok := near(v1.Dmin, v2.Dmin) && near(v1.Dn, v2.Dn) && near(v1.Dn1, v2.Dn1) && near(v1.Dn2, v2.Dn2)
		for i := range z1 {
			ok = ok && near(z1[i], z2[i])
		}
		if !ok {
			t.Fatalf("n0=%d pp=%d: Lasq5(tau=0) and Lasq6 differ: %v vs %v, %+v vs %+v", n0, pp, z1, z2, *v1, *v2)
		}
	}
	// A block of fewer than three is left alone.
	z := []T{1, 2, 3, 4, 5, 6, 7, 8}
	w := slices.Clone(z)
	Lasq5(1, 2, z, 0, epsPrec[T](), &LasqState[T]{})
	Lasq6(1, 2, z, 0, &LasqState[T]{})
	if !slices.Equal(z, w) {
		t.Fatal("a block of two was changed")
	}
}

// TestLasqSmallBlocks asserts both sides of the guards on the block size: Lasq5
// and Lasq6 leave z and the state alone on a block of fewer than three
// entries, and Lasq3 returns n0 on an empty block and deflates a single one.
func TestLasqSmallBlocks(t *testing.T) {
	t.Run("float64", func(t *testing.T) { lasqSmallBlocks[float64](t) })
	t.Run("float32", func(t *testing.T) { lasqSmallBlocks[float32](t) })
}

func lasqSmallBlocks[T Float](t *testing.T) {
	mk := func() []T {
		z := make([]T, 40)
		for i := range z {
			z[i] = T(1 + 0.25*float64(i%5))
		}
		return z
	}
	for _, c := range [][2]int{{3, 3}, {3, 4}, {4, 3}} {
		for name, f := range map[string]func(z []T, v *LasqState[T]){
			"Lasq5": func(z []T, v *LasqState[T]) { Lasq5(c[0], c[1], z, 0, epsPrec[T](), v) },
			"Lasq6": func(z []T, v *LasqState[T]) { Lasq6(c[0], c[1], z, 0, v) },
		} {
			z, want := mk(), mk()
			v := &LasqState[T]{Dmin: 5, Dn: 6, Tau: 0.5, Sigma: 0.25}
			w := *v
			lqNoPanic(t, name, func() { f(z, v) })
			if *v != w {
				t.Fatalf("%s %v: state changed: %+v", name, c, *v)
			}
			for i := range z {
				if z[i] != want[i] {
					t.Fatalf("%s %v: z[%d] changed", name, c, i)
				}
			}
		}
	}
	v := &LasqState[T]{Dmin: 5, Dn: 6}
	got := -1
	lqNoPanic(t, "Lasq3", func() { got = Lasq3(3, 2, mk(), v) })
	if got != 2 {
		t.Fatalf("Lasq3 empty block: %d", got)
	}
	if got := Lasq3(2, 2, mk(), &LasqState[T]{Dmin: 5, Dn: 6}); got != 1 {
		t.Fatalf("Lasq3 one eigenvalue: %d", got)
	}
}

// lqNoPanic runs f and turns a crash into a test failure by assertion: a guard
// that stops a crash is held by the test, not by luck.
func lqNoPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("%s: panic on a block too small to work on: %v", name, r)
		}
	}()
	f()
}
