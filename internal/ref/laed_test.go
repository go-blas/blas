package ref

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
)

func bg() *big.Float { return new(big.Float).SetPrec(oracle.Prec) }

// secularRoot is the root of f(x) = 1 + rho * sum z_j^2 / (d_j - x) in (lo, hi),
// by bisection in 256 bits: f increases from -Inf at lo = d_i to +Inf at hi = d_i+1
// (or to its value at d_n + rho*||z||^2, positive, for the last root).
func secularRoot[T Float](d, z []T, rho T, i int) *big.Float {
	n := len(d)
	f := func(x *big.Float) int {
		s := bg()
		for j := 0; j < n; j++ {
			t := bg().Mul(oracle.B(z[j]), oracle.B(z[j]))
			t.Quo(t, bg().Sub(oracle.B(d[j]), x))
			s.Add(s, t)
		}
		s.Mul(s, oracle.B(rho))
		s.Add(s, bg().SetInt64(1))
		return s.Sign()
	}
	lo := oracle.B(d[i])
	var hi *big.Float
	if i < n-1 {
		hi = oracle.B(d[i+1])
	} else {
		zz := bg()
		for j := range z {
			zz.Add(zz, bg().Mul(oracle.B(z[j]), oracle.B(z[j])))
		}
		hi = bg().Add(lo, bg().Mul(oracle.B(rho), zz))
	}
	half := bg().SetFloat64(0.5)
	for it := 0; it < 300; it++ {
		mid := bg().Mul(bg().Add(lo, hi), half)
		if mid.Cmp(lo) == 0 || mid.Cmp(hi) == 0 {
			break
		}
		if f(mid) < 0 {
			lo = mid
		} else {
			hi = mid
		}
	}
	return bg().Mul(bg().Add(lo, hi), half)
}

// secularData returns d ascending and distinct, z of unit norm and no zero entry,
// rho > 0, of a family: the data Laed4 receives after Laed2's deflation.
func secularData[T Float](kind string, n int, rng *rand.Rand) (d, z []T, rho T) {
	d, z = make([]T, n), make([]T, n)
	var nz float64
	zf := make([]float64, n)
	for j := range zf {
		zf[j] = 0.2 + rng.Float64()
		nz += zf[j] * zf[j]
	}
	x := -1.0
	for j := range d {
		switch kind {
		case "uniform":
			x += 0.05 + rng.Float64()
		case "clustered":
			x += 1e-3 * (1 + rng.Float64())
			if j%4 == 3 {
				x += 0.5
			}
		case "tinyz":
			x += 0.05 + rng.Float64()
			if j%3 == 1 {
				zf[j] = 1e-4 * (1 + rng.Float64())
			}
		case "wide":
			x += 10 * (0.05 + rng.Float64())
		}
		d[j] = T(x)
	}
	nz = 0
	for _, v := range zf {
		nz += v * v
	}
	for j := range z {
		z[j] = T(zf[j] / math.Sqrt(nz))
	}
	rho = T(0.1 + 3*rng.Float64())
	if kind == "wide" {
		rho = T(0.5 + 30*rng.Float64())
	}
	return d, z, rho
}

// laed4K is the constant of the bound on the root of Laed4, |lambda - root| <=
// gamma_k (max|d(j)|, |d(n)|+rho): tested, not proved, at least 4 times the worst
// ratio measured (logged), the 8 of the reference's stopping test eps*erretm
// (erretm sums 8 |phi+psi| and the iterates) being the first term of it.
const laed4K = 64

func TestLaed4Bisection(t *testing.T) {
	t.Run("float64", laed4Bisection[float64])
	t.Run("float32", laed4Bisection[float32])
}

func laed4Bisection[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	worst := 0.0
	for _, kind := range []string{"uniform", "clustered", "tinyz", "wide"} {
		for _, n := range []int{1, 2, 3, 4, 5, 8, 13} {
			for rep := 0; rep < 6; rep++ {
				d, z, rho := secularData[T](kind, n, rng)
				if n == 1 {
					z[0] = 1
				}
				var dmax float64
				for _, v := range d {
					dmax = max(dmax, math.Abs(float64(v)))
				}
				// The roots lie in [d(1), d(n)+rho]: the scale of the bound is the largest
				// of |d(j)| and |d(n)|+rho (the brief's gamma_8 max|d(j)| holds when rho
				// is small against the d(j); here rho is not).
				dmax = max(dmax, math.Abs(float64(d[n-1]))+float64(rho))
				for i := 0; i < n; i++ {
					delta := make([]T, n)
					lam, info := Laed4(n, i+1, d, z, delta, rho)
					if info != 0 {
						t.Fatalf("%s n=%d i=%d: info %d", kind, n, i+1, info)
					}
					root := secularRoot(d, z, rho, i)
					if n == 1 {
						root = bg().Add(oracle.B(d[0]), bg().Mul(oracle.B(rho), bg().Mul(oracle.B(z[0]), oracle.B(z[0]))))
					}
					diff, _ := bg().Sub(oracle.B(lam), root).Float64()
					lim, _ := bg().Mul(oracle.Gamma[T](laed4K), bg().SetFloat64(dmax)).Float64()
					if r := math.Abs(diff) / lim; r > worst {
						worst = r
					}
					if math.Abs(diff) > lim {
						t.Fatalf("%s n=%d i=%d: |lambda-root| = %g > laed4K scale = %g", kind, n, i+1, diff, lim)
					}
					// delta(j) = d(j) - lambda, rounded (for n = 2 it is the normalised
					// eigenvector, Laed5's output, and for n = 1 it is 1).
					for j := 0; j < n && n > 2; j++ {
						if want := float64(d[j]) - float64(lam); math.Abs(float64(delta[j])-want) > 8*oracle.U[T]()*(math.Abs(float64(d[j]))+math.Abs(float64(lam))) {
							t.Fatalf("%s n=%d i=%d: delta(%d) = %g, d-lambda = %g", kind, n, i+1, j+1, delta[j], want)
						}
					}
				}
			}
		}
	}
	t.Logf("worst |lambda-root| / (laed4K eps max(|d_j|, |d_n|+rho)) = %.3g", worst)
}

// TestLaed4NoConvergence: with the iteration limits at 0 the iterations of the two
// branches (i = n and i < n) give up, and so does Laed6: INFO is 1.
func TestLaed4NoConvergence(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	d, z, rho := secularData[float64]("uniform", 6, rng)
	delta := make([]float64, 6)
	old4, old6 := MaxItLaed4, MaxItLaed6
	defer func() { MaxItLaed4, MaxItLaed6 = old4, old6 }()
	MaxItLaed4 = 0
	for _, i := range []int{1, 3, 6} {
		if _, info := Laed4(6, i, d, z, delta, rho); info != 1 {
			t.Fatalf("laed4 i=%d with no iterations: info %d, want 1", i, info)
		}
	}
	MaxItLaed4 = old4
	MaxItLaed6 = 0
	seen := 0
	for _, kind := range []string{"uniform", "clustered", "tinyz", "wide"} {
		for rep := 0; rep < 40; rep++ {
			n := 3 + rep%9
			d, z, rho := secularData[float64](kind, n, rng)
			for i := 1; i <= n; i++ {
				_, info := Laed4(n, i, d, z, make([]float64, n), rho)
				if info == 1 {
					seen++
				}
			}
		}
	}
	if seen == 0 {
		t.Fatal("laed6 never failed with no iterations")
	}
}

// SyevdOrmNB follows dormql.f: NB = (LLWRK2-TSIZE)/n below the workspace of the
// blocked code (n = 79: 30), unblocked while that is under 2 (n = 34), and 32 above
// (n = 80) or when n-1 <= 32 anyway.
func TestSyevdOrmNB(t *testing.T) {
	for _, c := range []struct{ n, want int }{{33, 32}, {79, 30}, {80, 32}, {200, 32}} {
		if got := SyevdOrmNB(c.n); got != c.want {
			t.Errorf("SyevdOrmNB(%d) = %d, want %d", c.n, got, c.want)
		}
	}
	if got := SyevdOrmNB(34); got >= 2 {
		t.Errorf("SyevdOrmNB(34) = %d, want unblocked (< 2)", got)
	}
}

// A NaN f is not "ABS(F).LE.ZERO" (dlaed6.f:313): the reference iterates and
// never converges, info 1.
func TestLaed6NaNF(t *testing.T) {
	d := []float64{1, 2, 3}
	z := []float64{0.5, 0.5, 0.7}
	nan := math.NaN()
	for _, org := range []bool{true, false} {
		if _, info := Laed6(1, org, 0.7, d, z, nan); info != 1 {
			t.Fatalf("laed6 orgati=%v finit NaN: info %d, want 1", org, info)
		}
	}
}

func TestLaed6NoConvergence(t *testing.T) {
	old6 := MaxItLaed6
	defer func() { MaxItLaed6 = old6 }()
	d := []float64{1, 2, 3}
	z := []float64{0.5, 0.5, 0.7}
	MaxItLaed6 = 0
	for _, org := range []bool{true, false} {
		if _, info := Laed6(1, org, 0.7, d, z, 0.3); info != 1 {
			t.Fatalf("laed6 orgati=%v with no iterations: info %d, want 1", org, info)
		}
	}
}
