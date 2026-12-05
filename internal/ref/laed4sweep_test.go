package ref

import (
	"math"
	"math/rand/v2"
	"testing"
)

// roughSecular returns the data of a secular equation whose spacings, weights and
// rho span many orders of magnitude: the rounding-edge branches of Laed4 and Laed6
// (the interpolation on three poles, the bisection fallbacks, the scaling of Laed6)
// are reached by such data and rarely by the benign families of secularData.
func roughSecular[T Float](n int, rng *rand.Rand) (d, z []T, rho T) {
	d, z = make([]T, n), make([]T, n)
	logu := func(lo, hi float64) float64 { return math.Pow(10, lo+(hi-lo)*rng.Float64()) }
	x := -1 + 2*rng.Float64()
	zf := make([]float64, n)
	var nz float64
	for j := range d {
		if j > 0 {
			x += logu(-9, 0.5)
		}
		d[j] = T(x)
		if j > 0 && d[j] <= d[j-1] {
			d[j] = T(math.Nextafter(float64(d[j-1]), math.Inf(1)))
			if d[j] <= d[j-1] {
				d[j] = d[j-1] * T(1+1e-6)
			}
			x = float64(d[j])
		}
		zf[j] = logu(-8, 0)
		nz += zf[j] * zf[j]
	}
	for j := range z {
		z[j] = T(zf[j] / math.Sqrt(nz))
		if z[j] == 0 {
			z[j] = T(1e-30)
		}
	}
	return d, z, T(logu(-6, 1.5))
}

// TestLaed4Dyadic runs Laed4 on data of dyadic rationals (a grid of quarters for d,
// powers of two for z and rho), on which the products and sums of the iteration are
// exact and cancel to exactly zero: the branches taken only for a zero denominator
// (c = 0, a = 0) are reached by such data and not by random data. Z is not
// normalised (Laed4 does not need it to terminate); whatever INFO it returns, it
// terminates.
func TestLaed4Dyadic(t *testing.T) {
	t.Run("float64", laed4Dyadic[float64])
	t.Run("float32", laed4Dyadic[float32])
}

func laed4Dyadic[T Float](t *testing.T) {
	// Every d(1) < ... < d(n) on a grid of eighths, z and rho powers of two.
	zs := []float64{0.25, 0.5, 1, 2}
	rhos := []float64{0.25, 0.5, 1, 2, 4}
	grids := [][2]int{{3, 4}, {4, 4}, {3, 8}, {5, 2}, {6, 2}} // order, grid steps per unit
	if testing.Short() {
		// The -race lanes run -short: the full sweep is 15 million Laed4 calls
		// ({4,4} alone is half; 700 s of the 1670 s of internal/ref on
		// Windows). The 100% gate needs {3,4} for most branches and {4,4} for
		// one block only (laed.go, the Li Ren-Cang step of the last root), so
		// there {4,4} runs the last root alone. The full sweep runs on the
		// lanes that are not -short.
		grids = [][2]int{{3, 4}, {4, 4}}
	}
	for _, g := range grids {
		n, steps := g[0], g[1]
		first := 1
		if testing.Short() && n == 4 && steps == 4 {
			first = n
		}
		d, z, delta := make([]T, n), make([]T, n), make([]T, n)
		var gridD func(j int, last int)
		var gridZ func(j int, rho T)
		gridZ = func(j int, rho T) {
			if j == n {
				for i := first; i <= n; i++ {
					Laed4(n, i, d, z, delta, rho)
				}
				return
			}
			for _, v := range zs {
				z[j] = T(v)
				gridZ(j+1, rho)
			}
		}
		gridD = func(j int, last int) {
			if j == n {
				for _, r := range rhos {
					gridZ(0, T(r))
				}
				return
			}
			for k := last + 1; k <= 3*steps; k++ {
				d[j] = T(float64(k) / float64(steps))
				gridD(j+1, k)
			}
		}
		gridD(0, -1)
	}
}

func TestLaed4A0(t *testing.T) {
	if got := laed4A0(3.0, true, 1, 2, 3, 4, 5); got != 3 {
		t.Fatalf("a <> 0: %g", got)
	}
	if got := laed4A0(0.0, true, 1, 2, 3, 4, 5); got != 1+16*5 {
		t.Fatalf("orgati: %g", got)
	}
	if got := laed4A0(0.0, false, 1, 2, 3, 4, 5); got != 4+9*5 {
		t.Fatalf("not orgati: %g", got)
	}
}

// TestLaed6Scaling: when the distance of the origin to the poles is below SMALL1
// (and above SMALL2 or not), Laed6 scales d and z up and the root back down.
func TestLaed6Scaling(t *testing.T) {
	t.Run("float64", laed6Scaling[float64])
	t.Run("float32", laed6Scaling[float32])
}

func laed6Scaling[T Float](t *testing.T) {
	sm1 := small1[T]()
	for _, f := range []T{1 / 4.0, 1 / 4e9, 1 / 4e18} { // above SMALL2, around it, below
		for _, org := range []bool{true, false} {
			x := T(sm1 * f)
			d := []T{-1, x, 2 * x}
			z := []T{0.5, 0.5, 0.5}
			if _, info := Laed6(1, org, 0.3, d, z, 0.7); info > 1 || info < 0 {
				t.Fatalf("info %d", info)
			}
		}
	}
}

// TestLaed4Rough runs Laed4 on rough data: whatever INFO it returns, it terminates,
// and when INFO is 0 the root lies in its interval (d(i), d(i+1)) up to rounding.
func TestLaed4Rough(t *testing.T) {
	t.Run("float64", laed4Rough[float64])
	t.Run("float32", laed4Rough[float32])
}

func laed4Rough[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(31, 32))
	rounds := 600000
	if testing.Short() {
		rounds = 300000
	}
	for r := 0; r < rounds; r++ {
		n := 3 + r%10
		d, z, rho := roughSecular[T](n, rng)
		delta := make([]T, n)
		for i := 1; i <= n; i++ {
			lam, info := Laed4(n, i, d, z, delta, rho)
			if info != 0 {
				continue
			}
			lo := float64(d[i-1])
			hi := float64(d[n-1]) + float64(rho)
			if i < n {
				hi = float64(d[i])
			}
			slack := 64 * float64(epsRound[T]()) * (math.Abs(lo) + math.Abs(hi) + 1)
			if float64(lam) < lo-slack || float64(lam) > hi+slack || math.IsNaN(float64(lam)) {
				t.Fatalf("round %d n=%d i=%d: root %g outside [%g, %g]", r, n, i, lam, lo, hi)
			}
		}
	}
}

// TestLaed4Laed6Failure makes Laed6 fail at once (no iteration allowed) and checks
// that Laed4 reports the failure as its own INFO instead of using the unconverged
// step: whenever the failing Laed6 changes the outcome of Laed4, INFO must be set.
func TestLaed4Laed6Failure(t *testing.T) {
	t.Run("float64", laed4Laed6Failure[float64])
	t.Run("float32", laed4Laed6Failure[float32])
}

func laed4Laed6Failure[T Float](t *testing.T) {
	defer func(old int) { MaxItLaed6 = old }(MaxItLaed6)
	rng := rand.New(rand.NewPCG(33, 34))
	changed := 0
	for r := 0; r < 100000; r++ {
		n := 3 + r%10
		d, z, rho := roughSecular[T](n, rng)
		delta := make([]T, n)
		for i := 1; i <= n; i++ {
			MaxItLaed6 = 40
			lam0, info0 := Laed4(n, i, d, z, delta, rho)
			MaxItLaed6 = 0
			lam1, info1 := Laed4(n, i, d, z, delta, rho)
			if info0 == 0 && (lam0 != lam1 || info1 != 0) {
				changed++
				if info1 == 0 {
					t.Fatalf("round %d n=%d i=%d: Laed6 failed but Laed4 reports INFO 0", r, n, i)
				}
			}
		}
	}
	if changed == 0 {
		t.Fatal("no case reached Laed6")
	}
	t.Logf("%d cases where a failing Laed6 changed the outcome", changed)
}
