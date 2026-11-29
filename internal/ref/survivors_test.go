package ref

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestStedcSmallIsSteqr: for an order up to Smlsiz Stedc is Steqr, bit for bit (no
// scaling by the norm, which would change the last bits).
func TestStedcSmallIsSteqr(t *testing.T) {
	t.Run("float64", stedcSmallIsSteqr[float64])
	t.Run("float32", stedcSmallIsSteqr[float32])
}

func stedcSmallIsSteqr[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(61, 62))
	kn := RefKern[T]()
	for n := 2; n <= Smlsiz; n++ {
		for r := 0; r < 5; r++ {
			d0, e0 := stedcMatrix[T]("random", n, rng)
			d1, e1 := append([]T(nil), d0...), append([]T(nil), e0...)
			d2, e2 := append([]T(nil), d0...), append([]T(nil), e0...)
			z1, z2 := make([]T, n*n), make([]T, n*n)
			i1 := Stedc(kn, 2, n, d1, e1, z1, n)
			i2 := Steqr(2, n, d2, e2, z2, n)
			if i1 != i2 {
				t.Fatalf("n=%d: info %d vs %d", n, i1, i2)
			}
			for i := range d1 {
				if d1[i] != d2[i] {
					t.Fatalf("n=%d: d[%d] = %g vs %g", n, i, d1[i], d2[i])
				}
			}
			for i := range z1 {
				if z1[i] != z2[i] {
					t.Fatalf("n=%d: z[%d] = %g vs %g", n, i, z1[i], z2[i])
				}
			}
		}
	}
}

// TestStedcTrivialOrders: orders 0 and 1, for both icompz, touch nothing they should
// not and give the identity for n = 1.
func TestStedcTrivialOrders(t *testing.T) {
	t.Run("float64", stedcTrivialOrders[float64])
	t.Run("float32", stedcTrivialOrders[float32])
}

func stedcTrivialOrders[T Float](t *testing.T) {
	kn := RefKern[T]()
	for _, icompz := range []int{0, 2} {
		if info := Stedc(kn, icompz, 0, nil, nil, nil, 1); info != 0 {
			t.Fatalf("icompz %d n=0: info %d", icompz, info)
		}
		d, z := []T{-3}, []T{7}
		if info := Stedc(kn, icompz, 1, d, nil, z, 1); info != 0 || d[0] != -3 {
			t.Fatalf("icompz %d n=1: info %d d %v", icompz, info, d)
		}
		if want := map[int]T{0: 7, 2: 1}[icompz]; z[0] != want {
			t.Fatalf("icompz %d n=1: z %v, want %g", icompz, z, want)
		}
	}
}

// TestOrmtrOrderOne: Ormtr on a matrix of order 1 changes nothing and reads nothing
// of a and tau, whatever lda (a is one element long though lda is large).
func TestOrmtrOrderOne(t *testing.T) {
	t.Run("float64", ormtrOrderOne[float64])
	t.Run("float32", ormtrOrderOne[float32])
}

func ormtrOrderOne[T Float](t *testing.T) {
	kn := RefKern[T]()
	for _, left := range []bool{true, false} {
		for _, upper := range []bool{true, false} {
			for _, notran := range []bool{true, false} {
				m, n, ldc := 1, 3, 1
				if !left {
					m, n, ldc = 3, 1, 3
				}
				c := []T{1.5, -2.5, 3.5}
				Ormtr(kn, NBORM, left, upper, notran, m, n, make([]T, 1), 7, nil, c, ldc)
				if c[0] != 1.5 || c[1] != -2.5 || c[2] != 3.5 {
					t.Fatalf("left=%v upper=%v notran=%v: c = %v", left, upper, notran, c)
				}
			}
		}
	}
}

// TestSyevdOrderOne: the eigenvalue of a 1 x 1 matrix is its element exactly, however
// small or large (the scaling to the safe range, whose round trip changes the last
// bits, is not applied), and the vector is 1.
func TestSyevdOrderOne(t *testing.T) {
	t.Run("float64", syevdOrderOne[float64])
	t.Run("float32", syevdOrderOne[float32])
}

func syevdOrderOne[T Float](t *testing.T) {
	kn := RefKern[T]()
	rng := rand.New(rand.NewPCG(63, 64))
	maxe := 300.0
	big := 1e300
	if math.IsInf(float64(T(big)), 1) {
		maxe = 30
	}
	for r := 0; r < 4000; r++ {
		x := T((1 + rng.Float64()) * math.Pow(10, maxe*(2*rng.Float64()-1)))
		if r%2 == 1 {
			x = -x
		}
		for _, wantz := range []bool{false, true} {
			a, w := []T{x}, []T{0}
			if info := Syevd(kn, NBORM, wantz, r%3 == 0, 1, a, 1, w); info != 0 || w[0] != x {
				t.Fatalf("x=%g wantz=%v: info %d w %g", x, wantz, info, w[0])
			}
			if wantz && a[0] != 1 {
				t.Fatalf("x=%g: vector %g", x, a[0])
			}
		}
	}
}

// TestLaed4FirstTest: with no iteration allowed, Laed4 still succeeds for the roots
// found by the first evaluation (the convergence test before the loop), in both the
// branch of the last root and that of the others.
func TestLaed4FirstTest(t *testing.T) {
	t.Run("float64", laed4FirstTest[float64])
	t.Run("float32", laed4FirstTest[float32])
}

func laed4FirstTest[T Float](t *testing.T) {
	defer func(old int) { MaxItLaed4 = old }(MaxItLaed4)
	rng := rand.New(rand.NewPCG(65, 66))
	var last, other int
	for r := 0; r < 50000; r++ {
		n := 3 + r%10
		d, z, rho := roughSecular[T](n, rng)
		delta := make([]T, n)
		for i := 1; i <= n; i++ {
			MaxItLaed4 = 0
			lam0, info0 := Laed4(n, i, d, z, delta, rho)
			if info0 != 0 {
				continue
			}
			MaxItLaed4 = 30
			lam1, info1 := Laed4(n, i, d, z, delta, rho)
			if info1 != 0 || lam0 != lam1 {
				t.Fatalf("n=%d i=%d: %g (first test) vs %g (iterated, info %d)", n, i, lam0, lam1, info1)
			}
			if i == n {
				last++
			} else {
				other++
			}
		}
	}
	if last == 0 || other == 0 {
		t.Fatalf("roots converged by the first test: last %d, others %d", last, other)
	}
	t.Logf("first test: last %d, others %d", last, other)
}
