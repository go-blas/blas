package ref

import (
	"math"
	"math/rand/v2"
	"testing"
)

// stedcEdgeMatrix returns the tridiagonal matrices of the special structures of
// Stedc: negligible e that split the matrix (isolated rows, blocks above and below
// SMLSIZ), and couplings so small that every merge deflates all its eigenvalues.
func stedcEdgeMatrix[T Float](kind string, n int, rng *rand.Rand) (d, e []T) {
	d, e = make([]T, n), make([]T, n-1)
	for i := range d {
		d[i] = T(0.5 + 0.5*rng.Float64())
	}
	eps := float64(epsRound[T]())
	switch kind {
	case "split": // e = 0 at 0, 1 (isolated rows), n/2 and n-3
		for i := range e {
			e[i] = T(2*rng.Float64() - 1)
		}
		for _, i := range []int{0, 1, n / 2, n - 3} {
			e[i] = 0
		}
	case "alldeflated": // the cuts' couplings are a few eps: the merges deflate everything
		for i := range e {
			e[i] = T(eps * (3 + 2*rng.Float64()))
		}
	case "nearlydeflated": // a few couplings only just above the deflation tolerance
		for i := range e {
			e[i] = T(eps * (3 + 40*rng.Float64()))
		}
	}
	return d, e
}

func TestStedcEdges(t *testing.T) {
	t.Run("float64", stedcEdges[float64])
	t.Run("float32", stedcEdges[float32])
}

func stedcEdges[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(51, 52))
	kn := RefKern[T]()
	// n = 0 and n = 1.
	if info := Stedc(kn, 2, 0, nil, nil, nil, 1); info != 0 {
		t.Fatalf("n=0: info %d", info)
	}
	for _, icompz := range []int{0, 2} {
		d, z := []T{-3}, []T{7}
		if info := Stedc(kn, icompz, 1, d, nil, z, 1); info != 0 || d[0] != -3 || (icompz == 2 && z[0] != 1) || (icompz == 0 && z[0] != 7) {
			t.Fatalf("n=1 icompz=%d: info %d, d %v, z %v", icompz, info, d, z)
		}
	}
	// The zero matrix of order above SMLSIZ: the scaling is skipped.
	{
		n := Smlsiz + 5
		d, e, z := make([]T, n), make([]T, n-1), make([]T, n*n)
		if info := Stedc(kn, 2, n, d, e, z, n); info != 0 {
			t.Fatalf("zero matrix: info %d", info)
		}
		for j := 0; j < n; j++ {
			for i := 0; i < n; i++ {
				want := T(0)
				if i == j {
					want = 1
				}
				if z[i+j*n] != want {
					t.Fatalf("zero matrix: z(%d,%d) = %g", i, j, z[i+j*n])
				}
			}
		}
	}
	// Eigenvalues only (Sterf), for an order above SMLSIZ: the same eigenvalues as
	// the divide and conquer, to the bound of Steqr.
	{
		n := 3 * Smlsiz
		d0, e0 := stedcMatrix[T]("random", n, rng)
		d1, e1 := append([]T(nil), d0...), append([]T(nil), e0...)
		d2, e2 := append([]T(nil), d0...), append([]T(nil), e0...)
		z := make([]T, n*n)
		if info := Stedc(kn, 0, n, d1, e1, nil, 1); info != 0 {
			t.Fatalf("icompz 0: info %d", info)
		}
		if info := Stedc(kn, 2, n, d2, e2, z, n); info != 0 {
			t.Fatalf("icompz 2: info %d", info)
		}
		for i := range d1 {
			if math.Abs(float64(d1[i]-d2[i])) > 200*float64(epsRound[T]())*float64(n) {
				t.Fatalf("eigenvalue %d: %g (sterf) vs %g (stedc)", i, d1[i], d2[i])
			}
		}
	}
	for _, kind := range []string{"split", "alldeflated", "nearlydeflated"} {
		for _, n := range []int{Smlsiz + 3, 2*Smlsiz + 9, 4*Smlsiz + 1} {
			d, e := stedcEdgeMatrix[T](kind, n, rng)
			stedcCheck(t, kind+"/n"+itoa(n), d, e, stedcK(n))
		}
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for ; n > 0; n /= 10 {
		b = append([]byte{byte('0' + n%10)}, b...)
	}
	return string(b)
}

// TestQuickReturns: Laed3 with no root to find, and Ormtr of order 1 (no reflector),
// return without touching anything.
func TestQuickReturns(t *testing.T) {
	kn := RefKern[float64]()
	if info := Laed3(kn, 0, 3, 1, nil, nil, 1, 1, nil, nil, nil, nil, nil, nil); info != 0 {
		t.Fatalf("laed3 k=0: info %d", info)
	}
	c := []float64{3, 4}
	for _, left := range []bool{true, false} {
		m, n := 1, 2
		if !left {
			m, n = 2, 1
		}
		Ormtr(kn, 32, left, true, true, m, n, []float64{9}, 1, nil, c, m)
		Ormtr(kn, 32, left, false, false, m, n, []float64{9}, 1, nil, c, m)
		if c[0] != 3 || c[1] != 4 {
			t.Fatalf("ormtr nq=1 modified c: %v", c)
		}
	}
}

// TestStedcFailures: the failures of the QL/QR iteration (leaves, and blocks below
// SMLSIZ) and of Laed4 are reported as INFO > 0 with dstedc.f's formulas, by the
// merges as by the leaves, and nothing panics.
func TestStedcFailures(t *testing.T) {
	t.Run("float64", stedcFailures[float64])
	t.Run("float32", stedcFailures[float32])
}

func stedcFailures[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(53, 54))
	kn := RefKern[T]()
	oldMax, old4 := MaxIt, MaxItLaed4
	defer func() { MaxIt, MaxItLaed4 = oldMax, old4 }()
	// A leaf of Laed0 fails: n = 40 is cut in two blocks of 20; the first one, rows
	// 1 to 20, fails: Laed0 reports 1*(n+1) + 1 + 20 - 1 = 61 and Stedc, whose block
	// is the whole matrix (start 1, m = n), returns the same.
	MaxIt = 0
	d, e := stedcMatrix[T]("random", 40, rng)
	if info := Stedc(kn, 2, 40, d, e, make([]T, 1600), 40); info != 61 {
		t.Fatalf("a failing leaf: info %d, want 61", info)
	}
	// A whole matrix of order up to SMLSIZ fails: the info is Steqr's own (the number
	// of off-diagonal elements that did not converge), not the formula of a block.
	{
		n := Smlsiz - 3
		d, e := stedcMatrix[T]("random", n, rng)
		d2, e2 := append([]T(nil), d...), append([]T(nil), e...)
		want := Steqr(2, n, d2, e2, make([]T, n*n), n)
		if want == 0 || want == 1*(n+1)+n {
			t.Fatalf("Steqr info %d is not a distinguishing value", want)
		}
		if info := Stedc(kn, 2, n, d, e, make([]T, n*n), n); info != want {
			t.Fatalf("a failing small matrix: info %d, want Steqr's %d", info, want)
		}
	}
	// A block below SMLSIZ fails: the matrix splits after 5 rows, and the block of
	// 5 rows is Steqr's: info = start*(n+1) + finish = 31 + 5.
	n := Smlsiz + 5
	d, e = stedcEdgeMatrix[T]("split", n, rng)
	for i := range e {
		e[i] = 1
	}
	e[4] = 0
	if info := Stedc(kn, 2, n, d, e, make([]T, n*n), n); info != 1*(n+1)+5 {
		t.Fatalf("a failing Steqr block: info %d, want %d", info, 1*(n+1)+5)
	}
	// Laed4 fails in a merge: n = 40, first merge at the top (submat 1, matsiz 40).
	MaxIt = oldMax
	MaxItLaed4 = 0
	d, e = stedcMatrix[T]("random", 40, rng)
	if info := Stedc(kn, 2, 40, d, e, make([]T, 1600), 40); info != 81 {
		t.Fatalf("a failing merge: info %d, want 81", info)
	}
	// And one that is not the first block of the matrix: the second block, of 30
	// rows, starts at row 11; the merge of its two halves of 15 rows is Laed0's,
	// at submat 1 of the block, matsiz 30: info = 1*(31) + 1 + 30 - 1 = 61 in the
	// block, (61/31 + 10)*(n+1) + 61%31 + 10 for the matrix of n = 40 rows.
	d, e = stedcMatrix[T]("random", 40, rng)
	for i := range e {
		e[i] = 1
	}
	e[9] = 0
	MaxItLaed4 = 0
	m := 30
	in := 1*(m+1) + 1 + m - 1
	want := (in/(m+1)+10)*(40+1) + in%(m+1) + 10
	// Smlsiz is 25: the first block (rows 1 to 10) is Steqr's and converges.
	MaxIt = oldMax
	if info := Stedc(kn, 2, 40, d, e, make([]T, 1600), 40); info != want {
		t.Fatalf("a failing merge of the second block: info %d, want %d", info, want)
	}
}
