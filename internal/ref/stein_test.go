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

// steinKRes and steinKOrth are the constants of the bounds of Stein, per order n
// of the matrix (the constant of gamma is k*n): for each eigenvector z_j of the
// eigenvalue w_j given by Stebz,
//
//	||T z_j - w_j z_j||_2 <= gamma_{steinKRes*n} ||T||_F     (O-res)
//	||Z^T Z - I||_F       <= gamma_{steinKOrth*n} sqrt(m)    (orthogonality)
//
// in 256 bits. The worst ratios measured (TestStein logs them) are in
// docs/design.md, decision 14; the constants are at least four times them.
const (
	steinKRes  = 30
	steinKOrth = 60
)

// steinCheck runs Stebz (all eigenvalues, or il..iu) then Stein on (d, e), and
// asserts both bounds; it returns the worst ratios to them.
func steinCheck[T Float](t *testing.T, what string, d, e []T, il, iu int) (res, orth float64) {
	t.Helper()
	n := len(d)
	w, ib, is := make([]T, n), make([]int, n), make([]int, n)
	irange := 1
	if il > 0 {
		irange = 3
	}
	m, _, info := Stebz(irange, true, n, 0, 0, il, iu, 0, d, e, w, ib, is)
	if info != 0 {
		t.Fatalf("%s: stebz info %d", what, info)
	}
	z := make([]T, n*n)
	ifail := make([]int, n)
	if info := Stein(n, d, e, m, w, ib, is, z, n, ifail); info != 0 {
		t.Fatalf("%s: stein info %d, ifail %v", what, info, ifail[:info])
	}
	nt := bg()
	for i := 0; i < n; i++ {
		nt.Add(nt, bg().Mul(oracle.B(d[i]), oracle.B(d[i])))
		if i < n-1 {
			s := bg().Mul(oracle.B(e[i]), oracle.B(e[i]))
			nt.Add(nt, s.Mul(s, bg().SetInt64(2)))
		}
	}
	nt.Sqrt(nt)
	slack := bg().Mul(bg().SetInt64(int64(n)), bg().SetFloat64(math.SmallestNonzeroFloat32))
	lim := bg().Mul(oracle.Gamma[T](steinKRes*n), nt)
	lim.Add(lim, slack)
	col := func(j int) []*big.Float {
		c := make([]*big.Float, n)
		for i := range c {
			c[i] = oracle.B(z[i+j*n])
		}
		return c
	}
	cols := make([][]*big.Float, m)
	for j := 0; j < m; j++ {
		cols[j] = col(j)
		c := cols[j]
		lam := oracle.B(w[j])
		r2 := bg()
		for i := 0; i < n; i++ {
			s := bg().Mul(bg().Sub(oracle.B(d[i]), lam), c[i])
			if i > 0 {
				s.Add(s, bg().Mul(oracle.B(e[i-1]), c[i-1]))
			}
			if i < n-1 {
				s.Add(s, bg().Mul(oracle.B(e[i]), c[i+1]))
			}
			r2.Add(r2, s.Mul(s, s))
		}
		r, _ := bg().Quo(bg().Sqrt(r2), lim).Float64()
		if !(r <= 1) {
			t.Fatalf("%s: eigenvector %d: residual/bound %.3g", what, j, r)
		}
		res = max(res, r)
	}
	g := bg()
	for p := 0; p < m; p++ {
		for q := 0; q < m; q++ {
			s := bg()
			for i := 0; i < n; i++ {
				s.Add(s, bg().Mul(cols[p][i], cols[q][i]))
			}
			if p == q {
				s.Sub(s, bg().SetInt64(1))
			}
			g.Add(g, s.Mul(s, s))
		}
	}
	g.Sqrt(g)
	limO := bg().Mul(oracle.Gamma[T](steinKOrth*n), bg().SetFloat64(math.Sqrt(float64(max(m, 1)))))
	limO.Add(limO, slack)
	orth, _ = bg().Quo(g, limO).Float64()
	if !(orth <= 1) {
		t.Fatalf("%s: orthogonality/bound %.3g", what, orth)
	}
	return res, orth
}

func TestStein(t *testing.T) {
	t.Run("float64", steinRun[float64])
	t.Run("float32", steinRun[float32])
}

func steinRun[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	wres, worth, cases := 0.0, 0.0, 0
	for _, kind := range []string{"random", "split", "tiny", "wilk", "glued", "clustered", "graded"} {
		for _, n := range []int{2, 3, 5, 8, 13, 21, 42} {
			if kind == "glued" && n < 21 || kind == "wilk" && n > 21 {
				continue
			}
			d, e := stebzMatrix[T](kind, n, rng)
			n = len(d)
			r, o := steinCheck(t, kind, d, e, 0, 0)
			wres, worth, cases = max(wres, r), max(worth, o), cases+1
			// A subset of the eigenvectors.
			il := 1 + rng.IntN(n)
			iu := il + rng.IntN(n-il+1)
			r, o = steinCheck(t, kind+" subset", d, e, il, iu)
			wres, worth, cases = max(wres, r), max(worth, o), cases+1
		}
	}
	t.Logf("worst residual/gamma_{%dn} bound %.3g, orthogonality/gamma_{%dn} bound %.3g over %d matrices",
		steinKRes, wres, steinKOrth, worth, cases)
}

// TestSteinGap: two copies of the 3x3 matrix tridiag(1,2,1) glued by an off-diagonal
// of size g give three pairs of eigenvalues about g and g/2 apart. The pairs are
// close, but only the reorthogonalization of dstein.f (which applies to a gap up
// to 1e-3 of the norm) keeps their eigenvectors orthogonal: without it they are
// orthogonal to eps/gap only. With g = 1e-3 the gaps are 1.25e-4 to 2.5e-4 of the
// norm, between ortol/10 and ortol, so a threshold ten times smaller or a missing
// reorthogonalization shows as an orthogonality ratio above 1 (3.15 and 1.85,
// float64 and float32, with ortol/10). The smaller g put the computed eigenvalues
// of a pair within the shift pertol of each other; the bounds hold with or
// without that shift (see the comment in Stein).
func TestSteinGap(t *testing.T) {
	t.Run("float64", steinGap[float64])
	t.Run("float32", steinGap[float32])
}

func steinGap[T Float](t *testing.T) {
	for _, g := range []float64{1e-3, 3e-4, 1e-14, 1e-15, 1e-7} {
		d := []T{2, 2, 2, 2, 2, 2}
		e := []T{1, 1, T(g), 1, 1}
		r, o := steinCheck(t, fmt.Sprintf("glued g=%g", g), d, e, 0, 0)
		t.Logf("g=%g: residual ratio %.3g, orthogonality ratio %.3g", g, r, o)
	}
}

func TestSteinEdges(t *testing.T) {
	t.Run("float64", steinEdges[float64])
	t.Run("float32", steinEdges[float32])
}

func steinEdges[T Float](t *testing.T) {
	// n = 0 and m = 0 return at once; n = 1 gives the unit vector.
	if info := Stein[T](0, nil, nil, 0, nil, nil, nil, nil, 1, nil); info != 0 {
		t.Fatalf("n=0: %d", info)
	}
	if info := Stein(3, []T{1, 2, 3}, []T{1, 1}, 0, nil, nil, nil, nil, 3, nil); info != 0 {
		t.Fatalf("m=0: %d", info)
	}
	z := []T{7}
	if info := Stein(1, []T{4}, nil, 1, []T{4}, []int{1}, []int{1}, z, 1, make([]int, 1)); info != 0 || z[0] != 1 {
		t.Fatalf("n=1: %d %v", info, z)
	}
	// Argument errors, ifail zeroed first.
	d, e, w := []T{1, 2, 3}, []T{1, 1}, []T{1, 2, 3}
	ib, is, zz := []int{1, 1, 1}, []int{3, 0, 0}, make([]T, 9)
	for _, c := range []struct {
		name string
		want int
		f    func(f []int) int
	}{
		{"n<0", -1, func(f []int) int { return Stein(-1, d, e, 1, w, ib, is, zz, 3, f) }},
		{"m>n", -4, func(f []int) int { return Stein(3, d, e, 4, w, ib, is, zz, 3, f) }},
		{"m<0", -4, func(f []int) int { return Stein(3, d, e, -1, w, ib, is, zz, 3, f) }},
		{"ldz", -9, func(f []int) int { return Stein(3, d, e, 3, w, ib, is, zz, 2, f) }},
		{"iblock", -6, func(f []int) int { return Stein(3, d, e, 3, w, []int{1, 2, 1}, is, zz, 3, f) }},
		{"w", -5, func(f []int) int { return Stein(3, d, e, 3, []T{1, 3, 2}, ib, is, zz, 3, f) }},
	} {
		f := []int{9, 9, 9, 9}
		if got := c.f(f); got != c.want {
			t.Fatalf("%s: info %d, want %d", c.name, got, c.want)
		}
	}
	f := []int{9, 9, 9}
	Stein(3, d, e, 3, w, ib, is, zz, 2, f)
	if !slices.Equal(f, []int{0, 0, 0}) {
		t.Fatalf("ifail not zeroed: %v", f)
	}
}

// TestSteinFailure: with too few iterations allowed no eigenvector reaches the
// stopping criterion; each is accepted as it stands and listed in ifail, in order.
func TestSteinFailure(t *testing.T) {
	t.Run("float64", steinFailure[float64])
	t.Run("float32", steinFailure[float32])
}

func steinFailure[T Float](t *testing.T) {
	defer func(v int) { MaxItsStein = v }(MaxItsStein)
	d, e := []T{1, 2, 3, 4}, []T{1, 1, 1}
	w, ib, is := make([]T, 4), make([]int, 4), make([]int, 4)
	Stebz(1, true, 4, 0, 0, 0, 0, 0, d, e, w, ib, is)
	for _, its := range []int{0, 1} {
		MaxItsStein = its
		z, ifail := make([]T, 16), make([]int, 4)
		info := Stein(4, d, e, 4, w, ib, is, z, 4, ifail)
		if info != 4 || !slices.Equal(ifail, []int{1, 2, 3, 4}) {
			t.Fatalf("MaxItsStein %d: info %d ifail %v", its, info, ifail)
		}
		for j := 0; j < 4; j++ { // still unit vectors
			s := 0.0
			for i := 0; i < 4; i++ {
				s += float64(z[i+4*j]) * float64(z[i+4*j])
			}
			if math.Abs(s-1) > 1e-5 {
				t.Fatalf("MaxItsStein %d: column %d has norm^2 %v", its, j, s)
			}
		}
	}
}
