package ref

import (
	"math"
	"math/big"
	"math/rand/v2"
	"strconv"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
)

// stedcMatrix returns the tridiagonal matrix of a family of order about n (glued
// Wilkinson matrices have an order that is a multiple of 21).
func stedcMatrix[T Float](kind string, n int, rng *rand.Rand) (d, e []T) {
	u := func() float64 { return 2*rng.Float64() - 1 }
	switch kind {
	case "glued": // blocks of W21+ glued by 1e-6: clusters of near-equal eigenvalues
		n = n / 21 * 21
		d, e = make([]T, n), make([]T, n-1)
		for i := range d {
			d[i] = T(math.Abs(float64(i%21) - 10))
		}
		for i := range e {
			e[i] = 1
			if i%21 == 20 {
				e[i] = 1e-6
			}
		}
	case "clustered": // everything within 1e-9 of 1, a few outliers
		d, e = make([]T, n), make([]T, n-1)
		for i := range d {
			d[i] = T(1 + 1e-9*u())
			if i%11 == 5 {
				d[i] = T(4 * u())
			}
		}
		for i := range e {
			e[i] = T(1e-5 * u())
		}
	case "graded":
		d, e = make([]T, n), make([]T, n-1)
		for i := range d {
			d[i] = T(math.Pow(10, -6*float64(i)/float64(n-1)) * (1 + 0.1*u()))
		}
		for i := range e {
			e[i] = T(0.3 * math.Pow(10, -6*float64(i)/float64(n-1)) * u())
		}
	default: // random
		d, e = make([]T, n), make([]T, n-1)
		for i := range d {
			d[i] = T(u())
		}
		for i := range e {
			e[i] = T(u())
		}
	}
	return d, e
}

// stedcCheck runs Stedc('I') on the tridiagonal matrix (d0, e0) and asserts, in 256
// bits and with the constant k of gamma_k, that the eigenvalues ascend, that every
// eigenpair has the residual ||T z - lambda z|| <= gamma_k ||T||_F (O-res) and that
// the columns are orthonormal: the columns picked are every one for n <= 150, else
// 24 consecutive ones from the middle and 24 spread over the matrix (the Gram matrix
// of all of them costs n^3 operations in 256 bits). It returns the worst ratios.
func stedcCheck[T Float](t *testing.T, what string, d0, e0 []T, k int) (res, orth float64) {
	t.Helper()
	n := len(d0)
	d, e := append([]T(nil), d0...), append([]T(nil), e0...)
	z := make([]T, n*n)
	if info := Stedc(RefKern[T](), 2, n, d, e, z, n); info != 0 {
		t.Fatalf("%s: info %d", what, info)
	}
	for i := 1; i < n; i++ {
		if d[i] < d[i-1] {
			t.Fatalf("%s: eigenvalues not ascending at %d", what, i)
		}
	}
	// ||T||_F.
	nt := bg()
	for i := 0; i < n; i++ {
		nt.Add(nt, bg().Mul(oracle.B(d0[i]), oracle.B(d0[i])))
		if i < n-1 {
			s := bg().Mul(oracle.B(e0[i]), oracle.B(e0[i]))
			nt.Add(nt, s.Mul(s, bg().SetInt64(2)))
		}
	}
	nt.Sqrt(nt)
	lim := bg().Mul(oracle.Gamma[T](k), nt)
	slack := bg().Mul(bg().SetInt64(int64(k)), bg().SetFloat64(math.SmallestNonzeroFloat32))
	lim.Add(lim, slack)
	// The residual of every column.
	col := func(j int) []*big.Float {
		c := make([]*big.Float, n)
		for i := range c {
			c[i] = oracle.B(z[i+j*n])
		}
		return c
	}
	var all *big.Float = bg()
	for j := 0; j < n; j++ {
		c := col(j)
		lam := oracle.B(d[j])
		var r2 = bg()
		for i := 0; i < n; i++ {
			s := bg().Mul(bg().Sub(oracle.B(d0[i]), lam), c[i])
			if i > 0 {
				s.Add(s, bg().Mul(oracle.B(e0[i-1]), c[i-1]))
			}
			if i < n-1 {
				s.Add(s, bg().Mul(oracle.B(e0[i]), c[i+1]))
			}
			r2.Add(r2, s.Mul(s, s))
		}
		all.Add(all, r2)
	}
	all.Sqrt(all)
	res, _ = bg().Quo(all, lim).Float64()
	// Orthonormality of the columns picked.
	var pick []int
	if n <= 150 {
		for j := 0; j < n; j++ {
			pick = append(pick, j)
		}
	} else {
		for j := n/2 - 12; j < n/2+12; j++ {
			pick = append(pick, j)
		}
		seen := map[int]bool{}
		for _, j := range pick {
			seen[j] = true
		}
		for j := 0; j < 24; j++ {
			if c := j * (n - 1) / 23; !seen[c] { // a column picked twice would make the Gram matrix wrong
				seen[c] = true
				pick = append(pick, c)
			}
		}
	}
	cols := make([][]*big.Float, len(pick))
	for p, j := range pick {
		cols[p] = col(j)
	}
	g := bg()
	for p := range pick {
		for q := range pick {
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
	limO := bg().Mul(oracle.Gamma[T](k), bg().SetFloat64(math.Sqrt(float64(len(pick)))))
	limO.Add(limO, slack)
	orth, _ = bg().Quo(g, limO).Float64()
	if !(res <= 1) || !(orth <= 1) {
		t.Fatalf("%s: residual/bound %.3g, orthogonality/bound %.3g", what, res, orth)
	}
	return res, orth
}

// stedcK is the constant of the bound of Stedc: the one of Steqr, 30n (the merges
// are O(n) gamma_k each too, and the leaves are Steqr's).
func stedcK(n int) int { return 30 * n }

func TestStedcLarge(t *testing.T) {
	t.Run("float64", stedcLarge[float64])
	t.Run("float32", stedcLarge[float32])
}

// stedcLarge: orders up to 1000 (O-res). With the recomputation of z in Laed3
// (dlaed3.f:259-275) removed, the eigenvectors of the clusters (glued) lose their
// orthogonality: this is the test guardmut's mutant of RecomputeW fails.
func stedcLarge[T Float](t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	sizes := []int{100, 300, 1000}
	if testing.Short() {
		sizes = []int{100, 300, 630}
	}
	var wr, wo float64
	for _, n := range sizes {
		for _, kind := range []string{"glued", "clustered", "graded", "random"} {
			if n > 300 && kind != "glued" && kind != "clustered" {
				continue
			}
			d, e := stedcMatrix[T](kind, n, rng)
			r, o := stedcCheck(t, kind+"/n"+strconv.Itoa(len(d)), d, e, stedcK(len(d)))
			wr, wo = max(wr, r), max(wo, o)
		}
	}
	t.Logf("worst residual/bound %.3g, orthogonality/bound %.3g", wr, wo)
}
