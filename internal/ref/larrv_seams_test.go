package ref

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestStemrTryracEmptyBlocks asks for one eigenvalue lying in the second of two
// blocks with relative accuracy requested: the first block holds none of the
// wanted eigenvalues and is passed over by the refinement.
func TestStemrTryracEmptyBlocks(t *testing.T) {
	t.Run("float64", tryracEmptyT[float64])
	t.Run("float32", tryracEmptyT[float32])
}

func tryracEmptyT[T Float](t *testing.T) {
	const n = 8
	d := make([]T, n)
	e := make([]T, n)
	for i := range d {
		d[i] = 2
		if i >= 4 {
			d[i] = 5
		}
		e[i] = -0.5 // weak enough for Larrr to accept relative accuracy
	}
	e[3] = 0
	e[n-1] = 0
	w := make([]T, n)
	z := make([]T, n*n)
	m, info := Stemr(true, 'I', n, d, e, 0, 0, 6, 6, w, z, n, make([]int, 2*n), true)
	if info != 0 || m != 1 {
		t.Fatalf("m %d info %d", m, info)
	}
	if want := 5 - math.Cos(2*math.Pi/5); math.Abs(float64(w[0])-want) > 1e-4 {
		t.Errorf("w = %v, want %v", w[0], want)
	}
}

// TestLarrvSeams forces the two exits the reference reaches only on a failing
// Rayleigh quotient iteration (running out of tries: Stemr info 25) and the
// clearing of the rows an earlier iterate may have filled beyond the final
// support (z starts as garbage; every row outside the support must end zero).
func TestLarrvSeams(t *testing.T) {
	t.Run("float64", larrvSeamsT[float64])
	t.Run("float32", larrvSeamsT[float32])
}

func larrvSeamsT[T Float](t *testing.T) {
	const n = 40
	build := func() (d, e []T) {
		d, e = stemrTri[T]("random", n, rand.New(rand.NewPCG(5, 6)))
		e[n-1] = 0
		return
	}
	setFailHook(t, func(site string) bool { return site == "larrv:maxitr" })
	d, e := build()
	w := make([]T, n)
	z := make([]T, n*n)
	if _, info := Stemr(true, 'A', n, d, e, 0, 0, 0, 0, w, z, n, make([]int, 2*n), false); info != 25 {
		t.Errorf("maxitr: info %d, want 25", info)
	}
	setFailHook(t, func(site string) bool { return site == "larrv:earlier-wider" })
	d, e = build()
	for i := range z {
		z[i] = 7
	}
	isuppz := make([]int, 2*n)
	m, info := Stemr(true, 'A', n, d, e, 0, 0, 0, 0, w, z, n, isuppz, false)
	if info != 0 || m != n {
		t.Fatalf("earlier-wider: m %d info %d", m, info)
	}
	for j := 0; j < m; j++ {
		for i := 0; i < n; i++ {
			if inside := i+1 >= isuppz[2*j] && i+1 <= isuppz[2*j+1]; !inside && z[i+j*n] != 0 {
				t.Errorf("z[%d,%d] = %v outside the support %d..%d", i, j, z[i+j*n], isuppz[2*j], isuppz[2*j+1])
			}
		}
	}
}
