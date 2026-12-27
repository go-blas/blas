package lapack_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/go-blas/blas/internal/ref"
)

// FuzzStebzStein drives ref.Stebz and ref.Stein with arbitrary orders, ranges,
// orders, tolerances and data, planted NaN, infinities and zero off-diagonals
// included. Nothing panics or loops. On finite data of moderate magnitude the
// eigenvalues come back in order (E: ascending; B: per block), inside the
// Gershgorin interval, in the number the range asks for, and the eigenvectors
// that Stein reports as converged are finite and of unit norm.
func FuzzStebzStein(f *testing.F) {
	f.Add(uint8(9), uint64(1), uint8(1), true, uint8(0), uint8(0), uint8(0), uint8(0))
	f.Add(uint8(12), uint64(2), uint8(2), false, uint8(1), uint8(0), uint8(3), uint8(9))
	f.Add(uint8(7), uint64(3), uint8(3), true, uint8(2), uint8(1), uint8(2), uint8(5))
	f.Add(uint8(21), uint64(6), uint8(3), false, uint8(3), uint8(0), uint8(1), uint8(20))
	f.Add(uint8(1), uint64(7), uint8(2), false, uint8(0), uint8(0), uint8(0), uint8(0))
	f.Add(uint8(8), uint64(10), uint8(3), true, uint8(4), uint8(0), uint8(1), uint8(4))
	f.Add(uint8(8), uint64(11), uint8(1), true, uint8(5), uint8(1), uint8(0), uint8(0))
	f.Add(uint8(30), uint64(12), uint8(1), false, uint8(0), uint8(2), uint8(0), uint8(0))
	f.Fuzz(func(t *testing.T, n8 uint8, seed uint64, irange uint8, byBlock bool, flavor, atol, il8, iu8 uint8) {
		if seed&2 != 0 {
			fuzzStebz[float32](t, n8, seed, irange, byBlock, flavor, atol, il8, iu8)
		} else {
			fuzzStebz[float64](t, n8, seed, irange, byBlock, flavor, atol, il8, iu8)
		}
	})
}

func fuzzStebz[T float](t *testing.T, n8 uint8, seed uint64, irange uint8, byBlock bool, flavor, atol, il8, iu8 uint8) {
	n := int(n8) % 40
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	d, e := make([]T, n), make([]T, max(n-1, 0))
	for i := range d {
		d[i] = T(rng.NormFloat64())
	}
	for i := range e {
		e[i] = T(rng.NormFloat64())
	}
	finite := true
	switch flavor % 8 {
	case 1: // zero off-diagonals: split matrices, blocks of order one
		for i := range e {
			if rng.IntN(3) == 0 {
				e[i] = 0
			}
		}
	case 2: // tiny off-diagonals: Stebz splits at them
		for i := range e {
			if rng.IntN(2) == 0 {
				e[i] = 1e-30
			}
		}
	case 3: // a cluster
		for i := range d {
			d[i] = 1 + T(T(1e-6)*d[i]) // T(): no FMA, same data on every GOARCH
		}
	case 4:
		if n > 0 {
			d[rng.IntN(n)], finite = T(math.NaN()), false
		}
	case 5:
		if n > 1 {
			e[rng.IntN(n-1)], finite = T(math.Inf(1)), false
		}
	case 6: // graded
		for i := range d {
			d[i] *= T(math.Pow(10, -float64(i)/4))
		}
	}
	rg := int(irange)%3 + 1
	il := 1 + int(il8)%max(n, 1)
	iu := il + int(iu8)%(max(n, 1)-il+1)
	vl, vu := T(rng.NormFloat64()), T(rng.NormFloat64())
	vl, vu = min(vl, vu), max(vl, vu)
	abstol := []T{0, 1e-3, -1}[int(atol)%3]
	w, ib, is := make([]T, n), make([]int, n), make([]int, n)
	m, nsplit, info := ref.Stebz(rg, byBlock, n, vl, vu, il, iu, abstol, d, e, w, ib, is)
	if m < 0 || m > n || nsplit < 0 || nsplit > n || info < 0 || info > 4 {
		t.Fatalf("m %d nsplit %d info %d for n %d", m, nsplit, info, n)
	}
	if !finite {
		// Non-finite data: Stein is still driven, to prove it neither panics nor
		// loops (its iteration count is bounded), whatever it returns.
		if byBlock && info == 0 {
			z, ifail := make([]T, max(n*n, 1)), make([]int, n)
			ref.Stein(n, d, e, m, w, ib, is, z, max(n, 1), ifail)
		}
		return
	}
	if info != 0 {
		return
	}
	// The Gershgorin bound of the matrix, with room for rounding.
	var gb float64
	for i := range d {
		s := math.Abs(float64(d[i]))
		if i > 0 {
			s += math.Abs(float64(e[i-1]))
		}
		if i < n-1 {
			s += math.Abs(float64(e[i]))
		}
		gb = max(gb, s)
	}
	gb = gb*(1+1e-3) + 1e-30
	switch rg {
	case 1:
		if m != n {
			t.Fatalf("RANGE A: m %d of %d", m, n)
		}
	case 3:
		if n > 0 && m != iu-il+1 {
			t.Fatalf("RANGE I %d..%d of %d: m %d", il, iu, n, m)
		}
	}
	for j := 0; j < m; j++ {
		if math.Abs(float64(w[j])) > gb {
			t.Fatalf("w[%d] = %v outside the Gershgorin bound %v", j, w[j], gb)
		}
		if rg == 2 && !(w[j] > vl-T(1e-3)*(1+abs(vl)) && w[j] <= vu+T(1e-3)*(1+abs(vu))) {
			t.Fatalf("RANGE V (%v,%v]: w[%d] = %v", vl, vu, j, w[j])
		}
		if ib[j] < 1 || ib[j] > nsplit {
			t.Fatalf("iblock[%d] = %d, nsplit %d", j, ib[j], nsplit)
		}
		if j > 0 && (!byBlock && w[j] < w[j-1] || byBlock && (ib[j] < ib[j-1] || ib[j] == ib[j-1] && w[j] < w[j-1])) {
			t.Fatalf("order violated at %d: %v %v, iblock %v", j, w[j-1], w[j], ib[j-1:j+1])
		}
	}
	if !byBlock {
		return // Stein takes the eigenvalues grouped by block
	}
	z, ifail := make([]T, max(n*n, 1)), make([]int, n)
	nf := ref.Stein(n, d, e, m, w, ib, is, z, max(n, 1), ifail)
	if nf < 0 || nf > m {
		t.Fatalf("Stein info %d for m %d", nf, m)
	}
	failed := map[int]bool{}
	for _, j := range ifail[:nf] {
		failed[j-1] = true
	}
	for j := 0; j < m; j++ {
		if failed[j] {
			continue
		}
		s := 0.0
		for i := 0; i < n; i++ {
			v := float64(z[i+j*n])
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("eigenvector %d has a non-finite entry", j)
			}
			s += v * v
		}
		if math.Abs(s-1) > 1e-3 {
			t.Fatalf("eigenvector %d: norm^2 %v", j, s)
		}
	}
}

func abs[T float](x T) T {
	if x < 0 {
		return -x
	}
	return x
}
