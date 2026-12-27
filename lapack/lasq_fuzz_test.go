package lapack_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/go-blas/blas/internal/ref"
)

// FuzzLasq2 drives ref.Lasq2 (the dqds eigenvalue algorithm on a qd array) with
// arbitrary orders and data: zero e's (split and diagonal arrays), graded and
// clustered ones, huge and tiny scales, a planted NaN, an infinity or a negative
// entry. Nothing panics or loops. A negative entry is reported at its position
// (-(200+k)). On finite non-negative data that converges (INFO 0) the
// eigenvalues come back non-negative and in decreasing order, and their sum is
// the sum of the array, to rounding.
func FuzzLasq2(f *testing.F) {
	f.Add(uint8(9), uint64(1), uint8(0))
	f.Add(uint8(12), uint64(2), uint8(1))
	f.Add(uint8(7), uint64(5), uint8(2))
	f.Add(uint8(21), uint64(6), uint8(3))
	f.Add(uint8(2), uint64(7), uint8(0))
	f.Add(uint8(8), uint64(10), uint8(4))
	f.Add(uint8(8), uint64(11), uint8(5))
	f.Add(uint8(10), uint64(12), uint8(6))
	f.Add(uint8(30), uint64(14), uint8(7))
	f.Add(uint8(1), uint64(16), uint8(6))
	f.Fuzz(func(t *testing.T, n8 uint8, seed uint64, flavor uint8) {
		if seed&2 != 0 {
			fuzzLasq2[float32](t, n8, seed, flavor)
		} else {
			fuzzLasq2[float64](t, n8, seed, flavor)
		}
	})
}

func fuzzLasq2[T float](t *testing.T, n8 uint8, seed uint64, flavor uint8) {
	n := int(n8) % 40
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	z := make([]T, max(4*n, 6))
	for k := 0; k < 2*n-1; k++ {
		z[k] = T(0.05 + rng.Float64())
	}
	finite := true
	neg := -1
	switch flavor % 8 {
	case 1: // zero e's: split and diagonal arrays
		for k := 1; k < 2*n-1; k += 2 {
			if rng.IntN(2) == 0 {
				z[k] = 0
			}
		}
	case 2: // graded
		for k := 0; k < 2*n-1; k++ {
			z[k] *= T(math.Pow(10, -float64(k)/3))
		}
	case 3: // a cluster
		for k := 0; k < 2*n-1; k++ {
			if k%2 == 0 {
				z[k] = 1 + T(T(1e-6)*z[k]) // T(): no FMA, same data on every GOARCH
			} else {
				z[k] *= T(1e-3)
			}
		}
	case 4:
		if n > 0 {
			z[rng.IntN(max(2*n-1, 1))], finite = T(math.NaN()), false
		}
	case 5:
		if n > 0 {
			z[rng.IntN(max(2*n-1, 1))], finite = T(math.Inf(1)), false
		}
	case 6:
		if n > 0 {
			neg = rng.IntN(2*n - 1)
			z[neg] = -z[neg]
			finite = false
		}
	case 7: // far from 1 in both directions
		s := T(1e15)
		for k := 0; k < 2*n-1; k++ {
			if k%3 == 0 {
				z[k] *= s
			} else {
				z[k] /= s
			}
		}
	}
	// The upper bits of flavor scale the whole array by 10^-20 .. 10^20, to reach the
	// scaling and the safe-minimum paths, whatever the shape.
	if e := int(flavor>>3)%41 - 20; e != 0 {
		s := T(math.Pow(10, float64(e)))
		for k := 0; k < 2*n-1; k++ {
			z[k] *= s
			if math.IsInf(float64(z[k]), 0) {
				finite = false
			}
		}
	}
	var sum float64
	for k := 0; k < 2*n-1; k++ {
		sum += float64(z[k])
	}
	info := ref.Lasq2(n, z)
	if n == 0 {
		return
	}
	if neg >= 0 {
		if info != -(201 + neg) {
			t.Fatalf("n %d: negative z[%d]: info %d", n, neg, info)
		}
		return
	}
	if !finite || info != 0 {
		return
	}
	var out float64
	for i := 0; i < n; i++ {
		v := float64(z[i])
		if !(v >= 0) || math.IsInf(v, 0) || (i > 0 && z[i] > z[i-1]) {
			t.Fatalf("n %d: eigenvalues not non-negative and decreasing: %v", n, z[:n])
		}
		out += v
	}
	if math.Abs(out-sum) > 1e-3*sum {
		t.Fatalf("n %d: sum of the eigenvalues %v, of the array %v", n, out, sum)
	}
}
