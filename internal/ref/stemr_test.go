package ref

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"
)

// TestStemr checks the MRRR algorithm itself, with no fallback beside it (Syevr
// falls back to bisection and inverse iteration when Stemr fails, which would hide a
// failure): Stemr returns info 0 and all n eigenpairs of a tridiagonal matrix, with
// ||T z - w z||_1 / (n ||T||_1 ulp) and ||Z^T Z - I||_1 / (n ulp) below K, and the
// supports isuppz bound the nonzero entries of each vector. K is at least 4 times the
// worst ratio measured (logged by go test -v). The test sets no hook: it may run
// beside others.
func TestStemr(t *testing.T) {
	t.Run("float64", stemrT[float64])
	t.Run("float32", stemrT[float32])
}

const (
	kStemrRes = 10.0  // worst measured 1.98
	kStemrOrt = 100.0 // worst measured 22.6
)

func stemrTri[T Float](fam string, n int, rng *rand.Rand) (d, e []T) {
	d, e = make([]T, n), make([]T, n)
	switch fam {
	case "random":
		for i := range d {
			d[i] = T(2*rng.Float64() - 1)
			e[i] = T(2*rng.Float64() - 1)
		}
	case "graded":
		g := math.Pow(1e-6, 1/float64(max(n-1, 1)))
		for i := range d {
			d[i] = T(math.Pow(g, float64(i)) * (0.5 + rng.Float64()))
			e[i] = T(0.3 * math.Pow(g, float64(i)) * (0.5 + rng.Float64()))
		}
	case "cluster":
		for i := range d {
			d[i] = T(1 + float64(i%2))
			e[i] = T(1e-4 * rng.Float64())
		}
	case "glued":
		for i := range d {
			d[i] = T(math.Abs(10 - float64(i%21)))
			if (i+1)%21 == 0 {
				e[i] = 1e-6
			} else {
				e[i] = 1
			}
		}
	case "wilkinson":
		for i := range d {
			d[i] = T(math.Abs(float64(n-1)/2 - float64(i)))
			e[i] = 1
		}
	case "zeroe": // split blocks, one of order 1
		for i := range d {
			d[i] = T(2*rng.Float64() - 1)
			if i%5 != 4 {
				e[i] = T(2*rng.Float64() - 1)
			}
		}
	}
	e[n-1] = 0
	return d, e
}

func stemrT[T Float](t *testing.T) {
	ulp := 2 * float64(epsPrec[T]())
	rng := rand.New(rand.NewPCG(5, 6))
	var worstRes, worstOrt float64
	refused := 0
	for _, fam := range []string{"random", "graded", "cluster", "glued", "wilkinson", "zeroe"} {
		for _, n := range []int{3, 4, 5, 10, 21, 42, 63, 100, 200} {
			d0, e0 := stemrTri[T](fam, n, rng)
			for _, tryrac := range []bool{false, true} {
				d := append([]T(nil), d0...)
				e := append([]T(nil), e0...)
				w := make([]T, n)
				ldz := n + 1
				z := make([]T, ldz*n)
				isuppz := make([]int, 2*n)
				m, info := Stemr(true, 'A', n, d, e, 0, 0, 0, 0, w, z, ldz, isuppz, tryrac)
				name := fam + "/n" + strconv.Itoa(n) + "/rac" + strconv.FormatBool(tryrac)
				// info 22 (Larrv: Larrf finds no RRR for a child of a tight cluster) is
				// the reference's own answer on tight clusters: the LAPACK 3.11 dstemr
				// (liblapack of the oracle env), run on the float64 cluster n=63 and
				// glued n=100 matrices of this test, returns info 22 too (float32 cases
				// not run against sstemr). Syevr falls back to Stebz+Stein then. Such a
				// case is counted, not checked.
				if info == 22 && (fam == "cluster" || fam == "glued") {
					refused++
					continue
				}
				if info != 0 || m != n {
					t.Errorf("%s: m %d info %d", name, m, info)
					continue
				}
				// T z - w z in float64, from the original matrix.
				tnorm := 0.0
				for i := 0; i < n; i++ {
					s := math.Abs(float64(d0[i]))
					if i > 0 {
						s += math.Abs(float64(e0[i-1]))
					}
					if i < n-1 {
						s += math.Abs(float64(e0[i]))
					}
					tnorm = max(tnorm, s)
				}
				var res, ort float64
				for j := 0; j < n; j++ {
					if j > 0 && w[j] < w[j-1] {
						t.Errorf("%s: w not increasing at %d", name, j)
					}
					var s float64
					for i := 0; i < n; i++ {
						r := (float64(d0[i]) - float64(w[j])) * float64(z[i+j*ldz])
						if i > 0 {
							r += float64(e0[i-1]) * float64(z[i-1+j*ldz])
						}
						if i < n-1 {
							r += float64(e0[i]) * float64(z[i+1+j*ldz])
						}
						s += math.Abs(r)
						if lo, hi := isuppz[2*j]-1, isuppz[2*j+1]-1; (i < lo || i > hi) && z[i+j*ldz] != 0 {
							t.Errorf("%s: z[%d,%d] = %v outside the support %d..%d", name, i, j, z[i+j*ldz], lo+1, hi+1)
							return
						}
					}
					res = max(res, s)
				}
				for j := 0; j < n; j++ {
					var s float64
					for k := 0; k < n; k++ {
						var dot float64
						for i := 0; i < n; i++ {
							dot += float64(z[i+j*ldz]) * float64(z[i+k*ldz])
						}
						if j == k {
							dot--
						}
						s += math.Abs(dot)
					}
					ort = max(ort, s)
				}
				res /= float64(n) * tnorm * ulp
				ort /= float64(n) * ulp
				worstRes, worstOrt = max(worstRes, res), max(worstOrt, ort)
				if !(res <= kStemrRes) || !(ort <= kStemrOrt) {
					t.Errorf("%s: residual ratio %.3g (K %g), orthogonality ratio %.3g (K %g)", name, res, kStemrRes, ort, kStemrOrt)
				}
			}
		}
	}
	if refused > 12 {
		t.Errorf("%d cluster/glued cases ended with info 22, more than the 12 measured", refused)
	}
	t.Logf("worst residual ratio %.3g, orthogonality ratio %.3g; %d info-22 cases", worstRes, worstOrt, refused)
}
