package lapack_test

import (
	"math/big"
	"strconv"
	"testing"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/internal/oracle"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// dimpl is one implementation of Syevd and Ormtr of one element type.
type dimpl[T float] struct {
	name  string
	syevd func(jobz lapack.Jobz, uplo blas.Uplo, n int, a []T, lda int, w []T) (int, error)
	ormtr func(side blas.Side, uplo blas.Uplo, trans blas.Transpose, m, n int, a []T, lda int, tau []T, c []T, ldc int) error
	sytrd func(uplo blas.Uplo, n int, a []T, lda int, d, e, tau []T) error
}

var dimpls64 = []dimpl[float64]{
	{"lapack", lapack.Dsyevd, lapack.Dormtr, lapack.Dsytrd},
	{"netlib", netlib.Dsyevd, netlib.Dormtr, netlib.Dsytrd},
}

var dimpls32 = []dimpl[float32]{
	{"lapack", lapack.Ssyevd, lapack.Sormtr, lapack.Ssytrd},
	{"netlib", netlib.Ssyevd, netlib.Sormtr, netlib.Ssytrd},
}

// smlsizes are the SMLSIZ the divide and conquer tests run with: the reference's 25
// (a matrix of order 26 to 33 splits once, 65 and above several times), and 4, which
// makes a matrix of a few dozen rows go through four levels of Laed0 and of the
// merges, with leaves too small for the deflation to be rare.
func smlsizes(name string) []int {
	if name == "netlib" {
		return []int{25}
	}
	return []int{25, 4}
}

func eachD(t *testing.T, f64 func(t *testing.T, im dimpl[float64]), f32 func(t *testing.T, im dimpl[float32])) {
	t.Helper()
	for _, im := range dimpls64 {
		for _, sm := range smlsizes(im.name) {
			t.Run("float64/"+im.name+"/smlsiz"+strconv.Itoa(sm), func(t *testing.T) {
				defer noPanic(t)
				curName, curCfg = im.name, eigCfg{}
				lapack.SetSmlsiz(t, sm)
				f64(t, im)
			})
		}
	}
	for _, im := range dimpls32 {
		for _, sm := range smlsizes(im.name) {
			t.Run("float32/"+im.name+"/smlsiz"+strconv.Itoa(sm), func(t *testing.T) {
				defer noPanic(t)
				curName, curCfg = im.name, eigCfg{}
				lapack.SetSmlsiz(t, sm)
				f32(t, im)
			})
		}
	}
}

// kSyevd is the constant of the bound of Syevd: the one of Syev (sytrd, the
// eigensolver of the tridiagonal matrix, the reflectors applied by Ormtr), and the
// 8n+16 of the product by Q that Ormtr contributes.
func kSyevd(n int) int { return 16 * n }

// syevdSizes are the orders: below SMLSIZ (Steqr), at it and above it (one or
// several merges), and 65, where Laed0 splits twice.
func syevdSizes() []int {
	if testing.Short() {
		return []int{0, 1, 2, 3, 25, 26, 33}
	}
	return []int{0, 1, 2, 3, 24, 25, 26, 31, 33, 64, 65}
}

func syevdKinds(n int) []string {
	switch {
	case n <= 33:
		return kindsFor(n)
	default:
		return []string{"dense/random", "dense/clustered", "dense/repeated", "trid/wilkinson", "trid/clement", "trid/tinyoff"}
	}
}

func TestSyevd(t *testing.T) {
	defer reportCalib(t)
	eachD(t, syevdT[float64], syevdT[float32])
}

func syevdT[T float](t *testing.T, im dimpl[T]) {
	rng := newRNG(41)
	sc := scales[T]()
	idx := 0
	for _, n := range syevdSizes() {
		for _, kind := range syevdKinds(n) {
			for _, up := range []bool{true, false} {
				idx++
				s := sc[idx%len(sc)]
				if n > 33 && s != 1 {
					s = 1 // the exact arithmetic is what costs: scaling is tested at small orders
				}
				lda := max(1, n) + rng.IntN(3)
				a0 := denseSym[T](kind, n, lda, up, s, rng)
				what := kind + "/n" + strconv.Itoa(n) + "/" + triName(up) + "/s" + strconv.FormatFloat(s, 'g', 3, 64)
				var exact []*big.Float
				switch {
				case n == 0:
				case kind[:5] == "trid/":
					d, e := make([]T, n), make([]T, n-1)
					for i := range d {
						d[i] = a0[i+i*lda]
					}
					for i := range e {
						if up {
							e[i] = a0[i+(i+1)*lda]
						} else {
							e[i] = a0[i+1+i*lda]
						}
					}
					exact = sturmEigs(d, e, n)
				case n <= 33:
					exact = jacobiEigs(symFull(a0, n, lda, up))
				}
				// Eigenvectors.
				a := clone(a0)
				w := make([]T, n)
				info, err := im.syevd(lapack.EigenvaluesAndVectors, uploOf(up), n, a, lda, w)
				if err != nil || info != 0 {
					t.Fatalf("syevd V %s: info %d, err %v", what, info, err)
				}
				for i := 1; i < n; i++ {
					if w[i] < w[i-1] {
						t.Fatalf("syevd V %s: not ascending at %d", what, i)
					}
				}
				for j := 0; j < n; j++ {
					for i := n; i < lda && i+j*lda < len(a); i++ {
						if a[i+j*lda] != sentinel {
							t.Fatalf("syevd V %s: padding modified", what)
						}
					}
				}
				if n > 0 {
					ab := symFull(a0, n, lda, up)
					norm := fro(ab)
					res := sub(mul(ab, toBM(a, n, n, lda)), scaleCols(a, n, lda, w))
					record(t, tag[T]("syevd AZ-ZL"), ratio[T](fro(res), norm, kSyevd(n)))
					worst := 0.0
					for j := 0; j < n; j++ {
						if r := ratio[T](colNorm2(res, j), norm, kSyevd(n)); r > worst {
							worst = r
						}
					}
					record(t, tag[T]("syevd column residual"), worst)
					record(t, tag[T]("syevd Z'Z-I"), ratio[T](orthDefect(a, n, lda), bf().Sqrt(bf().SetInt64(int64(n))), kSyevd(n)))
					if exact != nil {
						worst := 0.0
						for i := 0; i < n; i++ {
							diff := bf().Abs(bf().Sub(oracle.B(w[i]), exact[i]))
							if r := ratio[T](diff, norm, kSyevd(n)); r > worst {
								worst = r
							}
						}
						record(t, tag[T]("syevd eigenvalues vs exact"), worst)
					}
				}
				// Eigenvalues only: the triangle is destroyed, nothing else changes.
				a = clone(a0)
				w2 := make([]T, n)
				info, err = im.syevd(lapack.EigenvaluesOnly, uploOf(up), n, a, lda, w2)
				if err != nil || info != 0 {
					t.Fatalf("syevd N %s: info %d, err %v", what, info, err)
				}
				sameOutside(t, "syevd N "+what, a, a0, n, lda, up, true)
				if exact != nil {
					norm := fro(symFull(a0, n, lda, up))
					worst := 0.0
					for i := 0; i < n; i++ {
						diff := bf().Abs(bf().Sub(oracle.B(w2[i]), exact[i]))
						if r := ratio[T](diff, norm, kSyevd(n)); r > worst {
							worst = r
						}
					}
					record(t, tag[T]("syevd N eigenvalues vs exact"), worst)
				}
			}
		}
	}
}
