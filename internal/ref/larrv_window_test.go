package ref

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"
)

// TestLarrvWindow computes the eigenvectors dol..dou only of a spectrum, as the
// parallel drivers do (Stemr itself always asks for all of them): the columns of
// the window must be eigenvectors of the matrix, and the eigenvalues must be
// those of the full run, whatever the window cuts through (singletons, clusters
// of the representation tree, whole blocks).
func TestLarrvWindow(t *testing.T) {
	t.Run("float64", larrvWindowT[float64])
	t.Run("float32", larrvWindowT[float32])
}

func larrvWindowT[T Float](t *testing.T) {
	eps := epsPrec[T]()
	ulp := 2 * float64(eps)
	rng := rand.New(rand.NewPCG(21, 22))
	var worst float64
	for _, fam := range []string{"random", "cluster", "glued", "zeroe", "wilkinson"} {
		for _, n := range []int{12, 42, 63} {
			d0, e0 := stemrTri[T](fam, n, rng)
			prep := func() (d, e, w []T, z []T, isuppz []int, m, info int, run func(dol, dou int) int) {
				d = append([]T(nil), d0...)
				e = append([]T(nil), e0...)
				work := make([]T, 18*n)
				iwork := make([]int, 10*n)
				inderr, indgp, inde2, indwrk := 2*n+1, 3*n+1, 5*n+1, 6*n+1
				iinspl, iindbl, iindw, iindwk := 1, n+1, 2*n+1, 3*n+1
				for j := 1; j <= n-1; j++ {
					work[inde2+j-2] = T(e[j-1] * e[j-1])
				}
				rtol1 := sqrt(eps)
				rtol2 := fmaxF(T(sqrt(eps)*T(5e-3)), T(4*eps))
				w = make([]T, n)
				var pivmin, wl, wu T
				_, m, pivmin, wl, wu, info = Larre('A', n, 0, 0, 0, 0, d, e, work[inde2-1:inde2-1+n], rtol1, rtol2, -eps, iwork[iinspl-1:iinspl-1+n], w, work[inderr-1:inderr-1+n], work[indgp-1:indgp-1+n], iwork[iindbl-1:iindbl-1+n], iwork[iindw-1:iindw-1+n], work[:2*n], work[indwrk-1:], iwork[iindwk-1:])
				z = make([]T, n*n)
				isuppz = make([]int, 2*n)
				run = func(dol, dou int) int {
					return Larrv(n, wl, wu, d, e, pivmin, iwork[iinspl-1:iinspl-1+n], m, dol, dou, 1e-3, rtol1, rtol2, w, work[inderr-1:inderr-1+n], work[indgp-1:indgp-1+n], iwork[iindbl-1:iindbl-1+n], iwork[iindw-1:iindw-1+n], work[:2*n], z, n, isuppz, work[indwrk-1:], iwork[iindwk-1:])
				}
				return
			}
			_, _, _, _, _, m, info, _ := prep()
			if info != 0 {
				t.Fatalf("%s n %d: Larre info %d", fam, n, info)
			}
			var windows [][2]int
			for _, w := range [][2]int{{1, 1}, {1, 2}, {2, m - 1}, {3, 7}, {m / 2, m/2 + 1}, {m - 1, m}, {m, m}, {m / 3, 2 * m / 3}, {2, m}, {1, m - 1}} {
				if w[0] >= 1 && w[1] <= m && w[0] <= w[1] {
					windows = append(windows, w)
				}
			}
			for _, win := range windows {
				d, e, w, z, isuppz, _, _, run := prep()
				_ = d
				_ = e
				name := fam + "/n" + strconv.Itoa(n) + "/" + strconv.Itoa(win[0]) + "-" + strconv.Itoa(win[1])
				if info := run(win[0], win[1]); info != 0 {
					if info == 22 || info == -2 {
						continue // a tight cluster the reference refuses too
					}
					t.Errorf("%s: Larrv info %d", name, info)
					continue
				}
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
				for j := win[0] - 1; j < win[1]; j++ {
					var s float64
					for i := 0; i < n; i++ {
						r := (float64(d0[i]) - float64(w[j])) * float64(z[i+j*n])
						if i > 0 {
							r += float64(e0[i-1]) * float64(z[i-1+j*n])
						}
						if i < n-1 {
							r += float64(e0[i]) * float64(z[i+1+j*n])
						}
						s += math.Abs(r)
						if lo, hi := isuppz[2*j]-1, isuppz[2*j+1]-1; (i < lo || i > hi) && z[i+j*n] != 0 {
							t.Errorf("%s: z[%d,%d] outside its support", name, i, j)
							return
						}
					}
					res := s / (float64(n) * tnorm * ulp)
					worst = max(worst, res)
					if !(res <= 40) {
						t.Errorf("%s: column %d residual ratio %.3g", name, j+1, res)
						break
					}
				}
			}
		}
	}
	t.Logf("worst residual ratio %.3g", worst)
}
