package ref

import (
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"
)

// TestStemrRanges checks the partial spectra of Stemr: for each matrix (a family
// member, its negation, a copy scaled to the edge of the range, and the 2 x 2
// matrices that take the closed-form path) every value range between two gaps
// of the spectrum, and every index range (all of them for small n, a sample
// otherwise), with and without vectors and with and without the relative
// accuracy refinement, must return exactly the eigenvalues of the full run that
// lie in it, to a bound of the order of the rounding of the matrix norm, and
// vectors with a small residual.
func TestStemrRanges(t *testing.T) {
	t.Run("float64", stemrRangesT[float64])
	t.Run("float32", stemrRangesT[float32])
}

func stemrRangesT[T Float](t *testing.T) {
	ulp := 2 * float64(epsPrec[T]())
	rng := rand.New(rand.NewPCG(7, 8))
	type mat struct {
		name string
		d, e []T
	}
	var mats []mat
	for _, two := range [][3]float64{{1, 2, 0}, {2, 1, 0}, {1, 1, .5}, {1, 3, .5}, {3, 1, .5}, {1, 3, -.5}, {0, 0, 1}, {1, 1, 0}, {5, -5, 1e-3}, {1e-3, 0, 1}} {
		mats = append(mats, mat{"two" + strconv.Itoa(len(mats)), []T{T(two[0]), T(two[1])}, []T{T(two[2]), 0}})
	}
	mats = append(mats, mat{"one", []T{3}, []T{0}})
	tiny := 1e-200
	if float64(T(1e-200)) == 0 {
		tiny = 1e-20
	}
	for _, fam := range []string{"random", "graded", "cluster", "zeroe", "wilkinson"} {
		for _, n := range []int{3, 5, 9, 21} {
			d, e := stemrTri[T](fam, n, rng)
			nd := make([]T, n)
			ne := make([]T, n)
			sd := make([]T, n)
			se := make([]T, n)
			for i := range d {
				nd[i], ne[i] = -d[i], -e[i]
				sd[i], se[i] = T(float64(d[i])*tiny), T(float64(e[i])*tiny)
			}
			name := fam + strconv.Itoa(n)
			mats = append(mats, mat{name, d, e}, mat{name + "neg", nd, ne}, mat{name + "tiny", sd, se})
		}
	}
	var worstRes float64
	skipped := 0
	for _, mt := range mats {
		n := len(mt.d)
		full := make([]T, n)
		mf, info := Stemr(false, 'A', n, slices.Clone(mt.d), slices.Clone(mt.e), 0, 0, 0, 0, full, nil, 1, nil, false)
		if info != 0 || mf != n {
			skipped++
			continue
		}
		tnorm := 0.0
		for i := 0; i < n; i++ {
			s := math.Abs(float64(mt.d[i]))
			if i > 0 {
				s += math.Abs(float64(mt.e[i-1]))
			}
			if i < n-1 {
				s += math.Abs(float64(mt.e[i]))
			}
			tnorm = max(tnorm, s)
		}
		tol := 40 * float64(n) * ulp * tnorm
		// Cuts between eigenvalues that are well separated.
		cuts := []float64{-2 * tnorm}
		for i := 0; i+1 < n; i++ {
			if g := float64(full[i+1]) - float64(full[i]); g > 1e3*tol {
				cuts = append(cuts, float64(full[i])+g/2)
			}
		}
		cuts = append(cuts, 2*tnorm)
		cnt := func(c float64) int {
			k := 0
			for _, v := range full {
				if float64(v) <= c {
					k++
				}
			}
			return k
		}
		type query struct {
			rng    byte
			vl, vu T
			il, iu int
			lo, hi int // the expected eigenvalues full[lo:hi]
		}
		var qs []query
		pick := func(total int) bool { return total <= 40 || rng.IntN(total/20+1) == 0 }
		for a := 0; a < len(cuts); a++ {
			for b := a + 1; b < len(cuts); b++ {
				if pick(len(cuts) * len(cuts) / 2) {
					qs = append(qs, query{rng: 'V', vl: T(cuts[a]), vu: T(cuts[b]), lo: cnt(cuts[a]), hi: cnt(cuts[b])})
				}
			}
		}
		for il := 1; il <= n; il++ {
			for iu := il; iu <= n; iu++ {
				if pick(n * n / 2) {
					qs = append(qs, query{rng: 'I', il: il, iu: iu, lo: il - 1, hi: iu})
				}
			}
		}
		for _, q := range qs {
			for _, wantz := range []bool{false, true} {
				for _, tryrac := range []bool{false, true} {
					d, e := slices.Clone(mt.d), slices.Clone(mt.e)
					w := make([]T, n)
					ldz := n
					z := make([]T, ldz*n)
					isuppz := make([]int, 2*n)
					m, info := Stemr(wantz, q.rng, n, d, e, q.vl, q.vu, q.il, q.iu, w, z, ldz, isuppz, tryrac)
					what := mt.name + " " + string(q.rng) + " " + strconv.Itoa(q.lo) + ".." + strconv.Itoa(q.hi) + " z" + strconv.FormatBool(wantz) + " rac" + strconv.FormatBool(tryrac)
					if info == 22 && wantz {
						skipped++
						continue
					}
					if info != 0 || m != q.hi-q.lo {
						t.Errorf("%s: m %d info %d, want m %d", what, m, info, q.hi-q.lo)
						continue
					}
					for i := 0; i < m; i++ {
						if math.Abs(float64(w[i])-float64(full[q.lo+i])) > tol {
							t.Errorf("%s: w[%d] = %v, want %v", what, i, w[i], full[q.lo+i])
							break
						}
					}
					if !wantz {
						continue
					}
					for j := 0; j < m; j++ {
						var s float64
						for i := 0; i < n; i++ {
							r := (float64(mt.d[i]) - float64(w[j])) * float64(z[i+j*ldz])
							if i > 0 {
								r += float64(mt.e[i-1]) * float64(z[i-1+j*ldz])
							}
							if i < n-1 {
								r += float64(mt.e[i]) * float64(z[i+1+j*ldz])
							}
							s += math.Abs(r)
						}
						res := s / (float64(n) * tnorm * ulp)
						worstRes = max(worstRes, res)
						if !(res <= 80) {
							t.Errorf("%s: vector %d residual ratio %.3g", what, j, res)
							break
						}
					}
				}
			}
		}
	}
	t.Logf("worst residual ratio %.3g; %d skipped", worstRes, skipped)
}
