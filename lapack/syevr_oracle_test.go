package lapack_test

import (
	"math"
	"math/big"
	"strconv"
	"testing"

	"github.com/go-blas/blas/internal/oracle"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// kSyevr is the constant k of the bounds of Syevr, gamma_k (gamma_k = ku/(1-ku), u
// the unit roundoff), the same as Syevd's (kSyevd): the reduction (Sytrd), the
// eigensolver of the tridiagonal matrix and the reflectors applied by Ormtr. With
// A the matrix as stored, Z the n x m matrix of the computed eigenvectors and L the
// diagonal of the m computed eigenvalues:
//
//	|w(i) - lambda(i)| <= gamma_k ||A||_F    (lambda: the eigenvalues, 256-bit)
//	||AZ - ZL||_F      <= gamma_k ||A||_F
//	||Z**T Z - I||_F   <= gamma_k sqrt(m)
//
// The same bounds are asserted on the Stebz and Stein path of a part of the
// spectrum. The whole spectrum takes the MRRR path, where only the orthogonality
// needs another constant, kSyevrOrt.
func kSyevr(n int) int { return 16 * n }

// kSyevrOrt is k of ||Z**T Z - I||_F <= gamma_k sqrt(n) on the MRRR path. Its
// vectors come from twisted factorizations (dsyevr.f, steps (a) to (d)) and are
// orthogonal by the relative gaps, not by Gram-Schmidt: the theoretical constant
// carries the inverse of the relative gap threshold (MINRGP in dstemr.f, 1e-3;
// sstemr.f, 3e-3), so gamma_16n is exceeded (2.2 times in float64, random
// tridiagonal n = 26). 64n is far below the theoretical n/MINRGP.
func kSyevrOrt(n int) int { return 64 * n }

func TestSyevrOracle(t *testing.T) {
	defer reportCalib(t)
	t.Run("float64/lapack", func(t *testing.T) { syevrOracleT[float64](t, lapack.Dsyevr, 0) })
	t.Run("float64/netlib", func(t *testing.T) { syevrOracleT[float64](t, netlib.Dsyevr, syevrNetlibFloor[float64]()) })
	t.Run("float32/lapack", func(t *testing.T) { syevrOracleT[float32](t, lapack.Ssyevr, 0) })
	t.Run("float32/netlib", func(t *testing.T) { syevrOracleT[float32](t, netlib.Ssyevr, syevrNetlibFloor[float32]()) })
}

// syevrNetlibFloor is the documented domain of netlib's Syevr for a part of the
// spectrum: the largest |a(i,j)| at least sqrt(safmin)/eps (netlib.Dsyevr).
func syevrNetlibFloor[T float]() float64 {
	var zero T
	if _, single := any(zero).(float32); single {
		return 0x1p-40
	}
	return 0x1p-459
}

// TestSyevrNetlibDomain measures the limit netlib documents, on [s cs; cs s]
// whose eigenvalues are s-cs and s+cs: inside the domain both packages are within
// the bound; below it, on either side of the reference's RMIN, netlib holds the
// matrix to be diagonal (dstebz.f:422 after the scaling of dsyevr.f) and lapack
// does not.
func TestSyevrNetlibDomain(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		syevrDomainT[float64](t, lapack.Dsyevr, netlib.Dsyevr, 1e-9, 0x1p-484, 0x1p-600)
	})
	t.Run("float32", func(t *testing.T) {
		syevrDomainT[float32](t, lapack.Ssyevr, netlib.Ssyevr, 1e-5, 0x1p-50, 0x1p-100)
	})
}

func syevrDomainT[T float](t *testing.T, def, ref syevrFn[T], c float64, outside ...float64) {
	floor := syevrNetlibFloor[T]()
	for _, s := range append([]float64{1, floor}, outside...) {
		d, off := T(s), T(c*s)
		a0 := []T{d, off, off, d}
		k := kSyevr(2)
		norm := fro(symFull(a0, 2, 2, true))
		exact := bf().Add(oracle.B(d), oracle.B(off))
		for _, f := range []struct {
			name string
			fn   syevrFn[T]
			ok   bool
		}{{"lapack", def, true}, {"netlib", ref, s >= floor}} {
			// The largest eigenvalue, by index and by interval (s, 2s].
			for _, rng := range []lapack.Range{lapack.IndexRange, lapack.ValueRange} {
				w, z := make([]T, 2), make([]T, 4)
				m, info, err := f.fn(lapack.EigenvaluesOnly, rng, uploOf(true), 2, clone(a0), 2, d, 2*d, 2, 2, 0, w, z, 2, make([]int, 4))
				if err != nil || info != 0 {
					t.Fatalf("%s s=%g %c: info %d, err %v", f.name, s, rng, info, err)
				}
				good := m == 1 && ratio[T](bf().Abs(bf().Sub(oracle.B(w[0]), exact)), norm, k) <= 1
				if good != f.ok {
					t.Errorf("%s s=%g %c: m = %d, w = %g, exact %g: within the bound %v, want %v", f.name, s, rng, m, w[0], exact, good, f.ok)
				}
			}
		}
	}
}

// syevrBound is gamma_k norm plus the subnormal slack, as ratio forms it.
func syevrBound[T float](norm *big.Float, k int) *big.Float {
	slack := bf().Mul(bf().SetInt64(int64(k)), bf().SetFloat64(denorm[T]()))
	return bf().Add(bf().Mul(oracle.Gamma[T](k), norm), slack)
}

// syevrPick is one selection and the indices [lo, hi) of the exact eigenvalues it
// must return.
type syevrPick[T float] struct {
	name   string
	rng    lapack.Range
	vl, vu T
	il, iu int
	lo, hi int
}

// syevrPicks are A, the index ranges (whole, one, the middle) and a half-open
// interval (vl, vu] cut in gaps of the exact spectrum wider than four bounds, so
// that the number of eigenvalues inside is decided. A diagonal matrix (exactDiag)
// is reduced exactly and counted exactly, so there the ends are eigenvalues: vl is
// excluded and vu included.
func syevrPicks[T float](exact []*big.Float, bound *big.Float, exactDiag bool) []syevrPick[T] {
	n := len(exact)
	picks := []syevrPick[T]{{name: "A", rng: lapack.AllEigenvalues, hi: n}}
	index := func(name string, il, iu int) {
		picks = append(picks, syevrPick[T]{name: name, rng: lapack.IndexRange, il: il, iu: iu, lo: il - 1, hi: iu})
	}
	index("Iall", 1, n)
	index("I1", n/2+1, n/2+1)
	if n >= 3 {
		index("Imid", 2, n-1)
		index("Ilow", 1, (n+1)/2)
	}
	wide := bf().Mul(bound, bf().SetInt64(4))
	var cuts []int // cuts[k] = i: there is a wide gap below exact[i]
	for i := 1; i < n; i++ {
		if bf().Sub(exact[i], exact[i-1]).Cmp(wide) > 0 {
			cuts = append(cuts, i)
		}
	}
	mid := func(i int) T {
		m := bf().Add(exact[i-1], exact[i])
		f, _ := m.Quo(m, bf().SetInt64(2)).Float64()
		return T(f)
	}
	if len(cuts) >= 2 {
		i, j := cuts[len(cuts)/4], cuts[(3*len(cuts))/4]
		if i < j {
			picks = append(picks, syevrPick[T]{name: "V", rng: lapack.ValueRange, vl: mid(i), vu: mid(j), lo: i, hi: j})
		}
	}
	if exactDiag && len(cuts) == n-1 && n >= 3 {
		i, j := n/4, (3*n)/4
		vl, _ := exact[i].Float64()
		vu, _ := exact[j].Float64()
		picks = append(picks, syevrPick[T]{name: "Vends", rng: lapack.ValueRange, vl: T(vl), vu: T(vu), lo: i + 1, hi: j + 1})
	}
	return picks
}

// syevrOracleT checks syevr against the exact spectrum. A part of the spectrum of
// a matrix whose largest |a(i,j)| is below floor is outside the domain of syevr
// and is left to TestSyevrNetlibDomain.
func syevrOracleT[T float](t *testing.T, syevr syevrFn[T], floor float64) {
	syevrOracleRun(t, syevr, floor, syevrRun{
		sizes:  syevdSizes(),
		kinds:  syevdKinds,
		scales: scales[T](),
		jobzs:  []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors},
	})
}

// syevrRun is what a pass of the oracle goes over. scales are taken in turn; with
// scaledAbstol every selection is also run with abstol 4 n ulp times the scale.
type syevrRun struct {
	sizes        []int
	kinds        func(n int) []string
	scales       []float64
	jobzs        []lapack.Jobz
	scaledAbstol bool
}

func syevrOracleRun[T float](t *testing.T, syevr syevrFn[T], floor float64, run syevrRun) {
	rng := newRNG(43)
	sc := run.scales
	idx := 0
	for _, n := range run.sizes {
		for _, kind := range run.kinds(n) {
			// The dense oracle (Jacobi) is run up to 33, as for Syevd.
			if n == 0 || (n > 33 && kind[:5] != "trid/") {
				continue
			}
			// Under -short (the CI lanes run it with -race) the 256-bit oracle is
			// spared the dense orders 25 and 26; 33 keeps the blocked reduction.
			if testing.Short() && (n == 25 || n == 26) && kind[:5] != "trid/" {
				continue
			}
			for _, up := range []bool{true, false} {
				idx++
				s := sc[idx%len(sc)]
				if n > 33 {
					s = 1
				}
				lda := n + rng.IntN(3)
				a0 := denseSym[T](kind, n, lda, up, s, rng)
				what := kind + "/n" + strconv.Itoa(n) + "/" + triName(up) + "/s" + strconv.FormatFloat(s, 'g', 3, 64)
				ab := symFull(a0, n, lda, up)
				norm := fro(ab)
				var exact []*big.Float
				if kind[:5] == "trid/" {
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
				} else {
					exact = jacobiEigs(ab)
				}
				k := kSyevr(n)
				check := func(quantity, sel string, r float64) {
					t.Helper()
					if !(r <= 1) {
						t.Errorf("%s %s: %s: value/bound = %g", what, sel, quantity, r)
					}
					path := "lapack"
					if floor > 0 {
						path = "netlib"
					}
					record(t, tag[T]("syevr "+path+" "+quantity), r)
				}
				amax := 0.0
				for j := 0; j < n; j++ {
					for i := 0; i < n; i++ {
						if (up && i <= j) || (!up && i >= j) {
							amax = max(amax, math.Abs(float64(a0[i+j*lda])))
						}
					}
				}
				for _, p := range syevrPicks[T](exact, syevrBound[T](norm, k), kind == "trid/zerooff") {
					part := p.rng == lapack.ValueRange || p.hi-p.lo < n
					if part && amax < floor {
						continue
					}
					abstols := []float64{0}
					// Above 2 n eps, Stemr no longer tries for relative accuracy.
					if run.scaledAbstol || p.rng == lapack.AllEigenvalues && s == 1 {
						abstols = append(abstols, 4*float64(n)*ulpOf[T]()*s)
					}
					for _, abstol := range abstols {
						for _, jobz := range run.jobzs {
							sel := p.name + "/" + string(jobz)
							a := clone(a0)
							w, z := make([]T, n), make([]T, n*(n+1))
							m, info, err := syevr(jobz, p.rng, uploOf(up), n, a, lda, p.vl, p.vu, p.il, p.iu, T(abstol), w, z, n+1, make([]int, 2*n))
							if err != nil || info != 0 {
								t.Fatalf("%s %s: info %d, err %v", what, sel, info, err)
							}
							if m != p.hi-p.lo {
								t.Fatalf("%s %s: m = %d, want %d", what, sel, m, p.hi-p.lo)
							}
							w = w[:m]
							for i := range w {
								if i > 0 && w[i] < w[i-1] {
									t.Fatalf("%s %s: not ascending at %d", what, sel, i)
								}
								diff := bf().Abs(bf().Sub(oracle.B(w[i]), exact[p.lo+i]))
								check(string(jobz)+" eigenvalues vs exact", sel, ratio[T](diff, norm, k))
							}
							if jobz != lapack.EigenvaluesAndVectors || m == 0 {
								continue
							}
							zb := toBM(z, n, m, n+1)
							lam := newBM(n, m)
							for j := 0; j < m; j++ {
								wj := oracle.B(w[j])
								for i := 0; i < n; i++ {
									lam.at(i, j).Mul(zb.at(i, j), wj)
								}
							}
							check("AZ-ZL", sel, ratio[T](fro(sub(mul(ab, zb), lam)), norm, k))
							orth := fro(sub(mul(zb.T(), zb), identityBM(m)))
							ko := k
							if m == n { // the MRRR path (Stemr)
								ko = kSyevrOrt(n)
							}
							check("Z'Z-I", sel, ratio[T](orth, bf().Sqrt(bf().SetInt64(int64(m))), ko))
						}
					}
				}
			}
		}
	}
}
