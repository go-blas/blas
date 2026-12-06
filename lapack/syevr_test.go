package lapack_test

import (
	"math"
	"math/rand/v2"
	"strconv"
	"testing"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// syevrFn is Dsyevr or Ssyevr (lapack or netlib) of one element type.
type syevrFn[T float] func(jobz lapack.Jobz, rng lapack.Range, uplo blas.Uplo, n int, a []T, lda int, vl, vu T, il, iu int, abstol T, w, z []T, ldz int, isuppz []int) (int, int, error)

type syevrImpl[T float] struct {
	name string
	f    syevrFn[T]
}

// The constants of the bounds of Syevr, in the style of the Lasq2 tests: the
// residual ||AZ - Z diag(w)||_1 / (n ||A||_1 ulp) and the orthogonality
// ||Z^T Z - I||_1 / (n ulp) must stay below K, a constant at least 4 times the worst
// ratio measured over this suite (the worst of each run is logged: go test -v -run
// TestSyevr), so that a regression shows and the arithmetic of another platform does
// not. The eigenvalue error is bounded by kSyevrVal n ulp ||A||_1 (plus abstol).
const (
	kSyevrRes64 = 20.0  // worst measured 3.9
	kSyevrRes32 = 20.0  // 3.57
	kSyevrOrt64 = 200.0 // 45.2
	kSyevrOrt32 = 120.0 // 28.9
	kSyevrVal   = 12.0  // 2.64
)

func ulpOf[T float]() float64 {
	if _, ok := any(T(0)).(float32); ok {
		return 1.1920928955078125e-07
	}
	return 2.220446049250313e-16
}

func syevrKs[T float]() (res, ort float64) {
	if _, ok := any(T(0)).(float32); ok {
		return kSyevrRes32, kSyevrOrt32
	}
	return kSyevrRes64, kSyevrOrt64
}

type syevrCase struct {
	fam string
	ns  []int
}

var syevrCases = []syevrCase{
	{"random", []int{0, 1, 2, 3, 7, 20, 40}},
	{"graded", []int{2, 10, 30}},
	{"cluster", []int{4, 16, 33}},
	{"glued", []int{21, 42, 63}},
	{"dense", []int{5, 17, 40}},
}

// syevrMatrix returns the full symmetric matrix (n x n, column-major, entries
// exactly representable in T) of the family.
func syevrMatrix[T float](fam string, n int, rng *rand.Rand) []float64 {
	m := make([]float64, n*n)
	set := func(i, j int, v float64) {
		v = float64(T(v))
		m[i+j*n] = v
		m[j+i*n] = v
	}
	d := make([]float64, n)
	e := make([]float64, max(n-1, 0))
	switch fam {
	case "random":
		for i := range d {
			d[i] = 2*rng.Float64() - 1
		}
		for i := range e {
			e[i] = 2*rng.Float64() - 1
		}
	case "graded":
		g := math.Pow(1e-6, 1/float64(max(n-1, 1)))
		for i := range d {
			d[i] = math.Pow(g, float64(i)) * (0.5 + rng.Float64())
		}
		for i := range e {
			e[i] = 0.3 * math.Pow(g, float64(i)) * (0.5 + rng.Float64())
		}
	case "cluster":
		for i := range d {
			d[i] = 1 + float64(i%2)
		}
		for i := range e {
			e[i] = 1e-4 * rng.Float64()
		}
	case "glued":
		for i := range d {
			d[i] = math.Abs(10 - float64(i%21))
		}
		for i := range e {
			if (i+1)%21 == 0 {
				e[i] = 1e-6
			} else {
				e[i] = 1
			}
		}
	case "dense":
		for j := 0; j < n; j++ {
			for i := 0; i <= j; i++ {
				set(i, j, 2*rng.Float64()-1)
			}
		}
		return m
	}
	for i, v := range d {
		set(i, i, v)
	}
	for i, v := range e {
		set(i, i+1, v)
	}
	return m
}

// syevrRef returns the eigenvalues of the matrix, increasing, by Dsyev.
func syevrRef(t *testing.T, m []float64, n int) []float64 {
	t.Helper()
	a := append([]float64(nil), m...)
	w := make([]float64, n)
	if n == 0 {
		return w
	}
	if info, err := lapack.Dsyev(lapack.EigenvaluesOnly, blas.Upper, n, a, n, w); info != 0 || err != nil {
		t.Fatalf("Dsyev reference: info %d err %v", info, err)
	}
	return w
}

func norm1(m []float64, n int) float64 {
	var nrm float64
	for j := 0; j < n; j++ {
		var s float64
		for i := 0; i < n; i++ {
			s += math.Abs(m[i+j*n])
		}
		nrm = max(nrm, s)
	}
	return nrm
}

var (
	syevrWorstRes = map[string]float64{}
	syevrWorstOrt = map[string]float64{}
	syevrWorstVal = map[string]float64{}
)

func TestSyevr(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		syevrT(t, []syevrImpl[float64]{{"lapack", lapack.Dsyevr}, {"netlib", netlib.Dsyevr}})
	})
	t.Run("float32", func(t *testing.T) {
		syevrT(t, []syevrImpl[float32]{{"lapack", lapack.Ssyevr}, {"netlib", netlib.Ssyevr}})
	})
	for k, v := range syevrWorstRes {
		t.Logf("worst residual ratio %s: %.3g", k, v)
	}
	for k, v := range syevrWorstOrt {
		t.Logf("worst orthogonality ratio %s: %.3g", k, v)
	}
	for k, v := range syevrWorstVal {
		t.Logf("worst eigenvalue ratio %s: %.3g", k, v)
	}
}

type syevrSel struct {
	name   string
	rng    lapack.Range
	vl, vu float64
	il, iu int
}

// syevrSels are the selections run on a spectrum: all, an interval cut in the gaps
// between eigenvalues, an empty interval above the spectrum, the whole spectrum by
// index, a middle range of indices and one index.
func syevrSels(ref []float64, anorm float64) []syevrSel {
	n := len(ref)
	sels := []syevrSel{{name: "A", rng: lapack.AllEigenvalues}}
	if n >= 3 {
		i, j := (n-1)/4, (3*n)/4
		j = min(max(j, i+2), n-1)
		sels = append(sels, syevrSel{name: "V", rng: lapack.ValueRange, vl: (ref[i] + ref[i+1]) / 2, vu: (ref[j-1] + ref[j]) / 2})
	}
	if n >= 1 {
		sels = append(sels,
			syevrSel{name: "Vempty", rng: lapack.ValueRange, vl: 2*anorm + 1, vu: 3*anorm + 2},
			syevrSel{name: "Vall", rng: lapack.ValueRange, vl: -2*anorm - 1, vu: 2*anorm + 1},
			syevrSel{name: "Iall", rng: lapack.IndexRange, il: 1, iu: n},
			syevrSel{name: "I1", rng: lapack.IndexRange, il: n/2 + 1, iu: n/2 + 1})
	}
	if n >= 3 {
		sels = append(sels, syevrSel{name: "Imid", rng: lapack.IndexRange, il: 2, iu: n - 1})
	}
	return sels
}

func syevrT[T float](t *testing.T, impls []syevrImpl[T]) {
	prec := "float64"
	if _, ok := any(T(0)).(float32); ok {
		prec = "float32"
	}
	kRes, kOrt := syevrKs[T]()
	ulp := ulpOf[T]()
	rng := newRNG(2026)
	for _, im := range impls {
		for _, c := range syevrCases {
			for _, n := range c.ns {
				m := syevrMatrix[T](c.fam, n, rng)
				ref := syevrRef(t, m, n)
				anorm := norm1(m, n)
				for _, up := range []bool{true, false} {
					for _, sel := range syevrSels(ref, anorm) {
						for _, jobz := range []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors} {
							for _, abstol := range []float64{0, ulp * anorm} {
								name := prec + "/" + im.name + "/" + c.fam + "/n" + strconv.Itoa(n) + "/" + triName(up) + "/" + sel.name + "/" + string(jobz) + "/abstol" + strconv.FormatBool(abstol != 0)
								t.Run(name, func(t *testing.T) {
									defer noPanic(t)
									syevrOne(t, im, prec, m, n, up, sel, jobz, abstol, ref, anorm, ulp, kRes, kOrt)
								})
							}
						}
					}
				}
			}
		}
	}
}

func syevrOne[T float](t *testing.T, im syevrImpl[T], prec string, m []float64, n int, up bool, sel syevrSel, jobz lapack.Jobz, abstol float64, ref []float64, anorm, ulp, kRes, kOrt float64) {
	t.Helper()
	nan := T(math.NaN())
	lda := n + 2
	a := make([]T, max(lda*n, 1))
	for i := range a {
		a[i] = nan
	}
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			if (up && i <= j) || (!up && i >= j) {
				a[i+j*lda] = T(m[i+j*n])
			}
		}
	}
	ldz := n + 1
	cols := n
	if sel.rng == lapack.IndexRange {
		cols = sel.iu - sel.il + 1
	}
	w := make([]T, max(n, 1))
	z := make([]T, max(ldz*cols, 1))
	isuppz := make([]int, max(2*cols, 1))
	uplo := blas.Lower
	if up {
		uplo = blas.Upper
	}
	got, info, err := im.f(jobz, sel.rng, uplo, n, a, lda, T(sel.vl), T(sel.vu), sel.il, sel.iu, T(abstol), w, z, ldz, isuppz)
	if err != nil || info != 0 {
		t.Fatalf("info %d err %v", info, err)
	}
	tol := abstol + kSyevrVal*float64(max(n, 1))*ulp*anorm
	// The expected eigenvalues: those of ref selected.
	var lo, hi int // the m found is in [lo, hi]; the first is ref[off+...]
	var offLo, offHi int
	switch sel.rng {
	case lapack.AllEigenvalues:
		lo, hi, offLo, offHi = n, n, 0, 0
	case lapack.IndexRange:
		lo, hi, offLo, offHi = cols, cols, sel.il-1, sel.il-1
	default:
		cnt := func(x float64) int {
			c := 0
			for _, v := range ref {
				if v <= x {
					c++
				}
			}
			return c
		}
		offLo, offHi = cnt(sel.vl-tol), cnt(sel.vl+tol)
		lo = max(cnt(sel.vu-tol)-offHi, 0)
		hi = cnt(sel.vu+tol) - offLo
	}
	if got < lo || got > hi {
		t.Fatalf("m = %d, want %d..%d", got, lo, hi)
	}
	var errW float64
	best := math.Inf(1)
	for off := offLo; off <= offHi; off++ {
		var worst float64
		for i := 0; i < got; i++ {
			if off+i >= n {
				worst = math.Inf(1)
				break
			}
			worst = max(worst, math.Abs(float64(w[i])-ref[off+i]))
		}
		best = min(best, worst)
	}
	if got > 0 {
		errW = best
	}
	for i := 1; i < got; i++ {
		if w[i] < w[i-1] {
			t.Fatalf("w not increasing at %d: %v", i, w[:got])
		}
	}
	if abstol == 0 && n > 0 {
		ratio := errW / (float64(max(n, 1)) * ulp * anorm)
		syevrWorstVal[prec] = max(syevrWorstVal[prec], ratio)
	}
	if errW > tol {
		t.Fatalf("eigenvalue error %.3g > %.3g (m %d)", errW, tol, got)
	}
	if jobz != lapack.EigenvaluesAndVectors || got == 0 {
		return
	}
	nf := float64(n)
	var resMax, ortMax float64
	for j := 0; j < got; j++ {
		var s float64
		for i := 0; i < n; i++ {
			r := -float64(w[j]) * float64(z[i+j*ldz])
			for k := 0; k < n; k++ {
				r += m[i+k*n] * float64(z[k+j*ldz])
			}
			s += math.Abs(r)
		}
		resMax = max(resMax, s)
	}
	for j := 0; j < got; j++ {
		var s float64
		for k := 0; k < got; k++ {
			var dot float64
			for i := 0; i < n; i++ {
				dot += float64(z[i+j*ldz]) * float64(z[i+k*ldz])
			}
			if j == k {
				dot--
			}
			s += math.Abs(dot)
		}
		ortMax = max(ortMax, s)
	}
	res := resMax / (nf * anorm * ulp)
	ort := ortMax / (nf * ulp)
	key := prec + "/" + im.name
	syevrWorstRes[key] = max(syevrWorstRes[key], res)
	syevrWorstOrt[key] = max(syevrWorstOrt[key], ort)
	if res > kRes || ort > kOrt || math.IsNaN(res) || math.IsNaN(ort) {
		t.Fatalf("residual ratio %.3g (K %g), orthogonality ratio %.3g (K %g)", res, kRes, ort, kOrt)
	}
}

// TestSyevrArgErrors: the illegal parameters, in the reference's order, and the
// rejection of a NaN or an empty interval. (The name ends in "Errors": the fast
// phase of cmd/guardmut selects the argument-check tests by that suffix.)
func TestSyevrArgErrors(t *testing.T) {
	nan := math.NaN()
	cases := []struct {
		name            string
		jobz            lapack.Jobz
		rng             lapack.Range
		uplo            blas.Uplo
		n, lda          int
		vl, vu          float64
		il, iu, ldz, lw int
		want            int
	}{
		{"jobz", 'X', 'A', blas.Upper, 3, 3, 0, 0, 1, 3, 3, 0, -1},
		{"range", 'V', 'X', blas.Upper, 3, 3, 0, 0, 1, 3, 3, 0, -2},
		{"uplo", 'V', 'A', 'X', 3, 3, 0, 0, 1, 3, 3, 0, -3},
		{"n", 'V', 'A', blas.Upper, -1, 3, 0, 0, 1, 3, 3, 0, -4},
		{"lda", 'V', 'A', blas.Upper, 3, 2, 0, 0, 1, 3, 3, 0, -6},
		{"vl=vu", 'V', 'V', blas.Upper, 3, 3, 1, 1, 1, 3, 3, 0, -8},
		{"vl>vu", 'V', 'V', blas.Upper, 3, 3, 2, 1, 1, 3, 3, 0, -8},
		{"vl NaN", 'V', 'V', blas.Upper, 3, 3, nan, 1, 1, 3, 3, 0, -8},
		{"vu NaN", 'V', 'V', blas.Upper, 3, 3, 0, nan, 1, 3, 3, 0, -8},
		{"il low", 'V', 'I', blas.Upper, 3, 3, 0, 0, 0, 3, 3, 0, -9},
		{"il high", 'V', 'I', blas.Upper, 3, 3, 0, 0, 4, 4, 3, 0, -9},
		{"iu low", 'V', 'I', blas.Upper, 3, 3, 0, 0, 2, 1, 3, 0, -10},
		{"iu high", 'V', 'I', blas.Upper, 3, 3, 0, 0, 1, 4, 3, 0, -10},
		{"ldz", 'V', 'A', blas.Upper, 3, 3, 0, 0, 1, 3, 2, 0, -15},
		{"ldz0", 'N', 'A', blas.Upper, 3, 3, 0, 0, 1, 3, 0, 0, -15},
		{"n0 il", 'N', 'I', blas.Upper, 0, 1, 0, 0, 2, 0, 1, 0, -9},
	}
	for _, c := range cases {
		a := make([]float64, 9)
		w := make([]float64, 3)
		z := make([]float64, 9)
		isuppz := make([]int, 6)
		m, info, err := lapack.Dsyevr(c.jobz, c.rng, c.uplo, c.n, a, c.lda, c.vl, c.vu, c.il, c.iu, 0, w, z, c.ldz, isuppz)
		if info != c.want || err == nil || m != 0 {
			t.Errorf("%s: m %d info %d err %v, want info %d", c.name, m, info, err, c.want)
		}
		m, info, err = netlib.Dsyevr(c.jobz, c.rng, c.uplo, c.n, a, c.lda, c.vl, c.vu, c.il, c.iu, 0, w, z, c.ldz, isuppz)
		if info != c.want || err == nil || m != 0 {
			t.Errorf("netlib %s: m %d info %d err %v, want info %d", c.name, m, info, err, c.want)
		}
		s := make([]float32, 9)
		m, info, err = lapack.Ssyevr(c.jobz, c.rng, c.uplo, c.n, s, c.lda, float32(c.vl), float32(c.vu), c.il, c.iu, 0, make([]float32, 3), make([]float32, 9), c.ldz, isuppz)
		if info != c.want || err == nil || m != 0 {
			t.Errorf("single %s: m %d info %d err %v, want info %d", c.name, m, info, err, c.want)
		}
	}
	// Short slices: a 5, w 13, z 14, isuppz 16.
	short := []struct {
		name           string
		la, lw, lz, lp int
		want           int
	}{
		{"a", 8, 3, 9, 6, -5},
		{"w", 9, 2, 9, 6, -13},
		{"z", 9, 3, 8, 6, -14},
		{"isuppz", 9, 3, 9, 5, -16},
	}
	// Without the length guard the kernel indexes past the slice and panics; the
	// recover turns that into an assertion failure naming the missing refusal.
	for _, f := range []struct {
		pkg string
		fn  func(lapack.Jobz, lapack.Range, blas.Uplo, int, []float64, int, float64, float64, int, int, float64, []float64, []float64, int, []int) (int, int, error)
	}{{"lapack", lapack.Dsyevr}, {"netlib", netlib.Dsyevr}} {
		for _, c := range short {
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Errorf("%s short %s: no refusal, panicked: %v", f.pkg, c.name, r)
					}
				}()
				_, info, err := f.fn('V', 'A', blas.Upper, 3, make([]float64, c.la), 3, 0, 0, 1, 3, 0, make([]float64, c.lw), make([]float64, c.lz), 3, make([]int, c.lp))
				if info != c.want || err == nil {
					t.Errorf("%s short %s: info %d err %v, want %d", f.pkg, c.name, info, err, c.want)
				}
			}()
		}
	}
	// A lower-case flag is accepted.
	a := []float64{2, 0, 0, 0, 1, 0, 0, 0, 3}
	w := make([]float64, 3)
	m, info, err := lapack.Dsyevr('n', 'a', 'u', 3, a, 3, 0, 0, 1, 3, 0, w, nil, 1, nil)
	if m != 3 || info != 0 || err != nil || w[0] != 1 || w[1] != 2 || w[2] != 3 {
		t.Errorf("lower case: m %d info %d err %v w %v", m, info, err, w)
	}
}

// FuzzSyevr drives the argument validation of Dsyevr and Ssyevr with arbitrary flags,
// dimensions, bounds and slice lengths: nothing panics, an illegal parameter gives
// info = -p with an error, and an accepted call returns 0 <= m <= n eigenvalues in
// increasing order.
func FuzzSyevr(f *testing.F) {
	f.Add(byte('V'), byte('A'), byte('U'), int8(3), int8(3), 0.0, 1.0, int8(1), int8(3), int8(3), uint8(0), uint64(1))
	f.Add(byte('N'), byte('V'), byte('L'), int8(5), int8(5), -1.0, 1.0, int8(1), int8(1), int8(1), uint8(0), uint64(2))
	f.Add(byte('V'), byte('I'), byte('U'), int8(6), int8(7), 0.0, 0.0, int8(2), int8(4), int8(6), uint8(0), uint64(3))
	f.Add(byte('V'), byte('V'), byte('L'), int8(4), int8(4), math.NaN(), 1.0, int8(1), int8(1), int8(4), uint8(0), uint64(4))
	f.Add(byte('V'), byte('A'), byte('U'), int8(4), int8(4), 0.0, 0.0, int8(1), int8(1), int8(4), uint8(3), uint64(5))
	// The two matrices that crashed the rescale after a failed Stebz.
	f.Add(byte('N'), byte('I'), byte('U'), int8(2), int8(2), 0.0, 0.0, int8(2), int8(2), int8(2), uint8(16), uint64(1)<<32|7)
	f.Add(byte('V'), byte('A'), byte('U'), int8(2), int8(2), 0.0, 0.0, int8(1), int8(2), int8(2), uint8(32), uint64(1)<<32|9)
	f.Add(byte('V'), byte('A'), byte('U'), int8(3), int8(3), 0.0, 0.0, int8(1), int8(3), int8(3), uint8(16), uint64(2))
	f.Add(byte('x'), byte('i'), byte('l'), int8(-1), int8(0), 5.0, 1.0, int8(-3), int8(99), int8(0), uint8(1), uint64(6))
	f.Fuzz(func(t *testing.T, jobz, rng, uplo byte, n8, lda8 int8, vl, vu float64, il8, iu8, ldz8 int8, short uint8, seed uint64) {
		n := int(n8) % 12
		lda, il, iu, ldz := int(lda8)%14, int(il8)%14, int(iu8)%14, int(ldz8)%14
		r := newRNG(seed)
		sz := func(k int) int { return max(k-int(short&3)*(1+int(short>>2)%2), 0) }
		a := make([]float64, sz(max(lda, 1)*max(n, 1)))
		// Entries: finite in [-1, 1], or (by the seed) NaN, +-Inf, huge or tiny.
		special := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 1e307, -1e307, 1e-307, 1e-320, 3e38, 1e-40}
		for i := range a {
			a[i] = 2*r.Float64() - 1
			if k := r.Uint64(); k%7 == 0 {
				a[i] = special[(k>>8)%uint64(len(special))]
			} else if k%7 == 1 {
				a[i] *= special[3+(k>>8)%6]
			}
		}
		// Bits 4-5 of short pick a fixed matrix, the two that once crashed
		// Syevr (index out of range after a failed Stebz): 1 is {1,0,0,+Inf},
		// 2 is 1e307 throughout (+Inf in float32).
		switch (short >> 4) & 3 {
		case 1:
			copy(a, []float64{1, 0, 0, math.Inf(1)})
		case 2:
			for i := range a {
				a[i] = 1e307
			}
		}
		abstol := []float64{0, 1e-3, 1e-12, -1, math.NaN(), 1e300}[(seed>>32)%6]
		w := make([]float64, sz(max(n, 0)))
		z := make([]float64, sz(max(ldz, 1)*max(n, 1)))
		isuppz := make([]int, sz(2*max(n, 0)))
		m, info, err := lapack.Dsyevr(lapack.Jobz(jobz), lapack.Range(rng), blas.Uplo(uplo), n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
		if (info < 0) != (err != nil) {
			t.Fatalf("info %d, err %v", info, err)
		}
		if info < 0 {
			if m != 0 || info < -16 {
				t.Fatalf("m %d info %d", m, info)
			}
			return
		}
		if m < 0 || m > max(n, 0) {
			t.Fatalf("m %d for n %d", m, n)
		}
		for i := 1; i < m; i++ {
			if w[i] < w[i-1] {
				t.Fatalf("w not increasing: %v", w[:m])
			}
		}
		a32 := make([]float32, len(a))
		_, info32, err32 := lapack.Ssyevr(lapack.Jobz(jobz), lapack.Range(rng), blas.Uplo(uplo), n, a32, lda, float32(vl), float32(vu), il, iu, float32(abstol), make([]float32, len(w)), make([]float32, len(z)), ldz, make([]int, len(isuppz)))
		if (info32 < 0) != (err32 != nil) {
			t.Fatalf("single: info %d, err %v", info32, err32)
		}
	})
}
