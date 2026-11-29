package lapack_test

import (
	"math"
	"math/big"
	"strconv"
	"testing"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/internal/oracle"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

func TestSyevdArgErrors(t *testing.T) {
	eachD(t, syevdArgT[float64], syevdArgT[float32])
}

func syevdArgT[T float](t *testing.T, im dimpl[T]) {
	a9, a8 := make([]T, 9), make([]T, 8)
	d3, d2 := make([]T, 3), make([]T, 2)
	N, V := lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors

	sd := func(what string, p int, jobz lapack.Jobz, uplo blas.Uplo, n int, a []T, lda int, w []T) {
		t.Helper()
		info, err := im.syevd(jobz, uplo, n, a, lda, w)
		wantArg(t, "syevd "+what, err, p, &info)
	}
	sd("jobz", 1, 'X', 'L', 3, a9, 3, d3)
	sd("uplo", 2, V, 'X', 3, a9, 3, d3)
	sd("n", 3, V, 'L', -1, a9, 3, d3)
	sd("lda", 5, V, 'L', 3, a9, 2, d3)
	sd("lda zero", 5, V, 'U', 0, a9, 0, d3)
	sd("a short", 4, V, 'L', 3, a8, 3, d3)
	sd("w short", 6, N, 'U', 3, a9, 3, d2)
	if info, err := im.syevd('v', 'l', 0, nil, 1, nil); err != nil || info != 0 {
		t.Fatalf("syevd lower case, n=0: info %d, err %v", info, err)
	}
	a1, w1 := []T{-2.5}, []T{0}
	if info, err := im.syevd(V, 'U', 1, a1, 1, w1); err != nil || info != 0 || w1[0] != -2.5 || a1[0] != 1 {
		t.Fatalf("syevd n=1: info %d, err %v, w %v, a %v", info, err, w1, a1)
	}
	a1, w1 = []T{-2.5}, []T{0}
	if info, err := im.syevd(N, 'l', 1, a1, 1, w1); err != nil || info != 0 || w1[0] != -2.5 || a1[0] != -2.5 {
		t.Fatalf("syevd N n=1: info %d, err %v, w %v, a %v", info, err, w1, a1)
	}

	om := func(what string, p int, side blas.Side, uplo blas.Uplo, tr blas.Transpose, m, n int, a []T, lda int, tau, c []T, ldc int) {
		t.Helper()
		wantArg(t, "ormtr "+what, im.ormtr(side, uplo, tr, m, n, a, lda, tau, c, ldc), p, nil)
	}
	t2, t1 := make([]T, 2), make([]T, 1)
	om("side", 1, 'X', 'L', 'N', 3, 3, a9, 3, t2, a9, 3)
	om("uplo", 2, 'L', 'X', 'N', 3, 3, a9, 3, t2, a9, 3)
	om("trans", 3, 'L', 'U', 'X', 3, 3, a9, 3, t2, a9, 3)
	om("trans C", 3, 'L', 'U', 'C', 3, 3, a9, 3, t2, a9, 3)
	om("m", 4, 'L', 'U', 'N', -1, 3, a9, 3, t2, a9, 3)
	om("n", 5, 'R', 'U', 'N', 3, -1, a9, 3, t2, a9, 3)
	om("lda left", 7, 'L', 'U', 'N', 3, 2, a9, 2, t2, a9, 3)
	om("lda right", 7, 'R', 'L', 'T', 2, 3, a9, 2, t2, a9, 2)
	om("ldc", 10, 'L', 'L', 'T', 3, 2, a9, 3, t2, a9, 2)
	om("a short left", 6, 'L', 'U', 'N', 3, 3, a8, 3, t2, a9, 3)
	om("a short right", 6, 'R', 'L', 'N', 3, 3, a8, 3, t2, a9, 3)
	om("tau short left", 8, 'L', 'U', 'N', 3, 3, a9, 3, t1, a9, 3)
	om("tau short right", 8, 'R', 'L', 'N', 3, 3, a9, 3, t1, a9, 3)
	om("c short", 9, 'L', 'U', 'N', 3, 3, a9, 3, t2, a8, 3)
	// Lower case flags, and the quick returns (m = 0, n = 0, nq = 1) that come
	// before the slice checks.
	for _, c := range []struct {
		side blas.Side
		m, n int
	}{{'l', 0, 3}, {'r', 3, 0}, {'L', 1, 3}, {'R', 3, 1}} {
		if err := im.ormtr(c.side, 'u', 't', c.m, c.n, nil, max(1, c.m, c.n), nil, nil, max(1, c.m)); err != nil {
			t.Fatalf("ormtr quick return %c %d %d: %v", c.side, c.m, c.n, err)
		}
	}
}

// TestSyevdAgreeOnArguments: lapack and netlib agree on every argument error and on
// INFO of Syevd and Ormtr over a grid that includes invalid dimensions and short
// slices (both call internal/check, so this is the test that the wrappers order
// the checks and the quick returns alike; TestSyevdArgErrors is the independent
// one).
func TestSyevdAgreeOnArguments(t *testing.T) {
	defer noPanic(t)
	for _, jz := range []lapack.Jobz{'N', 'V', 'X'} {
		for _, up := range []blas.Uplo{'U', 'L', 'X'} {
			for _, n := range []int{-1, 0, 1, 4} {
				for _, lda := range []int{0, 1, 4} {
					for _, la := range []int{0, 5, 16} {
						for _, lw := range []int{0, 2, 4} {
							a1, a2 := make([]float64, la), make([]float64, la)
							i1, e1 := lapack.Dsyevd(jz, up, n, a1, lda, make([]float64, lw))
							i2, e2 := netlib.Dsyevd(jz, up, n, a2, lda, make([]float64, lw))
							if i1 != i2 || !sameErr(e1, e2) {
								t.Fatalf("syevd %c %c %d %d %d %d: (%d, %v) vs (%d, %v)", jz, up, n, lda, la, lw, i1, e1, i2, e2)
							}
						}
					}
				}
			}
		}
	}
	for _, sd := range []blas.Side{'L', 'R', 'X'} {
		for _, up := range []blas.Uplo{'U', 'L'} {
			for _, tr := range []blas.Transpose{'N', 'T', 'C'} {
				for _, m := range []int{-1, 0, 1, 4} {
					for _, n := range []int{-1, 0, 1, 4} {
						for _, ld := range []int{0, 1, 4} {
							for _, la := range []int{0, 5, 16} {
								for _, lt := range []int{0, 2, 4} {
									a1, a2 := make([]float64, la), make([]float64, la)
									c1, c2 := make([]float64, la), make([]float64, la)
									e1 := lapack.Dormtr(sd, up, tr, m, n, a1, ld, make([]float64, lt), c1, ld)
									e2 := netlib.Dormtr(sd, up, tr, m, n, a2, ld, make([]float64, lt), c2, ld)
									if !sameErr(e1, e2) {
										t.Fatalf("ormtr %c %c %c %d %d %d %d %d: %v vs %v", sd, up, tr, m, n, ld, la, lt, e1, e2)
									}
								}
							}
						}
					}
				}
			}
		}
	}
}

// TestSyevdHuge: dimensions whose product overflows 32 bits (and far more) are
// refused by the length checks before anything is allocated.
func TestSyevdHuge(t *testing.T) {
	hg := math.MaxInt32
	info, err := lapack.Dsyevd('V', 'U', hg, make([]float64, 4), hg, make([]float64, 4))
	wantArg(t, "syevd huge", err, 4, &info)
	info, err = netlib.Ssyevd('V', 'L', hg, make([]float32, 4), hg, make([]float32, 4))
	wantArg(t, "syevd huge", err, 4, &info)
	wantArg(t, "ormtr huge", lapack.Dormtr('L', 'U', 'N', hg, 3, make([]float64, 4), hg, make([]float64, 4), make([]float64, 4), hg), 6, nil)
	wantArg(t, "ormtr huge", netlib.Sormtr('R', 'L', 'T', 3, hg, make([]float32, 4), hg, make([]float32, 4), make([]float32, 4), 3), 6, nil)
}

func TestSyevdNaNInf(t *testing.T) {
	eachD(t, syevdNaNInf[float64], syevdNaNInf[float32])
}

func syevdNaNInf[T float](t *testing.T, im dimpl[T]) {
	rng := newRNG(45)
	bad := []float64{math.NaN(), math.Inf(1), math.Inf(-1)}
	for _, n := range []int{2, 3, 5, 17, 40} {
		for _, b := range bad {
			for _, pos := range []int{0, n / 2, n*n - 1} {
				for _, up := range []bool{true, false} {
					a := denseSym[T]("dense/random", n, n, up, 1, rng)
					a[pos] = T(b)
					for _, jz := range []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors} {
						im.syevd(jz, uploOf(up), n, clone(a), n, make([]T, n))
					}
				}
			}
		}
	}
}

// TestSyevdNonConvergence: a divide and conquer whose QL/QR leaves, or whose secular
// equation solvers, run out of iterations returns INFO > 0 and no panic.
func TestSyevdNonConvergence(t *testing.T) {
	eachD(t, syevdNonConv[float64], syevdNonConv[float32])
}

func syevdNonConv[T float](t *testing.T, im dimpl[T]) {
	rng := newRNG(46)
	n := 40
	for _, mode := range []string{"maxit", "laed4", "laed6"} {
		switch mode {
		case "maxit":
			lapack.SetMaxIt(t, 1)
		case "laed4":
			lapack.SetMaxIt(t, 30)
			lapack.SetMaxItLaed4(t, 0)
		case "laed6":
			lapack.SetMaxItLaed4(t, 30)
			lapack.SetMaxItLaed6(t, 0)
		}
		for _, up := range []bool{true, false} {
			for _, kind := range []string{"dense/random", "dense/clustered", "dense/repeated"} {
				a := denseSym[T](kind, n, n, up, 1, rng)
				info, err := im.syevd(lapack.EigenvaluesAndVectors, uploOf(up), n, a, n, make([]T, n))
				if err != nil || info < 0 {
					t.Fatalf("%s %s: info %d, err %v", mode, kind, info, err)
				}
				// Laed6 is reached only by some secular equations: nothing to assert on
				// its INFO but that it terminates. A matrix that deflates every merge
				// avoids Laed4, so the clustered ones are not asserted either.
				if (mode == "maxit" || mode == "laed4") && kind == "dense/random" && info == 0 {
					t.Fatalf("%s %s: info 0", mode, kind)
				}
			}
		}
	}
}

// exactTridQ forms the orthogonal matrix of order nq that Sytrd represents by its
// stored reflectors, in 256-bit arithmetic: Q = H(1) ... H(nq-1) for the lower
// triangle, H(nq-1) ... H(1) for the upper one, H(i) = I - tau(i) v v**T, with
// v(1:i) = 0, v(i+1) = 1, v(i+2:nq) = A(i+2:nq,i) (lower) and v(i+1:nq) = 0, v(i) = 1,
// v(1:i-1) = A(1:i-1,i+1) (upper).
func exactTridQ[T float](a []T, lda int, tau []T, nq int, up bool) bm {
	q := identityBM(nq)
	v := make([]*big.Float, nq)
	w := bf()
	tmp := bf()
	apply := func(p int) { // Q := Q (I - tau v v')
		for k := range v {
			v[k] = bf()
		}
		if up {
			v[p].SetInt64(1)
			for k := 0; k < p; k++ {
				v[k].Set(oracle.B(a[k+(p+1)*lda]))
			}
		} else {
			v[p+1].SetInt64(1)
			for k := p + 2; k < nq; k++ {
				v[k].Set(oracle.B(a[k+p*lda]))
			}
		}
		tp := oracle.B(tau[p])
		for r := 0; r < nq; r++ {
			w.SetInt64(0)
			for k := 0; k < nq; k++ {
				w.Add(w, tmp.Mul(q.at(r, k), v[k]))
			}
			w.Mul(w, tp)
			for c := 0; c < nq; c++ {
				q.at(r, c).Sub(q.at(r, c), tmp.Mul(w, v[c]))
			}
		}
	}
	if up {
		for p := nq - 2; p >= 0; p-- {
			apply(p)
		}
	} else {
		for p := 0; p <= nq-2; p++ {
			apply(p)
		}
	}
	return q
}

// TestOrmtrBound: for every side, uplo, trans, a few orders (1 and 2 included), the
// blocked and the unblocked code: the computed Q*C differs from the exact product
// by the exact Q (formed from the stored reflectors) with C by at most
// gamma_{8n+16} ||C||_F.
func TestOrmtrBound(t *testing.T) {
	defer reportCalib(t)
	eachD(t, ormtrBoundT[float64], ormtrBoundT[float32])
}

func ormtrBoundT[T float](t *testing.T, im dimpl[T]) {
	rng := newRNG(47)
	orders := []int{1, 2, 3, 5, 9, 17}
	if !testing.Short() {
		orders = append(orders, 33)
	}
	nb0, nx0, _ := lapack.QR()
	for _, onb := range []int{0, 2, 3, 64} {
		lapack.SetQR(t, nb0, nx0, onb)
		for _, nq := range orders {
			for _, up := range []bool{true, false} {
				lda := nq + rng.IntN(3)
				a := denseSym[T]("dense/random", nq, lda, up, 1, rng)
				d, e, tau := make([]T, nq), make([]T, max(1, nq-1)), make([]T, max(1, nq-1))
				if err := im.sytrd(uploOf(up), nq, a, lda, d, e, tau); err != nil {
					t.Fatal(err)
				}
				q := exactTridQ(a, lda, tau, nq, up)
				for _, left := range []bool{true, false} {
					for _, trans := range []blas.Transpose{'N', 'T'} {
						m, n := nq, 1+rng.IntN(7)
						if !left {
							m, n = 1+rng.IntN(7), nq
						}
						ldc := m + rng.IntN(3)
						c := make([]T, ldc*n)
						for i := range c {
							c[i] = T(rng.NormFloat64())
						}
						cb := toBM(c, m, n, ldc)
						qq := q
						if trans == 'T' {
							qq = q.T()
						}
						var want bm
						side := blas.Right
						if left {
							want, side = mul(qq, cb), blas.Left
						} else {
							want = mul(cb, qq)
						}
						got := clone(c)
						if err := im.ormtr(side, uploOf(up), trans, m, n, a, lda, tau, got, ldc); err != nil {
							t.Fatal(err)
						}
						what := "ormtr " + strconv.Itoa(nq) + "/" + string(side) + "/" + string(trans) + "/" + triName(up) + "/nb" + strconv.Itoa(onb)
						record(t, tag[T]("ormtr QC"), ratio[T](fro(sub(toBM(got, m, n, ldc), want)), fro(cb), 8*nq+16))
						for j := 0; j < n; j++ {
							for i := m; i < ldc; i++ {
								if got[i+j*ldc] != c[i+j*ldc] {
									t.Fatalf("%s: padding of C modified", what)
								}
							}
						}
					}
				}
			}
		}
	}
}

// FuzzSyevd drives Dsyevd and netlib.Dsyevd with arbitrary orders, leading
// dimensions, slice lengths and data. Nothing panics; the two agree on the
// ArgError and on INFO; an error leaves the output as it was; on finite data of
// moderate magnitude the eigenvalues ascend and the residual is small. The
// divide and conquer is forced below SMLSIZ by the flavor.
func FuzzSyevd(f *testing.F) {
	f.Add(uint8(5), uint64(1), true, true, uint8(0), int8(0), int8(0))
	f.Add(uint8(33), uint64(2), false, true, uint8(0), int8(1), int8(0))
	f.Add(uint8(7), uint64(3), true, false, uint8(1), int8(0), int8(-1))
	f.Add(uint8(40), uint64(4), false, false, uint8(3), int8(0), int8(0))
	f.Add(uint8(2), uint64(5), true, true, uint8(2), int8(-1), int8(0))
	f.Add(uint8(47), uint64(6), true, true, uint8(0), int8(2), int8(1))
	f.Add(uint8(44), uint64(7), true, false, uint8(0), int8(0), int8(0))
	f.Fuzz(func(t *testing.T, n8 uint8, seed uint64, vec, up bool, flavor uint8, dl, dlen int8) {
		if seed%2 == 1 {
			lapack.SetSmlsiz(t, 4)
		}
		// Bit 1 of the seed picks the precision, so that the corpus of float64 inputs
		// keeps its meaning.
		if seed&2 != 0 {
			fuzzSyevd(t, dimpls32[0], dimpls32[1], n8, seed, vec, up, flavor, dl, dlen)
		} else {
			fuzzSyevd(t, dimpls64[0], dimpls64[1], n8, seed, vec, up, flavor, dl, dlen)
		}
	})
}

// fuzzSyevd is the body of FuzzSyevd in one precision; lp and nl are the lapack
// and netlib entry points. The residual, the column residual and the orthogonality
// are bounded as in TestSyevd, by gamma_{kSyevd(n)} against the exact products.
func fuzzSyevd[T float](t *testing.T, lp, nl dimpl[T], n8 uint8, seed uint64, vec, up bool, flavor uint8, dl, dlen int8) {
	{
		n := int(n8) % 48
		rng := newRNG(seed)
		lda := max(0, n+int(dl)%3)
		a := make([]T, max(0, matLen(n, n, lda)+int(dlen)%3))
		for i := range a {
			a[i] = T(rng.NormFloat64())
		}
		plant(a, seed, flavor)
		w := make([]T, max(0, n+int(dlen)%2))
		jz := lapack.EigenvaluesOnly
		if vec {
			jz = lapack.EigenvaluesAndVectors
		}
		a1, a2 := clone(a), clone(a)
		w1, w2 := clone(w), clone(w)
		i1, e1 := lp.syevd(jz, uploOf(up), n, a1, lda, w1)
		i2, e2 := nl.syevd(jz, uploOf(up), n, a2, lda, w2)
		if !sameErr(e1, e2) || i1 != i2 {
			t.Fatalf("lapack (info %d, %v) and netlib (info %d, %v) disagree", i1, e1, i2, e2)
		}
		if e1 != nil && (!same(a1, a) || !same(w1, w)) {
			t.Fatalf("an error modified the output")
		}
		if e1 != nil || i1 != 0 || n == 0 || !modest(a) {
			return
		}
		for i := 1; i < n; i++ {
			if w1[i] < w1[i-1] {
				t.Fatalf("not ascending")
			}
		}
		if !vec {
			return
		}
		ab := symFull(a, n, lda, up)
		norm := fro(ab)
		res := sub(mul(ab, toBM(a1, n, n, lda)), scaleCols(a1, n, lda, w1))
		record(t, tag[T]("fuzz syevd AZ-ZL"), ratio[T](fro(res), norm, kSyevd(n)))
		for j := 0; j < n; j++ {
			record(t, tag[T]("fuzz syevd column residual"), ratio[T](colNorm2(res, j), norm, kSyevd(n)))
		}
		record(t, tag[T]("fuzz syevd Z'Z-I"), ratio[T](orthDefect(a1, n, lda), bf().Sqrt(bf().SetInt64(int64(n))), kSyevd(n)))
	}
}
