package lapack_test

import "testing"

// The fuzz targets of the bidiagonal reduction drive lapack and netlib as those of
// QR do (fuzz_qr_test.go): arbitrary dimensions, leading dimension, slice lengths,
// block sizes and data. Each asserts that nothing panics; that the two agree on
// the *blas.ArgError; that an error or a quick return leaves every output as it
// was; that on finite data of moderate magnitude both are within the bound against
// the exact product of the stored reflectors; and, for the default block sizes
// (netlib has no others), that NaN and Inf reach the same elements in both.

func fuzzGebrd[T float](t *testing.T, m8, n8, ldaD, dA, dD, dE, dQ, dP int8, flavor uint8, seed uint64, cfg uint8, ims []bimpl[T]) {
	cs := brdConfigs("lapack")
	c := cs[int(cfg)%len(cs)]
	setBrd(t, c)
	m, n := dimOf(m8), dimOf(n8)
	lda := max(1, m) + int(ldaD)%4
	k := max(min(m, n), 0)
	full := general[T](newRNG(seed), max(m, 0), max(n, 0), max(lda, 1))
	plant(full, seed, flavor)
	a0 := resize(full, matLen(max(m, 0), max(n, 0), max(lda, 1)), dA)
	in := [4][]T{resize[T](nil, k, dD), resize[T](nil, max(k-1, 0), dE), resize[T](nil, k, dQ), resize[T](nil, k, dP)}
	var errs [2]error
	var as [2][]T
	var out [2][4][]T
	for i, im := range ims {
		as[i] = clone(a0)
		for j := range in {
			out[i][j] = clone(in[j])
		}
		errs[i] = im.gebrd(m, n, as[i], lda, out[i][0], out[i][1], out[i][2], out[i][3])
	}
	if !sameErr(errs[0], errs[1]) {
		t.Fatalf("lapack and netlib disagree: %v, %v", errs[0], errs[1])
	}
	if errs[0] != nil || k == 0 || m <= 0 || n <= 0 {
		for i := range as {
			same4 := true
			for j := range in {
				same4 = same4 && same(out[i][j], in[j])
			}
			if !same(as[i], a0) || !same4 {
				t.Fatal("an error or a quick return modified its arguments")
			}
		}
		return
	}
	lens := [4]int{k, k - 1, k, k}
	for i := range out {
		for j := range out[i] {
			// The elements past those asked for are not written.
			if !same(out[i][j][lens[j]:], in[j][lens[j]:]) {
				t.Fatalf("%s wrote past the end of output %d", ims[i].name, j)
			}
		}
	}
	if c == (brdConfig{}) {
		classSame(t, "a", as[0], as[1])
		for j := range in {
			classSame(t, "d e tauq taup", out[0][j], out[1][j])
		}
	}
	if flavor%5 != 0 || !modest(a0) {
		return
	}
	for i := range as {
		o := out[i]
		if !modest(as[i], o[0][:k], o[1][:k-1], o[2][:k], o[3][:k]) {
			continue
		}
		checkBrd(t, a0, as[i], m, n, lda, o[0][:k], o[1][:k-1], o[2][:k], o[3][:k])
	}
}

func FuzzDgebrd(f *testing.F) {
	f.Add(int8(7), int8(5), int8(0), int8(0), int8(0), int8(0), int8(0), int8(0), uint8(0), uint64(1), uint8(0))
	f.Fuzz(func(t *testing.T, m, n, ldaD, dA, dD, dE, dQ, dP int8, flavor uint8, seed uint64, cfg uint8) {
		fuzzGebrd(t, m, n, ldaD, dA, dD, dE, dQ, dP, flavor, seed, cfg, bimpls64)
	})
}

func FuzzSgebrd(f *testing.F) {
	f.Add(int8(7), int8(5), int8(0), int8(0), int8(0), int8(0), int8(0), int8(0), uint8(0), uint64(1), uint8(0))
	f.Fuzz(func(t *testing.T, m, n, ldaD, dA, dD, dE, dQ, dP int8, flavor uint8, seed uint64, cfg uint8) {
		fuzzGebrd(t, m, n, ldaD, dA, dD, dE, dQ, dP, flavor, seed, cfg, bimpls32)
	})
}
