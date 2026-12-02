package ozaki

import (
	"errors"
	"math"
	"math/big"
	"math/bits"
	"testing"
)

// gen returns uniform entries in (-1, 1) scaled by 2^exp.
func gen(r interface{ Float64() float64 }, exp int) func(i, j int) float64 {
	return func(i, j int) float64 { return math.Ldexp(2*r.Float64()-1, exp) }
}

func TestRandomWithinBound(t *testing.T) {
	r := newRand(1)
	for _, s := range []int{2, 3, 6, 10, 14, 16, 20, 24} {
		for _, sh := range [][3]int{{1, 1, 1}, {5, 4, 7}, {9, 3, 40}, {2, 11, 1}} {
			m, n, k := sh[0], sh[1], sh[2]
			a := colMajor(m, k, m+2, gen(r, 3))
			b := colMajor(k, n, k+1, gen(r, -5))
			checkBound(t, m, n, k, a, m+2, b, k+1, &Options{Moduli: s})
		}
	}
}

// TestDGEMMLevelAccuracy: with 16 moduli on well-scaled data the result is
// within a few units in the last place of the exact product, a few orders of
// magnitude better than the stated (worst-case) bound.
func TestDGEMMLevelAccuracy(t *testing.T) {
	r := newRand(2)
	const m, n, k = 12, 12, 64
	a := colMajor(m, k, m, gen(r, 0))
	b := colMajor(k, n, k, gen(r, 0))
	c := make([]float64, m*n)
	if err := Gemm(m, n, k, a, m, b, k, c, m, nil); err != nil {
		t.Fatal(err)
	}
	ex := exactGemm(m, n, k, a, m, b, k)
	for i, x := range c {
		d := new(big.Float).Sub(bf(x), ex[i])
		d.Abs(d)
		df, _ := d.Float64()
		ef, _ := ex[i].Float64()
		if df > 4*math.Abs(ef)*0x1p-53*float64(k) {
			t.Fatalf("entry %d: error %g for value %g", i, df, ef)
		}
	}
}

// TestSkewedRows: rows mixing 2^0 and 2^-40 entries, columns with mixed
// magnitudes. The bound holds, and it is not native's: the emulation is less
// accurate than K u |A||B| on some entry (the documented caveat).
func TestSkewedRows(t *testing.T) {
	r := newRand(3)
	const m, n, k = 6, 6, 32
	skew := func(i, j int) float64 {
		x := 2*r.Float64() - 1
		if (i+j)%3 == 0 {
			return x
		}
		return math.Ldexp(x, -40-int(r.Uint64()%20))
	}
	a := colMajor(m, k, m, skew)
	b := colMajor(k, n, k, skew)
	opt := &Options{Moduli: 8}
	checkBound(t, m, n, k, a, m, b, k, opt)

	c := make([]float64, m*n)
	if err := Gemm(m, n, k, a, m, b, k, c, m, opt); err != nil {
		t.Fatal(err)
	}
	ex := exactGemm(m, n, k, a, m, b, k)
	worse := false
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			var absAB float64 // (|A||B|)_ij
			for q := 0; q < k; q++ {
				absAB += math.Abs(a[i+q*m] * b[q+j*k])
			}
			d := new(big.Float).Sub(bf(c[i+j*m]), ex[i+j*m])
			df, _ := d.Abs(d).Float64()
			worse = worse || df > float64(k)*0x1p-53*absAB
		}
	}
	if !worse {
		t.Fatal("expected an entry less accurate than native on skewed rows")
	}
}

// TestControlBoundCanFail: the assertion is not vacuous. Shrinking the bound
// by 2^-12 makes it fail, and so does a result with one low bit flipped.
func TestControlBoundCanFail(t *testing.T) {
	r := newRand(4)
	const m, n, k = 8, 8, 64
	a := colMajor(m, k, m, gen(r, 0))
	b := colMajor(k, n, k, gen(r, 0))
	opt := &Options{Moduli: 3}
	h, _ := ScaleBits(opt)
	c := make([]float64, m*n)
	if err := Gemm(m, n, k, a, m, b, k, c, m, opt); err != nil {
		t.Fatal(err)
	}
	ex := exactGemm(m, n, k, a, m, b, k)
	e := boundE(m, n, k, a, m, b, k, h)
	if w := violation(c, m, m, n, ex, e, 1); w > 1 {
		t.Fatalf("bound violated: %g", w)
	} else if w < 0x1p-12 {
		t.Fatalf("errors (%g of the bound) too small for the control", w)
	}
	if w := violation(c, m, m, n, ex, e, 0x1p-12); w <= 1 {
		t.Fatalf("shrunk bound not violated (ratio %g)", w)
	}
	c[0] += 1 // a deliberately wrong result
	if w := violation(c, m, m, n, ex, e, 1); w <= 1 {
		t.Fatalf("perturbed result not caught (ratio %g)", w)
	}
}

func TestZerosSubnormalsExtremes(t *testing.T) {
	// all zero: exact zeros, any padding untouched.
	z := colMajor(3, 4, 3, func(i, j int) float64 { return 0 })
	zb := colMajor(4, 2, 4, func(i, j int) float64 { return 0 })
	c := []float64{1, 1, 1, 1, 1, 1}
	if err := Gemm(3, 2, 4, z, 3, zb, 4, c, 3, nil); err != nil {
		t.Fatal(err)
	}
	for _, x := range c {
		if x != 0 {
			t.Fatalf("zero product: %v", c)
		}
	}
	r := newRand(5)
	// subnormals: every entry subnormal; the product underflows to a
	// subnormal or zero and the bound (with the 2^-1075 slack) holds.
	sub := func(i, j int) float64 { return math.Float64frombits(1 + r.Uint64()%(1<<52)) }
	as := colMajor(3, 5, 3, sub)
	bs := colMajor(5, 3, 5, sub)
	checkBound(t, 3, 3, 5, as, 3, bs, 5, nil)
	// subnormal times huge: the product is a normal number.
	big1 := func(i, j int) float64 { return math.Ldexp(1+r.Float64(), 1000) }
	checkBound(t, 3, 3, 5, as, 3, colMajor(5, 3, 5, big1), 5, nil)
	// huge times huge overflows, as natively.
	ah := colMajor(2, 2, 2, big1)
	ch := make([]float64, 4)
	if err := Gemm(2, 2, 2, ah, 2, ah, 2, ch, 2, nil); err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(ch[0], 1) {
		t.Fatalf("overflow: %v", ch)
	}
	// mixed zero and non-zero rows and columns.
	mixed := func(i, j int) float64 {
		if i%2 == 0 {
			return 0
		}
		return 2*r.Float64() - 1
	}
	checkBound(t, 4, 4, 6, colMajor(4, 6, 4, mixed), 4, colMajor(6, 4, 6, func(i, j int) float64 { return mixed(j, i) }), 6, nil)
}

func TestNonFiniteRefused(t *testing.T) {
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		for which := 0; which < 2; which++ {
			a := []float64{1, 2, 3, 4}
			b := []float64{1, 2, 3, 4}
			[][]float64{a, b}[which][3] = bad
			c := []float64{7, 7, 7, 7}
			err := Gemm(2, 2, 2, a, 2, b, 2, c, 2, nil)
			if !errors.Is(err, ErrNonFinite) {
				t.Fatalf("bad=%v which=%d: err = %v", bad, which, err)
			}
			if c[0] != 7 || c[3] != 7 {
				t.Fatalf("C written on error: %v", c)
			}
		}
	}
}

// chunkLen is the largest K a modulus allows in one piece on a backend.
func chunkLen(be Backend, mod int64) int { return int(be.Lambda() / ((mod / 2) * (mod / 2))) }

// TestChunkBoundary: K just below, at and above a chunk of the float32
// backend (1024 terms for modulus 256, 1040 for 255), against the int32
// backend and the oracle.
func TestChunkBoundary(t *testing.T) {
	if got := chunkLen(CPUFP32{}, 256); got != 1024 {
		t.Fatalf("chunk for 256 = %d", got)
	}
	r := newRand(6)
	for _, k := range []int{1023, 1024, 1025, 1039, 1040, 1041, 2049} {
		const m, n = 2, 2
		a := colMajor(m, k, m, gen(r, 0))
		b := colMajor(k, n, k, gen(r, 0))
		opt := &Options{Moduli: 4, Backend: CPUFP32{}}
		checkBound(t, m, n, k, a, m, b, k, opt)
		c1 := make([]float64, m*n)
		c2 := make([]float64, m*n)
		if err := Gemm(m, n, k, a, m, b, k, c1, m, opt); err != nil {
			t.Fatal(err)
		}
		if err := Gemm(m, n, k, a, m, b, k, c2, m, &Options{Moduli: 4}); err != nil {
			t.Fatal(err)
		}
		for i := range c1 {
			if c1[i] != c2[i] {
				t.Fatalf("k=%d: backends differ at %d: %v vs %v", k, i, c1[i], c2[i])
			}
		}
	}
}

// lying claims the int32 bound while accumulating in float32.
type lying struct{ CPUFP32 }

func (lying) Lambda() int64 { return 1<<31 - 1 }

// TestChunkingIsNeeded: the float32 model, told it is an int32 accumulator
// (so the scheme does not cut K), is wrong on operands whose residues sit at
// the edge of their range; the honest one is right on the same operands.
func TestChunkingIsNeeded(t *testing.T) {
	const k = 8192
	wrong := false
	for p := 0; p < 8; p++ {
		x := 1 + float64(p)/8
		a := colMajor(1, k, 1, func(i, j int) float64 { return x })
		b := colMajor(k, 1, k, func(i, j int) float64 { return 1 })
		checkBound(t, 1, 1, k, a, 1, b, k, &Options{Backend: CPUFP32{}})
		checkBound(t, 1, 1, k, a, 1, b, k, &Options{Backend: CPU{}})
		c := make([]float64, 1)
		if err := Gemm(1, 1, k, a, 1, b, k, c, 1, &Options{Backend: lying{}}); err != nil {
			t.Fatal(err)
		}
		wrong = wrong || c[0] != float64(k)*x
	}
	if !wrong {
		t.Fatal("no operand drove the float32 accumulator past 2^24")
	}
}

func TestSixteenBitBackend(t *testing.T) {
	r := newRand(7)
	const m, n, k = 3, 4, 20
	a := colMajor(m, k, m, gen(r, 0))
	b := colMajor(k, n, k, gen(r, 2))
	for _, s := range []int{2, 5, 16} {
		checkBound(t, m, n, k, a, m, b, k, &Options{Moduli: s, Backend: CPU16{}})
	}
	if h8, _ := ScaleBits(nil); h8 != 62 {
		t.Fatalf("h for 16 moduli of 8 bits = %d, doc says 62", h8)
	}
}

func TestZeroSizes(t *testing.T) {
	c := []float64{9, 9}
	if err := Gemm(2, 1, 0, nil, 2, nil, 1, c, 2, nil); err != nil || c[0] != 0 || c[1] != 0 {
		t.Fatalf("k=0: %v %v", err, c)
	}
	for _, d := range [][3]int{{0, 3, 2}, {3, 0, 2}, {0, 0, 0}} {
		a := colMajor(d[0], d[2], max(d[0], 1), func(i, j int) float64 { return 1 })
		b := colMajor(d[2], d[1], max(d[2], 1), func(i, j int) float64 { return 1 })
		if err := Gemm(d[0], d[1], d[2], a, max(d[0], 1), b, max(d[2], 1), make([]float64, 9), 3, nil); err != nil {
			t.Fatalf("%v: %v", d, err)
		}
	}
}

type fakeBackend struct {
	bits int
	lam  int64
}

func (fakeBackend) Name() string { return "fake" }
func (f fakeBackend) Lambda() int64 {
	return f.lam
}
func (f fakeBackend) InputBits() int { return f.bits }
func (fakeBackend) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	return nil
}

func TestArgumentErrors(t *testing.T) {
	ok := make([]float64, 16)
	cases := []struct {
		name string
		err  error
		is   error
	}{
		{"negative m", Gemm(-1, 1, 1, ok, 1, ok, 1, ok, 1, nil), ErrArg},
		{"negative n", Gemm(1, -1, 1, ok, 1, ok, 1, ok, 1, nil), ErrArg},
		{"negative k", Gemm(1, 1, -1, ok, 1, ok, 1, ok, 1, nil), ErrArg},
		{"lda", Gemm(3, 1, 1, ok, 2, ok, 1, ok, 3, nil), ErrArg},
		{"ldb", Gemm(1, 1, 3, ok, 1, ok, 2, ok, 1, nil), ErrArg},
		{"ldc", Gemm(3, 1, 1, ok, 3, ok, 1, ok, 2, nil), ErrArg},
		{"short a", Gemm(4, 4, 4, ok[:15], 4, ok, 4, ok, 4, nil), ErrArg},
		{"short b", Gemm(4, 4, 4, ok, 4, ok[:15], 4, ok, 4, nil), ErrArg},
		{"short c", Gemm(4, 4, 4, ok, 4, ok, 4, ok[:15], 4, nil), ErrArg},
		{"span overflow", Gemm(1, 1, math.MaxInt, ok, math.MaxInt, ok, 1, ok, 1, nil), ErrArg},
		{"moduli 1", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Moduli: 1}), ErrArg},
		{"moduli 25", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Moduli: 25}), ErrArg},
		{"moduli 17 on 16 bits", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Moduli: 17, Backend: CPU16{}}), ErrArg},
		{"negative work", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{MaxWorkBytes: -1}), ErrArg},
		{"bits 12", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Backend: fakeBackend{12, 1 << 30}}), ErrBackend},
		{"lambda 0", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Backend: fakeBackend{8, 0}}), ErrBackend},
		{"lambda big", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Backend: fakeBackend{8, 1 << 40}}), ErrBackend},
		{"lambda below one product", Gemm(1, 1, 1, ok, 1, ok, 1, ok, 1, &Options{Backend: fakeBackend{8, 100}}), ErrBackend},
		{"work", Gemm(4, 4, 4, ok, 4, ok, 4, ok, 4, &Options{MaxWorkBytes: 100}), ErrSize},
	}
	for _, c := range cases {
		if !errors.Is(c.err, c.is) {
			t.Errorf("%s: err = %v, want %v", c.name, c.err, c.is)
		}
	}
	if _, err := ScaleBits(&Options{Moduli: 1}); !errors.Is(err, ErrArg) {
		t.Errorf("ScaleBits: %v", err)
	}
	// Huge operands with empty slices: refused by the length checks, before
	// any allocation.
	huge := math.MaxInt >> 20
	if err := Gemm(huge, huge, 1, nil, huge, nil, 1, nil, huge, nil); !errors.Is(err, ErrArg) {
		t.Errorf("huge: %v", err)
	}
}

// TestSizesRefusedBeforeAllocation: with slices long enough (zero-length
// dimensions let the checks pass) the work bound refuses what cannot fit; on
// every word size.
func TestSizesRefusedBeforeAllocation(t *testing.T) {
	// m = n = 0 and a huge k: A and B need 0 elements; C nothing.
	if err := Gemm(0, 0, 1<<20, nil, 1, nil, 1<<20, nil, 1, nil); err != nil {
		t.Fatalf("empty product with long k: %v", err)
	}
	// 2^31 does not fit the bound on k (64-bit only: on 32-bit it is not an int).
	if bits.UintSize == 64 {
		k := math.MaxInt32
		k++
		if err := Gemm(0, 0, k, nil, 1, nil, k, nil, 1, &Options{MaxWorkBytes: math.MaxInt}); !errors.Is(err, ErrSize) {
			t.Fatalf("k = 2^31: %v", err)
		}
	}
	// Large m with the default bound: A has m*k elements; ask for more than
	// the bound by dimension alone using a slice of length 1 that fails the
	// length check first, and with a legitimate one under a tiny bound.
	one := make([]float64, 1)
	if err := Gemm(1, 1, 1, one, 1, one, 1, one, 1, &Options{MaxWorkBytes: 1}); !errors.Is(err, ErrSize) {
		t.Fatalf("tiny bound: %v", err)
	}
}

func TestModuliTables(t *testing.T) {
	for _, bw := range []int{8, 16} {
		ms := moduliTable(bw)
		if len(ms) != MaxModuli(bw) {
			t.Fatalf("%d bits: %d moduli", bw, len(ms))
		}
		for i, x := range ms {
			if x < 2 || x > 1<<bw {
				t.Fatalf("modulus %d out of range", x)
			}
			for _, y := range ms[:i] {
				if gcd(x, y) != 1 {
					t.Fatalf("%d and %d not coprime", x, y)
				}
			}
			if i > 0 && ms[i] >= ms[i-1] {
				t.Fatalf("not decreasing at %d", i)
			}
		}
	}
	// Eq. (19) of the paper.
	want := []int64{256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191}
	for i, w := range want {
		if moduliTable(8)[i] != w {
			t.Fatalf("modulus %d = %d, paper has %d", i, moduliTable(8)[i], w)
		}
	}
}

func TestPlanAndReconstruction(t *testing.T) {
	p := newPlan(8, 5)
	for t0, m := range p.ms {
		for u := 0; u < t0; u++ {
			if got := p.inv[t0][u] * (p.ms[u] % m) % m; got != 1 {
				t.Fatalf("inverse of %d mod %d wrong", p.ms[u], m)
			}
		}
	}
	// 2^(2h) <= (M-1)/2 < 2^(2h+2).
	lo := new(big.Int).Lsh(big.NewInt(1), uint(2*p.h))
	if lo.Cmp(p.half) > 0 || new(big.Int).Lsh(lo, 2).Cmp(p.half) <= 0 {
		t.Fatalf("h = %d does not match (M-1)/2 = %v", p.h, p.half)
	}
}

func TestResidue(t *testing.T) {
	for _, m := range []int64{256, 255, 3, 65536} {
		p2 := make([]int64, 200)
		p2[0] = 1 % m
		for e := 1; e < len(p2); e++ {
			p2[e] = p2[e-1] * 2 % m
		}
		for _, x := range []float64{0, 1, -1, 5, -77, 1 << 52, -(1 << 53), 0x1p53 + 2, -0x1p100, 0x1p120 + 0x1p80, 12345678901234567} {
			got := int64(residue(x, m, p2))
			bx, _ := new(big.Float).SetFloat64(x).Int(nil)
			want := new(big.Int).Mod(bx, big.NewInt(m)).Int64()
			if want > (m-1)/2 {
				want -= m
			}
			if got != want {
				t.Fatalf("residue(%g, %d) = %d, want %d", x, m, got, want)
			}
			if got < -(m/2) || got > m/2 {
				t.Fatalf("residue(%g, %d) = %d out of range", x, m, got)
			}
		}
	}
}

func TestBackendsMatMulAgree(t *testing.T) {
	a := []int16{1, -2, 3, 4, 5, -6}
	bt := []int16{7, 8, 9, -1, 0, 2}
	want := []int32{1*7 + -2*8 + 3*9, 1*-1 + 3*2, 4*7 + 5*8 + -6*9, 4*-1 + -6*2}
	for _, be := range []Backend{CPU{}, CPU16{}, CPUFP32{}} {
		c := make([]int32, 4)
		if be.Name() == "" {
			t.Fatal("unnamed backend")
		}
		if err := be.MatMul(2, 2, 3, a, 3, bt, 3, c, 2); err != nil {
			t.Fatalf("%s: %v", be.Name(), err)
		}
		for i := range want {
			if c[i] != want[i] {
				t.Fatalf("%s: %v want %v", be.Name(), c, want)
			}
		}
	}
	// a short chunk of a longer row: leading dimension larger than k.
	c := make([]int32, 1)
	if err := (CPU{}).MatMul(1, 1, 2, a[1:], 3, bt[1:], 3, c, 1); err != nil {
		t.Fatal(err)
	}
	if c[0] != -2*8+3*9 {
		t.Fatalf("strided chunk: %v", c)
	}
}

func BenchmarkGemm(b *testing.B) {
	for _, tc := range []struct {
		name string
		n, s int
		be   Backend
	}{
		{"n64-s14", 64, 14, CPU{}},
		{"n64-s16", 64, 16, CPU{}},
		{"n128-s16", 128, 16, CPU{}},
		{"n64-s16-fp32acc", 64, 16, CPUFP32{}},
	} {
		r := newRand(8)
		a := colMajor(tc.n, tc.n, tc.n, gen(r, 0))
		bb := colMajor(tc.n, tc.n, tc.n, gen(r, 0))
		c := make([]float64, tc.n*tc.n)
		opt := &Options{Moduli: tc.s, Backend: tc.be}
		b.Run(tc.name, func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if err := Gemm(tc.n, tc.n, tc.n, a, tc.n, bb, tc.n, c, tc.n, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
