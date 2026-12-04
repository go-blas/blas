package ozaki

import (
	"errors"
	"math"
	"math/big"
	"math/rand/v2"
	"runtime"
	"testing"
)

// residuesOfInt returns the residues of x (any sign) modulo the moduli of pl.
func residuesOfInt(pl *plan, x *big.Int) []uint16 {
	r := make([]uint16, len(pl.ms))
	t := new(big.Int)
	for i, m := range pl.ms {
		r[i] = uint16(t.Mod(x, big.NewInt(m)).Uint64())
	}
	return r
}

// sameBits fails unless the fixed-width reconstruction of the integer with
// residues r, times 2^e, has the bits of the big.Int/big.Float oracle.
func sameBits(t *testing.T, pl *plan, fp *fixedPlan, r []uint16, e int, what string) {
	t.Helper()
	want := reconstructBig(pl, r, e, new(bigScratch))
	mag, neg := fp.crt(r)
	got, ok := mag.float64(e)
	if !ok {
		got = want // the exact path is the oracle itself
	} else if neg {
		got = -got
	}
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s: s=%d e=%d: fixed-width %v (%#x), oracle %v (%#x)", what, len(pl.ms), e, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

// edgeInts are the integers around which a fixed-width sign decision or
// rounding goes wrong: 0, +-1, +-(M-1)/2 and its neighbours (the symmetric
// range boundary), M/4, M-1, powers of two and their neighbours.
func edgeInts(pl *plan) []*big.Int {
	var out []*big.Int
	add := func(x *big.Int) {
		for d := int64(-3); d <= 3; d++ {
			out = append(out, new(big.Int).Add(x, big.NewInt(d)))
			out = append(out, new(big.Int).Neg(new(big.Int).Add(x, big.NewInt(d))))
		}
	}
	add(big.NewInt(0))
	add(pl.half)
	add(new(big.Int).Rsh(pl.prod, 1))
	add(new(big.Int).Rsh(pl.prod, 2))
	add(pl.prod)
	for k := 1; k < pl.prod.BitLen(); k += 7 {
		add(new(big.Int).Lsh(big.NewInt(1), uint(k)))
	}
	return out
}

func TestReconstructEdges(t *testing.T) {
	for _, bw := range []int{8, 16} {
		for s := 2; s <= MaxModuli(bw); s++ {
			pl := newPlan(bw, s)
			fp := newFixedPlan(pl)
			for _, x := range edgeInts(pl) {
				r := residuesOfInt(pl, x)
				for _, e := range []int{0, -40, 5, -pl.prod.BitLen(), -pl.prod.BitLen() - 1021, -pl.prod.BitLen() - 1022, 1023 - pl.prod.BitLen(), 1024 - pl.prod.BitLen(), -1100, 1100} {
					sameBits(t, pl, fp, r, e, "edge")
				}
			}
		}
	}
}

// The widest scaled integers, quoted in the package documentation.
func TestScaleBitsMaxima(t *testing.T) {
	if h, _ := ScaleBits(&Options{Moduli: 24}); h != 91 {
		t.Fatalf("24 moduli of 8 bits: h = %d, documented 91", h)
	}
	if h, _ := ScaleBits(&Options{Moduli: 16, Backend: CPU16{}}); h != 127 {
		t.Fatalf("16 moduli of 16 bits: h = %d, documented 127", h)
	}
}

// A zero never needs the exact path, whatever the scaling.
func TestZeroTakesTheFastPath(t *testing.T) {
	var z u256
	for _, e := range []int{0, -5000, 5000} {
		if v, ok := z.float64(e); v != 0 || !ok {
			t.Fatalf("zero * 2^%d = %v, fast path %v", e, v, ok)
		}
	}
}

// Exactly the integers of the symmetric range come back with the right value
// and sign: +-(M-1)/2 exact, and just across.
func TestCRTSymmetricRange(t *testing.T) {
	for _, bw := range []int{8, 16} {
		for s := 2; s <= MaxModuli(bw); s++ {
			pl := newPlan(bw, s)
			fp := newFixedPlan(pl)
			check := func(x *big.Int, wantNeg bool, wantMag *big.Int) {
				t.Helper()
				mag, neg := fp.crt(residuesOfInt(pl, x))
				got := new(big.Int).SetBytes(func() []byte {
					var b [32]byte
					for i := range mag {
						for j := 0; j < 8; j++ {
							b[31-8*i-j] = byte(mag[i] >> (8 * j))
						}
					}
					return b[:]
				}())
				if neg != wantNeg || got.Cmp(wantMag) != 0 {
					t.Fatalf("bw=%d s=%d x=%v: got neg=%v mag=%v, want neg=%v mag=%v", bw, s, x, neg, got, wantNeg, wantMag)
				}
			}
			h := pl.half
			check(h, false, h)
			check(new(big.Int).Neg(h), true, h)
			// just across: half+1 is represented as the negative value half+1-M.
			across := new(big.Int).Add(h, big.NewInt(1))
			check(across, true, new(big.Int).Sub(pl.prod, across))
			check(new(big.Int).Sub(pl.prod, big.NewInt(1)), true, big.NewInt(1))
			check(big.NewInt(0), false, big.NewInt(0))
		}
	}
}

// randInt returns a random integer of exactly l bits (l >= 1), with a trailing
// pattern that exercises the rounding: random, a tie pattern (53 bits, a one,
// zeros), or a tie plus a sticky bit far below.
func randInt(rng *rand.Rand, l int) *big.Int {
	x := new(big.Int)
	for i := 0; i < l; i++ {
		if rng.IntN(2) == 1 {
			x.SetBit(x, i, 1)
		}
	}
	x.SetBit(x, l-1, 1)
	if l > 54 {
		switch rng.IntN(3) {
		case 1, 2:
			// bit l-54 is the first dropped one of a 53-bit rounding; the
			// others below it are zero, or one far bit is set.
			low := new(big.Int).Rsh(x, uint(l-54))
			low.SetBit(low, 0, 1)
			x.Lsh(low, uint(l-54))
			if rng.IntN(2) == 1 && l > 55 {
				x.SetBit(x, rng.IntN(l-54), 1)
			}
		}
	}
	return x
}

func TestReconstructRandomVsBig(t *testing.T) {
	rng := newRand(1)
	for _, bw := range []int{8, 16} {
		for s := 2; s <= MaxModuli(bw); s++ {
			pl := newPlan(bw, s)
			fp := newFixedPlan(pl)
			for l := 1; l <= pl.half.BitLen(); l++ {
				for rep := 0; rep < 6; rep++ {
					x := randInt(rng, l)
					if x.Cmp(pl.half) > 0 {
						continue
					}
					if rep%2 == 1 {
						x.Neg(x)
					}
					e := -l - 1100 + rng.IntN(2400)
					sameBits(t, pl, fp, residuesOfInt(pl, x), e, "random")
				}
			}
			// uniformly random residues
			r := make([]uint16, s)
			for rep := 0; rep < 200; rep++ {
				for i, m := range pl.ms {
					r[i] = uint16(rng.Uint64N(uint64(m)))
				}
				sameBits(t, pl, fp, r, -pl.half.BitLen()+rng.IntN(200)-100, "uniform")
			}
		}
	}
}

// reconstruct (the matrix routine) against a per-element big oracle, on
// scalings that put results in the normal, subnormal and overflow ranges.
func TestReconstructMatrixVsBig(t *testing.T) {
	rng := newRand(2)
	for _, bw := range []int{8, 16} {
		for _, s := range []int{2, 5, 16} {
			pl := newPlan(bw, s)
			const m, n, ldc = 4, 5, 7
			res := make([]uint16, s*m*n)
			for t0, mod := range pl.ms {
				for i := 0; i < m*n; i++ {
					res[t0*m*n+i] = uint16(rng.Uint64N(uint64(mod)))
				}
			}
			for _, base := range []int{-1200, -300, 0, 300, 1100} {
				mu := make([]int, m)
				nu := make([]int, n)
				for i := range mu {
					mu[i] = base/2 + rng.IntN(100) - 50
				}
				for j := range nu {
					nu[j] = base/2 + rng.IntN(100) - 50
				}
				c := make([]float64, ldc*n)
				reconstruct(pl, res, mu, nu, m, n, c, ldc)
				r := make([]uint16, s)
				for i := 0; i < m; i++ {
					for j := 0; j < n; j++ {
						for t0 := range r {
							r[t0] = res[t0*m*n+i*n+j]
						}
						want := reconstructBig(pl, r, -mu[i]-nu[j], new(bigScratch))
						if math.Float64bits(c[i+j*ldc]) != math.Float64bits(want) {
							t.Fatalf("bw=%d s=%d base=%d (%d,%d): %v want %v", bw, s, base, i, j, c[i+j*ldc], want)
						}
					}
				}
			}
		}
	}
}

// Gemm (fixed width) equals the same pipeline finished by the big oracle, bit
// for bit, for every number of moduli, on random and skewed operands.
func TestGemmFixedEqualsBigPipeline(t *testing.T) {
	rng := newRand(3)
	for _, bw := range []int{8, 16} {
		var be Backend = CPU{}
		if bw == 16 {
			be = CPU16{}
		}
		for s := 2; s <= MaxModuli(bw); s++ {
			const m, n, k = 3, 4, 9
			a := make([]float64, m*k)
			b := make([]float64, k*n)
			for i := range a {
				a[i] = rng.NormFloat64() * math.Ldexp(1, rng.IntN(60)-30)
			}
			for i := range b {
				b[i] = rng.NormFloat64() * math.Ldexp(1, rng.IntN(60)-30)
			}
			a[0], b[1] = 0, 0
			opt := &Options{Moduli: s, Backend: be}
			c := make([]float64, m*n)
			if err := Gemm(m, n, k, a, m, b, k, c, m, opt); err != nil {
				t.Fatal(err)
			}
			pl := newPlan(bw, s)
			mu, ap, _ := scaleRows(m, k, pl.h, func(i, h int) float64 { return a[i+h*m] })
			nu, bp, _ := scaleRows(n, k, pl.h, func(j, h int) float64 { return b[h+j*k] })
			res := make([]uint16, s*m*n)
			if err := residuesViaMatMul(be, m, n, k, ap, bp, pl.ms, res); err != nil {
				t.Fatal(err)
			}
			r := make([]uint16, s)
			for i := 0; i < m; i++ {
				for j := 0; j < n; j++ {
					for t0 := range r {
						r[t0] = res[t0*m*n+i*n+j]
					}
					want := reconstructBig(pl, r, -mu[i]-nu[j], new(bigScratch))
					if math.Float64bits(c[i+j*m]) != math.Float64bits(want) {
						t.Fatalf("bw=%d s=%d (%d,%d): %v want %v", bw, s, i, j, c[i+j*m], want)
					}
				}
			}
		}
	}
}

// The reconstruction allocates a constant number of objects, not one batch per
// entry.
func TestReconstructAllocsIndependentOfSize(t *testing.T) {
	pl := newPlan(8, 16)
	allocs := func(m, n int) float64 {
		res := make([]uint16, 16*m*n)
		mu, nu := make([]int, m), make([]int, n)
		c := make([]float64, m*n)
		return testing.AllocsPerRun(5, func() { reconstruct(pl, res, mu, nu, m, n, c, m) })
	}
	small, large := allocs(2, 2), allocs(32, 32)
	if small != large {
		t.Fatalf("allocations depend on the size: %v for 2x2, %v for 32x32", small, large)
	}
}

// exactBatch is a BatchBackend computing the residues from the exact integer
// products in arbitrary precision, to test the contract of the interface and
// that Gemm only uses it.
type exactBatch struct {
	CPU
	calls  int
	failOn error
}

func (b *exactBatch) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	b.calls++
	if b.failOn != nil {
		return b.failOn
	}
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			sum := new(big.Int)
			for h := 0; h < k; h++ {
				x, _ := big.NewFloat(a[i*k+h]).Int(nil) // exact: integer-valued
				y, _ := big.NewFloat(bt[j*k+h]).Int(nil)
				sum.Add(sum, x.Mul(x, y))
			}
			for t, mod := range ms {
				res[t*m*n+i*n+j] = uint16(new(big.Int).Mod(sum, big.NewInt(mod)).Uint64())
			}
		}
	}
	return nil
}

func (b *exactBatch) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	panic("a BatchBackend's MatMul must not be called by Gemm")
}

func TestBatchBackendEqualsPlainBackend(t *testing.T) {
	rng := newRand(4)
	for _, s := range []int{2, 7, 16, 24} {
		const m, n, k = 5, 6, 40
		a := make([]float64, m*k)
		b := make([]float64, k*n)
		for i := range a {
			a[i] = rng.NormFloat64() * math.Ldexp(1, rng.IntN(20)-10)
		}
		for i := range b {
			b[i] = rng.NormFloat64()
		}
		run := func(be Backend) []float64 {
			c := make([]float64, m*n)
			if err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Moduli: s, Backend: be}); err != nil {
				t.Fatal(err)
			}
			return c
		}
		plain := run(CPU{})
		eb := &exactBatch{}
		for name, got := range map[string][]float64{"CPUBatch": run(CPUBatch{}), "exact": run(eb)} {
			for i := range plain {
				if math.Float64bits(got[i]) != math.Float64bits(plain[i]) {
					t.Fatalf("s=%d %s: entry %d is %v, plain backend %v", s, name, i, got[i], plain[i])
				}
			}
		}
		if eb.calls != 1 {
			t.Fatalf("Residues called %d times, want 1", eb.calls)
		}
	}
	if (CPUBatch{}).Name() == (CPU{}).Name() {
		t.Fatal("CPUBatch must have its own name")
	}
}

// exact16 is exactBatch with 16-bit inputs.
type exact16 struct{ *exactBatch }

func (exact16) InputBits() int { return 16 }

func TestBatchBackendEqualsPlainBackend16(t *testing.T) {
	rng := newRand(5)
	for _, s := range []int{2, 9, 16} {
		const m, n, k = 4, 3, 30
		a := make([]float64, m*k)
		b := make([]float64, k*n)
		for i := range a {
			a[i] = rng.NormFloat64() * math.Ldexp(1, rng.IntN(20)-10)
		}
		for i := range b {
			b[i] = rng.NormFloat64()
		}
		run := func(be Backend) []float64 {
			c := make([]float64, m*n)
			if err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Moduli: s, Backend: be}); err != nil {
				t.Fatal(err)
			}
			return c
		}
		plain := run(CPU16{})
		got := run(exact16{&exactBatch{}})
		for i := range plain {
			if math.Float64bits(got[i]) != math.Float64bits(plain[i]) {
				t.Fatalf("s=%d: entry %d is %v, plain 16-bit backend %v", s, i, got[i], plain[i])
			}
		}
	}
}

// liar is a BatchBackend whose answer is chosen by the test.
type liar struct {
	CPU
	fill func(ms []int64, res []uint16)
}

func (l liar) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	l.fill(ms, res)
	return nil
}

func TestBatchBackendLiesAreRefused(t *testing.T) {
	a, b := []float64{3, 1}, []float64{1, 2}
	for name, fill := range map[string]func([]int64, []uint16){
		"one bad residue": func(ms []int64, res []uint16) { res[0] = 65535 },
		"all 65535": func(ms []int64, res []uint16) {
			for i := range res {
				res[i] = 65535
			}
		},
		"residue equal to the modulus": func(ms []int64, res []uint16) { res[len(res)-1] = uint16(ms[len(ms)-1]) },
	} {
		c := []float64{7}
		err := Gemm(1, 1, 2, a, 1, b, 2, c, 1, &Options{Backend: liar{fill: fill}})
		if !errors.Is(err, ErrBackend) {
			t.Fatalf("%s: err = %v, want ErrBackend", name, err)
		}
		if c[0] != 7 {
			t.Fatalf("%s: C written on error", name)
		}
	}
}

// A backend that scribbles on the moduli it is handed cannot corrupt the
// reconstruction.
func TestBatchBackendCannotCorruptModuli(t *testing.T) {
	a, b := []float64{3, 1, 2, 5}, []float64{1, 2, 4, 1}
	want := make([]float64, 4)
	if err := Gemm(2, 2, 2, a, 2, b, 2, want, 2, &Options{Backend: CPUBatch{}}); err != nil {
		t.Fatal(err)
	}
	eb := &exactBatch{}
	scribble := scribbler{eb}
	got := make([]float64, 4)
	if err := Gemm(2, 2, 2, a, 2, b, 2, got, 2, &Options{Backend: scribble}); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("entry %d: %v, want %v", i, got[i], want[i])
		}
	}
}

type scribbler struct{ *exactBatch }

func (s scribbler) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	err := s.exactBatch.Residues(m, n, k, a, bt, ms, res)
	for i := range ms {
		ms[i] = 3
	}
	return err
}

func TestCPUBatchRefusesBadArguments(t *testing.T) {
	ok := func() ([]float64, []float64, []int64, []uint16) {
		return make([]float64, 2), make([]float64, 2), []int64{251, 253}, make([]uint16, 2)
	}
	a, bt, ms, res := ok()
	if err := (CPUBatch{}).Residues(1, 1, 2, a, bt, ms, res); err != nil {
		t.Fatal(err)
	}
	cases := map[string]func() error{
		"negative":    func() error { return (CPUBatch{}).Residues(-1, 1, 2, a, bt, ms, res) },
		"short res":   func() error { return (CPUBatch{}).Residues(1, 1, 2, a, bt, ms, res[:1]) },
		"short a":     func() error { return (CPUBatch{}).Residues(1, 1, 2, a[:1], bt, ms, res) },
		"overflow":    func() error { return (CPUBatch{}).Residues(math.MaxInt, math.MaxInt, 2, a, bt, ms, res) },
		"modulus 1":   func() error { return (CPUBatch{}).Residues(1, 1, 2, a, bt, []int64{1, 253}, res) },
		"modulus 0":   func() error { return (CPUBatch{}).Residues(1, 1, 2, a, bt, []int64{0, 253}, res) },
		"modulus big": func() error { return (CPUBatch{}).Residues(1, 1, 2, a, bt, []int64{251, 70000}, res) },
		"NaN":         func() error { return (CPUBatch{}).Residues(1, 1, 2, []float64{math.NaN(), 0}, bt, ms, res) },
		"Inf":         func() error { return (CPUBatch{}).Residues(1, 1, 2, a, []float64{0, math.Inf(1)}, ms, res) },
	}
	// every length product is zero here, so only the sign check refuses them
	cases["negative k"] = func() error { return (CPUBatch{}).Residues(0, 0, -1, nil, nil, nil, nil) }
	cases["negative m"] = func() error { return (CPUBatch{}).Residues(-1, 0, 0, nil, nil, nil, nil) }
	cases["negative n"] = func() error { return (CPUBatch{}).Residues(0, -1, 0, nil, nil, nil, nil) }
	cases["no modulus"] = func() error { return (CPUBatch{}).Residues(0, 0, 0, nil, nil, nil, nil) }
	cases["no modulus, huge m*n"] = func() error { return (CPUBatch{}).Residues(4096, 4096, 0, nil, nil, nil, nil) }
	cases["fraction in a"] = func() error { return (CPUBatch{}).Residues(1, 1, 2, []float64{1.5, 0}, bt, ms, res) }
	cases["fraction in bt"] = func() error { return (CPUBatch{}).Residues(1, 1, 2, a, []float64{0, -0.25}, ms, res) }
	for name, f := range cases {
		// a panic is a failed assertion here, not a crash of the suite
		err := func() (err error) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panicked: %v", name, r)
					err = ErrArg
				}
			}()
			return f()
		}()
		if !errors.Is(err, ErrArg) {
			t.Fatalf("%s: err = %v, want ErrArg", name, err)
		}
	}
}

// A refused call allocates nothing proportional to the dimensions it was given.
func TestCPUBatchRefusalDoesNotAllocateBuffers(t *testing.T) {
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	err1 := (CPUBatch{}).Residues(1<<20, 1<<20, 0, nil, nil, nil, nil)
	err2 := (CPUBatch{}).Residues(1<<20, 1<<20, 3, nil, nil, []int64{251}, nil)
	runtime.ReadMemStats(&after)
	if !errors.Is(err1, ErrArg) || !errors.Is(err2, ErrArg) {
		t.Fatalf("errors %v, %v: want ErrArg", err1, err2)
	}
	if d := after.TotalAlloc - before.TotalAlloc; d > 1<<20 {
		t.Fatalf("refusing allocated %d bytes", d)
	}
}

func TestBatchBackendError(t *testing.T) {
	boom := errors.New("device lost")
	a, b, c := []float64{1}, []float64{1}, []float64{0}
	err := Gemm(1, 1, 1, a, 1, b, 1, c, 1, &Options{Backend: &exactBatch{failOn: boom}})
	if !errors.Is(err, ErrBackend) || !errors.Is(err, boom) {
		t.Fatalf("err = %v, want ErrBackend wrapping the device error", err)
	}
	if c[0] != 0 {
		t.Fatal("C written on error")
	}
}
