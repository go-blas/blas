package ref

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The oracle of logE and cosE: series in math/big, at oraclePrec bits.
const oraclePrec = 320

func bigF(x float64) *big.Float { return new(big.Float).SetPrec(oraclePrec).SetFloat64(x) }

func bigNew() *big.Float { return new(big.Float).SetPrec(oraclePrec) }

// atanSeries sums z + z^3/3 + z^5/5 + ... (atanh z), with alternating signs
// when alt is set (atan z), until the terms vanish at oraclePrec bits.
func atanSeries(z *big.Float, alt bool) *big.Float {
	z2 := bigNew().Mul(z, z)
	if alt {
		z2.Neg(z2)
	}
	sum, pow := bigNew().Set(z), bigNew().Set(z)
	for k := 3; pow.Sign() != 0 && pow.MantExp(nil) > -oraclePrec-8; k += 2 {
		pow.Mul(pow, z2)
		sum.Add(sum, bigNew().Quo(pow, bigF(float64(k))))
	}
	return sum
}

func atanInv(n float64, alt bool) *big.Float {
	return atanSeries(bigNew().Quo(bigF(1), bigF(n)), alt)
}

var (
	// ln 2 = 2 atanh(1/3); Machin: pi = 16 atan(1/5) - 4 atan(1/239).
	oracleLn2   = bigNew().Mul(bigF(2), atanInv(3, false))
	oracleTwoPi = bigNew().Mul(bigF(2), bigNew().Sub(
		bigNew().Mul(bigF(16), atanInv(5, true)),
		bigNew().Mul(bigF(4), atanInv(239, true))))
)

// oracleLog is the logarithm of a positive finite x.
func oracleLog(x float64) *big.Float {
	m, e := math.Frexp(x)
	z := bigNew().Quo(bigNew().Sub(bigF(m), bigF(1)), bigNew().Add(bigF(m), bigF(1)))
	r := bigNew().Mul(bigF(2), atanSeries(z, false))
	return r.Add(r, bigNew().Mul(bigF(float64(e)), oracleLn2))
}

// oracleCos is the cosine of a finite x with |x| < 2**40.
func oracleCos(x float64) *big.Float {
	// Reduce by the nearest multiple of 2*pi, then sum the Taylor series.
	k, _ := bigNew().Quo(bigF(x), oracleTwoPi).Int(nil)
	r := bigNew().Sub(bigF(x), bigNew().Mul(bigNew().SetInt(k), oracleTwoPi))
	r2 := bigNew().Mul(r, r)
	r2.Neg(r2)
	sum, term := bigF(1), bigF(1)
	for n := 1; term.Sign() != 0 && term.MantExp(nil) > -oraclePrec-8; n++ {
		term.Mul(term, r2)
		term.Quo(term, bigF(float64(2*n-1)*float64(2*n)))
		sum.Add(sum, term)
	}
	return sum
}

// errors returns |got - exact| and the same in ulps of exact.
func oracleErr(got float64, exact *big.Float) (abs, ulps float64) {
	d := bigNew().Sub(bigF(got), exact)
	d.Abs(d)
	abs, _ = d.Float64()
	e, _ := exact.Float64()
	e = math.Abs(e)
	return abs, abs / (math.Nextafter(e, math.Inf(1)) - e)
}

func TestLogEOracle(t *testing.T) {
	var worst, at float64
	check := func(x float64) {
		if x == 1 { // exact zero: TestElementarySpecial
			return
		}
		if _, u := oracleErr(logE(x), oracleLog(x)); !(u <= worst) {
			worst, at = u, x
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 2000 {
		check(rng.Float64())                                  // Larnv's arguments
		check(math.Float64frombits(rng.Uint64N(0x7ff << 52))) // every exponent
		check(math.Float64frombits(rng.Uint64N(1 << 52)))     // subnormals
		check(1 + (rng.Float64()-0.5)/64)                     // around 1
	}
	for n := 1; n <= 4096; n++ { // Stebz takes the log of ratios and orders
		check(float64(n))
	}
	for _, x := range []float64{0x1p-1074, 0x1p-1022, math.Nextafter(0x1p-1022, 0), math.Sqrt2 / 2, math.Sqrt2,
		math.Nextafter(1, 0), math.Nextafter(1, 2), math.MaxFloat64} {
		check(x)
	}
	t.Logf("logE: at most %.3f ulp (at %g)", worst, at)
	if !(worst < 1) {
		t.Errorf("logE is %.3f ulp off at %g, the bound is below 1 ulp", worst, at)
	}
}

// The bounds of cosE: an absolute error of at most 2**-52 over its whole
// domain, and at most 2 ulp where |cos x| >= 1/4. Nearer the zeros of the
// cosine the relative error grows (about 12 ulp next to 3*pi/2, as in
// math.Cos). Sweeps a hundred times denser than this one measured 0.82 ulp
// for logE, and for cosE 0.75*2**-52 and 1.50 ulp.
func TestCosEOracle(t *testing.T) {
	var worstAbs, atAbs, worstRel, atRel, worstAll float64
	check := func(x float64) {
		exact := oracleCos(x)
		abs, u := oracleErr(cosE(x), exact)
		if !(abs <= worstAbs) {
			worstAbs, atAbs = abs, x
		}
		worstAll = max(worstAll, u)
		if e, _ := exact.Float64(); math.Abs(e) >= 0.25 && !(u <= worstRel) {
			worstRel, atRel = u, x
		}
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for range 3000 {
		u := rng.Float64()
		check(2 * math.Pi * u) // Larnv's arguments
		check(float64(float32(2 * math.Pi * u)))
		check(u * 0x1p29)
		check(-2 * math.Pi * u)
	}
	for k := range 17 { // next to every multiple of pi/4 up to 4*pi
		lo, hi := float64(k)*math.Pi/4, float64(k)*math.Pi/4
		for range 40 {
			check(lo)
			check(hi)
			lo, hi = math.Nextafter(lo, math.Inf(-1)), math.Nextafter(hi, math.Inf(1))
		}
	}
	for _, x := range []float64{0, math.Copysign(0, -1), 0x1p-1074, -0x1p-1022, 1, -1,
		math.Nextafter(1<<29, 0), -math.Nextafter(1<<29, 0), 1<<29 - 0.5, 1 << 28} {
		check(x)
	}
	t.Logf("cosE: absolute %.3f*2^-52 (at %g), relative %.3f ulp where |cos|>=1/4 (at %g), %.2f ulp anywhere",
		worstAbs*0x1p52, atAbs, worstRel, atRel, worstAll)
	if !(worstAbs <= 0x1p-52) {
		t.Errorf("cosE is %g off at %g, the bound is 2^-52", worstAbs, atAbs)
	}
	if !(worstRel <= 2) {
		t.Errorf("cosE is %.3f ulp off at %g, the bound is 2 ulp where |cos x| >= 1/4", worstRel, atRel)
	}
}
