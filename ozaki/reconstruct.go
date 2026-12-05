package ozaki

import (
	"encoding/binary"
	"math"
	"math/big"
	"math/bits"
)

// u256 is an unsigned 256-bit integer, little-endian limbs. The product M of
// the moduli fits: at most 24 moduli below 2^8 (under 2^192), or 16 moduli at
// most 2^16 of which only one reaches it (under 2^256).
type u256 [4]uint64

func u256FromBig(x *big.Int) u256 {
	var buf [32]byte
	x.FillBytes(buf[:])
	var r u256
	for i := range r {
		r[i] = binary.BigEndian.Uint64(buf[24-8*i:])
	}
	return r
}

// mulAdd sets x = x*m + v. The caller guarantees the result fits 256 bits.
func (x *u256) mulAdd(m, v uint64) {
	carry := v
	for i := range x {
		hi, lo := bits.Mul64(x[i], m)
		var c uint64
		x[i], c = bits.Add64(lo, carry, 0)
		carry = hi + c // hi <= m-1, so no overflow
	}
}

// greater reports x > y.
func (x *u256) greater(y *u256) bool {
	for i := len(x) - 1; i >= 0; i-- {
		if x[i] != y[i] {
			return x[i] > y[i]
		}
	}
	return false
}

// sub returns x - y; x >= y.
func (x u256) sub(y u256) u256 {
	var r u256
	var b uint64
	for i := range r {
		r[i], b = bits.Sub64(x[i], y[i], b)
	}
	return r
}

// bitLen is the number of bits of x (0 for 0).
func (x *u256) bitLen() int {
	for i := len(x) - 1; i >= 0; i-- {
		if x[i] != 0 {
			return 64*i + bits.Len64(x[i])
		}
	}
	return 0
}

// float64 returns x * 2^e rounded to nearest even, exactly as math/big rounds
// it, and true. It returns (0, false) when x 2^e is below 2^-1022 (subnormal
// range) or reaches 2^1023: the caller then takes the exact path, because a
// rounding to 53 bits followed by Ldexp's rounding into the subnormals would
// round twice. A zero x gives (0, true).
func (x *u256) float64(e int) (float64, bool) {
	l := x.bitLen()
	if l == 0 {
		return 0, true
	}
	if l-1+e < -1022 || l+e > 1023 {
		return 0, false
	}
	if l <= 64 {
		return math.Ldexp(float64(x[0]), e), true
	}
	// Keep the 64 leading bits, with the OR of all the bits below them in the
	// lowest one: the 11 bits float64() drops include it, so the nearest-even
	// rounding of the 64-bit value is the rounding of x.
	shift := l - 64
	var w [5]uint64
	copy(w[:], x[:])
	wi, bo := shift/64, uint(shift%64)
	top := w[wi] >> bo
	if bo != 0 {
		top |= w[wi+1] << (64 - bo)
	}
	sticky := w[wi]&(1<<bo-1) != 0
	for i := 0; i < wi; i++ {
		sticky = sticky || w[i] != 0
	}
	if sticky {
		top |= 1
	}
	return math.Ldexp(float64(top), shift+e), true
}

// fixedPlan is the fixed-width form of a plan.
type fixedPlan struct {
	ms     []uint64
	inv    [][]uint64
	m      u256 // M
	half   u256 // (M-1)/2
	digits []uint64
}

func newFixedPlan(p *plan) *fixedPlan {
	f := &fixedPlan{
		ms:     make([]uint64, len(p.ms)),
		inv:    make([][]uint64, len(p.ms)),
		m:      u256FromBig(p.prod),
		half:   u256FromBig(p.half),
		digits: make([]uint64, len(p.ms)),
	}
	for t, m := range p.ms {
		f.ms[t] = uint64(m)
		f.inv[t] = make([]uint64, t)
		for u := range f.inv[t] {
			f.inv[t][u] = uint64(p.inv[t][u])
		}
	}
	return f
}

// crt returns the integer in [-M/2, M/2) with the residues r (r[t] in
// [0, ms[t])), as a magnitude and a sign, by Garner's mixed-radix algorithm in
// uint64 arithmetic: the digits v_t with
//
//	x = v_0 + m_0 (v_1 + m_1 (v_2 + ...))
//
// and Horner's rule in 256 bits.
func (f *fixedPlan) crt(r []uint16) (mag u256, neg bool) {
	v := f.digits
	for t, mod := range f.ms {
		w := uint64(r[t])
		for u := 0; u < t; u++ {
			w = (w + mod - v[u]%mod) % mod * f.inv[t][u] % mod
		}
		v[t] = w
	}
	mag[0] = v[len(v)-1]
	for t := len(v) - 2; t >= 0; t-- {
		mag.mulAdd(f.ms[t], v[t])
	}
	if mag.greater(&f.half) {
		return f.m.sub(mag), true
	}
	return mag, false
}

// reconstruct is steps 5 and 6: for every entry the integer A'B' from its
// residues (res holds s planes of m*n), then C_ij = A'B' 2^-(mu_i+nu_j) rounded
// once to the nearest float64. It is bit-identical to reconstructBig, which it
// calls for the entries whose result is subnormal or overflows.
func reconstruct(pl *plan, res []uint16, mu, nu []int, m, n int, c []float64, ldc int) {
	var scratch bigScratch
	reconstructRows(pl, newFixedPlan(pl), make([]uint16, len(pl.ms)), &scratch, 0, m, res, mu, nu, n, m*n, c, ldc)
}

// reconstructRows is reconstruct for the rows lo <= i < hi, with the caller's
// scratch (fp, its digits, r of len s, scratch): the one kernel of the serial
// and of the parallel reconstruction. mn is m*n, the size of a residue plane.
func reconstructRows(pl *plan, fp *fixedPlan, r []uint16, scratch *bigScratch, lo, hi int, res []uint16, mu, nu []int, n, mn int, c []float64, ldc int) {
	for i := lo; i < hi; i++ {
		for j := 0; j < n; j++ {
			idx := i*n + j
			for t := range r {
				r[t] = res[t*mn+idx]
			}
			mag, neg := fp.crt(r)
			x, ok := mag.float64(-mu[i] - nu[j])
			if !ok {
				x = reconstructBig(pl, r, -mu[i]-nu[j], scratch)
			} else if neg {
				x = -x
			}
			c[i+j*ldc] = x
		}
	}
}

// bigScratch holds the reusable arbitrary-precision temporaries of
// reconstructBig.
type bigScratch struct {
	x, vb big.Int
	f     big.Float
	v     []int64
}

// reconstructBig is the arbitrary-precision reference of one entry: Garner's
// digits, the value assembled in a big.Int in [-M/2, M/2), and its product
// with 2^e rounded once by big.Float. It is the oracle of reconstruct.
func reconstructBig(pl *plan, r []uint16, e int, sc *bigScratch) float64 {
	s := len(pl.ms)
	if len(sc.v) < s {
		sc.v = make([]int64, s)
	}
	v := sc.v
	for t, mod := range pl.ms {
		w := int64(r[t])
		for u := 0; u < t; u++ {
			w = ((w-v[u])%mod + mod) % mod * pl.inv[t][u] % mod
		}
		v[t] = w
	}
	x := sc.x.SetInt64(v[s-1])
	for t := s - 2; t >= 0; t-- {
		x.Mul(x, pl.mbig[t])
		x.Add(x, sc.vb.SetInt64(v[t]))
	}
	if x.Cmp(pl.half) > 0 {
		x.Sub(x, pl.prod)
	}
	sc.f.SetPrec(0).SetInt(x)
	sc.f.SetMantExp(&sc.f, e)
	out, _ := sc.f.Float64()
	return out
}
