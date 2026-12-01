package ozaki

import (
	"math/big"
)

// paperModuli are the 16 moduli of Eq. (19) of the Ozaki scheme II paper
// (arXiv 2504.08009, Section 3.1): the largest pairwise coprime integers up to
// 256, so that every residue fits INT8.
var paperModuli = [16]int64{256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191}

// Largest number of moduli per input width: the 8-bit table is the paper's 16
// continued with the next pairwise coprime integers below 191; the 16-bit one
// is generated the same way from 65536.
const (
	maxModuli8  = 24
	maxModuli16 = 16
)

// MaxModuli is the largest Options.Moduli for a backend of the given input
// width (8 or 16 bits).
func MaxModuli(inputBits int) int {
	if inputBits == 16 {
		return maxModuli16
	}
	return maxModuli8
}

func gcd(a, b int64) int64 {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// extend appends to ms the integers c, c-1, ... that are coprime to all of
// ms, until it holds want.
func extend(ms []int64, c int64, want int) []int64 {
	for ; len(ms) < want; c-- {
		ok := true
		for _, x := range ms {
			ok = ok && gcd(x, c) == 1
		}
		if ok {
			ms = append(ms, c)
		}
	}
	return ms
}

// moduliTable returns the table of moduli for inputBits (8 or 16).
func moduliTable(inputBits int) []int64 {
	if inputBits == 16 {
		return extend(nil, 1<<16, maxModuli16)
	}
	return extend(append([]int64(nil), paperModuli[:]...), 190, maxModuli8)
}

// modInv returns the inverse of a modulo m (gcd(a, m) = 1), by the extended
// Euclidean algorithm.
func modInv(a, m int64) int64 {
	r0, r1 := m, a%m
	t0, t1 := int64(0), int64(1)
	for r1 != 0 {
		q := r0 / r1
		r0, r1 = r1, r0-q*r1
		t0, t1 = t1, t0-q*t1
	}
	return (t0%m + m) % m
}

// plan is the table of one configuration: the moduli, Garner's inverses, the
// product M and the exponent h of the scaling.
type plan struct {
	ms   []int64   // moduli
	inv  [][]int64 // inv[t][u] = ms[u]^-1 mod ms[t], u < t
	mbig []*big.Int
	prod *big.Int // M
	half *big.Int // (M-1)/2: the largest |A'B'| the CRT represents
	h    int      // 2^(2h) <= half
}

func newPlan(inputBits, s int) *plan {
	p := &plan{ms: moduliTable(inputBits)[:s], prod: big.NewInt(1)}
	p.inv = make([][]int64, s)
	p.mbig = make([]*big.Int, s)
	for t, m := range p.ms {
		p.inv[t] = make([]int64, t)
		for u := 0; u < t; u++ {
			p.inv[t][u] = modInv(p.ms[u]%m, m)
		}
		p.mbig[t] = big.NewInt(m)
		p.prod.Mul(p.prod, p.mbig[t])
	}
	p.half = new(big.Int).Rsh(new(big.Int).Sub(p.prod, big.NewInt(1)), 1)
	p.h = (p.half.BitLen() - 1) / 2
	return p
}
