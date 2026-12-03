package ozaki

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The oracle: C = A*B exactly, in arbitrary precision. Float64 products span
// 2^-2148 .. 2^2048, so one product spans about 4200 bits: 3000 bits do NOT
// hold every sum exactly. They hold the sums of the tests (operands within a
// window of about 2^+-300, or within 2^+-1000 for two terms), and any rounding
// of the oracle is far below the bound (relative 2^-3000 of the largest term).
const oraclePrec = 3000

func bf(x float64) *big.Float { return new(big.Float).SetPrec(oraclePrec).SetFloat64(x) }

func exactGemm(m, n, k int, a []float64, lda int, b []float64, ldb int) []*big.Float {
	c := make([]*big.Float, m*n)
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			s := new(big.Float).SetPrec(oraclePrec)
			for h := 0; h < k; h++ {
				s.Add(s, new(big.Float).SetPrec(oraclePrec).Mul(bf(a[i+h*lda]), bf(b[h+j*ldb])))
			}
			c[i+j*m] = s
		}
	}
	return c
}

// norms returns the 1-norm and the 2-norm of k values, the squares being formed
// after a power-of-two scaling so that neither underflows (subnormal operands)
// nor overflows (operands near 2^1000), which a plain x*x does.
func norms(k int, get func(q int) float64) (n1, n2 float64) {
	amax := 0.0
	for q := 0; q < k; q++ {
		amax = math.Max(amax, math.Abs(get(q)))
	}
	if amax == 0 {
		return 0, 0
	}
	_, e := math.Frexp(amax)
	var s2 float64
	for q := 0; q < k; q++ {
		x := math.Abs(get(q))
		n1 += x
		y := math.Ldexp(x, -e)
		s2 += y * y
	}
	return n1, math.Ldexp(math.Sqrt(s2), e)
}

// boundE is the E_ij of the package comment (with a 1e-9 relative inflation
// for the rounding of its own evaluation), for every entry.
func boundE(m, n, k int, a []float64, lda int, b []float64, ldb int, h int) []float64 {
	tau := math.Ldexp(1+1.0/(1<<19), 1-h)
	a1, a2 := make([]float64, m), make([]float64, m)
	b1, b2 := make([]float64, n), make([]float64, n)
	for i := 0; i < m; i++ {
		a1[i], a2[i] = norms(k, func(q int) float64 { return a[i+q*lda] })
	}
	for j := 0; j < n; j++ {
		b1[j], b2[j] = norms(k, func(q int) float64 { return b[q+j*ldb] })
	}
	e := make([]float64, m*n)
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			e[i+j*m] = (1 + 1e-9) * tau * (a1[i]*b2[j] + a2[i]*b1[j] + float64(k)*tau*a2[i]*b2[j])
		}
	}
	return e
}

// violation returns the largest ratio error/bound over the entries (0 when
// every error is 0), where the bound is (1+u)E + u|C| + 2^-1074 (the last term
// for the underflow of the result: one subnormal step). An entry whose error is
// exactly zero is skipped; any NaN ratio is a violation (+Inf), never a pass.
func violation(c []float64, ldc, m, n int, exact []*big.Float, e []float64, scale float64) float64 {
	const u = 1.0 / (1 << 53)
	worst := 0.0
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			ex := exact[i+j*m]
			if x := c[i+j*ldc]; math.IsNaN(x) || math.IsInf(x, 0) {
				return math.Inf(1) // the exact result is finite: never a pass
			}
			d := new(big.Float).SetPrec(oraclePrec).Sub(bf(c[i+j*ldc]), ex)
			if d.Sign() == 0 {
				continue
			}
			d.Abs(d)
			ac, _ := new(big.Float).Abs(ex).Float64()
			bound := (1+u)*e[i+j*m]*scale + u*ac + math.Ldexp(1, -1074)
			df, _ := d.Float64()
			r := df / bound
			if math.IsNaN(r) {
				return math.Inf(1)
			}
			worst = math.Max(worst, r)
		}
	}
	return worst
}

// colMajor fills a rows x cols matrix with leading dimension ld (padding
// filled with a sentinel) from gen.
func colMajor(rows, cols, ld int, gen func(i, j int) float64) []float64 {
	v := make([]float64, max(ld*cols, 1))
	for i := range v {
		v[i] = math.NaN() // padding must never be read
	}
	for j := 0; j < cols; j++ {
		for i := 0; i < rows; i++ {
			v[i+j*ld] = gen(i, j)
		}
	}
	return v
}

func newRand(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15)) }

func checkBound(t *testing.T, m, n, k int, a []float64, lda int, b []float64, ldb int, opt *Options) float64 {
	t.Helper()
	h, err := ScaleBits(opt)
	if err != nil {
		t.Fatal(err)
	}
	ldc := m + 1
	c := make([]float64, ldc*max(n, 1))
	if err := Gemm(m, n, k, a, lda, b, ldb, c, ldc, opt); err != nil {
		t.Fatal(err)
	}
	exact := exactGemm(m, n, k, a, lda, b, ldb)
	e := boundE(m, n, k, a, lda, b, ldb, h)
	w := violation(c, ldc, m, n, exact, e, 1)
	if w > 1 {
		t.Fatalf("m=%d n=%d k=%d moduli=%v: error/bound = %g > 1", m, n, k, opt, w)
	}
	return w
}
