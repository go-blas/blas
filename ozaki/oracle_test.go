package ozaki

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The oracle: C = A*B exactly, in arbitrary precision. Float64 products span
// 2^-2148 .. 2^2048, so 3000 bits hold every product and every sum of up to
// 2^20 of them exactly.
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

// boundE is the E_ij of the package comment (with a 1e-9 relative inflation
// for the rounding of its own evaluation), for every entry.
func boundE(m, n, k int, a []float64, lda int, b []float64, ldb int, h int) []float64 {
	tau := math.Ldexp(1+1.0/(1<<19), 1-h)
	a1, a2 := make([]float64, m), make([]float64, m)
	b1, b2 := make([]float64, n), make([]float64, n)
	for i := 0; i < m; i++ {
		var s2 float64
		for q := 0; q < k; q++ {
			x := math.Abs(a[i+q*lda])
			a1[i] += x
			s2 += x * x
		}
		a2[i] = math.Sqrt(s2)
	}
	for j := 0; j < n; j++ {
		var s2 float64
		for q := 0; q < k; q++ {
			x := math.Abs(b[q+j*ldb])
			b1[j] += x
			s2 += x * x
		}
		b2[j] = math.Sqrt(s2)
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
// every error is 0), where the bound is (1+u)E + u|C| + 2^-1075 (the last term
// for the underflow of the result).
func violation(c []float64, ldc, m, n int, exact []*big.Float, e []float64, scale float64) float64 {
	const u = 1.0 / (1 << 53)
	worst := 0.0
	for j := 0; j < n; j++ {
		for i := 0; i < m; i++ {
			ex := exact[i+j*m]
			d := new(big.Float).SetPrec(oraclePrec).Sub(bf(c[i+j*ldc]), ex)
			d.Abs(d)
			ac, _ := new(big.Float).Abs(ex).Float64()
			bound := (1+u)*e[i+j*m]*scale + u*ac + math.Ldexp(1, -1075)
			df, _ := d.Float64()
			worst = math.Max(worst, df/bound)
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
