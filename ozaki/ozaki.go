package ozaki

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/bits"
)

// Errors returned by Gemm; test them with errors.Is.
var (
	// ErrArg: a negative dimension, a leading dimension too small, a slice
	// too short, or an invalid option.
	ErrArg = errors.New("ozaki: invalid argument")
	// ErrNonFinite: an element of A or B is Inf or NaN.
	ErrNonFinite = errors.New("ozaki: non-finite input")
	// ErrSize: the sizes exceed the resource bounds (see the package
	// comment).
	ErrSize = errors.New("ozaki: problem too large")
	// ErrBackend: the backend cannot run the scheme (unsupported input
	// width, or an accumulator too small to hold even one product).
	ErrBackend = errors.New("ozaki: unusable backend")
)

// DefaultModuli is the number of moduli used when Options.Moduli is 0: the
// paper reaches DGEMM-level accuracy with 14 to 15 on well-scaled data.
const DefaultModuli = 16

// defaultMaxWork is 8 GiB on 64-bit targets and 512 MiB on 32-bit ones.
const defaultMaxWork = (1 << 29) << ((bits.UintSize - 32) / 8)

// maxK keeps the sums of squares of the scaling step within the 2^-19
// relative slack of the error bound, and every accumulator within int64.
const maxK = 1<<31 - 1

// Options selects the configuration. The zero value, and a nil *Options, are
// DefaultModuli moduli on the CPU backend.
type Options struct {
	// Moduli is the number of moduli, hence of integer GEMMs: 2 up to
	// MaxModuli(backend.InputBits()). 0 means DefaultModuli (or the largest
	// allowed when that is smaller).
	Moduli int
	// Backend runs the integer GEMMs; nil means CPU{}.
	Backend Backend
	// MaxWorkBytes bounds the working storage; 0 means the default.
	MaxWorkBytes int64
}

// resolve returns the backend, the number of moduli and the work bound, or an
// error.
func (o *Options) resolve() (Backend, int, int64, error) {
	var opt Options
	if o != nil {
		opt = *o
	}
	be := opt.Backend
	if be == nil {
		be = CPU{}
	}
	if bw := be.InputBits(); bw != 8 && bw != 16 {
		return nil, 0, 0, fmt.Errorf("%w: %s has %d-bit inputs, want 8 or 16", ErrBackend, be.Name(), bw)
	}
	if lam := be.Lambda(); lam < 1 || lam > math.MaxInt32 {
		return nil, 0, 0, fmt.Errorf("%w: %s has accumulator bound %d, want 1..2^31-1", ErrBackend, be.Name(), lam)
	}
	maxS := MaxModuli(be.InputBits())
	s := opt.Moduli
	if s == 0 {
		s = min(DefaultModuli, maxS)
	}
	if s < 2 || s > maxS {
		return nil, 0, 0, fmt.Errorf("%w: %d moduli, want 2..%d", ErrArg, s, maxS)
	}
	work := opt.MaxWorkBytes
	if work == 0 {
		work = defaultMaxWork
	}
	if work < 0 || work > math.MaxInt {
		return nil, 0, 0, fmt.Errorf("%w: MaxWorkBytes %d", ErrArg, work)
	}
	return be, s, work, nil
}

// ScaleBits returns h, the exponent of the scaling: after it every row of A'
// and column of B' has Euclidean norm below 2^h. The error bound of the
// package comment is stated with it. It depends on the number of moduli and
// the input width of the backend only.
func ScaleBits(opt *Options) (int, error) {
	be, s, _, err := opt.resolve()
	if err != nil {
		return 0, err
	}
	return newPlan(be.InputBits(), s).h, nil
}

// span is the length a column-major rows x cols matrix with leading dimension
// ld needs, (cols-1)*ld+rows, computed without overflow; ok is false when it
// does not fit an int.
func span(rows, cols, ld int) (int, bool) {
	if rows == 0 || cols == 0 {
		return 0, true
	}
	hi, lo := bits.Mul64(uint64(cols-1), uint64(ld))
	lo, carry := bits.Add64(lo, uint64(rows), 0)
	return int(lo), hi == 0 && carry == 0 && lo <= math.MaxInt
}

// checkMat validates one operand.
func checkMat(name string, rows, cols, ld, n int) error {
	if ld < max(1, rows) {
		return fmt.Errorf("%w: ld%s = %d < max(1, %d)", ErrArg, name, ld, rows)
	}
	need, ok := span(rows, cols, ld)
	if !ok || need > n {
		return fmt.Errorf("%w: %s has length %d, needs %d", ErrArg, name, n, need)
	}
	return nil
}

// workBytes is the working storage of a call, exactly (arbitrary precision).
func workBytes(m, n, k, s int) *big.Int {
	mk := new(big.Int).Mul(big.NewInt(int64(m)), big.NewInt(int64(k)))
	kn := new(big.Int).Mul(big.NewInt(int64(k)), big.NewInt(int64(n)))
	mn := new(big.Int).Mul(big.NewInt(int64(m)), big.NewInt(int64(n)))
	// scaled copies (8) and residue planes (2) of A and B, the int32 chunk
	// (4), the int64 accumulator (8) and s residue planes (2 each) of C.
	w := new(big.Int).Mul(new(big.Int).Add(mk, kn), big.NewInt(10))
	w.Add(w, new(big.Int).Mul(mn, big.NewInt(int64(12+2*s))))
	// the exponent vectors and the scaling buffer.
	w.Add(w, big.NewInt(8*int64(k)+16*(int64(m)+int64(n))))
	return w
}

// scaleExp returns the power of two mu with ||2^mu v||_2 < 2^h, or an error if
// v holds a non-finite number; mu is 0 when v is zero.
func scaleExp(v []float64, h int) (int, error) {
	amax := 0.0
	for _, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, ErrNonFinite
		}
		amax = math.Max(amax, math.Abs(x))
	}
	if amax == 0 {
		return 0, nil
	}
	_, ea := math.Frexp(amax)
	var sum float64
	for _, x := range v {
		y := math.Ldexp(x, -ea)
		sum += y * y
	}
	// The relative error of sum is at most (k+2)u <= 2^-22 for k <= 2^31; the
	// margin 2^-20 keeps nb an upper bound of the norm of v / 2^ea.
	nb := math.Sqrt(sum) * (1 + 1.0/(1<<20))
	_, en := math.Frexp(nb)
	return h - ea - en, nil
}

// residue returns the symmetric residue of the integer-valued t modulo m (an
// int in [-m/2, m/2)), p2 being the powers of two modulo m.
func residue(t float64, m int64, p2 []int64) int16 {
	neg := t < 0
	t = math.Abs(t)
	var r int64
	if t < 1<<53 {
		r = int64(t) % m
	} else {
		f, ex := math.Frexp(t)
		r = (int64(f*(1<<53)) % m) * p2[ex-53] % m
	}
	if neg {
		r = (m - r) % m
	}
	if r > (m-1)/2 {
		r -= m
	}
	return int16(r)
}

// Gemm computes C := A*B, with A m x k, B k x n and C m x n, all column-major
// like the rest of this module: element (i, j) of A is a[i+j*lda]. The result
// satisfies the error bound of the package comment. C is only written on a nil
// return, and need not be initialised. C must not overlap A or B.
func Gemm(m, n, k int, a []float64, lda int, b []float64, ldb int, c []float64, ldc int, opt *Options) error {
	be, s, maxWork, err := opt.resolve()
	if err != nil {
		return err
	}
	if m < 0 || n < 0 || k < 0 {
		return fmt.Errorf("%w: negative dimension m=%d n=%d k=%d", ErrArg, m, n, k)
	}
	if err := errors.Join(checkMat("A", m, k, lda, len(a)), checkMat("B", k, n, ldb, len(b)), checkMat("C", m, n, ldc, len(c))); err != nil {
		return err
	}
	if k > maxK || workBytes(m, n, k, s).Cmp(big.NewInt(maxWork)) > 0 {
		return fmt.Errorf("%w: m=%d n=%d k=%d, %d moduli, limit %d bytes", ErrSize, m, n, k, s, maxWork)
	}
	// From here m*k, k*n and m*n are below maxWork <= MaxInt. An empty C has
	// nothing to compute (and A and B are not read).
	if m == 0 || n == 0 {
		return nil
	}
	pl := newPlan(be.InputBits(), s)

	// Steps 1 and 2: scaling and truncation, into row-major scaled copies
	// (B transposed, so that both operands are read along rows).
	mu, ap, err := scaleRows(m, k, pl.h, func(i, h int) float64 { return a[i+h*lda] })
	if err != nil {
		return err
	}
	nu, bp, err := scaleRows(n, k, pl.h, func(j, h int) float64 { return b[h+j*ldb] })
	if err != nil {
		return err
	}

	// Steps 3 and 4: for each modulus the residues, the chunked integer
	// products and their reduction.
	mn := m * n
	res := make([]uint16, s*mn)
	ar := make([]int16, m*k)
	bt := make([]int16, n*k)
	cbuf := make([]int32, mn)
	acc := make([]int64, mn)
	p2 := make([]int64, pl.h+1)
	for t, mod := range pl.ms {
		p2[0] = 1 % mod
		for e := 1; e < len(p2); e++ {
			p2[e] = p2[e-1] * 2 % mod
		}
		for i, x := range ap {
			ar[i] = residue(x, mod, p2)
		}
		for i, x := range bp {
			bt[i] = residue(x, mod, p2)
		}
		rho := mod / 2
		kc := int(min(be.Lambda()/(rho*rho), maxK))
		if kc < 1 {
			return fmt.Errorf("%w: %s accumulator bound %d is below one product of modulus %d", ErrBackend, be.Name(), be.Lambda(), mod)
		}
		clear(acc)
		step := max(kc, 1) // kc >= 1 here; the max keeps a bug from looping forever
		for h0 := 0; h0 < k; h0 += step {
			kk := min(step, k-h0)
			if err := be.MatMul(m, n, kk, ar[h0:], k, bt[h0:], k, cbuf, n); err != nil {
				return fmt.Errorf("%w: %s: %w", ErrBackend, be.Name(), err)
			}
			for i, v := range cbuf {
				acc[i] += int64(v)
			}
		}
		for i, v := range acc {
			r := v % mod
			if r < 0 {
				r += mod
			}
			res[t*mn+i] = uint16(r)
		}
	}

	// Steps 5 and 6: Garner's reconstruction, the inverse scaling and the one
	// rounding.
	v := make([]int64, s)
	x := new(big.Int)
	vb := new(big.Int)
	f := new(big.Float)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			idx := i*n + j
			for t, mod := range pl.ms {
				w := int64(res[t*mn+idx])
				for u := 0; u < t; u++ {
					w = ((w-v[u])%mod + mod) % mod * pl.inv[t][u] % mod
				}
				v[t] = w
			}
			x.SetInt64(v[s-1])
			for t := s - 2; t >= 0; t-- {
				x.Mul(x, pl.mbig[t])
				x.Add(x, vb.SetInt64(v[t]))
			}
			if x.Cmp(pl.half) > 0 {
				x.Sub(x, pl.prod)
			}
			f.SetPrec(0).SetInt(x)
			f.SetMantExp(f, -mu[i]-nu[j])
			c[i+j*ldc], _ = f.Float64()
		}
	}
	return nil
}

// scaleRows scales and truncates the rows of a rows x k matrix given by get,
// returning the exponents and the row-major truncated matrix.
func scaleRows(rows, k, h int, get func(i, h int) float64) ([]int, []float64, error) {
	exp := make([]int, rows)
	out := make([]float64, rows*k)
	tmp := make([]float64, k)
	for i := range exp {
		for q := range tmp {
			tmp[q] = get(i, q)
		}
		mu, err := scaleExp(tmp, h)
		if err != nil {
			return nil, nil, err
		}
		exp[i] = mu
		for q, x := range tmp {
			out[i*k+q] = math.Trunc(math.Ldexp(x, mu))
		}
	}
	return exp, out, nil
}
