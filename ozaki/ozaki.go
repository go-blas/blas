package ozaki

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"slices"
)

// (The reconstruction of steps 5 and 6 is in reconstruct.go.)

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
	// Workers bounds the goroutines of the host phases (scaling, residues of
	// the operands, accumulation, Garner's reconstruction, and the integer GEMM
	// when Backend is exactly CPU{}, CPU16{}, CPUFP32{} or CPUBatch{}), each
	// split by disjoint rows or index ranges: the result is bit-identical for
	// every value. 0 means runtime.GOMAXPROCS(0), 1 the serial code on the
	// calling goroutine alone (no goroutine is started, whatever the Backend),
	// and the count is capped at 1024; a negative value is refused with ErrArg.
	// The scratch of each extra worker counts in MaxWorkBytes, which lowers the
	// count when it does not fit. A Backend of another type (a pointer, a type
	// embedding CPU, a device) has its own MatMul called serially, and a
	// BatchBackend other than CPUBatch runs its own Residues: neither is
	// controlled by Workers. The exported MatMul methods are always serial.
	Workers int
}

// workers returns Options.Workers of a possibly nil receiver.
func (o *Options) workers() int {
	if o == nil {
		return 0
	}
	return o.Workers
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
	if opt.Workers < 0 {
		return nil, 0, 0, fmt.Errorf("%w: Workers %d", ErrArg, opt.Workers)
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
	workers := resolveWorkers(opt.workers())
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
	// Scratch per worker is charged to the bound: the worker count is lowered
	// until it fits (the serial count always does, workBytes passed above).
	if workers > 1 {
		base := workBytes(m, n, k, s)
		room := new(big.Int).Sub(big.NewInt(maxWork), base).Int64() // 0 <= room <= maxWork
		workers = int(min(int64(workers), 1+room/workerScratchBytes(k, s)))
	}
	// The reference batch backend is the CPU one with Workers applied to it.
	if cb, ok := be.(CPUBatch); ok {
		be = cb.CPU
	}
	pl := newPlan(be.InputBits(), s)

	// Steps 1 and 2: scaling and truncation, into row-major scaled copies
	// (B transposed, so that both operands are read along rows).
	mu, ap, err := scaleRowsPar(workers, m, k, pl.h, func(i, h int) float64 { return a[i+h*lda] })
	if err != nil {
		return err
	}
	nu, bp, err := scaleRowsPar(workers, n, k, pl.h, func(j, h int) float64 { return b[h+j*ldb] })
	if err != nil {
		return err
	}

	// Steps 3 and 4: for each modulus the residues of A'B', by the backend
	// in one call when it is a BatchBackend, else by chunked integer GEMMs.
	mn := m * n
	res := make([]uint16, s*mn)
	if bb, ok := be.(BatchBackend); ok {
		if err := bb.Residues(m, n, k, ap, bp, slices.Clone(pl.ms), res); err != nil {
			return fmt.Errorf("%w: %s: %w", ErrBackend, be.Name(), err)
		}
		// A device's answer is not trusted: an unreduced residue would be
		// reconstructed into a silently wrong value.
		if err := checkResidues(res, pl.ms, mn); err != nil {
			return fmt.Errorf("%w: %s: %w", ErrBackend, be.Name(), err)
		}
	} else if err := residuesViaMatMulN(workers, be, m, n, k, ap, bp, pl.ms, res); err != nil {
		return err
	}

	// Steps 5 and 6: Garner's reconstruction, the inverse scaling and the one
	// rounding.
	reconstructPar(workers, pl, res, mu, nu, m, n, c, ldc)
	return nil
}

// checkResidues refuses a residue plane t holding a value not below ms[t].
func checkResidues(res []uint16, ms []int64, mn int) error {
	for t, mod := range ms {
		for i, r := range res[t*mn : (t+1)*mn] {
			if int64(r) >= mod {
				return fmt.Errorf("residue %d at entry %d is not below modulus %d", r, i, mod)
			}
		}
	}
	return nil
}

// checkBatchArgs validates the arguments of CPUBatch.Residues, which is
// exported: sizes, moduli in 2..2^16, finite operands.
func checkBatchArgs(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	if m < 0 || n < 0 || k < 0 {
		return fmt.Errorf("%w: negative dimension m=%d n=%d k=%d", ErrArg, m, n, k)
	}
	need := func(x, y int) (int, bool) {
		hi, lo := bits.Mul64(uint64(x), uint64(y))
		return int(lo), hi == 0 && lo <= math.MaxInt
	}
	mk, ok1 := need(m, k)
	nk, ok2 := need(n, k)
	mn, ok3 := need(m, n)
	tot, ok4 := need(mn, len(ms))
	if !(ok1 && ok2 && ok3 && ok4) || len(a) != mk || len(bt) != nk || len(res) != tot {
		return fmt.Errorf("%w: lengths a=%d bt=%d res=%d do not match m=%d n=%d k=%d and %d moduli", ErrArg, len(a), len(bt), len(res), m, n, k, len(ms))
	}
	// With at least one modulus, len(res) >= m*n: every buffer of
	// residuesViaMatMul (2mk + 2nk + 12mn bytes) is then bounded by 7 times
	// the slices the caller already holds, and nothing is allocated before
	// this function has returned nil.
	if len(ms) < 1 {
		return fmt.Errorf("%w: no modulus", ErrArg)
	}
	for _, mod := range ms {
		if mod < 2 || mod > 1<<16 {
			return fmt.Errorf("%w: modulus %d outside 2..65536", ErrArg, mod)
		}
	}
	for _, v := range [2][]float64{a, bt} {
		for _, x := range v {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				return fmt.Errorf("%w: non-finite operand", ErrArg)
			}
			if x != math.Trunc(x) {
				return fmt.Errorf("%w: operand %v is not an integer", ErrArg, x)
			}
		}
	}
	return nil
}

// residuesViaMatMul fills res (s planes of m*n, plane t holding (A'B')_ij mod
// ms[t] at i*n+j) from the scaled row-major matrices ap (m x k) and bp (n x k,
// B transposed), one modulus at a time: the residues of both operands, the
// chunked integer products of the backend, their sum in int64 and its
// reduction.
func residuesViaMatMul(be Backend, m, n, k int, ap, bp []float64, ms []int64, res []uint16) error {
	return residuesViaMatMulN(1, be, m, n, k, ap, bp, ms, res)
}

// residuesViaMatMulN is residuesViaMatMul with every per-element phase (the
// residues of the operands, the integer GEMM when the backend is a pure-Go one,
// the accumulation and the final reduction) split over workers goroutines.
// Each output element depends on its own inputs only, so res is the same for
// every worker count.
func residuesViaMatMulN(workers int, be Backend, m, n, k int, ap, bp []float64, ms []int64, res []uint16) error {
	mn := m * n
	ar := make([]int16, m*k)
	bt := make([]int16, n*k)
	cbuf := make([]int32, mn)
	acc := make([]int64, mn)
	var p2 []int64
	top := maxExp(ap, bp)
	for t, mod := range ms {
		p2 = pow2Table(p2, top, mod)
		reduceIntoPar(workers, ar, ap, mod, p2)
		reduceIntoPar(workers, bt, bp, mod, p2)
		rho := mod / 2
		kc := int(min(be.Lambda()/(rho*rho), maxK))
		if kc < 1 {
			return fmt.Errorf("%w: %s accumulator bound %d is below one product of modulus %d", ErrBackend, be.Name(), be.Lambda(), mod)
		}
		clear(acc)
		step := max(kc, 1) // kc >= 1 here; the max keeps a bug from looping forever
		for h0 := 0; h0 < k; h0 += step {
			kk := min(step, k-h0)
			if err := matMulWith(workers, be, m, n, kk, ar[h0:], k, bt[h0:], k, cbuf, n); err != nil {
				return fmt.Errorf("%w: %s: %w", ErrBackend, be.Name(), err)
			}
			addIntoPar(workers, acc, cbuf)
		}
		modInto(workers, res[t*mn:(t+1)*mn], acc, mod)
	}
	return nil
}

// maxExp is the binary exponent of the largest magnitude of the two integer
// matrices (the table of powers of two needs entries up to it).
func maxExp(a, b []float64) int {
	amax := 0.0
	for _, v := range [2][]float64{a, b} {
		for _, x := range v {
			amax = math.Max(amax, math.Abs(x))
		}
	}
	_, e := math.Frexp(amax)
	return e
}

// pow2Table returns p2[e] = 2^e mod mod for 0 <= e <= top, reusing buf.
func pow2Table(buf []int64, top int, mod int64) []int64 {
	buf = buf[:0]
	p := 1 % mod
	for e := 0; e <= top; e++ {
		buf = append(buf, p)
		p = p * 2 % mod
	}
	return buf
}

// reduceInto sets dst[i] to the symmetric residue of src[i] modulo mod.
func reduceInto(dst []int16, src []float64, mod int64, p2 []int64) {
	for i, x := range src {
		dst[i] = residue(x, mod, p2)
	}
}

// addInto adds the chunk product src to the int64 accumulator acc.
func addInto(acc []int64, src []int32) {
	for i, v := range src {
		acc[i] += int64(v)
	}
}

// scaleRows scales and truncates the rows of a rows x k matrix given by get,
// returning the exponents and the row-major truncated matrix.
func scaleRows(rows, k, h int, get func(i, h int) float64) ([]int, []float64, error) {
	exp := make([]int, rows)
	out := make([]float64, rows*k)
	tmp := make([]float64, k)
	for i := range exp {
		mu, err := scaleRow(tmp, out[i*k:(i+1)*k], i, h, get)
		if err != nil {
			return nil, nil, err
		}
		exp[i] = mu
	}
	return exp, out, nil
}

// scaleRow scales and truncates row i, read through get into the scratch tmp
// (len k), into dst (len k), and returns its exponent. It is the one kernel of
// the serial and of the parallel scaling.
func scaleRow(tmp, dst []float64, i, h int, get func(i, h int) float64) (int, error) {
	for q := range tmp {
		tmp[q] = get(i, q)
	}
	mu, err := scaleExp(tmp, h)
	if err != nil {
		return 0, err
	}
	for q, x := range tmp {
		dst[q] = math.Trunc(math.Ldexp(x, mu))
	}
	return mu, nil
}
