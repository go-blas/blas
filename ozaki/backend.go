package ozaki

// Backend is an exact small-integer GEMM: the one step of the scheme that a
// matrix engine runs.
//
// MatMul computes, for 0 <= i < m and 0 <= j < n,
//
//	c[i*ldc+j] = sum over 0 <= h < k of a[i*lda+h] * bt[j*ldb+h]
//
// (A is m x k row-major, and bt holds B transposed, n x k row-major, so that
// both operands are read along contiguous rows). The result must be EXACT.
// The scheme guarantees that every |a| and |bt| entry lies in the signed
// range of InputBits bits, and that k * rho_a * rho_b <= Lambda() for the
// residue radii rho of the call, so a backend whose accumulator holds
// integers up to Lambda() without rounding is exact. A backend must not
// retain the slices after returning.
type Backend interface {
	// Name identifies the backend in errors and benchmarks.
	Name() string
	// Lambda is the largest absolute value the accumulator holds exactly,
	// at most 2^31-1 (results are int32): 2^31-1 for an int32 accumulator,
	// 2^24 for a float32 one.
	Lambda() int64
	// InputBits is 8 (operands in [-128, 127]) or 16 (in [-32768, 32767]).
	InputBits() int
	// MatMul is the product above. A backend that can fail (a device, a
	// driver) returns the error; Gemm stops, leaves C untouched and returns
	// it wrapped in ErrBackend.
	MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error
}

// BatchBackend is an optional extension of Backend, found by type assertion:
// a device that can do the residue reductions and the integer GEMMs of ALL
// moduli in one submission, from the scaled integer matrices uploaded once,
// instead of one Backend.MatMul round trip per modulus and chunk.
//
// Residues receives the scaled operands as integer-valued float64 (exact:
// every entry is below 2^ScaleBits in absolute value): a is A' (m x k,
// row-major) and bt is B' transposed (n x k, row-major), and the pairwise
// coprime moduli ms (each at most 2^InputBits). For every modulus index t and
// every 0 <= i < m, 0 <= j < n it must set
//
//	res[t*m*n + i*n + j] = (sum over h of a[i*k+h] * bt[j*k+h]) mod ms[t]
//
// in [0, ms[t]), the sum being the EXACT integer. res has length len(ms)*m*n.
// A returned error stops Gemm, which wraps it in ErrBackend. The method
// must not retain its arguments. Gemm called with a BatchBackend returns
// exactly the bits it returns with the plain Backend (the rest of the scheme is
// shared), provided the residues are right.
type BatchBackend interface {
	Backend
	Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error
}

// CPUBatch is CPU as a BatchBackend: a reference implementation of the batch
// interface, computing the residues with the chunked CPU MatMul. Gemm itself
// unwraps CPUBatch{} to CPU and runs the CPU residues directly; Residues is the
// path of other BatchBackends and of direct callers.
type CPUBatch struct{ CPU }

// Name implements Backend.
func (CPUBatch) Name() string { return "cpu-int32-batch" }

// Residues implements BatchBackend.
func (c CPUBatch) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	if err := checkBatchArgs(m, n, k, a, bt, ms, res); err != nil {
		return err
	}
	return residuesViaMatMulN(1, c.CPU, m, n, k, a, bt, ms, res)
}

// CPU is the pure-Go backend with int32 accumulation (Lambda = 2^31-1) on
// 8-bit residues. It is the reference: simple loops, no tricks.
type CPU struct{}

// Name implements Backend.
func (CPU) Name() string { return "cpu-int32" }

// Lambda implements Backend.
func (CPU) Lambda() int64 { return 1<<31 - 1 }

// InputBits implements Backend.
func (CPU) InputBits() int { return 8 }

// MatMul implements Backend.
//
// It runs on the calling goroutine, so a panic (a short c, say) reaches the
// caller. Gemm splits the rows over Options.Workers goroutines itself, calling
// the same kernel (matMulRows).
func (CPU) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	matMulRows[int32](0, m, n, k, a, lda, bt, ldb, c, ldc)
	return nil
}

// matMulRows is the pure-Go integer product for the rows lo <= i < hi of the
// result, accumulating in T (int32 or float32): the one kernel of MatMul and of
// its row-parallel form inside Gemm.
func matMulRows[T int32 | float32](lo, hi, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) {
	for i := lo; i < hi; i++ {
		ar := a[i*lda : i*lda+k]
		for j := 0; j < n; j++ {
			br := bt[j*ldb : j*ldb+k]
			var s T
			for h, x := range ar {
				s += T(x) * T(br[h])
			}
			c[i*ldc+j] = int32(s)
		}
	}
}

// CPU16 is CPU for 16-bit residues (Lambda = 2^31-1, InputBits = 16): it
// exercises the wider-input path of the scheme (larger moduli, fewer of them,
// much shorter chunks of K).
type CPU16 struct{ CPU }

// Name implements Backend.
func (CPU16) Name() string { return "cpu-int32-16bit" }

// InputBits implements Backend.
func (CPU16) InputBits() int { return 16 }

// CPUFP32 is a pure-Go model of a float32-accumulator matrix unit (the
// simdgroup matrices of a GPU, say): operands of 8 bits, products accumulated
// in float32. It is exact only while every partial sum stays within 2^24
// (Lambda = 2^24), which is what makes the scheme cut K into chunks of at most
// 1024 terms. It exists to test that cut: a K longer than a chunk, run as one
// piece, comes out wrong.
type CPUFP32 struct{}

// Name implements Backend.
func (CPUFP32) Name() string { return "cpu-fp32acc" }

// Lambda implements Backend.
func (CPUFP32) Lambda() int64 { return 1 << 24 }

// InputBits implements Backend.
func (CPUFP32) InputBits() int { return 8 }

// MatMul implements Backend. Like CPU's, it runs on the calling goroutine.
func (CPUFP32) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	matMulRows[float32](0, m, n, k, a, lda, bt, ldb, c, ldc)
	return nil
}
