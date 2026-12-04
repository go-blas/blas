// Package ozaki is a reference implementation of the Ozaki scheme II: it
// emulates a double-precision matrix product C := A*B with GEMMs on small
// integers, through the Chinese Remainder Theorem (CRT).
//
// It is the equality oracle for the integer-GEMM backends to come (GPU
// simdgroup matrices, a neural engine, SME), not a fast routine: the pure-Go
// CPU backend is far slower than [github.com/go-blas/blas.Dgemm]. Nothing
// here claims a speed.
//
// # The algorithm
//
// After Ozaki, Uchino and Imamura, "Ozaki Scheme II: A GEMM-oriented
// emulation of floating-point matrix multiplication using an integer modular
// technique" (arXiv 2504.08009, Section 3 and Algorithm 1):
//
//  1. Scaling. One power of two 2^mu_i per row of A and one 2^nu_j per column
//     of B, from the Euclidean norms (the Cauchy-Schwarz variant of the paper,
//     "OS II-fast"): mu_i is an integer with ||2^mu_i a_i||_2 < 2^h
//     that is at most one unit below the largest one (it is chosen from an
//     upper bound of the norm, rounded up to a power of two), and likewise nu_j, where 2^(2h) <= (M-1)/2 and M is the product of the
//     moduli. Scaling by a power of two is exact.
//  2. Truncation. A' = trunc(diag(2^mu) A) and B' = trunc(B diag(2^nu)) are
//     integer matrices. This is the only step that loses information.
//     Cauchy-Schwarz gives |(A'B')_ij| <= ||a'_i||_2 ||b'_j||_2 < 2^(2h) <=
//     (M-1)/2, so A'B' is determined by its residues modulo M.
//  3. Residues. For every modulus m_t (pairwise coprime, at most 2^bits, the
//     table of the paper for 8-bit inputs) A' and B' are reduced to the
//     symmetric residues in [-m_t/2, m_t/2), which fit the backend's input
//     range.
//  4. Integer GEMM. A backend computes the exact integer products
//     A'_t B'_t. The inner dimension is cut into chunks of at most
//     Lambda/rho_t^2 terms, rho_t = floor(m_t/2) (Eqs. 8-10 of Mazumder,
//     Calotoiu and Hoefler, arXiv 2609.37693, Section III-C, for the
//     accumulator bound Lambda), and the chunks are added in 64-bit.
//  5. Reduction and CRT. Each product is reduced modulo m_t, and A'B' is
//     rebuilt as the representative of absolute value below M/2. The paper
//     writes the direct CRT sum of c_t M_t y_t; this package uses Garner's
//     mixed-radix form, which the paper names as the alternative and which
//     yields the same unique integer. It runs in fixed width, without
//     allocation per entry: the mixed-radix digits in uint64 (every modulus is
//     at most 2^16), the value by Horner's rule in a 256-bit integer
//     (math/bits Mul64 and Add64; M is below 2^256), the representative of
//     absolute value at most M/2 by one comparison with (M-1)/2.
//  6. Inverse scaling: C_ij = (A'B')_ij 2^-(mu_i+nu_j), rounded once to the
//     nearest float64 (ties to even) straight from the 256-bit integer.
//
// The fixed-width reconstruction is BIT-IDENTICAL to an arbitrary-precision
// one (Garner digits, math/big integer, one big.Float rounding), not merely
// within the error bound below: the integer is exact, and the rounding of
// the 256-bit value keeps its 64 leading bits with the OR of the rest in the
// lowest one, which float64 conversion then rounds correctly. Results below
// 2^-1022 or from 2^1023 up, where a second rounding (into the subnormals)
// would break this, are finished by the arbitrary-precision path for that
// entry alone. The arbitrary-precision path is kept as the test oracle.
//
// The number of moduli (Options.Moduli) is the precision/speed knob: one
// integer GEMM per modulus. 14 to 16 moduli reach DGEMM-level accuracy on
// well-scaled data (paper, Section 4.1); fewer moduli are faster and less
// accurate.
//
// # Error bound
//
// Let h = ScaleBits(opts) and tau = 2^(1-h) (1 + 2^-19). With a_i the ith row
// of A and b_j the jth column of B, the result satisfies, for every entry
// whose exact value and result neither underflow nor overflow,
//
//	|Chat_ij - (AB)_ij| <= (1+u) E_ij + u |(AB)_ij| ,   u = 2^-53,
//	E_ij = tau (||a_i||_1 ||b_j||_2 + ||a_i||_2 ||b_j||_1
//	            + K tau ||a_i||_2 ||b_j||_2) ,
//
// for K <= 2^31-1. Proof: truncation changes a_ih by less than
// alpha_i = 2^-mu_i, and b_hj by less than beta_j = 2^-nu_j, so
// a_ih b_hj - a'b' (unscaled) is at most alpha_i |b_hj| + beta_j |a_ih| +
// alpha_i beta_j in absolute value; sum over h. The choice of mu_i gives
// 2^(e-1) <= (1+2^-19) ||a_i||_2 with alpha_i = 2^(e-h), hence alpha_i <=
// tau ||a_i||_2 (the slack 2^-19 covers the rounding of the norm and the
// safety margin of 2^-20 added to it); the same holds for beta_j. CRT
// recovers A'B' exactly, so the only other error is the final rounding, of
// relative size u. For Moduli = 16 on 8-bit inputs h = 62 and tau is about
// 2^-61.
//
// Caveat, as in the paper's limitations (Mazumder et al., Section VIII-E):
// the bound is relative to the row and column NORMS, not to |A||B|. A native
// GEMM errs by at most about K u (|A||B|)_ij, which is tiny when the entries
// of a row are small. Where a row of A (or a column of B) mixes large and
// small entries, the entries far below the row's norm lose their low-order
// bits to truncation, and the emulation can be much LESS accurate than the
// native product on such an entry (up to the bound above, which can exceed
// the native one). For an exact emulation of fl(AB) on such operands more
// moduli are needed. Raise Options.Moduli, or call blas.Dgemm.
//
// # Batch backends
//
// A Backend that also implements [BatchBackend] receives the scaled integer
// matrices once and returns the residues of A'B' for all the moduli in one call
// (the residue reductions, the chunking of K and the accumulation are then its
// business), so that a device does not pay a round trip per modulus and chunk.
// [CPUBatch] is the CPU reference; Gemm returns the same bits through it as
// through plain [CPU].
//
// What a device must handle. The scaled integers have absolute value below
// 2^h with h = ScaleBits: up to 91 for 24 moduli of 8 bits and 127 for 16
// moduli of 16 bits. They fit neither int64 nor an int32 hi/lo pair, so they
// are passed as integer-valued float64 (exact: at most 53 significant bits,
// scaled by a power of two). A stage-C kernel must reduce each entry modulo
// m_t from its float64 mantissa and exponent (as Gemm does), not through a
// 64-bit integer. Every residue returned must be below its modulus: Gemm
// checks all s*m*n of them and refuses the call with ErrBackend otherwise, and
// it hands the backend a private copy of the moduli.
//
// Of the Backend methods, only Name is used on the batch path: MatMul, Lambda
// and InputBits are not called by Gemm for the products (InputBits and Lambda
// still select the moduli table and are validated). The chunking of K is the
// device's business. Options.MaxWorkBytes bounds the host storage only; the
// memory a device allocates is its own and is not bounded by it.
//
// # Non-finite input, zeros, subnormals
//
// Gemm refuses an A or B holding Inf or NaN with ErrNonFinite (it does not
// guess a semantics for infinities: call blas.Dgemm). Zero rows and columns
// are exact (the result entries are zero). Subnormal inputs are handled
// exactly like normal ones (scaling by powers of two is exact); a result that
// lies below the normal range is rounded once, to a subnormal or zero, by the
// final conversion, and one above the range becomes Inf, as in native
// arithmetic.
//
// # Resources
//
// All sizes are checked before anything is allocated. The working storage
// (scaled copies of A and B, residue and accumulator planes, one residue
// plane of the result per modulus) is computed exactly, in arbitrary
// precision, and refused with ErrSize above Options.MaxWorkBytes (8 GiB by
// default on 64-bit targets, 512 MiB on 32-bit targets), or when K exceeds
// 2^31-1.
package ozaki
