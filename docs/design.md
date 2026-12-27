# Design

The decisions of this repository, agreed on
[go-embedded-ruby/ruby#918](https://github.com/go-embedded-ruby/ruby/issues/918)
(read the last two comments there) and recorded here so that the code can be
judged against them. julia binds libblastrampoline to this module
([go-embedded-julia/julia#67](https://github.com/go-embedded-julia/julia/issues/67));
go-ndarray will consume it in a later pull request.

## What this is

The fleet's pure-Go BLAS, and later LAPACK, with the Fortran reference
signatures, so that a Fortran ABI shim can call it exactly: column-major
storage, leading dimensions, increments, the reference's scalar rules and quick
returns.

## Decisions

1. **Reference signatures and semantics.** One Go routine per Fortran routine,
   parameter for parameter, named with the s/d/c/z prefix convention
   (`Dgemm`, `Sgemv`, `Idamax`, and later `Zgemm`, `Zdotc`, `Zgetrf`).
   `beta = 0` never reads C; `alpha = 0` never reads A or B; `m = 0`, `n = 0`
   and the netlib quick returns return at once.
2. **Complex and LAPACK come next, without breaking anything.** This release is
   `float32` and `float64`. The API is shaped so that c and z follow as pure
   additions: `Transpose` has `NoTrans`, `Trans` and `ConjTrans` from the start
   (for real types `ConjTrans` behaves like `Trans`, as in netlib); the
   routines carry the s/d/c/z prefix; `ArgError` and the `Uplo`, `Diag` and
   `Side` enums are type-independent. The complex routines (`Cgemm`, `Zgemm`,
   `Zgemv`, `Zdotc`/`Zdotu`, ...) take `complex64` and `complex128` slices,
   and LAPACK (`zgetrf`, `zheevd`, `zgesdd`, ...) follows the BLAS.
3. **Argument errors never panic.** Each routine returns `error`: nil, or
   `*ArgError{Routine, Param}` carrying xerbla's parameter number (LAPACK
   `info = -Param`). Beyond the reference's tests, every slice is checked
   against what the call needs (`lda*(cols-1)+rows`, `1+(n-1)*|inc|`) with
   overflow-safe arithmetic that holds on 386 and arm. A slice is checked
   only when the call reads or writes it. The checks live in
   `internal/check` and return a parameter number; `blas` and `netlib` wrap it,
   so both report the same error.
4. **The contract is an error bound, not bit identity.** Each routine states a
   bound, asserted against a `math/big` oracle of 256 bits
   (`internal/oracle`); the bounds are in the package comment of `blas`. FMA,
   blocking, packing and reordered sums are allowed and used inside it. For
   gemm the bound is `gamma_{k+2} (|alpha||op(A)||op(B)| + |beta||C|)`,
   elementwise, `gamma_k = ku/(1-ku)`. The `beta` term is inside the `k+2`
   because C is scaled first and the product accumulated into it, which is what
   the reference's own NN and NT loops do and what every blocked BLAS does; a
   bound of `gamma_1 |beta||C|` alone would need the product formed apart and
   combined at the end, at the price of an `m*n` scratch matrix on every call
   with `beta != 0`.
5. **No new kernel.** The column-major product is the row-major product
   `C^T = op(B)^T op(A)^T` over ndarray's strided GEMM kernel. The only change
   to the moved driver is that its destination takes a row stride
   (`MatMulLDStridedP`: `dst += a*b`, rows `ldc` apart) instead of assuming
   `ldc = n`; the micro-kernels already took `ldc`. The kernel has no alpha:
   with `alpha != 1` the product is formed in a pooled scratch matrix and added
   with alpha. `Sgemm` without a float32 kernel (CPUs and targets that have none)
   runs the reference loops.
6. **`netlib` is a public exact option.** Plain-Go ports of reference BLAS 3.12
   (Reference-LAPACK/lapack, tag `v3.12.0`, `BLAS/SRC`), in netlib's loop order
   and without FMA: every product is wrapped in an explicit conversion, which
   the Go specification says forbids fusing (arm64, loong64, ppc64le, riscv64,
   s390x and amd64 at `GOAMD64=v3` fuse `x*y+z` otherwise);
   `TestNetlibIsNotFused` pins it twice: with an operand pair on which fused and
   unfused differ, and by compiling `netlib` for those six architectures and
   refusing any fused instruction in `netlib` or in the `internal/ref` routines
   it instantiates. Ported files: `dgemm.f`, `sgemm.f`,
   `dgemv.f`, `sgemv.f`, `ddot.f`, `sdot.f`, `daxpy.f`, `saxpy.f`, `dscal.f`,
   `sscal.f`, `dnrm2.f90`, `snrm2.f90`, `dasum.f`, `sasum.f`, `idamax.f`,
   `isamax.f`, and (decision 9) `dtrsm.f`, `strsm.f`, `dtrmm.f`, `strmm.f`,
   `dsyrk.f`, `ssyrk.f`, `dsyr2k.f`, `ssyr2k.f`, `dsymm.f`, `ssymm.f`. Double and single precision share one generic implementation
   (`internal/ref`), which differ only in the type and the four constants of
   nrm2. They are the equality oracle of the tests while porting, and the
   fallback of `Sgemm`.
7. **Level 1 with unit increments calls go-simd/floats** (`Dot`, `Axpy`,
   `Scale`, `Float32Dot`) instead of duplicating it; `Gemv` is one `Axpy` or
   `Dot` per column. Strided calls, nrm2, asum and iamax run the reference
   loops.
8. **A general-stride entry, `DgemmStrided` / `SgemmStrided`, beside the
   column-major one.** go-ndarray's arrays are row-major views with an arbitrary
   row and column stride (`a[:, ::2]`, a transposed or a sliced matrix), which
   `Dgemm`'s leading dimension cannot express: the only way through it was to
   copy the operand first, measured at 1.1x (n = 256) to 1.5x (n = 1024)
   slower than the packing that reads the strides in place. The precedent is
   BLIS's typed API, `bli_?gemm(transa, transb, m, n, k, alpha, a, rsa, csa, b,
   rsb, csb, beta, c, rsc, csc)`, where "all matrix arguments have associated
   row and column strides arguments", row stride first, and "unit row stride
   implies column-major storage and unit column stride implies row-major
   storage"
   ([BLISTypedAPI.md](https://github.com/flame/blis/blob/master/docs/BLISTypedAPI.md),
   read 2026-11-15).

   The shape chosen:
   `DgemmStrided(m, n, k, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc) error`,
   and `SgemmStrided`. Element (i, j) of an operand is `x[i*rs+j*cs]`; A is
   m x k, B k x n, C m x n. There are no transpose flags (a transpose is a
   stride swap, so a flag would be a second spelling), and a Go `error` replaces
   BLIS's `bli_check`.

   *Parameters*, numbered from 1 as in the signature, for `*ArgError`
   (`Routine` is `DGEMMSTRIDED` or `SGEMMSTRIDED`): 1 m, 2 n, 3 k, 4 alpha, 5 a,
   6 rsa, 7 csa, 8 b, 9 rsb, 10 csb, 11 beta, 12 c, 13 rsc, 14 csc. Negative
   dimensions are 1, 2, 3. Every stride of A and B must be at least 1 (6, 7, 9,
   10): zero and negative strides, which BLIS accepts, are refused, because they
   alias elements or run backwards past the start of the slice. C must be
   row-major (`csc = 1`, `rsc >= n`) or column-major (`rsc = 1`, `csc >= m`):
   those are the two destinations the kernel writes (the second through the
   transpose identity of decision 5), and C is written, so overlapping or
   doubly-strided C is refused: `rsc < n`, `rsc < 1` and neither stride 1 are
   13; `csc < 1` and a column-major C with `csc < m` are 14. A slice must hold
   `1+(rows-1)*rs+(cols-1)*cs` elements (0 for an empty matrix), computed
   without overflow (`check.NeedStrided`), against its own number (5, 8, 12),
   only when the call reads or writes it, after the quick returns. A caller with
   a stride-0 broadcast, a reversed view or an extent-1 dimension with an
   odd stride normalizes it first.

   *Semantics and bound* are `Dgemm`'s: the same quick returns, `beta = 0`
   never reads C, `alpha = 0` never reads A or B, and the elementwise bound
   `gamma_{k+2}(|alpha||A||B| + |beta||C|)`, asserted against the oracle on
   every storage of A, B and C. It runs the same packed kernel through
   `MatMulLDStridedP`: no new kernel. Where `Dgemm` builds a `Mat` from `lda`
   and the transpose flag, this builds it from the two strides; for the same
   matrices the result is bit for bit that of `Dgemm` (float64,
   `TestGemmStridedSameAsGemm`; float32 where there is a kernel). Without a float32 kernel `SgemmStrided` runs
   plain loops over the strides. `HasSgemmKernel` reports whether it has one.

9. **The rest of level 3, `Strsm`/`Dtrsm`, `Strmm`/`Dtrmm`, `Ssyrk`/`Dsyrk`,
   `Ssyr2k`/`Dsyr2k`, `Ssymm`/`Dsymm`, built on the one GEMM.** They are the
   reference signatures (`side`, `uplo`, `transA`, `diag` as `Side`, `Uplo`,
   `Transpose`, `Diag`, case-insensitive), with xerbla's numbers: trsm and trmm
   side 1, uplo 2, transA 3, diag 4, m 5, n 6, alpha 7, a 8, lda 9, b 10, ldb 11;
   syrk uplo 1, trans 2, n 3, k 4, alpha 5, a 6, lda 7, beta 8, c 9, ldc 10;
   syr2k the same with b 8, ldb 9, beta 10, c 11, ldc 12; symm side 1, uplo 2, m
   3, n 4, alpha 5, a 6, lda 7, b 8, ldb 9, beta 10, c 11, ldc 12. The checks are
   in `internal/check` (`Tr`, `TrLens`, `Syrk`, `Syr2k`, `Symm` and their `Lens`),
   shared by `blas` and `netlib`; the quick returns are the reference's (trsm and
   trmm: `m = 0` or `n = 0`; syrk and syr2k: `n = 0`, or `alpha = 0` or `k = 0`
   with `beta = 1`; symm: `m = 0`, `n = 0`, or `alpha = 0` with `beta = 1`), taken
   before the slice-length checks, and a slice a call does not read (A and B for
   `alpha = 0`) is not checked.

   *Algorithms*, as in GotoBLAS and BLIS: a blocked algorithm whose bulk is GEMM
   and whose diagonal is a small triangular kernel, here the reference loops of
   `internal/ref` (ports of `dtrsm.f`, `dtrmm.f`, `dsyrk.f`, `dsyr2k.f`,
   `dsymm.f` of Reference-LAPACK 3.12.0, in loop order, no FMA, each product
   wrapped in a conversion; they are `netlib`'s routines). No micro-kernel was
   written. `blockSize` (64) is the order of a diagonal block, a variable only so
   that the tests can make 40-row matrices span many blocks.
   * *trsm* solves block row by block row (Left) or block column by block column
     (Right), in the order the triangle dictates: B is scaled by alpha once, a block
     is B minus the GEMM of the blocks already solved, then substitution on the
     diagonal block. *trmm* is the same in the opposite order, so that the blocks
     a GEMM reads are still the original ones: the diagonal block in place, plus
     the GEMM of the other blocks of the row or column.
   * *syrk*, *syr2k* cut the triangle of C into tiles: a tile off the diagonal is
     a GEMM (two for syr2k), a diagonal tile is one GEMM into a pooled scratch
     tile whose triangle is merged into C (for syr2k the tile product A B**T, and
     the merge takes `t + t**T`). The other triangle of C is never written.
   * *symm* copies the referenced triangle, exactly, into a dense s x s scratch
     matrix, s the order of A (at most the size of A, which the length check
     guarantees the caller holds), and is one GEMM.
   Without a float32 kernel (and for `alpha = 0`, and syrk/syr2k with `k = 0`) the
   routine runs the reference loops.

   *Bounds*, asserted against the 256-bit oracle for every combination of side,
   uplo, trans and diag, padded leading dimensions, zero dimensions, `alpha = 0`,
   `beta = 0` (C holding NaN), two block sizes, `float32` and `float64`, with NaN
   in every element the routine must not read (the other triangle, the diagonal of
   a unit triangle) so a routine that reads one fails by its result; the other
   triangle of C is asserted untouched. With `u` the unit roundoff, `gamma_k =
   ku/(1-ku)` and `s` the order of A:
   * syrk: `gamma_{k+2}(|alpha||op(A)||op(A)^T| + |beta||C|)`, gemm's bound. A tile
     off the diagonal is a GEMM; on the diagonal the tile has `k` terms, then
     `alpha*t`, `beta*c` and their sum: `k+2` roundings on the product term (`k`,
     the product by alpha, the sum) and 2 on the `beta` term (the product, the
     sum): exactly `k+2`.
   * syr2k: `gamma_{2k+2}(|alpha|(|op(A)||op(B)^T| + |op(B)||op(A)^T|) + |beta||C|)`.
     Two GEMMs accumulated into C cost at most `k+3` on any term (`k+3 <= 2k+2` for
     `k >= 1`), and the reference's own loops `2k+2`.
   * symm: `gamma_{s+2}(|alpha||A||B| + |beta||C|)`, gemm's with `k = s`, the copy
     being exact.
   * trmm: `gamma_{s+3}|alpha||op(A)||B|`: on one element the reference loops of a
     diagonal block contribute at most `ib+1` roundings, the GEMM `k` for its
     product and 2 for `alpha` and the accumulation, `ib + k + 3 <= s + 3`.
   * trsm, a **backward error (residual) bound**, not a forward one:
     `|op(A) X^ - alpha B| <= gamma_{s+4}(|op(A)||X^| + |alpha B|)`, elementwise.
     **Source, opened 2026-11-15:** J. W. Demmel and N. J. Higham, *Stability
     of Block Algorithms with Fast Level 3 BLAS*, LAPACK Working Note 22 (July
     27, 1990), http://www.netlib.org/lapack/lawnspdf/lawn22.pdf. Page 4, eq.
     (4): for the substitution algorithms for `T X = B`, `T` of order `m`,
     `T X^ = B + dB`, `|dB| <= (m+1) u |T||X^| + O(u^2)`. That is a first-order
     componentwise residual bound with constant `m+1`. Page 3 adds the caveat
     that matters here: for block algorithms with conventional BLAS3, "it is
     generally accepted that the same stability results are valid, although we
     are not aware of any detailed proofs". So for this BLOCKED trsm the bound
     is asserted by the tests against the 256-bit oracle, not by a proof.
     The rounding of `alpha*B` adds `u |alpha B|` (absent for `alpha = 1`). The
     asserted bound, `gamma_{s+4}` on both terms, is the first-order constant
     `s+1` widened by 3, in the non-asymptotic `gamma` form; it is conservative,
     not the tightest. The constant did not change when the source was read.
     Higham's book (*Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
     ch. 8, Theorem 8.5 and Lemma 8.4), which states the non-asymptotic
     `gamma_n` form for substitution, was NOT opened; it is named, not cited. It was chosen over the forward
     form `|x - x^| <= gamma_n cond(T, x)|x|` because the latter needs the exact
     solution, and so a condition number that a test must construct and a fuzz
     target cannot, whereas the residual is computed exactly from the computed
     `X^`, with no assumption on the conditioning of `A`: the fuzz targets run
     on arbitrary, ill-conditioned triangles. The forward bound follows from it
     by the usual `|x - x^| <= |T^-1||dT||x^|`. A zero on the diagonal is not tested for, as in the reference.

   *Not promised*: bit identity with netlib (the order of the sums differs, and
   the reference skips a product when a factor is exactly zero where GEMM forms it,
   so that an infinity times such a zero is NaN here). OpenBLAS sides with this
   package, not with netlib: measured by go-embedded-julia on 2026-11-15 with
   julia 1.12.6 over libopenblas64_ (ILP64, one thread, 4×4 so the BLAS path is
   taken), `zeros(4,4) * fill(Inf,4,4)` and `zeros(4,4) * fill(Inf,4)` give NaN.
   What all three agree on: beta = 0 never reads C (or y), and alpha = 0 reads
   neither A nor B (julia's `gemm!` with alpha = 0 over an Inf-filled A returns
   beta·C); the tests hold both for every routine, with NaN planted in C under
   beta = 0 and nil operands under alpha = 0. Special values travel the
   same way when the data are finite apart from a planted NaN or infinity, which
   the fuzz targets compare by class. Each routine is not safe with an output that
   overlaps an input.

   *Measured* against netlib's ports of the reference (not against OpenBLAS or
   MKL, which this repository has no run of), `level3_bench_test.go`, a
   cross-compiled test binary on cfarm420 (AMD EPYC 7773X, linux/amd64),
   `taskset -c 9`, `GOMAXPROCS=1`, 1-minute load 2.4 before and after, 10
   iterations, `blockSize` 64, 2026-11-15. Gflop/s counts `n^3` flops for trsm,
   trmm and syrk and `2n^3` for syr2k and symm (the flops of the operation, not
   of what the blocked code does); one run, no confidence interval, and one core
   of a shared machine:

   | n = 512 | float64 blas | float64 netlib | float32 blas | float32 netlib |
   |---|---|---|---|---|
   | trsm | 10.4 | 2.3 | 11.4 | 2.3 |
   | trmm | 11.7 | 2.5 | 14.2 | 2.3 |
   | syrk | 21.3 | 1.9 | 36.5 | 2.0 |
   | syr2k | 23.3 | 2.8 | 38.4 | 3.0 |
   | symm | 30.1 | 3.2 | 63.9 | 3.7 |

   trsm and trmm run at about half of syrk's rate: the diagonal blocks are the
   reference's scalar loops (`blockSize/m`, an eighth of the flops at n = 512,
   at scalar speed). A smaller diagonal kernel, or recursion into it, is the
   obvious next step and would be a measurement away from a kernel of its own.

   *Fuzz*: one target per routine and type (ten), each comparing blas with netlib
   (same `*ArgError`, same class of NaN or infinity, an error or a quick return
   leaves the outputs as they were) and, on finite data of moderate magnitude, both
   with the oracle's bound; the input chooses the block order, so that matrices
   below 40 rows span several blocks. For trsm the finite entries of A are scaled
   to a well-conditioned triangle before the class comparison, since a random
   triangle overflows in one order of summation and not in another.

10. **LAPACK, first part (v0.4.0): package `lapack`, `Sgetrf`/`Dgetrf`,
    `Sgetrs`/`Dgetrs`, `Spotrf`/`Dpotrf`, `Spotrs`/`Dpotrs`.** julia's
    libblastrampoline needs them for `\`, `lu` and `cholesky`
    ([go-embedded-julia/julia#67](https://github.com/go-embedded-julia/julia/issues/67)).
    They are LAPACK 3.12's signatures, parameter for parameter, column-major, with
    the conventions of decisions 1 to 4: flags case-insensitive (`Transpose`,
    `Uplo`; for real types `ConjTrans` is `Trans`), `*ArgError` with xerbla's
    numbers, overflow-safe length checks in `internal/check` (`Getrf`, `Getrs`,
    `Potrf`, `Potrs` and their `Lens`, shared by `lapack` and `netlib`), the
    reference's quick returns before the slice checks.

    *Parameter numbers*: getrf m 1, n 2, a 3, lda 4, ipiv 5; getrs trans 1, n 2,
    nrhs 3, a 4, lda 5, ipiv 6, b 7, ldb 8; potrf uplo 1, n 2, a 3, lda 4; potrs
    uplo 1, n 2, nrhs 3, a 4, lda 5, b 6, ldb 7. The reference's own tests are on m,
    n, nrhs, lda, ldb and the flags (`INFO` -1, -2, -3, -4, -5, -7, -8 as in
    `dgetrf.f`, `dgetrs.f`, `dpotrf.f`, `dpotrs.f`); a slice too short is reported
    against its own number, `ipiv` against `min(m, n)` (getrf) or `n` (getrs).
    Getrs also refuses a pivot outside `1..n` as parameter 6: the reference would
    read outside the array, and a pivot is data from a caller that may have
    corrupted it.

    *The shape of `info`.* A positive `INFO` is a result, not an error: a singular
    `U` (getrf; the factorization is complete, a solve with it divides by zero) or a
    matrix that is not positive definite (potrf). So the factorizations return
    **`(info int, err error)`**, `info` being exactly what LAPACK leaves in `INFO`:
    0, `i > 0`, or `-p` for an illegal parameter `p`, in which case `err` is the
    `*ArgError` of parameter `p` (`err.Info() == info`). `err != nil` if and only if
    `info < 0`. A Fortran shim reads `info` alone; a Go caller tests `err`, then
    `info`. The solves have no positive `INFO` and return `error` only. The same
    shape for every later factorization (`geqrf`, `sytrf`, ...): the second result is
    the xerbla error, the first is `INFO`. `ipiv` is `[]int`, 1-based, as in LAPACK
    (a shim converts to its integer width).

    *Algorithms.* No kernel was written. Getrf and potrf are recursive, as the
    reference's `dgetrf2.f` and `dpotrf2.f` (Toledo's recursive LU), over the
    blocked `blas.Dtrsm`, `Dgemm` and `Dsyrk` of decision 9, down to a panel of
    `leaf` = 16 columns factored by plain loops (`getf2`, `potf2`: right-looking
    LU with partial pivoting, the pivot being the first entry of largest magnitude
    as `IDAMAX`, the multipliers formed with the reciprocal or, below the smallest
    normal number, by division as the reference; Cholesky by inner products for
    Upper and by a rank-1 update for Lower). The recursion is the same as
    go-ndarray's `linalg.luRec` (read for it; ndarray's code is row-major and
    generic, this is column-major with LAPACK's interchanges applied lazily, as
    `dlaswp.f`). Getrs and potrs are two `Dtrsm` calls and the interchanges.
    `leaf` is a variable only so that the tests can make 5-column matrices span
    every level of the recursion (1, 2, 3 and the default are run).

    *`netlib`* has the exact option, in the reference's order and block size: ports
    of `dgetrf.f`, `dgetrf2.f`, `dgetrs.f`, `dlaswp.f`, `dpotrf.f`, `dpotrf2.f`,
    `dpotrs.f` and the s twins of Reference-LAPACK 3.12.0 (`SRC`, opened), with the
    block size `ilaenv.f` answers for `GETRF` and `POTRF`, 64. They call the BLAS
    ports of `internal/ref`, so they are without FMA, and they are the equality
    oracle of the tests. The ports skip a BLAS call the reference makes with `k = 0`
    (a `GEMM` or `SYRK` over no columns), since the ports leave the BLAS quick
    returns to their callers.

    *Bounds*, asserted against the 256-bit oracle (`oracle.Prec`) with `u` the unit
    roundoff, `gamma_k = ku/(1-ku)`, `r = min(m, n)`, `L^`, `U^` the computed
    factors, `C^` the computed Cholesky factor, `X^` the computed solution, all
    elementwise, and `P` the operator of the row interchanges of `ipiv` applied in
    order as `DLASWP` does (`P X` is `X` with them applied, so `P A = L U`; it is
    the transpose of the permutation matrix of LAPACK's `A = P L U`):
    * getrf: `|P A - L^ U^| <= gamma_{3r+2} |L^||U^|`, for `INFO > 0` too (the
      factorization as completed);
    * getrs: `|P B - L^ U^ X^| <= gamma_{2n+8} |L^||U^||X^|`, and for Trans
      `|B - U^T L^T P X^| <= gamma_{2n+8} |U^T||L^T||P X^|` (`P X^` the forward
      interchanges applied to `X^`);
    * potrf: `|A - C^T C^| <= gamma_{3n+3} |C^T||C^|` (Upper; `C^ C^T` for Lower) on
      the triangle referenced, for `INFO > 0` on the leading block of order
      `INFO - 1`;
    * potrs: `|B - C^T C^ X^| <= gamma_{2n+8} |C^T||C^||X^|` (Upper; Lower likewise).

    **Sources, opened 2026-11-17:** J. W. Demmel and N. J. Higham, *Stability of
    Block Algorithms with Fast Level 3 BLAS*, LAPACK Working Note 22 (the copy of
    decision 9). §2.1, "Error Analysis" of block LU, pp. 4 to 8: p. 4, eq. (3), a
    product by a conventional BLAS3 satisfies `|C^ - AB| <= n u |A||B| + O(u^2)`,
    and eq. (4), substitution gives `T X^ = B + dB`, `|dB| <= (m+1) u |T||X^| +
    O(u^2)`, componentwise; p. 5 to 7, the induction on the blocks of the outer
    product form, eqs. (5) to (14), ending in eq. (15), `|| dA || <= u (delta(n,r)
    ||A|| + theta(n,r) || L^ || || U^ ||) + O(u^2)`, with `delta(n,r) <= n/r` (eq. 7
    and the text after eq. 15) and, with partial pivoting, the same for `P A` ("(14)
    (with A replaced by P A) and (15) remain valid, with minor changes in the
    recurrences", p. 7 to 8); p. 8, eqs. (17) and (18), the solve by the computed LU
    and the residual for several right-hand sides, with the closing remark that the
    analysis "adapts in a straightforward way to ... block Cholesky factorization of
    (banded) symmetric positive definite matrices". **What the source gives and
    what it does not.** Its bounds are first-order and *normwise* (a max-entry
    norm) for the block factorization; only (3) and (4), for the BLAS operations,
    are componentwise. The bounds above are componentwise and non-asymptotic: the
    `gamma` form with constants `3r+2`, `3n+3`, `2n+8` is **my own widening** of
    those first-order results. The constants are not derived from a proof and not
    taken from a source: I chose them with the pieces in mind (the `gemm` bound
    `gamma_{k+2}` and the `trsm` residual bound `gamma_{s+4}` of decisions 4 and 9,
    each applied to the blocks of every level of the recursion, plus the panel's
    own sums of at most `r` terms) and with room, without summing them, and they are
    *tested*, over every panel width and shape of the test suite, not proved. The reference list of LAWN 22 names Demmel,
    *On floating point errors in Cholesky* (LAWN 14, its ref. [8]) and Higham's
    book; **neither was opened**, they are named here, not cited, and no Cholesky
    constant of this package comes from them. Page 3 carries the caveat that
    matters for the blocked algorithms: for conventional BLAS3 "it is generally
    accepted that the same stability results are valid, although we are not aware
    of any detailed proofs". The blocked and recursive algorithms here rest on
    that statement plus the bounds of the BLAS they call; where it fails, the tests
    (against the oracle, on random mixed-magnitude matrices, singular and not
    positive definite ones, and the fuzz targets) are what stands, as for `trsm`
    in decision 9.

    *Quick returns that carry no `// guard` marker.* The `m = 0 || n = 0` return of
    `getrf` and the `n = 0` return of `potrf` in `lapack`: disabling them changes
    nothing (the recursion does nothing on an empty matrix and returns INFO 0), so
    the mutant is equivalent to the original and no test can kill it. The same two
    lines in `netlib` are unmarked for another reason: the ported `dgetrf2.f` and
    `dpotrf2.f` recurse without end on an empty matrix (the reference never gets
    there, its callers return first), and a mutant that overflows the stack is found
    by the runtime, not by an assertion. Both are tested by the quick-return cases of
    `TestArgErrors` (nil slices, `m = 0`, `n = 0`). The quick returns of `getrs` and
    `potrs` are guards, and are killed.

    *Testing.* Every bound above for both implementations, `float32` and `float64`,
    padded `lda` and `ldb`, every `Trans`/`Uplo` flag in both cases, panel widths 1,
    2, 3 and 16, shapes up to 130 (past netlib's block of 64: 63, 64, 65, ragged last
    blocks, wide and tall); zero columns (exact `INFO`), a negative, zero or NaN
    diagonal for potrf (exact `INFO` in every block position); a subnormal pivot
    (division, as the reference); NaN and Inf in the data (no panic, no error, a
    leading NaN is the pivot as in `IDAMAX`; the factors of `lapack` and `netlib`
    are of the same class at every element, in several positions of the bad value
    and for every panel width; a zero pivot skips the interchange and the scaling
    but not the update, as `DGETF2`, so that `0 * Inf` is NaN in both: review of
    this PR found `lapack` skipping the update, and the test now fails without it); every parameter number, every short
    slice, the quick returns; `lapack` against `netlib` on `INFO` and `*ArgError`
    over a grid of arguments; a ref-level test of `Laswp` (increments 1, -1, 0,
    columns on both sides of the 32-column unroll) and of `Getrf`/`Potrf` at block
    sizes other than 64. Eight fuzz targets (`FuzzDgetrf` ... `FuzzSpotrs`), with the
    committed corpus `lapack/testdata/fuzz` (written by `fuzzcorpus`, run by
    `fuzzall`), compare `lapack` with `netlib` (same `*ArgError` and `INFO`,
    outputs untouched on an error or a quick return) and, on finite data of
    moderate magnitude, both with the bound; INFO is compared for equality on
    finite data only where rounding cannot change it (potrf, whose matrix is
    strictly diagonally dominant; getrf only as "a zero pivot at or before the
    exactly zero column", since a pivot that cancels to zero in one order of
    evaluation and not in the other is legitimate); the fuzzer found two bugs of the
    harness itself, kept in the corpus. Whole module block coverage 100%
    (`covblocks`); `guardmut` on the LAPACK files, 47 guards, none survives.

    *Measured* against netlib's ports (not against OpenBLAS or LAPACK proper, of
    which this repository has no run), `lapack/bench_test.go`, a cross-compiled
    test binary on cfarm420 (AMD EPYC 7773X, linux/amd64), `taskset -c 9`,
    `GOMAXPROCS=1`, `-test.benchtime 300ms -test.count 3`, files in
    `~/nd-bench/lapack1/`, 2026-11-17. The run was deferred until the machine's
    1-minute load fell under 8 (it was 40 to 50 shortly before): **1-minute load 5.73
    at the start, 2.64 after**. Median of three runs, Gflop/s, `lapack / netlib`;
    flops counted are `2n^3/3` (getrf), `n^3/3` (potrf), `2 n^2 nrhs` (the solves,
    `nrhs` = 64), the operation's own, not the blocked code's; one core of a shared
    machine, three runs, no confidence interval (the spread of the three is up to
    about 15%, `potrs` float64 at n = 512, and mostly under 3%):

    | | n = 64 | 128 | 256 | 512 | 1024 |
    |---|---|---|---|---|---|
    | getrf float64 | 4.06 / 2.10 | 5.16 / 2.22 | 7.36 / 2.27 | 10.84 / 2.37 | 15.55 / 2.54 |
    | getrf float32 | 4.08 / 2.05 | 5.45 / 2.00 | 8.07 / 2.29 | 13.21 / 2.42 | 21.22 / 2.49 |
    | potrf float64 | 2.93 / 1.89 | 3.48 / 2.06 | 5.52 / 2.16 | 8.58 / 2.24 | 13.30 / 2.38 |
    | potrf float32 | 3.13 / 1.91 | 3.59 / 2.03 | 5.53 / 2.19 | 9.79 / 2.34 | 16.21 / 2.37 |
    | getrs float64 | 2.08 / 2.05 | 3.81 / 2.27 | 6.79 / 2.31 | 10.55 / 2.35 | 16.53 / 2.40 |
    | getrs float32 | 2.04 / 2.02 | 3.92 / 2.19 | 7.46 / 2.22 | 13.37 / 2.33 | 21.28 / 2.38 |
    | potrs float64 | 1.88 / 1.85 | 3.50 / 2.10 | 6.24 / 2.19 | 10.23 / 2.24 | 15.49 / 2.29 |
    | potrs float32 | 1.83 / 1.89 | 3.63 / 2.03 | 6.80 / 2.18 | 12.06 / 2.20 | 19.60 / 2.24 |

    Every size from 128 up is 1.7 to 8.5 times netlib's. At n = 64 the solves
    are level with it (two `Trsm` of 64 rows are one diagonal block of the scalar
    reference loops, `blockSize` of decision 9), and `potrs` float32 is 3% under
    (1.83 against 1.89, inside the spread of the runs). The rates grow with n
    because more of the work is in the GEMM; potrf trails getrf by about 15% at
    n = 1024 (13.3 against 15.6 in float64), which this run does not explain (it
    did not profile). The scalar panel and diagonal blocks are what holds trsm at
    half of syrk's rate in the table above, and a smaller diagonal kernel behind
    `Trsm` is the obvious next step, a measurement away.

11. **LAPACK, QR (v0.5.0): `Sgeqrf`/`Dgeqrf`, `Sormqr`/`Dormqr`,
    `Sorgqr`/`Dorgqr`** (requested by go-embedded-julia, julia#67), in
    package `lapack`, with ports of the reference (3.12.0) in `netlib`. The
    algorithms are the reference's: xGEQRF (block 32, crossover 128) over xGEQR2,
    xLARFG, xLARF and, for the block, xLARFT and xLARFB; xORMQR over xORM2R;
    xORGQR over xORG2R. One implementation serves both packages, `internal/ref`,
    parameterised by the four level 2 and 3 kernels it calls (`Gemm`, `Trmm`,
    `Gemv`, `Ger`): `netlib` passes the reference loops, `lapack` the packed
    `Gemm` and `Trmm` of package `blas`, `Gemv`, and the rank-1 update as an
    `Axpy` per column. The workspace of the reference is allocated, not passed, so
    the numbering of an `*blas.ArgError` is the reference's with the workspace
    parameters left in place.

    *The bound.* Per column, against the exact product of the stored reflectors
    (`Q = H(1) ... H(k)` formed in 256-bit arithmetic): `||A(:,j) - (QR)(:,j)||_2
    <= g ||A(:,j)||_2`, `||Q**T Q - I||_F <= g`, and the analogues for Orgqr
    and Ormqr (package comment of `lapack`), `g = gamma_{8(m+n)+16}`. The
    only source opened for it is LAWN 22 (Demmel and Higham, "Stability of
    block algorithms with fast level 3 BLAS"), section 3, equation (30): it shows
    that a product of Householder transformations applied through the WY
    representation is an exact orthogonal update of a perturbation bounded by
    first-order terms in `u`, and concludes that the analysis of the unblocked
    algorithm carries over with changed constants. It does not give this constant.
    **`8(m+n)+16` is a tested constant, not a proved one**: the tests assert it
    in both precisions on random data (and, for Geqrf, extreme-scale data), for
    five block configurations (block, crossover, Ormqr block): (2, 0, 2), (3, 2, 3),
    (4, 5, 4) and (8, 0, 7) on shapes up to 65 x 30 (Ormqr cases up to k = 31),
    where every panel path of the blocked code runs on a few dozen columns, and
    the default (32, 128, 32) on those shapes plus, for that configuration only
    (the exact products would cost minutes under the others), a 160 x 140
    Geqrf and Orgqr (k = 140 above the crossover 128, so the default blocked path
    runs) and an Ormqr case with k = 40 (above its block 32). That is the native
    lanes; the emulated ones (qemu, `go test -short`) run (3, 2, 3) and the
    default on the small shapes only: with every configuration, ppc64le under qemu
    ran past go test's ten minutes. It is a stated bound
    the code is asserted against, and a counterexample would be a defect of the
    bound's constant, to be raised and stated again. The Geqrf test also asserts
    the contract of xLARFG on every tau: 0, or in [1, 2] up to rounding.

    *Tests.* The oracle is the exact `Q` of the stored reflectors in 256-bit
    arithmetic, not agreement with netlib. Where NaN and Inf are compared, it is
    the blocked `lapack` against the `netlib` port at the default block sizes,
    and both run the same `internal/ref` algorithms with different kernels, so
    that comparison shows the kernels agree, not that either matches the
    Fortran reference. Fuzz targets for the six routines
    with a committed corpus; the coverage gate and `guardmut` apply.

    *Measured* against netlib's ports (not against OpenBLAS or LAPACK proper), as
    in decision 10: `lapack/bench_test.go` (`BenchmarkGeqrf`, `BenchmarkOrgqr`,
    `BenchmarkOrmqr`), cross-compiled test binary on cfarm420 (AMD EPYC 7773X,
    linux/amd64), `taskset -c 9`, `GOMAXPROCS=1`, `-test.benchtime 300ms
    -test.count 3`, head 2ddb654, 2026-11-22. cfarm420's 1-minute load was 1.13
    before and 1.97 after. Median of three runs, Gflop/s, `lapack / netlib`, the
    number of runs in parentheses; flops counted are `4n^3/3` (geqrf, orgqr) and
    `2n^3` (ormqr, `nrhs` = n, left, Trans), the operation's own, not the blocked
    code's; one core of a shared machine, no confidence interval:

    | | n = 64 | 128 | 256 | 512 | 1024 |
    |---|---|---|---|---|---|
    | geqrf float64 | 3.84 / 2.33 | 5.15 / 2.34 | 7.24 / 1.97 | 10.70 / 1.98 | 14.35 / 2.20 |
    | geqrf float32 | 2.26 / 2.38 | 2.66 / 2.27 | 6.50 / 2.03 | 11.81 / 2.12 | 18.32 / 2.24 |
    | orgqr float64 | 4.11 / 2.47 | 5.54 / 2.27 | 8.51 / 1.68 | 11.47 / 2.14 | 15.00 / 2.23 |
    | orgqr float32 | 2.34 / 2.50 | 2.68 / 2.24 | 7.56 / 1.56 | 12.36 / 2.12 | 19.21 / 2.17 |
    | ormqr float64 | 2.26 / 1.59 | 4.44 / 1.86 | 7.50 / 2.06 | 10.83 / 2.13 | 13.08 / 2.21 |
    | ormqr float32 | 2.39 / 1.68 | 5.11 / 1.97 | 9.22 / 2.11 | 14.08 / 2.13 | 19.80 / 2.20 |

    From n = 256 up every cell is 3.2 to 9 times netlib's. Two cells
    are behind it: float32 `geqrf` and `orgqr` at n = 64 (2.26 against 2.38 and
    2.34 against 2.50, 5% and 6% under), an open defect. Float32 is also slow for
    its size at n = 64 and 128 in all three routines (about 2.3 to 2.7 Gflop/s,
    against 3.8 to 5.5 in float64), which this run does not explain: it did not
    profile and the spread of the three runs was not tabulated. A likely cause,
    not measured, is that below the crossover of 128 the work is the level 2
    panel (`Gemv` and `Axpy` per column), which is not blocked; a faster panel
    is the next step, a measurement away. This table is against netlib's ports,
    not a claim against OpenBLAS, which this repository has not run.

12. **The symmetric eigensolver (v0.6.0): `Ssyev`/`Dsyev` and what they
    need, ported from reference LAPACK 3.12, bounds stated as tested constants.**
    The root package gains `Ssymv`/`Dsymv`, `Ssyr2`/`Dsyr2`, `Srot`/`Drot`,
    `Sswap`/`Dswap`, `Scopy`/`Dcopy`; `lapack` gains `Syev` over `sytrd` (blocked
    `latrd` panel plus the packed `Syr2k`, `sytd2` below the crossover), `orgtr`
    (`orgql`/`org2l`; the upper form is the reference's), `steqr` (implicit QL/QR
    with `lasr`) and `sterf` (root-free QL/QR), and the auxiliaries `lamch`,
    `lartg`, `lae2`, `laev2`, `lasr`, `lasrt`, `lascl`, `laset`, `lanst`,
    `lansy`. As for decision 10, the workspace arguments do not exist, and a
    positive `info` (an unconverged eigenvalue) is a result with `err == nil`.
    `netlib` holds the eigen routines on the unblocked reference kernels; the
    BLAS routines above have no `netlib` twin, as they are the reference loops
    already.

    *Bounds.* With `u` the unit roundoff, `gamma_k = ku/(1-ku)`, each constant is
    tested, not proved (the analyses of Demmel, *Applied Numerical Linear
    Algebra*, section 5, and LAWN 22 give the shape `O(n) u ||A||`, not the
    constant of this code): `A - Q T Q^T` in Frobenius norm at most
    `gamma_{16n+32} ||A||_F` (`sytrd`); `Q^T Q - I` the same constant over
    `sqrt(n)` (`orgtr`); `T Z - Z L` at most `gamma_{30n} ||T||_F` and the
    eigenvalues of `steqr`/`sterf` within `gamma_{30n} ||T||_2` of an exact
    Sturm-sequence oracle in 256-bit arithmetic; `Syev` residual `A Z - Z L`,
    each column's residual, `Z^T Z - I` and the eigenvalues against the exact
    ones, all at `gamma_{16n}`. `Symv` is within `gamma_{n+2}(|alpha||A||x| +
    |beta||y|)` per element and `Syr2` within `gamma_4(|A| + |alpha|(|x||y|^T +
    |y||x|^T))` (the reference loop is four operations deep, not three: the
    first version of the test said gamma_3 and failed).

    *Calibration.* Worst measured `value / (gamma_k * norm)` over every shape,
    block-size configuration and matrix kind of the tests (dense spectra
    random, clustered, repeated, graded; tridiagonals random, clustered,
    repeated, graded, tiny off-diagonal, Wilkinson, Clement, zero
    off-diagonal; scales 1e150, 1e200, 1e300, 1e-150, 1e-300, 1e-310 in
    float64 and 1e20, 1e30, 1e-20, 1e-30, 1e-40 in float32, plus 0.9 of the
    largest finite number in `TestSyevScaling` alone). The scalings are
    proved by mutation, not by the passing tests: disabling the high-side
    `Syev` scaling is caught only by `TestSyevScaling` (1e150 to 1e300 are
    accurate without it, since the reduction is linear and `Steqr`/`Sterf`
    scale themselves), and disabling the `ssfmax` scaling of `Steqr` and
    `Sterf` is caught by `TestSteqr`. The low-side `Syev` scaling
    (`anrm < rmin`) is NOT caught by any test: its mutation survives, because
    the subnormal slack of the bound absorbs the difference. Dense matrices
    of order 129 have no
    eigenvalue oracle (the dense oracle runs at n <= 33, and at n = 65 for the
    default configuration only), float64 / float32: sytrd 0.064 / 0.198, orgtr 0.025 / 0.067, steqr
    `TZ-ZL` 0.035 / 0.042, steqr `Z^T Z - I` 0.069 / 0.036, eigenvalues against
    the Sturm oracle 0.044 / 0.033, `Syev` `AZ-ZL` 0.153 / 0.135, column
    residual 0.135 / 0.130, `Z^T Z - I` 0.137 / 0.115, eigenvalues 0.120 / 0.087
    (`N` only 0.068 / 0.089). The first run used `8n+16` for sytrd and the
    float32 worst case was 0.396, only a 2.5 times margin, so the constant was
    doubled (0.198, 5 times): every constant now has at least a 5 times margin.
    A counterexample would be a defect of the constant, to be raised and
    stated again.

    *Tests.* The oracle is exact arithmetic, not netlib: the exact `Q`, `T`
    and Sturm counts in `math/big`. Blocked `lapack` and `netlib` run the same
    `internal/ref` algorithms on different kernels, so comparing them (used for
    NaN, Inf and the argument errors) shows the kernels agree, not that either
    matches the Fortran. `FuzzSyev` has a committed corpus and ran 60 s
    (1.29 million executions) without a failure before this change; the
    coverage gate, `guardmut` and the fuzz lane apply.

    *Measured* (2026-11-23, cfarm420, AMD EPYC 7773X, one core:
    `taskset -c 9`, `GOMAXPROCS=1`; 1-minute load 3.6 to 4.3 before and after,
    below the 8 limit). Go: `-test.benchtime 300ms -test.count 3`, median of
    three. NumPy: `numpy.linalg.eigh` / `eigvalsh` (`UPLO='L'`, OpenBLAS with
    one thread, so LAPACK `syevd`), median of three 300 ms runs, same
    symmetric matrix (seed 3); the grid was run twice and the second round
    differs from the first by at most 10 % in every cell (the A/A control).
    Times in microseconds per call, `V` = eigenvectors, `N` = values only.
    Go and NumPy ran back to back, not interleaved cell by cell.

    | type | n | mode | lapack | netlib | NumPy (rounds 1 / 2) | lapack / NumPy |
    |---|---|---|---|---|---|---|
    | float64 | 64 | N | 231 | 318 | 169 / 163 | 1.4 |
    | float64 | 64 | V | 851 | 982 | 349 / 348 | 2.4 |
    | float64 | 128 | N | 1183 | 1759 | 645 / 607 | 1.8 |
    | float64 | 128 | V | 4737 | 6302 | 1487 / 1563 | 3.2 |
    | float64 | 256 | N | 6728 | 12274 | 2771 / 2825 | 2.4 |
    | float64 | 256 | V | 31248 | 43465 | 7088 / 7036 | 4.4 |
    | float64 | 512 | N | 40100 | 66801 | 14766 / 15296 | 2.7 |
    | float64 | 512 | V | 218503 | 319415 | 39045 / 41203 | 5.6 |
    | float32 | 64 | N | 243 | 271 | 163 / 179 | 1.5 |
    | float32 | 64 | V | 786 | 783 | 355 / 355 | 2.2 |
    | float32 | 128 | N | 1218 | 1576 | 647 / 614 | 1.9 |
    | float32 | 128 | V | 4896 | 5733 | 1512 / 1440 | 3.2 |
    | float32 | 256 | N | 6799 | 9718 | 3365 / 3405 | 2.0 |
    | float32 | 256 | V | 30121 | 37726 | 8126 / 8404 | 3.7 |
    | float32 | 512 | N | 38092 | 61896 | 17848 / 17811 | 2.1 |
    | float32 | 512 | V | 189793 | 293382 | 46480 / 43533 | 4.1 |

    Reading: the blocked `lapack` path beats `netlib` in every cell (up to
    1.7 times at n = 512, the one tie being float32 n = 64 V), but **every
    row is slower than NumPy, by 1.4 to 5.6 times: an open defect**, not
    accepted. The gap grows with n and is largest with vectors. The cause is
    not profiled yet; the hypotheses are the `steqr` rotations applied to `Z`
    at level 1 (`lasr`) where `syevd` uses divide and conquer (`stedc`) with
    level 3 products, and the `sytrd` / `orgtr` trailing updates not using the
    packed GEMM driver. Profiling and those two are the next slices; the
    contract (the error bounds above) is unchanged by them. Tracked in
    [go-blas/blas#37](https://github.com/go-blas/blas/issues/37).

13. **The divide and conquer eigensolver (S2): `Ssyevd`/`Dsyevd` and
    `Sormtr`/`Dormtr`, ported from reference LAPACK 3.12.** `lapack` and
    `netlib` gain `Syevd` (`dsyevd.f`: `sytrd`, `stedc` on the tridiagonal
    matrix, `ormtr` to apply the reflectors to its eigenvectors, the scaling and
    the `info` of `Syev`) and `Ormtr` (`dormtr.f`, over `ormql`/`orm2l` for the
    upper form and the existing `ormqr` for the lower one, with the new
    backward `larfb`/`larft` variants). `Stedc` itself is internal
    (`internal/ref`), for `icompz` 0 (`sterf`) and 2 (the eigenvectors of the
    tridiagonal matrix, from the identity) only: `laed0` (the tree of
    merges), `laed1`, `laed2` (deflation), `laed3` (the secular equation, the
    recomputation of `z` and the products), `laed4`/`laed5`/`laed6` (the root
    finder) and `lamrg`. `laed7`, `laed8`, `laed9` and `laeda` (`icompz` 1, the
    original matrix) are not ported: design question 4 (a public `Stedc`) is still
    open. `SMLSIZ` is 25 as in the reference; blocks of that order or less use
    `steqr`. The workspace arguments do not exist (decision 10), the work
    arrays are allocated per call, and `Syevd`'s checks reuse `Syev`'s
    (same parameters and order), with no workspace check since the
    allocations are bounded by the validated input.

    *Bounds* (tested constants, as in decision 12). `Syevd`: the residual
    `A Z - Z L`, each column's residual, `Z^T Z - I` and the eigenvalues
    against the exact ones at `gamma_{16n}` (the constant of `Syev`; the
    first run measured 0.128 at worst, so the margin is 7.8 times). `Ormtr`: with
    the exact `Q` formed in 256 bits from the stored reflectors, `||Q C -
    fl(Q C)||_F <= gamma_{8n+16} ||C||_F` (worst 0.047, over both sides, both
    triangles, both transposes, orders 1 to 33, blocked and unblocked). `Stedc`
    on a tridiagonal matrix `T` of order up to 1000: residual and orthogonality
    at `gamma_{30n} ||T||` (the constant of `steqr`); worst 0.0038 / 0.0047 in
    float64 and 0.0035 / 0.0036 in float32. `Laed4`: every root within
    `64 u max(|d_j|, |d_n| + rho)` of a 256-bit bisection root: the scale
    differs from the brief's `gamma_8 max|d_j|`, which does not hold when `rho`
    is large against the poles (the root then sits near `d_n + rho`), and that
    change is justified. The constant 64 is not: it was fitted to the
    measurements (`laed_test.go`), the worst error being 12 times
    `gamma_8 max|d_j|` in float64 and 3.97 times in float32, so the bound is
    a calibrated one, not a derived one; worst 0.129 (float32) / 0.057 (float64)
    of it.

    *The Gu-Eisenstat recomputation is tested, not assumed.* `Laed3` recomputes
    the components of `z` from the computed eigenvalues
    (`dlaed3.f:259-275`), which is what keeps the eigenvectors of close
    eigenvalues orthogonal. The large-order `Stedc` test (`TestStedcLarge`,
    n up to 1000, runs under `-short`) fails without it in float64 only: the
    variable `RecomputeW` turns it off for the test, and `Z^T Z - I` is then 436
    times its bound. In float32 the same test passes with `RecomputeW` off (worst
    orthogonality / bound 0.169), because `gamma_{30n}` at n = 1000 is about
    1.8e-3, too wide to see the loss; the `lapack`-level `TestSyevd` is what
    catches it in float32. `RecomputeW`, `MaxItLaed4`, `MaxItLaed6` and `Smlsiz` are package
    variables only so that tests can reach these paths; they are not API.

    *Deviations from the reference, and why.* (1) `Laed6`'s `SMALL1` is computed
    exactly (`math.Frexp`/`Ldexp`) instead of through `LOG`, which rounds. (2)
    The `a == 0` fallback of the first step of `Laed4` (`dlaed4.f:631`) is a
    function (`laed4A0`), because 40 million dyadic and random secular
    equations never reached it and it had to be unit-tested directly; the
    arithmetic is the same. (3) The `Laed4` bound above. (4) The block size
    of `Ormtr` inside `Syevd`. `dsyevd.f` gives `DORMTR` only
    `LLWRK2 = 1+4n+n^2` of the workspace the query returns (`1+6n+2n^2`), so
    `DORMQL`/`DORMQR` lower `NB` to `(LLWRK2-TSIZE)/n` (`TSIZE = 65*64`) or go
    unblocked (`dormql.f`, the `LWORK.LT.LWKOPT` test), for `34 <= n <= 79`;
    the rounding there differs from a fixed 32. `netlib.Syevd` mirrors the
    reference (`ref.SyevdOrmNB`), since `netlib` is the exact option; `lapack.Syevd`
    keeps the block size of `Dormtr` (one seam, `ormNB`), which is the faster
    choice and within the same bound.

    *Calibration of the tests.* `kSyevd(n) = 16n`, `stedcK = 30n`, `laed4K = 64`.

    *Tests.* Argument errors (all ten parameters of `Ormtr`, six of `Syevd`),
    a `lapack`/`netlib` grid, dimensions whose product overflows 32 bits
    refused before any allocation, NaN and Inf (terminate, no panic), `INFO > 0`
    when the QL/QR iteration or `Laed4`/`Laed6` run out of iterations (with
    `dstedc.f`'s formulas for the position), splitting and fully deflated
    matrices, clustered, graded and repeated spectra at orders 0 to 65 (down to
    `SMLSIZ` = 4 so that small matrices go through four levels of merges), and
    `FuzzSyevd` with a committed corpus. The coverage gate and `guardmut` apply.

    *Performance: not measured yet.* The brief asks for `Dsyevd`/`Ssyevd`
    against `Syev` and NumPy `eigh`/`eigvalsh` at n = 64, 128, 256, 512 on one
    core; the first gap of decision 12 (every `Syev` row is slower than NumPy,
    whose `eigh` is `syevd`) is exactly what this routine is meant to narrow.
    The comparison was promised before the v0.7.0 release and v0.7.0 shipped
    without it, so no speed claim is made for `Syevd` or for `Syevr` (v0.10.0).
    The measurement, run through `offload`, is tracked in
    [go-blas/blas#37](https://github.com/go-blas/blas/issues/37).

14. **The bisection and inverse iteration fallback of `syevr`: `stebz`, `laebz`,
    `stein`, `lagtf`, `lagts`, `larnv`, `laruv` (`internal/ref`, both precisions).**
    Ported from Reference-LAPACK 3.12.0. Not exposed in the package layer yet.
    The test bounds are asserted against 256-bit oracles (O-sturm: the Sturm count
    in `big.Float`, the exact eigenvalues by 200 bisection steps; O-res and the
    Gram matrix for the vectors), with a constant at least four times the worst
    ratio measured:

    | routine | statement (256-bit) | constant | worst measured, f64 / f32 | margin |
    |---|---|---|---|---|
    | `Lagtf`+`Lagts` | `max|r_i| <= gamma_k ‖T-λI‖∞ ‖x‖∞` | k = 12 | 0.151 / 0.174 | 5.7x |
    | `Stebz` | `|w_i - λ_i| <= K ulp max(|gl|,|gu|)` (abstol = 0) | K = 8 | 1.08 / 1.18 (in ulp·block norm) | 6.8x |
    | `Stein` residual | `‖T z - w z‖₂ <= gamma_{30n} ‖T‖_F` | 30n | 0.040 / 0.089 | 11x |
    | `Stein` orthogonality | `‖ZᵀZ - I‖_F <= gamma_{60n} sqrt(m)` | 60n | 0.17 / 0.12 | 5.8x |

    The design note proposed k = 8 for `Lagtf`+`Lagts`; at 8 the worst ratio was
    0.261 (float32), a margin of 3.8x, below the required 4x, so it is 12. The
    orthogonality of `Stein` is bounded at 60n and not 30n for the same reason
    (0.344 at 30n, 2.9x). Both are measured over about 6000 tridiagonal systems or
    86 matrices (random, split by zero or tiny off-diagonals, Wilkinson, glued
    Wilkinson, clustered, graded; orders 2 to 42; ranges A, V, I; orders B, E).

    *Ported with these choices.* `ilaenv` for `xSTEBZ` is the constant 1, so
    `xLAEBZ` runs its serial loop only (`NBMIN` = 0); the non-IEEE branches are
    dropped. The bisection step count `ITMAX = INT(...) + 2` is clamped to
    [0, 2200] (the reference takes `INT` of a NaN or of an infinity for a NaN or
    infinite entry). `Laebz` returns the queue length reached when it overflows
    (the reference leaves it unset). The Fortran `MAX`/`MIN` ignore a NaN
    argument, as `fmaxF`/`fminF` do, and `Larnv` with `IDIST = 3` uses float64
    functions in both precisions. The logarithm (`Larnv`, `Larre`, `Larrv`,
    `Stebz`) and the cosine (`Larnv`) are the ports in `internal/ref/elementary.go`.
    Asserted against `math/big`: the logarithm is below 1 ulp; the cosine is
    within 2^-52 absolute, and within 2 ulp where `|cos x| >= 1/4`, but about
    12 ulp off in relative terms next to its zeros (as `math.Cos`). `math.Log` and `math.Cos` give different bits on arm64
    and amd64, and the tolerances and `ITMAX` derived from them must not. `Stein` starts from the fixed seed
    (1,1,1,1) of the reference, so it is deterministic. `MaxItsStein` is a test
    hook for the `INFO > 0` path.

    *Further deviations from the reference.* `ITMAX` is computed in float64 for
    float32 too, so it can differ from `sstebz` by one step. `Stebz` clamps
    `m += max(im, 0)`, and the discard-kill loops of `stebzDiscard` guard `iw >= 0`
    (the reference indexes with an unset `IW` when nothing is left to kill).
    `Stein` has no `n == 1` shortcut: the one block has order 1, which sets the
    vector to 1 as the reference does after its own early return. `Stein` skips
    `Axpy` when the Gram-Schmidt multiplier is zero (DAXPY's quick return).
    `Larnv` with `IDIST = 3` in float32 can differ from `slarnv` by one ulp, since
    the float64 functions are used; `Stein` uses `IDIST = 2` only. `Stebz` accepts
    a NaN `vl`/`vu` and invalid ranges: `Xsyevr` (the driver PR) must reject them.

    *Tests that pin more than the bound.* The `Stebz` eigenvalue error is also
    pinned at 2 ulp·block norm for `abstol = 0` (worst 1.18, so a default
    tolerance ten times looser, which measured 5.12 at worst, fails), and the bound
    is per unreduced block, as stated. `TestSteinGap` glues two 3x3 blocks with an
    off-diagonal giving eigenvalue gaps between 1e-4 and 1e-3 of the norm: with the
    reorthogonalization threshold ten times smaller the orthogonality ratio is 3.15
    (float64) and 1.85 (float32). The shift by `pertol` of `Stein` is ported but
    no assertion distinguishes it (see the comment in `stein.go`).

15. **dqds for `Syevr` (S2b, part 2): `Lasq2`..`Lasq6` and `LasrtD`
    (`internal/ref/lasq.go`, `eigaux.go`).** Ports of `dlasq2`..`dlasq6` (the
    dqds eigenvalue algorithm on a qd array, LAPACK 3.12.0) and of `dlasrt`
    with `ID = 'D'`, generic over float32/float64. This follows #17's decision
    14 (the fallback of `Syevr`); nothing here is reachable from the public API
    yet. `Lasrt` is now `lasrt(false, ...)`, `LasrtD` is `lasrt(true, ...)`.

    *Constants.* The relative error of every eigenvalue,
    `|lambda_computed - lambda| <= K * n * ulp * lambda`, against a
    `math/big` oracle (Sturm count by bisection on the tridiagonal, 256 bits),
    with a K per precision (a zero eigenvalue is checked with the absolute bound
    `K * n * ulp * lambda_max`, not skipped); and, for the array that `INFO = 2`
    leaves, the normwise bound `max_i |mu_i - lambda_i| / (lambda_max * n * ulp)
    <= 8`.

    | routine | statement | constant | worst measured f64 / f32 | margin |
    |---|---|---|---|---|
    | `Lasq2` | each eigenvalue, relative | `lasqK64 = 16`, `lasqK32 = 32` | 4.37 / 7.28 | 3.7x / 4.4x |
    | `Lasq2`, `INFO = 2` | spectrum of the restored qd array, normwise | 8 | 0.52 / 1.04 | 15x / 7.7x |

    The worst ratios are over 39600 eigenvalues per precision (12 matrix
    families: random, graded, growing grades, clusters, split, tiny, flat, the
    Laplacian, Wilkinson, log-uniform, flipped, and three blocks of different
    scales; float32 graded over 15 decades; 60 repetitions). The committed
    test runs 2 repetitions (a 60 s run is too long for CI); its worst are
    1.07 / 5.76. A K common to both precisions (32) let a mutation of the
    deflation test of `Lasq3` (`tol2` for `tol`) pass in float64, whose errors are
    far below float32's; with 16 it is held, together with the pinned counts below.

    *Deviations from the reference, and why.* (1) IEEE arithmetic only: the
    non-IEEE branches of `dlasq5` (`:231`, `:341`) are dropped and `ILAENV(10)`
    is the constant 1. (2) `min`/`max` are the Go builtins and propagate NaN
    where gfortran's `MIN`/`MAX` may drop it. (3) Dead branches are removed:
    the zero trace of `dlasq2` (`e == 0` returns first and the data are
    non-negative), and the "possible underflow" arm of `dlasq3` (DMIN >= 0 >
    DMIN1), unreachable with NaN-propagating minima. (4) Three upstream faults of
    the `INFO = 2` restore (`dlasq2.f:509-530`), the first found by `FuzzLasq2`,
    all held by `TestLasq2RestoreSpectrum` (the spectrum of the restored array
    against the 256-bit oracle, over every kind, several `NBIG` caps and a stuck
    `Lasq3`; reverting any one fix fails it by a ratio of 8e4 or more):
    (a) the scan never moves `I1` off the block boundary because `Z(4*I1-5)` is
    negative there, so it loops forever when `I0 > 1`; here the scan runs while
    `Z(4*I1-5) > 0` (a boundary marker is `-sigma`, which is `-0` when sigma = 0,
    and `>= 0` ran across it and merged two blocks); (b) when the loop ended on
    `I0 > N0` the data were already final, and the restore added `SIGMA` to them
    a second time; here that exit skips the restore; (c) the loop toggles `PP`
    after every step (a flipped array, `PP = 2`, turns into 0 and then toggles),
    so the live data can be the second half of each block even when `NBIG` is
    even; the restore reads the half that is live and copies it back. (5) Package
    variables `Lasq2NbigPer`, `Lasq2Outer`, `lasq2BadSigma`, `lasqSafminScale` and
    `lasq3MaxTry` let tests reach the `INFO` exits (`INFO = 1` is unreachable from
    any input) and the SAFMIN guards; they are not API, and tests restore them
    with `t.Cleanup`. (5b) `Lasq3` retries `Lasq5` at most 20 times (upstream:
    without bound, it loops while `DMIN < 0` and the shift is retried); a stuck step sets `LasqState.Stuck` and `Lasq2` returns `INFO = 2`
    with the restored array. `NBIG` is computed in 64 bits and clamped, so that
    it cannot wrap where `int` is 32 bits.
    (6) `Lasq5` with `tau = 0` and `Lasq6` differ by rounding in the last two
    steps, as in the references; the test asserts agreement within 4 eps.

    *Tests.* Accuracy against the oracle on the families above, specials (NaN,
    Inf, negative entries reported at their position, zero and tiny data), the
    three failure exits, every case of `Lasq4`, `Lasq3`..`Lasq6` called
    directly, `LasrtD` against `sort`, and `FuzzLasq2` with a committed corpus.
    The coverage gate and `guardmut` apply; `mutsweep` on `lasq.go`:
    all 20 mutants of `lasq.go` are caught (none survives), 17 by an assertion
    and three (`Lasq3`, `n0 < i0`, the empty block; the `n0-i0-1 <= 0` returns
    of `Lasq5` and `Lasq6`) by a panic, which the plain output reads as a crash
    of the code after the guard, although `TestLasqSmallBlocks` recovers it and
    asserts. Also pinned: the sums of iterations and divisions of
    `TestLasq2Counts`, which hold the shift formulas, the `G` of case 6 and the
    `PP = 2` flip, to which the eigenvalues are insensitive. Ten of them (the "z > z" early
    returns of `Lasq4`, which only non-monotone data trips) are held by a pinned
    count of the calls of `TestLasq4Cases` that return before choosing a shift.

16. **The MRRR eigensolver (S3): `Ssyevr`/`Dsyevr`.** `internal/ref` gains the
    LAPACK 3.12.0 ports `Larra`, `Larrb`, `Larrd`, `Larre`, `Larrf`,
    `Larrj`, `Larrv`, `Stemr` and `Syevr` (generic over float32 and float64, every
    Fortran product wrapped in `T(...)` against FMA fusion), ported exactly first as
    the oracle; `lapack` and `netlib` export `Ssyevr`/`Dsyevr`
    `(jobz, rng, uplo, n, a, lda, vl, vu, il, iu, abstol, w, z, ldz, isuppz)
    (m, info, err)`, `rng` being `lapack.Range` (`AllEigenvalues`, `ValueRange`,
    `IndexRange`). Refusals: -8 (`vl >= vu`, NaN included, by `!(vu > vl)`), -9 and
    -10 (`il`, `iu`), and the length checks (5, 13, 14, 16) by `check.SyevrLens`.
    As in `dsyevr.f`, `Syevr` falls back to `Stebz` + `Stein` when `Stemr` fails
    (info other than 0).

    *A reference behaviour, not a defect.* `Stemr` returns info 22 (`Larrv` -2: `Larrf`
    finds no RRR for a child in a tight cluster) on the tight-cluster family of
    `TestStemr` (d alternating 1, 2; e = 1e-4 rand), n >= 42, and on the glued
    Wilkinson n = 100. The LAPACK 3.11 `dstemr` (the `liblapack` of the oracle
    environment, linked from a Fortran driver on the same matrices) returns info 22 on the
    float64 cluster n = 63 and glued n = 100 matrices too; the float32 cases were
    not run against `sstemr`. `TestStemr` counts those cases and checks every other
    one, so the fallback cannot hide a failure elsewhere.

    *Bounds (tested constants).* Residual `||AZ - Z L||_1 / (n ||A||_1 ulp)` and
    orthogonality `||Z^T Z - I||_1 / (n ulp)`, each K at least 4 times the worst
    measured. `TestSyevr` (random, graded, clustered, glued Wilkinson; RANGE A/V/I;
    JOBZ N/V; both `uplo`; n = 0, 1, 2 and up to 40; `lapack` and `netlib`): worst
    residual 3.9 (float64), 3.57 (float32), K = 20; orthogonality 45.2 (float64),
    28.9 (float32), K = 200 and 120; eigenvalue error `<= kVal n ulp ||A||_1` plus
    `abstol`, worst 2.64, K = 12. `TestStemr` alone, with no fallback: worst
    residual 1.98 (float64), 1.85 (float32), K = 10; orthogonality 22.6 and 16.9,
    K = 100.

    *Departure on finite input: the scaling* (`lapack` only; `netlib` keeps the
    reference's). `dsyevr.f` multiplies by `sigma` up to `rmin =
    sqrt(safmin/eps)` or down to `rmax`. That is not enough at the lower end:
    `dstebz.f:422` (`Larrd`, `Stebz`) splits where `(d_j d_{j-1}) ulp^2 + safmin >
    e_{j-1}^2`, so below `sqrt(safmin)/eps` (2^-459 in float64, 2^-40 in float32,
    above `rmin` in float64) off-diagonals that matter are dropped. Reference LAPACK 3.12.0,
    compiled with gfortran 16.2, returns the diagonal entry for the 2x2 matrix
    `s [1 1e-9; 1e-9 1]`, `il = iu = 2`, `s = 2^-600`, and 19 eigenvalues
    instead of 12 for a RANGE 'V' selection on a clustered n = 24 matrix at
    `s = 1e-300`, both with `info = 0`. When the largest entry is finite, nonzero
    and outside `[sqrt(safmin)/eps, rmax]`, `ref.Syevr` scales by `2^-ilogb(anrm)`
    (exact, so no rounding is added), with `abstol`, `vl` and `vu` following
    (`syevr_scale.go`). The second dependency on the scale is in `dstein.f`: the
    right-hand side is normalised to `blksiz*onenrm*max(eps, |u_nn|)` (`:371`)
    and the iterate must reach `sqrt(0.1/blksiz)` (`:407`), so on a block whose
    one-norm is below 1 the floor `eps`, which is absolute, can keep it from ever
    getting there (`info > 0`). `ssyevr` 3.12.0 returns `info = 2` on a clustered
    n = 24 matrix scaled by 2^-20 or 2^-5. Scaling the whole matrix would not
    reach a small block beside a large one, so `ref.Syevr` has `stein` scale each
    block of norm below 1 to `[1, 2)`; blocks of norm 1 or more are iterated on as
    in the reference. `netlib` keeps the reference's iteration, so there the
    threshold is necessary and not sufficient. The failure is not monotonic in
    the scale: the same float32 matrix beside an entry 1 returns `info = 0` at
    2^-60 and 2^-100. In float64 the failure is measured with `dsyevr` on
    repeated-eigenvalue matrices scaled by 2^-400 or 2^-20: the one of order
    100 (seed 404) fails, the one of order 50 (seed 13) does not, on every
    architecture. The outcome follows the input bits, so the test matrix
    generators keep their products unfused (`float64(x*y)`) and
    `TestFixtureBits` pins what they produce.
    `TestSyevrNetlibDomain` and `TestSyevrNetlibSteinLimit` measure the two
    limits; `TestSyevrOracle` and `TestSyevrOracleBand` check `netlib`'s subset
    selections only above the first, and in the band with eigenvalues only.

    *Departures on input the reference loops or crashes on* (a NaN or an
    infinity):
    (1) `Larrb` and `Larrj`: the two loops that widen `[left, right]` until it
    holds the wanted eigenvalue are unbounded in `dlarrb.f`/`dlarrj.f` and spin
    forever on a NaN; they stop after `widenMax` (4096) doublings of the step (a
    finite matrix needs at most about 2100, the exponent range of float64) and
    return -1. A `Larrb` -1 reaches `Stemr` as info 14 (`Larre` turns it into
    -4, `larre.go:341`, and `Stemr` adds 10, `stemr.go:184`), as info 21
    (`larrv.go:171` returns it as is, `stemr.go:192-195` adds 20, as
    `dlarrv.f:590` does) or as info 23 (`larrv.go:304` returns -3), not 23
    alone; `Stemr` turns `Larrj`'s into info 30, so `Syevr` falls back to
    Stebz + Stein, as for any `Stemr` failure. (2) `Dsyevr`/`Ssyevr`
    refuse a NaN `vl` or `vu` for RANGE 'V' (`dsyevr.f` accepts it, `VU.LE.VL`
    being false for a NaN). (3) `IMAX` of the rescale of the eigenvalues is
    `min(m, info-1)`, not `info-1`: after a failed Stebz `info` can exceed `m`
    and the reference indexes `w` out of range. (4) A negative `info` from
    Stein (the reference passes it through with an XERBLA message; it happens
    only on a non-finite matrix, Stebz returning its blocks out of order) is
    reported as the failure of all `m` eigenvectors, so a negative `info`
    stays the sign of an illegal argument. The `failAt` seams (`larrj:forced`
    among them) are test-only. The workspace is
    allocated per call (as decision 13), and `ormtr`'s block size is the one of
    decision 13 (`ref.SyevrOrmNB`; `netlib` mirrors it, `lapack` uses its own).
    The `Lasq2` test hooks are documented as not safe under `t.Parallel`, and
    `FuzzLasq2` now also scales the array by 10^-20 .. 10^20 to reach the
    scaling and safe-minimum paths. `FuzzSyevr` (committed corpus under
    `lapack/testdata/fuzz/FuzzSyevr`) covers the argument validation.
    *Performance: not measured yet*; tracked in
    [go-blas/blas#37](https://github.com/go-blas/blas/issues/37).

17. **Bidiagonal reduction: `Sgebrd`/`Dgebrd`** (step G5 of the gesdd work).
    `internal/ref` gains `Gebd2`, `Labrd` and `Gebrd`, ports of
    `dgebd2.f`, `dlabrd.f`, `dgebrd.f` and their single precision twins
    (3.12.0); `netlib` calls them with the reference kernels. NB = 32 and
    NX = 128, ILAENV's values for xGEBRD: panels are reduced by `Labrd` while
    `i < min(m,n) - max(NB, NX)`, the trailing matrix getting `A := A - V Y**T`
    and `A := A - X U**T`, and `Gebd2` finishes. `Gebrd` is exported (design D4).

    *Parameters.* `WORK` and `LWORK` do not exist (the workspace `x`, `y` is
    allocated): m 1, n 2, a 3, lda 4, d 5, e 6, tauq 7, taup 8.

    *Bounds (tested constants).* With Q and P the exact (256-bit) products of the
    stored reflectors and g = gamma_{8(m+n)+16}: `||A - Q B P**T||_F <= g ||A||_F`,
    `||Q**T Q - I||_F <= g`, `||P**T P - I||_F <= g`. `TestGebrdBound` (both
    shapes m >= n and m < n, `lda > m`, block sizes and crossovers small enough
    that small matrices go through the blocked path, and 160x140 / 140x160 with
    the default ones): worst residual/bound 0.114 (float64), 0.137 (float32).

    *Where the constant comes from.* It is not derived from the algorithm. The
    worst-case analysis of Householder reductions (Higham, *Accuracy and
    Stability of Numerical Algorithms*, ch. 19: r reflectors of length p give
    an error of order r gamma_{cp}) makes the constant for this reduction grow
    like min(m, n)(m + n), which the linear 8(m + n) + 16 does not dominate in
    large dimensions. It is the constant of the QR tests (`qrGamma`,
    `lapack/qr_test.go`), reused because rounding errors do not all add in the
    worst direction. It is therefore a stated, tested bound, tighter than the
    worst-case theorem, and not a proof: the largest observed ratio is 0.137 of
    it, on the shapes listed above.

    *Performance: an open defect
    ([#42](https://github.com/go-blas/blas/issues/42)).* Measured on 2026-12-27
    on one core of an AMD Ryzen 9 7950X, `lapack` takes 1.5 to 2.1 times
    (float64) and 3.6 to 5.3 times (float32) as long as SciPy 1.18.1 with
    OpenBLAS 0.3.31, on square matrices of order 64 to 1024
    (`BenchmarkGebrd`). The panels are level 2 work (`Gemv`), as in the
    reference; no profile has been taken yet.

## What was moved from go-ndarray

From `go-ndarray/ndarray` at `main` (v0.41.3, commit `8370f0f`):

* `internal/kernels/gemm.go` (the packed, cache-blocked, multicore driver),
  `gemm_<arch>.go`, `gemm32_*.go`, `gemmua_other.go`, `gemm_generic.go`;
  from `parallel.go` only `spinUntil`, from `hwcap.go` the AT_HWCAP parser, and
  the CPU-feature variables of `reduce_<arch>.go` (`cpu_<arch>.go` here). The
  mat-vec and dot code of `gemm.go`, the thread pool and the elementwise
  fan-out stay in ndarray, which has no GEMM left to share with them.
* The GEMM micro-kernels of the six architectures (amd64 AVX2/FMA 6x8, arm64
  NEON 4x8, ppc64le VSX 8x8, loong64 LASX 8x8, riscv64 RVV 6x16 and 8x16, s390x
  4x8) with their tests and benchmarks.
* The go-asmgen generators, `internal/kernels/asmgen/<arch>/gen.go`, which in
  ndarray write GEMM and non-GEMM kernels into one `sum_<arch>.s`. Here each
  emits only the GEMM kernels, to the same file names. `asmgen/splitdiff` proves
  that the output is exactly the GEMM part of ndarray's file: every TEXT block and
  DATA symbol is byte-identical and in the same order, and the headers are
  identical. The kernels left in ndarray's files (`dot*`, `blocks8*`, `*32*`
  elementwise, `sqrt32*`, `max*`/`min*`) are not GEMM.
* Their tests: per-architecture kernels, one worker (`TestGemmOneWorkerSameBits`),
  bits, `packRows8`, the fences that fault on a one-element overrun, and the
  `BLAS_REQUIRE_RVV`/`_LASX`/`_VXE` lane guards (`NDARRAY_REQUIRE_*` in ndarray).

Switching ndarray to this module is a later pull request.

## Ozaki scheme II reference (package `ozaki`)

`ozaki.Gemm` emulates `C := A*B` in float64 with exact small-integer GEMMs and
the Chinese Remainder Theorem (Ozaki, Uchino, Imamura, arXiv 2504.08009;
accumulator-bound chunking and the skewed-row caveat from Mazumder, Calotoiu,
Hoefler, arXiv 2609.37693 Sections III-C and VIII-E). It is the equality oracle
for the accelerator backends, not a fast path: it is a separate package, takes
no part in `Dgemm`, and the pure-Go `CPU` backend is slow by design.

- The integer GEMM is the `Backend` interface (`Lambda`, `InputBits`,
  `MatMul`). The scheme, not the backend, cuts K into chunks of at most
  `Lambda/rho^2` terms per modulus, so an FP32-accumulator backend
  (`Lambda = 2^24`) and an int32 one run the same code.
- The contract is the bound of the package documentation (derived from the
  truncation step, tested against `math/big`), not bit identity with `Dgemm`.
  It is relative to row and column norms and can be worse than native on skewed
  rows; the test suite shows an entry where it is.
- Inf and NaN are refused (`ErrNonFinite`); the working storage is computed
  exactly before allocation and refused above `MaxWorkBytes`. The CRT step is
  Garner's mixed-radix form in fixed-width (256-bit) arithmetic, with no
  allocation per entry; it is bit-identical to the arbitrary-precision
  `math/big` assembly, which stays as the oracle of the tests and as the
  fallback for entries whose result is subnormal or overflows. It yields the
  same unique integer as the paper's direct sum.
- A backend that can compute the residues of all moduli in one submission
  implements the optional `BatchBackend` (`Residues`); `CPUBatch` is its
  reference implementation. `Gemm` runs the plain `CPU` residues directly for
  `CPUBatch{}` (ozaki.go, `be = cb.CPU`), not through `Residues`; a test pins
  the two to the same bits.
- The Metal backend exists as the separate module
  [go-blas/ozakimetal](https://github.com/go-blas/ozakimetal/blob/v0.2.0/README.md)
  (v0.2.0). Its README reports it measured 46-64x slower than Accelerate at
  n = 4096, with the host phase dominant (go-blas/ozakimetal#4).
- The host phases (scaling, operand residues, the pure-Go integer GEMM,
  accumulation and the reconstruction) run over a bounded worker pool,
  `Options.Workers` (0 = `GOMAXPROCS`, 1 = serial), each output element or row
  computed from its own inputs by the same kernels as the serial path: the
  result is bit-identical for every worker count, asserted against the serial
  path and against hashes pinned at v0.8.0. The exported `MatMul` methods stay
  serial; `Workers: 1` starts no goroutine.
- Deferred: transposes and `alpha`/`beta`, the Neural Engine and SME backends,
  the accurate scaling variant ("OS II-accu") and measurements of this package
  against `Dgemm`.

## Testing the guards

Every argument guard is a line ending in `// guard`. `internal/cmd/guardmut`
disables each in turn and requires the tests to fail by an assertion: a
mutant that survives is an untested guard, and one that ends in a panic is a
guard the language found for us. `-only a,b` restricts the mutants to the files
whose path contains one of the strings, and `-pkgs` the packages the tests of each
mutant run on, `-run` the tests (CI runs them all). The routines never panic, and a test turns a
panic of the routine under test into a failed assertion (`noPanic`).
