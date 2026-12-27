# blas

Pure-Go BLAS with the Fortran reference signatures, column-major: real
(`float32`/`float64`) level 1, gemv and level 3 (gemm, trsm, trmm, syrk, syr2k,
symm), with a SIMD GEMM on six
architectures, and the first LAPACK routines (LU and Cholesky with their
solves since v0.4.0; QR since v0.5.0; the symmetric eigensolvers `Syev` since
v0.6.0, `Syevd` since v0.7.0 and `Syevr` since v0.10.0, which since v0.11.0
also scales very small and very large matrices; the bidiagonal reduction `Gebrd`
since v0.11.0), error bounds stated per routine, and a netlib-exact option.
Complex (c/z) BLAS and the rest of LAPACK are next.

```go
import "github.com/go-blas/blas"

// C := alpha*op(A)*op(B) + beta*C, column-major, as DGEMM. a is m x k, b is
// k x n, c is m x n, with leading dimensions lda, ldb, ldc.
err := blas.Dgemm(blas.NoTrans, blas.NoTrans, m, n, k, 1, a, lda, b, ldb, 0, c, ldc)
```

## Status

Real routines only (the LAPACK rows since v0.4.0, v0.5.0, v0.6.0, v0.7.0, v0.10.0 and v0.11.0):

| Level | Routines (`S` and `D`) |
|---|---|
| LAPACK (package `lapack`, v0.4.0) | `Sgetrf`/`Dgetrf`, `Sgetrs`/`Dgetrs`, `Spotrf`/`Dpotrf`, `Spotrs`/`Dpotrs`: LU with partial pivoting and Cholesky, and their solves, recursive and blocked over the packed GEMM, TRSM and SYRK; a factorization returns `(info, err)`, a positive `info` being a result (see [docs/design.md](docs/design.md) decision 10) |
| LAPACK, QR (package `lapack`, v0.5.0) | `Sgeqrf`/`Dgeqrf`, `Sormqr`/`Dormqr`, `Sorgqr`/`Dorgqr`: Householder QR, multiplication by Q or Q**T, and generation of Q, the reference's blocked algorithms over the packed GEMM and TRMM; the bound's constant is tested, not proved (see [docs/design.md](docs/design.md) decision 11) |
| LAPACK, symmetric eigenproblem (package `lapack`, v0.6.0) | `Ssyev`/`Dsyev`: tridiagonal reduction (`sytrd`), `orgtr`, implicit QL/QR (`steqr`) and root-free QL (`sterf`), with `Ssymv`/`Dsymv`, `Ssyr2`/`Dsyr2`, `Srot`/`Drot`, `Sswap`/`Dswap`, `Scopy`/`Dcopy`; bounds are tested constants (see [docs/design.md](docs/design.md) decision 12) |
| LAPACK, divide and conquer eigenproblem (package `lapack`, v0.7.0) | `Ssyevd`/`Dsyevd` (`stedc` and the `laed*` family on the tridiagonal matrix, then `ormtr`), `Sormtr`/`Dormtr`; bounds are tested constants; the measurement against NumPy is tracked in [#37](https://github.com/go-blas/blas/issues/37) and will run through `offload` (see [docs/design.md](docs/design.md) decision 13) |
| LAPACK, MRRR eigenproblem (package `lapack`, v0.10.0) | `Ssyevr`/`Dsyevr` (all, a value interval or an index range of the eigenpairs: `sytrd`, then `stemr`, the multiple relatively robust representations algorithm, with the reference's fallback to `stebz` + `stein` whenever `stemr` reports a failure, info 30 from the bounded `larrj` included); bounds are tested constants; the measurement against NumPy is tracked in [#37](https://github.com/go-blas/blas/issues/37) and will run through `offload` (see [docs/design.md](docs/design.md) decision 16) |
| LAPACK, bidiagonal reduction (package `lapack`, v0.11.0) | `Sgebrd`/`Dgebrd`: A = Q B P**T with B bidiagonal, the reference's blocked algorithm (`gebd2`, `labrd`, two GEMM updates); the bound's constant is tested, not proved (see [docs/design.md](docs/design.md) decision 17) |
| 3 | `Strsm`/`Dtrsm`, `Strmm`/`Dtrmm`, `Ssyrk`/`Dsyrk`, `Ssyr2k`/`Dsyr2k`, `Ssymm`/`Dsymm`, blocked on the packed GEMM (a residual bound for trsm, see [docs/design.md](docs/design.md) decision 9) |
| 3 | `Sgemm`, `Dgemm`; `SgemmStrided`, `DgemmStrided` (row and column stride per operand, as BLIS's `bli_?gemm`, no copy of a sliced or transposed view); `HasSgemmKernel` |
| 2 | `Sgemv`, `Dgemv` |
| 1 | `Sdot`/`Ddot`, `Saxpy`/`Daxpy`, `Sscal`/`Dscal`, `Snrm2`/`Dnrm2`, `Sasum`/`Dasum`, `Isamax`/`Idamax` |

The signatures are the reference's, parameter for parameter, so that a Fortran
ABI shim (julia's libblastrampoline, for one) can call them exactly:
column-major storage, leading dimensions, increments (negative ones included),
`beta = 0` never reads C, `alpha = 0` never reads A or B, the reference's quick
returns. `Idamax` and `Isamax` return the 1-based Fortran index.

## No routine panics

Each routine returns an `error`: nil, or a `*blas.ArgError{Routine, Param}`
carrying xerbla's parameter number (`Info()` is LAPACK's `-Param`). Beyond the
reference's own tests, every slice is checked against the length the call needs,
`lda*(cols-1)+rows` for a matrix and `1+(n-1)*|inc|` for a vector, with
overflow-safe arithmetic that also holds on 32-bit targets; a slice that is too
short is reported against its own parameter number.

## The contract is an error bound, not bit identity

Each routine states an elementwise error bound, asserted in the tests against a
`math/big` oracle of 256 bits (for `Dgemm`, with `u` the unit roundoff and
`gamma_k = ku/(1-ku)`:
`|C^ - C| <= gamma_{k+2} (|alpha||op(A)||op(B)| + |beta||C|)`; the others are in
the package comment). Inside the bound, FMA, packing, blocking and reordered
sums are all used. Bit identity with netlib is not promised.

`Dgemm` and `Sgemm` run on a packed, cache-blocked, multicore SIMD kernel
(AVX2/FMA on amd64, NEON on arm64, VSX on ppc64le, LASX on loong64, RVV on
riscv64, the vector facility on s390x), moved here from
[go-ndarray/ndarray](https://github.com/go-ndarray/ndarray). The column-major
product is the row-major product `C^T = op(B)^T op(A)^T`, so the one strided
kernel serves both layouts and no operand is copied beyond the kernel's own
packing.

## `netlib`, the exact option

`github.com/go-blas/blas/netlib` has the same routines as plain-Go ports of
reference BLAS 3.12 (`dgemm.f`, `sgemm.f`, `dgemv.f`, `sgemv.f`, `ddot.f`,
`daxpy.f`, `dscal.f`, `dnrm2.f90`, `dasum.f`, `idamax.f`, `dtrsm.f`, `dtrmm.f`,
`dsyrk.f`, `dsyr2k.f`, `dsymm.f` and their single
precision twins), in the reference's loop order and without fused multiply-add,
so the results are the same on every architecture. Where the LAPACK routines
need a logarithm or a cosine they use a Go port whose products are unfused too,
because Go's `math.Log` and `math.Cos` do not round alike on every architecture.
After v0.11.1 this also changes `lapack.Ssyevr` and `Dsyevr`, which use the
logarithm port through `Syevr`: a result next to a tolerance boundary can differ from v0.11.1's. The
logarithm is below 1 ulp; the cosine is within 2^-52 absolute, and within 2 ulp
where `|cos x| >= 1/4`.
"Exact option" means this: the
arithmetic of the reference source, operation by operation. It does not mean an
exact (error-free) result, nor bit equality with a reference binary that its
Fortran compiler was free to contract or reorder. The ports are the equality
oracle of the tests and a public option for callers who need that rounding. They
are not fast. Being exact ports, they also keep the reference's
domain limits (see `Syevr` below).

## LAPACK: LU and Cholesky (since v0.4.0)

```go
import "github.com/go-blas/blas/lapack"

// A = P*L*U, in place; ipiv is 1-based as in LAPACK. info > 0 means U(info,info)
// is exactly zero: a result, not an error. err is non-nil only when info < 0.
info, err := lapack.Dgetrf(n, n, a, lda, ipiv)
err = lapack.Dgetrs(blas.NoTrans, n, nrhs, a, lda, ipiv, b, ldb)

// A = L*L**T; info > 0 means the leading minor of order info is not positive definite.
info, err = lapack.Dpotrf(blas.Lower, n, a, lda)
err = lapack.Dpotrs(blas.Lower, n, nrhs, a, lda, b, ldb)
```

The reference LAPACK 3.12 signatures and `xerbla` numbering, column-major, the
same conventions as the BLAS above. Each routine states a backward-error bound
(`|P A - L U| <= gamma_{3r+2} |L||U|` for getrf, and so on, in the package
comment of `lapack`), asserted against the 256-bit oracle. `netlib` has ports of
`dgetrf.f`, `dgetrf2.f`, `dgetrs.f`, `dlaswp.f`, `dpotrf.f`, `dpotrf2.f`,
`dpotrs.f` and their single precision twins as the exact option.

### QR (since v0.5.0)

```go
// A = Q*R: R in the upper triangle of a, the reflectors below it, tau their scalars.
err := lapack.Dgeqrf(m, n, a, lda, tau)
// C := Q**T * C, with Q taken from the reflectors in a (k of them).
err = lapack.Dormqr(blas.Left, blas.Trans, m, nrhs, k, a, lda, tau, c, ldc)
// Overwrite the first n columns of a with the m x n matrix Q.
err = lapack.Dorgqr(m, n, k, a, lda, tau)
```

The workspace arguments of the reference (`WORK`, `LWORK`) do not exist: the
workspace is allocated. The bound is per column against the exact product of the
stored reflectors, `gamma_{8(m+n)+16}`, a tested constant (LAWN 22 shows the
blocked form keeps the Householder analysis, with changed constants); `netlib`
has `dgeqrf.f`, `dgeqr2.f`, `dlarfg.f`, `dlarf.f`, `dlarft.f`, `dlarfb.f`,
`dorgqr.f`, `dorg2r.f`, `dormqr.f`, `dorm2r.f` ports.

### Bidiagonal reduction (since v0.11.0)

```go
// A = Q*B*P**T: B's diagonal in d and off-diagonal in e (upper bidiagonal for
// m >= n, lower for m < n), the reflectors of Q and P in a, tauq and taup.
err := lapack.Dgebrd(m, n, a, lda, d, e, tauq, taup)
```

`d`, `tauq` and `taup` have length `min(m, n)`, `e` one less; the workspace is
allocated. The bounds are `||A - Q B P**T||_F <= gamma_{8(m+n)+16} ||A||_F` and
the same constant for the orthogonality of Q and P, tested against the 256-bit
product of the stored reflectors (worst measured: 0.114 of the bound in
float64, 0.137 in float32). `netlib` has the exact option.

### Symmetric eigensolvers: `Syev` (v0.6.0), `Syevd` (v0.7.0), `Syevr` (v0.10.0)

```go
// Eigenvalues of the symmetric matrix in the uplo triangle of a, ascending in w;
// with lapack.EigenvaluesAndVectors a holds the orthonormal eigenvectors on return.
info, err := lapack.Dsyev(lapack.EigenvaluesAndVectors, blas.Upper, n, a, lda, w)
```

`Ssyev`/`Dsyev` (reference LAPACK 3.12's `xsyev`: `xsytrd`, `xorgtr`, `xsteqr`,
`xsterf`) and the routines they need are ported exactly: `Ssymv`/`Dsymv`,
`Ssyr2`/`Dsyr2`, `Srot`/`Drot`, `Sswap`/`Dswap`, `Scopy`/`Dcopy` in the root
package; `lamch`, `lartg`, `lae2`, `laev2`, `lasr`, `lasrt`, `lascl`, `laset`,
`lanst`, `lansy`, `sytd2`, `latrd`, `sytrd`, `steqr`, `sterf`, `org2l`, `orgql`,
`orgtr` in `lapack`. A positive `info` (an eigenvalue iteration that did not
converge) is a result, as for the factorizations. The bounds (reduction,
orthogonality, residual, eigenvalues) are tested constants, not proofs; they are
listed with their measured worst cases in [docs/design.md](docs/design.md)
decision 12. `netlib` has the eigenvalue routines' ports (not the BLAS ones).

`Ssyevd`/`Dsyevd` (`xsyevd`, same arguments and results as `Ssyev`/`Dsyev`) solve
the tridiagonal problem by divide and conquer (`xstedc`, `xlaed0` to `xlaed4`,
`xlaed5`, `xlaed6`, `xlamrg`) and apply the reflectors with
`Sormtr`/`Dormtr` (`xormtr`, which is also public). Their bounds and deviations
are in [docs/design.md](docs/design.md) decision 13. The measurement against
NumPy is tracked in [#37](https://github.com/go-blas/blas/issues/37) and will
run through `offload`.

`Ssyevr`/`Dsyevr` (`xsyevr`) compute all or a selected part (`lapack.AllEigenvalues`,
`ValueRange`, `IndexRange`) of the eigenpairs by MRRR (`xstemr`, `xlarre`, `xlarrv`,
`xlarrf`, ...), returning `(m, info, err)` and the support of each vector in
`isuppz`. Where MRRR reports failure on a tight cluster (the reference does too),
the driver falls back to bisection and inverse iteration, as the reference does.
Bounds, measured ratios and departures: [docs/design.md](docs/design.md) decision 16.

Two departures change results on valid input. When the largest entry of the
matrix is below `sqrt(safmin)/eps` (about `6.7e-139` for `Dsyevr`, `9.1e-13` for
`Ssyevr`) or above `xsyevr`'s `rmax`, `lapack` scales by an exact power of two to
bring it near 1, then scales the eigenvalues back. And inverse iteration runs on
each tridiagonal block of norm below 1 multiplied by a power of two that brings
that norm to `[1, 2)`, because its stopping test has an absolute floor
(`dstein.f:371`).

**`netlib` keeps the reference's behaviour on both points.** For a selection
(`ValueRange`, or an `IndexRange` shorter than `n`) it needs the largest entry
to be at or above that threshold: below it, it can return a wrong number of
eigenvalues or wrong values with `info = 0`, because bisection splits the matrix
on off-diagonals whose squares underflow (`dstebz.f:422`). That condition is
necessary, not sufficient: with eigenvectors, inverse iteration can fail to
converge (`info > 0`) on a block whose norm is below 1, however far above the
threshold, for instance `Ssyevr` on a clustered matrix of order 24 scaled by
`2^-20`, or `Dsyevr` on a matrix with repeated eigenvalues scaled by `2^-20`
(one of order 100 fails; one of order 50 does not). The outcome is a property of
the input bits, the same on every architecture. Failure is not monotonic in the
scale: a smaller matrix may well return `info = 0`. Reference LAPACK 3.12.0 has
the same stopping test.

## Ozaki scheme II: DGEMM emulation on integer GEMMs (`ozaki`)

```go
// C := A*B (column-major) through 16 exact integer GEMMs and the Chinese
// Remainder Theorem; the moduli count is the precision/speed knob.
err := ozaki.Gemm(m, n, k, a, lda, b, ldb, c, ldc, &ozaki.Options{Moduli: 16})
```

`ozaki` is the **reference port** of the Ozaki scheme II (Ozaki, Uchino, Imamura,
arXiv 2504.08009): one power-of-two scale per row of A and column of B,
truncation, residues modulo pairwise-coprime moduli, one exact small-integer GEMM
per modulus, CRT reconstruction. It is the equality oracle for the integer-GEMM
backends to come (GPU simdgroup matrices, neural engine, SME), so the integer
GEMM is a `Backend` interface carrying its accumulator bound (`Lambda`: 2^31-1
for int32, 2^24 for a float32 accumulator); the scheme cuts K into chunks
whenever K times the squared residue radius would exceed it. `ozaki.CPU{}` (pure
Go, int32) is the first backend; `CPU16` (16-bit residues) and `CPUFP32` (a
float32-accumulator model) test the other paths. A backend that can do the
residues of all moduli in one submission (a GPU, from the scaled matrices
uploaded once) implements the optional `BatchBackend` (`Residues`); `CPUBatch`
is its reference implementation (`Gemm` runs the plain `CPU` residues directly
for `CPUBatch{}`; a tested equality, not a path through `Residues`). The CRT
reconstruction is fixed-width (no allocation per entry) and bit-identical to the
arbitrary-precision one. Inf and NaN are refused
(`ErrNonFinite`); sizes are bounded before any allocation.

The **host phases run on all cores**: scaling, the residues of the operands, the
pure-Go integer GEMM, the accumulation and the CRT reconstruction are split into
disjoint row or index ranges over a bounded worker pool (`Options.Workers`: 0 =
`GOMAXPROCS`, 1 = serial, no goroutine started). Every output element is computed
from its own inputs by the same kernels as the serial path (one implementation,
called over a range), so the result is bit-identical for every worker count;
tests assert it against the serial path and against hashes pinned at v0.8.0. The
exported `MatMul` methods stay serial on the caller's goroutine.

The contract is an **error bound**, derived in the package documentation and
asserted in the tests against a `math/big` oracle, not equality with `Dgemm`.
It comes from the truncation step and is relative to the row and column norms:
**on rows with skewed magnitudes the emulation can be less accurate than
native** (Mazumder et al., arXiv 2609.37693, Section VIII-E). It is a reference,
not a fast routine: no timing is claimed.

## Next

Complex BLAS (`Cgemm`, `Zgemm`, `Zgemv`, `Zdotc`/`Zdotu`, ... on `complex64` and
`complex128` slices), then the rest of LAPACK (`zgetrf`, `zheevd`, `zgesdd`, ...),
under the same naming and error conventions; see [docs/design.md](docs/design.md).

## Flags

Transpose flags are case-insensitive, as in netlib (`blas.Transpose(n)` is
`NoTrans`).

## Testing

* Per-architecture kernel tests (one worker, bit equality, packing, fences that
  fault on a one-element overrun), run natively on amd64 and arm64 and under
  qemu on riscv64, loong64, ppc64le, s390x and 32-bit arm.
* API tests over every transpose combination, odd leading dimensions, zero
  dimensions, the scalar rules, every argument error, and the bound of every
  routine against the oracle.
* A fuzz target per routine (`go test -fuzz`): no panic, and either an error or
  a result within the bound, with a committed corpus in `testdata/fuzz`.
* 100% block coverage, and `internal/cmd/guardmut`, which disables each
  argument guard in turn and requires the tests to fail by an assertion.
* The macOS `-race` shards (the arm64 host) do not run on pull requests: they
  run on every push to main, nightly at 03:17 UTC, and on `workflow_dispatch`.
* Which suite runs where: the `-race` lanes (ubuntu, windows, arm64, macOS)
  run `go test -race -short`, the sweeps sized for the race detector, and hold
  the 100% block gate. The `arch-native` (amd64, arm64) and `arch-386` lanes
  run the whole suite (`go test ./...`, no `-short`, no `-race`: the full
  Laed4 grids, every Laed4Rough round, the large eigen sizes) on every event,
  pull requests included. Syevd also runs once under `-race -short` at
  n = 129, where its GEMM calls (Laed3 and the blocked Ormtr) reach the
  parallel path.

## Regenerating the assembly

The kernels' assembly is generated by [go-asmgen](https://github.com/go-asmgen/asmgen)
(`internal/kernels/asmgen/<arch>/gen.go`, a module of its own):

```sh
go generate ./internal/kernels         # every architecture, whatever the host
cd internal/kernels/asmgen && go run ./regen   # the same, without a shell
```

## License

BSD-3-Clause, see [LICENSE](LICENSE).
