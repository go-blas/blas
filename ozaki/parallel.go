package ozaki

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
)

// minParallelWork is the number of elementary operations below which a phase
// runs on the calling goroutine: starting workers costs more than it saves, and
// the small-size allocation behaviour stays that of the serial code.
//
// It is a variable so that the tests can force the parallel path on small data.
var minParallelWork int64 = 1 << 16

// resolveWorkers maps the Options.Workers knob to a worker count: 0 means
// GOMAXPROCS, 1 means serial, a negative value is rejected by Options.resolve.
func resolveWorkers(w int) int {
	if w == 0 {
		return runtime.GOMAXPROCS(0)
	}
	return w
}

// maxWorkers caps the pool whatever the caller asks for.
const maxWorkers = 1024

// parallelFor calls fn(lo, hi) for disjoint ranges covering [0, n), from at
// most workers goroutines (the caller's among them), each range handed out once
// by an atomic counter. Every call is independent of the others, so the result
// does not depend on the order or the number of ranges; every goroutine has
// returned when parallelFor does. work is the estimated operation count, below
// minParallelWork the whole range is one serial call. fn must not panic.
func parallelFor(workers, n int, work int64, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	workers = min(workers, n, maxWorkers)
	if workers <= 1 || work < minParallelWork {
		fn(0, n)
		return
	}
	chunk := max(1, (n+4*workers-1)/(4*workers))
	var next atomic.Int64
	run := func() {
		for {
			lo := int(next.Add(int64(chunk))) - chunk
			if lo >= n {
				return
			}
			fn(lo, min(lo+chunk, n))
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	for w := 1; w < workers; w++ {
		go func() {
			defer wg.Done()
			run()
		}()
	}
	run()
	wg.Wait()
}

// scaleRowsPar is scaleRows over disjoint row ranges: the same exponents and
// the same truncated matrix, bit for bit. Rows are scaled independently, each by
// its own scratch row; the error is ErrNonFinite as in the serial code.
func scaleRowsPar(workers, rows, k, h int, get func(i, h int) float64) ([]int, []float64, error) {
	if workers <= 1 || int64(rows)*int64(k) < minParallelWork {
		return scaleRows(rows, k, h, get)
	}
	exp := make([]int, rows)
	out := make([]float64, rows*k)
	var bad atomic.Bool
	parallelFor(workers, rows, int64(rows)*int64(k), func(lo, hi int) {
		tmp := make([]float64, k)
		for i := lo; i < hi; i++ {
			if bad.Load() {
				return
			}
			for q := range tmp {
				tmp[q] = get(i, q)
			}
			mu, err := scaleExp(tmp, h)
			if err != nil {
				bad.Store(true)
				return
			}
			exp[i] = mu
			for q, x := range tmp {
				out[i*k+q] = math.Trunc(math.Ldexp(x, mu))
			}
		}
	})
	if bad.Load() {
		return nil, nil, ErrNonFinite
	}
	return exp, out, nil
}

// reduceIntoPar is reduceInto over disjoint index ranges.
func reduceIntoPar(workers int, dst []int16, src []float64, mod int64, p2 []int64) {
	parallelFor(workers, len(src), int64(len(src))*4, func(lo, hi int) {
		reduceInto(dst[lo:hi], src[lo:hi], mod, p2)
	})
}

// addIntoPar is addInto over disjoint index ranges.
func addIntoPar(workers int, acc []int64, src []int32) {
	parallelFor(workers, len(acc), int64(len(acc)), func(lo, hi int) {
		addInto(acc[lo:hi], src[lo:hi])
	})
}

// modInto sets res[i] to acc[i] reduced to [0, mod), over disjoint ranges.
func modInto(workers int, res []uint16, acc []int64, mod int64) {
	parallelFor(workers, len(acc), int64(len(acc))*4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r := acc[i] % mod
			if r < 0 {
				r += mod
			}
			res[i] = uint16(r)
		}
	})
}

// reconstructPar is reconstruct over disjoint ranges of rows i: every entry is
// computed from its own residues only, with a per-range copy of the Garner
// scratch, so C is bit-identical to reconstruct's.
func reconstructPar(workers int, pl *plan, res []uint16, mu, nu []int, m, n int, c []float64, ldc int) {
	if workers <= 1 || int64(m)*int64(n) < minParallelWork {
		reconstruct(pl, res, mu, nu, m, n, c, ldc)
		return
	}
	proto := newFixedPlan(pl)
	s := len(pl.ms)
	mn := m * n
	parallelFor(workers, m, int64(m)*int64(n)*int64(s), func(lo, hi int) {
		fp := *proto
		fp.digits = make([]uint64, s)
		r := make([]uint16, s)
		var scratch bigScratch
		for i := lo; i < hi; i++ {
			for j := 0; j < n; j++ {
				idx := i*n + j
				for t := range r {
					r[t] = res[t*mn+idx]
				}
				mag, neg := fp.crt(r)
				x, ok := mag.float64(-mu[i] - nu[j])
				if !ok {
					x = reconstructBig(pl, r, -mu[i]-nu[j], &scratch)
				} else if neg {
					x = -x
				}
				c[i+j*ldc] = x
			}
		}
	})
}

// matMulPar is the row-parallel integer GEMM of the pure-Go backends: rows of
// the result are independent, each is computed by the serial kernel unchanged.
func matMulPar[T int32 | float32](workers, m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) {
	parallelFor(workers, m, int64(m)*int64(n)*int64(k), func(lo, hi int) {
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
	})
}

// matMulWith runs be.MatMul, split over workers goroutines when be is exactly
// one of the pure-Go backends of this package. A type embedding one of them and
// overriding MatMul is not: it must see its own MatMul called.
func matMulWith(workers int, be Backend, m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	switch be.(type) {
	case CPU, CPU16, CPUBatch:
		matMulPar[int32](workers, m, n, k, a, lda, bt, ldb, c, ldc)
		return nil
	case CPUFP32:
		matMulPar[float32](workers, m, n, k, a, lda, bt, ldb, c, ldc)
		return nil
	}
	return be.MatMul(m, n, k, a, lda, bt, ldb, c, ldc)
}
