package ozaki

import (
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

// goStarted counts the goroutines parallelForW has started (the package's only
// go statement) and goWidest the most it started in one call: the tests read
// them to prove that Workers 1 starts none, that Workers 4 does start some and
// that a lowered worker count holds, counts a goroutine sampler can only
// estimate (it saw none on a loaded arm64 runner while four workers ran).
var goStarted, goWidest atomic.Int64

// resolveWorkers maps the Options.Workers knob to a worker count: 0 means
// GOMAXPROCS, 1 means serial, a negative value is rejected by Options.resolve.
func resolveWorkers(w int) int {
	if w == 0 {
		return runtime.GOMAXPROCS(0)
	}
	return w
}

// maxWorkers caps the pool whatever the caller asks for: Options.Workers above
// it is served with this many goroutines.
const maxWorkers = 1024

// workerScratchBytes is the scratch one extra worker goroutine owns: the
// scaling row (8k), the Garner digits and residues (10s) and the big-number
// temporaries of the rare entries (a generous 4096). Gemm charges it to
// MaxWorkBytes and lowers the worker count to fit.
func workerScratchBytes(k, s int) int64 { return 8*int64(k) + 10*int64(s) + 4096 }

// parallelFor is parallelForW for a fn that needs no per-worker scratch.
func parallelFor(workers, n int, work int64, fn func(lo, hi int)) {
	parallelForW(workers, n, work, func() func(lo, hi int) { return fn })
}

// parallelForW calls fn(lo, hi) for disjoint ranges covering [0, n), from at
// most workers goroutines (the caller's among them), each range handed out once
// by an atomic counter. mk is called once per goroutine and returns its range
// function, which may own scratch storage: scratch is per worker, not per range.
// Every call is independent of the others, so the result does not depend on the
// order or the number of ranges; every goroutine has returned when parallelForW
// does. work is the estimated operation count, below minParallelWork the whole
// range is one serial call. fn must not panic.
func parallelForW(workers, n int, work int64, mk func() func(lo, hi int)) {
	if n <= 0 {
		return
	}
	workers = min(workers, n, maxWorkers)
	if workers <= 1 || work < minParallelWork {
		mk()(0, n)
		return
	}
	// chunk = ceil(n / 4*workers), computed without overflowing int on 32 bits.
	q, r := n/(4*workers), n%(4*workers)
	if r != 0 {
		q++
	}
	chunk := int64(max(1, q))
	var next atomic.Int64
	run := func() {
		fn := mk()
		for {
			// compared as int64: the counter may pass MaxInt32 on 386.
			lo64 := next.Add(chunk) - chunk
			if lo64 >= int64(n) {
				return
			}
			lo := int(lo64)
			fn(lo, int(min(lo64+chunk, int64(n))))
		}
	}
	var wg sync.WaitGroup
	wg.Add(workers - 1)
	goStarted.Add(int64(workers - 1))
	for {
		w := goWidest.Load()
		if int64(workers-1) <= w || goWidest.CompareAndSwap(w, int64(workers-1)) {
			break
		}
	}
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
	parallelForW(workers, rows, int64(rows)*int64(k), func() func(lo, hi int) {
		tmp := make([]float64, k)
		return func(lo, hi int) {
			for i := lo; i < hi; i++ {
				if bad.Load() {
					return
				}
				mu, err := scaleRow(tmp, out[i*k:(i+1)*k], i, h, get)
				if err != nil {
					bad.Store(true)
					return
				}
				exp[i] = mu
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
	parallelForW(workers, m, int64(m)*int64(n)*int64(s), func() func(lo, hi int) {
		fp := *proto
		fp.digits = make([]uint64, s)
		r := make([]uint16, s)
		var scratch bigScratch
		return func(lo, hi int) {
			reconstructRows(pl, &fp, r, &scratch, lo, hi, res, mu, nu, n, mn, c, ldc)
		}
	})
}

// matMulPar is matMulRows over disjoint row ranges: rows of the result are
// independent, each is computed by the serial kernel unchanged.
func matMulPar[T int32 | float32](workers, m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) {
	parallelFor(workers, m, int64(m)*int64(n)*int64(k), func(lo, hi int) {
		matMulRows[T](lo, hi, n, k, a, lda, bt, ldb, c, ldc)
	})
}

// matMulWith runs be.MatMul. With more than one worker and be exactly one of
// the value types CPU, CPU16 or CPUFP32, the rows are split over the workers;
// anything else (a pointer, a type embedding one of them, a device) has its
// own MatMul called on this goroutine, which is serial for the pure-Go ones.
// Workers == 1 is therefore always serial.
func matMulWith(workers int, be Backend, m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if workers > 1 {
		switch be.(type) {
		case CPU, CPU16:
			matMulPar[int32](workers, m, n, k, a, lda, bt, ldb, c, ldc)
			return nil
		case CPUFP32:
			matMulPar[float32](workers, m, n, k, a, lda, bt, ldb, c, ldc)
			return nil
		}
	}
	return be.MatMul(m, n, k, a, lda, bt, ldb, c, ldc)
}
