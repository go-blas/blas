package ozaki

import (
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"math"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// forceParallel makes every phase take the parallel path whatever the size.
func forceParallel(t *testing.T) {
	t.Helper()
	old := minParallelWork
	minParallelWork = 0
	t.Cleanup(func() { minParallelWork = old })
}

func firstDiff(a, b []float64) int {
	for i := range a {
		if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
			return i
		}
	}
	return -1
}

// skewed gives every row (and column, through j) its own magnitude, with zero
// rows, so that the scaling exponents differ widely.
func skewed(r interface{ Float64() float64 }) func(i, j int) float64 {
	return func(i, j int) float64 {
		if i%7 == 3 {
			return 0
		}
		return math.Ldexp(2*r.Float64()-1, (i*37+j*11)%90-45)
	}
}

// TestParallelEqualsSerial: every worker count returns the bits of the serial
// path, for every backend, several moduli counts, random and skewed data and
// sizes that are not multiples of any chunk.
func TestParallelEqualsSerial(t *testing.T) {
	forceParallel(t)
	backends := []Backend{CPU{}, CPU16{}, CPUFP32{}, CPUBatch{}}
	shapes := [][3]int{{1, 1, 1}, {7, 5, 13}, {33, 17, 70}, {3, 41, 2}, {50, 1, 9}, {9, 11, 700}}
	r := newRand(11)
	for _, be := range backends {
		for _, s := range []int{2, 5, MaxModuli(be.InputBits())} {
			for _, sh := range shapes {
				m, n, k := sh[0], sh[1], sh[2]
				for fi, f := range []func(i, j int) float64{gen(r, 2), skewed(r)} {
					a := colMajor(m, k, m+1, f)
					b := colMajor(k, n, k+2, f)
					name := fmt.Sprintf("%s/s=%d/%dx%dx%d/data%d", be.Name(), s, m, n, k, fi)
					ref := make([]float64, m*n)
					if err := Gemm(m, n, k, a, m+1, b, k+2, ref, m, &Options{Backend: be, Moduli: s, Workers: 1}); err != nil {
						t.Fatalf("%s: serial: %v", name, err)
					}
					for _, w := range []int{0, 3, 64} {
						c := make([]float64, m*n)
						if err := Gemm(m, n, k, a, m+1, b, k+2, c, m, &Options{Backend: be, Moduli: s, Workers: w}); err != nil {
							t.Fatalf("%s: workers=%d: %v", name, w, err)
						}
						if i := firstDiff(ref, c); i >= 0 {
							t.Fatalf("%s: workers=%d differs from serial at %d: %v vs %v", name, w, i, c[i], ref[i])
						}
					}
				}
			}
		}
	}
}

// TestParallelGOMAXPROCS1: the default worker count under GOMAXPROCS=1 (serial)
// and under many processors agree, including through CPUBatch.
func TestParallelGOMAXPROCS1(t *testing.T) {
	forceParallel(t)
	r := newRand(12)
	const m, n, k = 21, 17, 45
	a := colMajor(m, k, m, skewed(r))
	b := colMajor(k, n, k, gen(r, 0))
	for _, be := range []Backend{CPU{}, CPUBatch{}} {
		run := func(procs int) []float64 {
			defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(procs))
			c := make([]float64, m*n)
			if err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Backend: be}); err != nil {
				t.Fatal(err)
			}
			return c
		}
		one, many := run(1), run(8)
		if i := firstDiff(one, many); i >= 0 {
			t.Fatalf("%s: GOMAXPROCS 1 and 8 differ at %d", be.Name(), i)
		}
	}
}

func TestPhasesParallelEqualSerial(t *testing.T) {
	forceParallel(t)
	r := newRand(13)
	pl := newPlan(8, DefaultModuli)
	// scaling
	const rows, k = 37, 29
	a := colMajor(rows, k, rows, skewed(r))
	get := func(i, h int) float64 { return a[i+h*rows] }
	mu0, out0, err := scaleRows(rows, k, pl.h, get)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []int{2, 5, 16} {
		mu, out, err := scaleRowsPar(w, rows, k, pl.h, get)
		if err != nil {
			t.Fatal(err)
		}
		if i := firstDiff(out0, out); i >= 0 {
			t.Fatalf("scaling workers=%d differs at %d", w, i)
		}
		for i := range mu0 {
			if mu[i] != mu0[i] {
				t.Fatalf("scaling workers=%d: exponent %d differs", w, i)
			}
		}
	}
	// reconstruction, with exponents that send some entries to reconstructBig
	// (subnormal and overflowing results).
	const m, n = 23, 31
	s := len(pl.ms)
	res := make([]uint16, s*m*n)
	for t, mod := range pl.ms {
		for i := 0; i < m*n; i++ {
			res[t*m*n+i] = uint16(r.Uint64N(uint64(mod)))
		}
	}
	mu, nu := make([]int, m), make([]int, n)
	for i := range mu {
		mu[i] = []int{60, -1000, 1000, 0, 1070}[i%5]
	}
	for j := range nu {
		nu[j] = []int{60, 3, -900, 1000}[j%4]
	}
	want := make([]float64, m*n)
	reconstruct(pl, res, mu, nu, m, n, want, m)
	for _, w := range []int{2, 7, 32} {
		got := make([]float64, m*n)
		reconstructPar(w, pl, res, mu, nu, m, n, got, m)
		if i := firstDiff(want, got); i >= 0 {
			t.Fatalf("reconstruct workers=%d differs at %d", w, i)
		}
	}
	// residues of the operands, accumulation, reduction
	src := make([]float64, 1000)
	for i := range src {
		src[i] = math.Trunc(2000*r.Float64() - 1000)
	}
	p2 := pow2Table(nil, maxExp(src, src), 251)
	d0, d1 := make([]int16, len(src)), make([]int16, len(src))
	reduceInto(d0, src, 251, p2)
	reduceIntoPar(6, d1, src, 251, p2)
	for i := range d0 {
		if d0[i] != d1[i] {
			t.Fatalf("reduceIntoPar differs at %d", i)
		}
	}
}

func goroutinesSettle(t *testing.T, before int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > before {
		if time.Now().After(deadline) {
			t.Fatalf("goroutines leaked: %d before, %d after", before, runtime.NumGoroutine())
		}
		time.Sleep(5 * time.Millisecond)
	}
}

// countingFail is a backend, not one of the pure-Go types (it embeds CPU and
// overrides MatMul), failing on its n-th call.
type countingFail struct {
	CPU
	calls *atomic.Int64
	at    int64
}

var errBoom = errors.New("boom")

func (f countingFail) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if f.calls.Add(1) == f.at {
		return errBoom
	}
	return f.CPU.MatMul(m, n, k, a, lda, bt, ldb, c, ldc)
}

// TestParallelErrorPathsDoNotLeak: a non-finite entry and a backend failure in
// the middle both return their error, leave C untouched, and leave no goroutine
// behind.
func TestParallelErrorPathsDoNotLeak(t *testing.T) {
	forceParallel(t)
	r := newRand(14)
	const m, n, k = 40, 30, 20
	a := colMajor(m, k, m, gen(r, 0))
	b := colMajor(k, n, k, gen(r, 0))
	before := runtime.NumGoroutine()

	for _, bad := range []float64{math.NaN(), math.Inf(-1)} {
		a2 := append([]float64(nil), a...)
		a2[25+7*m] = bad
		c := make([]float64, m*n)
		c[0] = 42
		if err := Gemm(m, n, k, a2, m, b, k, c, m, &Options{Workers: 8}); !errors.Is(err, ErrNonFinite) {
			t.Fatalf("err=%v, want ErrNonFinite", err)
		}
		b2 := append([]float64(nil), b...)
		b2[3+11*k] = bad
		if err := Gemm(m, n, k, a, m, b2, k, c, m, &Options{Workers: 8}); !errors.Is(err, ErrNonFinite) {
			t.Fatalf("B: err=%v, want ErrNonFinite", err)
		}
		if c[0] != 42 {
			t.Fatal("C written on error")
		}
	}
	goroutinesSettle(t, before)

	for at := int64(1); at <= 3; at++ {
		var calls atomic.Int64
		c := make([]float64, m*n)
		c[0] = 42
		err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Backend: countingFail{calls: &calls, at: at}, Moduli: 4, Workers: 8})
		if !errors.Is(err, ErrBackend) || !errors.Is(err, errBoom) {
			t.Fatalf("at=%d: err=%v", at, err)
		}
		if c[0] != 42 {
			t.Fatalf("at=%d: C written on error", at)
		}
		if got := calls.Load(); got != at {
			t.Fatalf("at=%d: %d calls", at, got)
		}
	}
	goroutinesSettle(t, before)
}

// TestExportedMatMulIsSerial: the exported MatMul methods run on the caller's
// goroutine, so the caller can recover from a panic (a short c); on a pool
// goroutine it would kill the process.
func TestExportedMatMulIsSerial(t *testing.T) {
	const m, n, k = 300, 300, 64 // big enough for any parallel path
	a := make([]int16, m*k)
	bt := make([]int16, n*k)
	for _, be := range []Backend{CPU{}, CPU16{}, CPUFP32{}, CPUBatch{}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("%s: a short c did not panic on the caller's goroutine", be.Name())
				}
			}()
			_ = be.MatMul(m, n, k, a, k, bt, k, make([]int32, 2), n)
		}()
	}
}

// embedCPU embeds CPU without overriding anything.
type embedCPU struct{ CPU }

// startedGoroutines runs f and returns how many goroutines parallelForW started
// during it, in all and in its widest single call. It counts at the go
// statement, so a call that ends before any scheduler sample is still seen; the
// ozaki tests never run in parallel, so no other call adds to the counters.
func startedGoroutines(f func()) (total, widest int) {
	goStarted.Store(0)
	goWidest.Store(0)
	f()
	return int(goStarted.Load()), int(goWidest.Load())
}

// TestWorkersOneStartsNoGoroutine: Workers == 1 is serial for every backend
// type, the value types, a pointer and an embedding type included; the same
// call with Workers 4 does start goroutines (the control of the counter).
func TestWorkersOneStartsNoGoroutine(t *testing.T) {
	forceParallel(t)
	const m, n, k = 40, 40, 100
	r := newRand(21)
	a := colMajor(m, k, m, gen(r, 2))
	b := colMajor(k, n, k, gen(r, 2))
	c := make([]float64, m*n)
	for _, be := range []Backend{CPU{}, &CPU{}, embedCPU{}, CPU16{}, CPUFP32{}, CPUBatch{}} {
		run := func(w int) func() {
			return func() {
				if err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Backend: be, Workers: w}); err != nil {
					t.Error(err)
				}
			}
		}
		if total, _ := startedGoroutines(run(1)); total != 0 {
			t.Fatalf("%T with Workers 1: %d goroutines started", be, total)
		}
		if total, widest := startedGoroutines(run(4)); total < 1 || widest != 3 {
			t.Fatalf("%T with Workers 4: %d goroutines started, %d at most in one call, want 3", be, total, widest)
		}
	}
}

// TestWorkerScratchIsPerWorker: parallelForW builds its range function once
// per goroutine, while many more ranges than workers are handed out.
func TestWorkerScratchIsPerWorker(t *testing.T) {
	const workers, n = 4, 1000
	var made, ranges atomic.Int64
	parallelForW(workers, n, 1<<30, func() func(lo, hi int) {
		made.Add(1)
		return func(lo, hi int) { ranges.Add(1) }
	})
	if made.Load() > workers || ranges.Load() <= made.Load() {
		t.Fatalf("%d scratch sets for %d ranges, %d workers", made.Load(), ranges.Load(), workers)
	}
}

// TestWorkerScratchCountsInBound: with MaxWorkBytes just above the serial need,
// the worker count is lowered and the call still succeeds (no new ErrSize).
func TestWorkerScratchCountsInBound(t *testing.T) {
	forceParallel(t)
	const m, n, k, s = 40, 40, 200, 4
	r := newRand(22)
	a := colMajor(m, k, m, gen(r, 2))
	b := colMajor(k, n, k, gen(r, 2))
	ref := make([]float64, m*n)
	if err := Gemm(m, n, k, a, m, b, k, ref, m, &Options{Moduli: s, Workers: 1}); err != nil {
		t.Fatal(err)
	}
	tight := workBytes(m, n, k, s).Int64()
	c := make([]float64, m*n)
	bounds := []struct {
		bound int64
		extra int
	}{{tight, 0}, {tight + workerScratchBytes(k, s), 1}, {tight + 3*workerScratchBytes(k, s), 3}}
	for _, bd := range bounds {
		bound := bd.bound
		_, extra := startedGoroutines(func() {
			if err := Gemm(m, n, k, a, m, b, k, c, m, &Options{Moduli: s, Workers: 64, MaxWorkBytes: bound}); err != nil {
				t.Error(err)
			}
		})
		if i := firstDiff(ref, c); i >= 0 {
			t.Fatalf("bound %d: differs at %d", bound, i)
		}
		if extra != bd.extra {
			t.Fatalf("bound %d leaves room for %d extra workers, %d started in one call", bound, bd.extra, extra)
		}
	}
}

// TestOnlyOneGoStatement: the goStarted and goWidest counters are exact only
// while parallelForW holds the package's only go statement, so a goroutine
// started anywhere else in ozaki fails here.
func TestOnlyOneGoStatement(t *testing.T) {
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, ".", func(fi fs.FileInfo) bool {
		return !strings.HasSuffix(fi.Name(), "_test.go")
	}, 0)
	if err != nil {
		t.Fatal(err)
	}
	gos := map[string]int{}
	for _, p := range pkgs {
		for name, f := range p.Files {
			ast.Inspect(f, func(n ast.Node) bool {
				if fd, ok := n.(*ast.FuncDecl); ok {
					ast.Inspect(fd, func(m ast.Node) bool {
						if _, ok := m.(*ast.GoStmt); ok {
							gos[name+" "+fd.Name.Name]++
						}
						return true
					})
					return false
				}
				if _, ok := n.(*ast.GoStmt); ok {
					gos[name+" (outside a func)"]++
				}
				return true
			})
		}
	}
	if len(gos) != 1 || gos["parallel.go parallelForW"] != 1 {
		t.Fatalf("go statements by file and function: %v, want exactly parallel.go parallelForW once", gos)
	}
}

func TestNegativeWorkersRefused(t *testing.T) {
	a := []float64{1}
	c := []float64{0}
	if err := Gemm(1, 1, 1, a, 1, a, 1, c, 1, &Options{Workers: -1}); !errors.Is(err, ErrArg) {
		t.Fatalf("err=%v, want ErrArg", err)
	}
}

// TestParallelAllocsIndependentOfSize: the allocation count of the parallel
// reconstruction and scaling depends on the worker count, not on the size of the
// matrix nor on the number of ranges handed out. The range count is varied
// directly through the worker count (4*workers ranges): with scratch per range
// the allocations would follow it, with scratch per worker they follow the
// goroutines only (a fixed few per worker).
func TestParallelAllocsIndependentOfSize(t *testing.T) {
	forceParallel(t)
	pl := newPlan(8, DefaultModuli)
	rec := func(w, m, n int) float64 {
		res := make([]uint16, DefaultModuli*m*n)
		mu, nu := make([]int, m), make([]int, n)
		c := make([]float64, m*n)
		return testing.AllocsPerRun(5, func() { reconstructPar(w, pl, res, mu, nu, m, n, c, m) })
	}
	scale := func(w, rows, k int) float64 {
		get := func(i, h int) float64 { return float64(i + h + 1) }
		return testing.AllocsPerRun(5, func() { scaleRowsPar(w, rows, k, pl.h, get) })
	}
	// same workers, a 16x larger matrix (chunks 16x longer, same range count).
	if s, l := rec(4, 64, 64), rec(4, 256, 256); l > s {
		t.Fatalf("reconstruct allocations grow with the size: %v then %v", s, l)
	}
	if s, l := scale(4, 64, 64), scale(4, 1024, 64); l > s {
		t.Fatalf("scaling allocations grow with the size: %v then %v", s, l)
	}
	// 2 then 16 workers: 8 then 64 ranges. Allocations per extra worker are
	// constant: the step from 2 to 9 workers equals the step from 9 to 16.
	for name, f := range map[string]func(w int) float64{
		"reconstruct": func(w int) float64 { return rec(w, 128, 128) },
		"scaling":     func(w int) float64 { return scale(w, 128, 64) },
	} {
		a2, a9, a16 := f(2), f(9), f(16)
		if a9-a2 != a16-a9 {
			t.Fatalf("%s: allocations are not linear in the workers: %v, %v, %v", name, a2, a9, a16)
		}
	}
}

// BenchmarkParallelVsSerial pairs the serial and the parallel host phases at
// n = 1024 (Workers 1 against GOMAXPROCS).
func BenchmarkParallelVsSerial(b *testing.B) {
	const n = 1024
	pl := newPlan(8, DefaultModuli)
	rng := newRand(5)
	res := make([]uint16, DefaultModuli*n*n)
	for t, mod := range pl.ms {
		for i := 0; i < n*n; i++ {
			res[t*n*n+i] = uint16(rng.Uint64N(uint64(mod)))
		}
	}
	mu, nu := make([]int, n), make([]int, n)
	for i := range mu {
		mu[i], nu[i] = 60, 60
	}
	c := make([]float64, n*n)
	a := benchMat(n)
	get := func(i, h int) float64 { return a[i+h*n] }
	for _, w := range []int{1, 0} {
		name := "serial"
		if w == 0 {
			name = "parallel"
		}
		workers := resolveWorkers(w)
		b.Run("Scaling/"+name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, _, err := scaleRowsPar(workers, n, n, pl.h, get); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run("Reconstruct/"+name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				reconstructPar(workers, pl, res, mu, nu, n, n, c, n)
			}
		})
	}
}

func TestResolveWorkers(t *testing.T) {
	if got, want := resolveWorkers(0), runtime.GOMAXPROCS(0); got != want {
		t.Fatalf("resolveWorkers(0) = %d, want GOMAXPROCS %d", got, want)
	}
	for _, w := range []int{1, 3, 17} {
		if got := resolveWorkers(w); got != w {
			t.Fatalf("resolveWorkers(%d) = %d", w, got)
		}
	}
	var o *Options
	if o.workers() != 0 || (&Options{Workers: 5}).workers() != 5 {
		t.Fatal("Options.workers")
	}
}

// coverage runs parallelFor and returns how many times each index was visited
// and how many ranges were handed out; it fails instead of hanging.
func coverage(t *testing.T, workers, n int, work int64) ([]int32, int64) {
	t.Helper()
	seen := make([]int32, max(n, 0))
	var ranges atomic.Int64
	done := make(chan struct{})
	go func() {
		defer close(done)
		parallelFor(workers, n, work, func(lo, hi int) {
			ranges.Add(1)
			for i := lo; i < hi; i++ {
				atomic.AddInt32(&seen[i], 1)
			}
		})
	}()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatalf("parallelFor(%d, %d, %d) does not return", workers, n, work)
	}
	return seen, ranges.Load()
}

func TestParallelForRanges(t *testing.T) {
	for _, n := range []int{0, -3} {
		if _, r := coverage(t, 4, n, 1<<40); r != 0 {
			t.Fatalf("n=%d: %d ranges, want none", n, r)
		}
	}
	// below the work threshold, or with one worker: one range on the caller.
	for _, c := range []struct {
		workers int
		work    int64
	}{{8, minParallelWork - 1}, {1, 1 << 40}, {0, 1 << 40}} {
		seen, r := coverage(t, c.workers, 1000, c.work)
		if r != 1 || seen[0] != 1 || seen[999] != 1 {
			t.Fatalf("%+v: %d ranges, want 1", c, r)
		}
	}
	// at the threshold with several workers: several ranges, each index once.
	for _, n := range []int{2, 7, 1000, 1001} {
		seen, r := coverage(t, 4, n, minParallelWork)
		if r < 2 {
			t.Fatalf("n=%d: %d ranges, want several", n, r)
		}
		for i, v := range seen {
			if v != 1 {
				t.Fatalf("n=%d: index %d visited %d times", n, i, v)
			}
		}
	}
	// more workers than rows.
	if seen, _ := coverage(t, 64, 3, minParallelWork); seen[0] != 1 || seen[1] != 1 || seen[2] != 1 {
		t.Fatalf("workers > n: %v", seen)
	}
}

// TestSmallInputsStaySerial: the guards of the phases are an allocation cost
// observable from outside: below the threshold, or with one worker, the
// parallel entry points allocate exactly what the serial code does.
func TestSmallInputsStaySerial(t *testing.T) {
	pl := newPlan(8, DefaultModuli)
	const rows, k = 8, 8
	a := colMajor(rows, k, rows, gen(newRand(21), 0))
	get := func(i, h int) float64 { return a[i+h*rows] }
	serialScale := testing.AllocsPerRun(5, func() { scaleRows(rows, k, pl.h, get) })
	scale := func(w int) float64 {
		return testing.AllocsPerRun(5, func() { scaleRowsPar(w, rows, k, pl.h, get) })
	}
	const m, n = 8, 8
	res := make([]uint16, DefaultModuli*m*n)
	mu, nu := make([]int, m), make([]int, n)
	c := make([]float64, m*n)
	serialRec := testing.AllocsPerRun(5, func() { reconstruct(pl, res, mu, nu, m, n, c, m) })
	rec := func(w int) float64 {
		return testing.AllocsPerRun(5, func() { reconstructPar(w, pl, res, mu, nu, m, n, c, m) })
	}
	// default threshold, many workers: serial.
	if got := scale(8); got != serialScale {
		t.Fatalf("scaleRowsPar small: %v allocs, serial %v", got, serialScale)
	}
	if got := rec(8); got != serialRec {
		t.Fatalf("reconstructPar small: %v allocs, serial %v", got, serialRec)
	}
	// threshold 0: the parallel code is used with 2 workers, not with 1.
	forceParallel(t)
	if got := scale(1); got != serialScale {
		t.Fatalf("scaleRowsPar one worker: %v allocs, serial %v", got, serialScale)
	}
	if got := rec(1); got != serialRec {
		t.Fatalf("reconstructPar one worker: %v allocs, serial %v", got, serialRec)
	}
	if got := scale(2); got == serialScale {
		t.Fatalf("scaleRowsPar with 2 workers took the serial path (%v allocs)", got)
	}
	if got := rec(2); got == serialRec {
		t.Fatalf("reconstructPar with 2 workers took the serial path (%v allocs)", got)
	}
}

// TestScaleRowsParError: the parallel scaling returns ErrNonFinite and no
// data, and stops reading once a row has failed.
func TestScaleRowsParError(t *testing.T) {
	forceParallel(t)
	pl := newPlan(8, DefaultModuli)
	const rows, k = 2000, 50
	a := colMajor(rows, k, rows, gen(newRand(22), 0))
	a[0] = math.NaN()
	var reads atomic.Int64
	mu, out, err := scaleRowsPar(4, rows, k, pl.h, func(i, h int) float64 {
		reads.Add(1)
		return a[i+h*rows]
	})
	if !errors.Is(err, ErrNonFinite) || mu != nil || out != nil {
		t.Fatalf("err=%v mu=%v out=%v", err, mu != nil, out != nil)
	}
	if got := reads.Load(); got > rows*k/2 {
		t.Fatalf("%d of %d entries read after the first row failed", got, rows*k)
	}
}
