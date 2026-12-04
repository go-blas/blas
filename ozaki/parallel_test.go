package ozaki

import (
	"errors"
	"fmt"
	"math"
	"runtime"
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
// and under many processors agree, including through CPUBatch, which is not
// given Options.Workers.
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

func TestNegativeWorkersRefused(t *testing.T) {
	a := []float64{1}
	c := []float64{0}
	if err := Gemm(1, 1, 1, a, 1, a, 1, c, 1, &Options{Workers: -1}); !errors.Is(err, ErrArg) {
		t.Fatalf("err=%v, want ErrArg", err)
	}
}

// TestParallelAllocsIndependentOfSize: the allocation count of the parallel
// reconstruction depends on the worker count, not on the size of the matrix.
func TestParallelAllocsIndependentOfSize(t *testing.T) {
	forceParallel(t)
	pl := newPlan(8, DefaultModuli)
	allocs := func(m, n int) float64 {
		res := make([]uint16, DefaultModuli*m*n)
		mu, nu := make([]int, m), make([]int, n)
		c := make([]float64, m*n)
		return testing.AllocsPerRun(5, func() { reconstructPar(4, pl, res, mu, nu, m, n, c, m) })
	}
	small, large := allocs(64, 64), allocs(256, 256)
	// the pool starts at most 3 goroutines, each with a few scratch buffers; the
	// number of ranges handed out must not show.
	if large > small+8 {
		t.Fatalf("allocations grow with the size: %v for 64x64, %v for 256x256", small, large)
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
