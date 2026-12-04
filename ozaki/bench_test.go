package ozaki

import (
	"fmt"
	"math"
	"testing"
)

// Benchmarks of the phases of Gemm at n = 256..2048 (m = n = k), one per step
// of the package comment: scaling, residues, the integer MatMul, the int64
// accumulation, and the CRT reconstruction. They are for locating the cost of
// a phase when a backend changes; the pure-Go MatMul at 2048 takes minutes, so
// select what you need with -bench.
var benchSizes = []int{256, 512, 1024, 2048}

func benchMat(n int) []float64 {
	rng := newRand(uint64(n))
	v := make([]float64, n*n)
	for i := range v {
		v[i] = rng.NormFloat64()
	}
	return v
}

func BenchmarkScaling(b *testing.B) {
	pl := newPlan(8, DefaultModuli)
	for _, n := range benchSizes {
		a := benchMat(n)
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, _, err := scaleRows(n, n, pl.h, func(i, h int) float64 { return a[i+h*n] }); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkResidues(b *testing.B) {
	pl := newPlan(8, DefaultModuli)
	for _, n := range benchSizes {
		_, ap, _ := scaleRows(n, n, pl.h, func(i, h int) float64 { return benchMatAt(n, i, h) })
		dst := make([]int16, len(ap))
		p2 := pow2Table(nil, maxExp(ap, ap), pl.ms[0])
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				reduceInto(dst, ap, pl.ms[0], p2)
			}
		})
	}
}

// benchMatAt is a cheap deterministic stand-in for matrix entries.
func benchMatAt(n, i, h int) float64 { return math.Sin(float64(i*n+h)) + 1.5 }

func BenchmarkMatMul(b *testing.B) {
	for _, n := range benchSizes {
		ar := make([]int16, n*n)
		bt := make([]int16, n*n)
		for i := range ar {
			ar[i], bt[i] = int16(i%255-127), int16(i%251-125)
		}
		c := make([]int32, n*n)
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if err := (CPU{}).MatMul(n, n, min(n, 4096), ar, n, bt, n, c, n); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkAccumulate(b *testing.B) {
	for _, n := range benchSizes {
		acc := make([]int64, n*n)
		src := make([]int32, n*n)
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				addInto(acc, src)
			}
		})
	}
}

func benchRecon(b *testing.B, n int, f func(pl *plan, res []uint16, mu, nu []int, c []float64)) {
	pl := newPlan(8, DefaultModuli)
	rng := newRand(7)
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
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f(pl, res, mu, nu, c)
	}
}

// BenchmarkReconstruct is the fixed-width CRT; BenchmarkReconstructBig the
// math/big oracle it replaced, per entry, for comparison.
func BenchmarkReconstruct(b *testing.B) {
	for _, n := range benchSizes {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			benchRecon(b, n, func(pl *plan, res []uint16, mu, nu []int, c []float64) {
				reconstruct(pl, res, mu, nu, n, n, c, n)
			})
		})
	}
}

func BenchmarkReconstructBig(b *testing.B) {
	for _, n := range benchSizes {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			benchRecon(b, n, func(pl *plan, res []uint16, mu, nu []int, c []float64) {
				var sc bigScratch
				r := make([]uint16, len(pl.ms))
				for i := 0; i < n; i++ {
					for j := 0; j < n; j++ {
						for t := range r {
							r[t] = res[t*n*n+i*n+j]
						}
						c[i+j*n] = reconstructBig(pl, r, -mu[i]-nu[j], &sc)
					}
				}
			})
		})
	}
}
