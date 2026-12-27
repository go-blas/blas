package ref

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// ulps is the number of float64 between a and b, for finite a and b of one sign.
func ulps(a, b float64) uint64 {
	x, y := math.Float64bits(a), math.Float64bits(b)
	return max(x, y) - min(x, y)
}

// TestElementaryBits pins the bits logE and cosE return, which must not depend
// on the architecture, and holds them next to math.Log and math.Cos, which
// may. The arguments are those the ports use: Larnv's uniforms and angles,
// every block order logE is given, and magnitudes across the range.
func TestElementaryBits(t *testing.T) {
	seed := [4]int{1, 2, 3, 5}
	var u [128]float64
	lh, ch := sha256.New(), sha256.New()
	var b [8]byte
	var worstLog uint64
	var worstCos float64
	log := func(x float64) {
		got := logE(x)
		worstLog = max(worstLog, ulps(got, math.Log(x)))
		binary.LittleEndian.PutUint64(b[:], math.Float64bits(got))
		lh.Write(b[:])
	}
	for range 2000 {
		Laruv(&seed, len(u), u[:])
		for _, v := range u {
			log(v)
			log(v * 0x1p600)
			log(v * 0x1p-600)
			x := 6.28318530717958647692528676655900576839 * v
			got := cosE(x)
			worstCos = max(worstCos, math.Abs(got-math.Cos(x)))
			binary.LittleEndian.PutUint64(b[:], math.Float64bits(got))
			ch.Write(b[:])
		}
	}
	for n := 1; n <= 100000; n++ {
		log(float64(n))
	}
	if worstLog > 1 {
		t.Errorf("logE is %d ulp from math.Log", worstLog)
	}
	if worstCos > 0x1p-52 {
		t.Errorf("cosE is %g from math.Cos", worstCos)
	}
	if got, want := fmt.Sprintf("%x", lh.Sum(nil)[:8]), "6a07b71dcceee8f0"; got != want {
		t.Errorf("logE hashes to %s, want %s", got, want)
	}
	if got, want := fmt.Sprintf("%x", ch.Sum(nil)[:8]), "2d19ab300e9583f3"; got != want {
		t.Errorf("cosE hashes to %s, want %s", got, want)
	}
}

func TestElementarySpecial(t *testing.T) {
	for _, c := range []struct{ x, want float64 }{
		{1, 0},
		{0, math.Inf(-1)},
		{math.Inf(1), math.Inf(1)},
		{-1, math.NaN()},
		{math.Inf(-1), math.NaN()},
		{math.NaN(), math.NaN()},
		{0x1p-1074, -744.4400719213812},
	} {
		if got := logE(c.x); got != c.want && !(math.IsNaN(got) && math.IsNaN(c.want)) {
			t.Errorf("logE(%g) = %g, want %g", c.x, got, c.want)
		}
	}
	nan := math.NaN()
	for _, c := range []struct{ x, want float64 }{
		{0, 1},
		{math.Copysign(0, -1), 1},
		{0x1p-1074, 1},
		{math.Pi, -1},
		{-math.Pi, -1},
		{2 * math.Pi, 1},
		{-1, math.Cos(1)},
		{nan, nan},
		{math.Inf(1), nan},
		{math.Inf(-1), nan},
		{0x1p29, nan}, // refused, where math.Cos reduces
		{-0x1p29, nan},
		{math.MaxFloat64, nan},
	} {
		if got := cosE(c.x); got != c.want && !(math.IsNaN(got) && math.IsNaN(c.want)) {
			t.Errorf("cosE(%g) = %g, want %g", c.x, got, c.want)
		}
	}
}

var benchSink float64

func BenchmarkElementary(b *testing.B) {
	for _, f := range []struct {
		name string
		fn   func(float64) float64
	}{{"logE", logE}, {"mathLog", math.Log}, {"cosE", cosE}, {"mathCos", math.Cos}} {
		b.Run(f.name, func(b *testing.B) {
			x := 0.5
			for b.Loop() {
				benchSink = f.fn(x)
				x += 1e-7
			}
		})
	}
}
