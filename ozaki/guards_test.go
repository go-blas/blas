package ozaki

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// tinyLambda is a backend whose accumulator cannot hold one product.
type tinyLambda struct{ CPU }

func (tinyLambda) Lambda() int64 { return 1 }

func TestScaleExpZeroAndNonFinite(t *testing.T) {
	mu, err := scaleExp([]float64{0, 0, 0}, 62)
	if err != nil || mu != 0 {
		t.Fatalf("zero vector: mu=%d err=%v, want 0 nil", mu, err)
	}
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := scaleExp([]float64{1, bad}, 62); !errors.Is(err, ErrNonFinite) {
			t.Fatalf("%v: err=%v, want ErrNonFinite", bad, err)
		}
	}
	if mu, err := scaleExp([]float64{1}, 62); err != nil || mu == 0 {
		t.Fatalf("unit vector: mu=%d err=%v, want nonzero", mu, err)
	}
}

func TestNegativeDimensionsNamed(t *testing.T) {
	a := make([]float64, 16)
	for _, d := range [][3]int{{-1, 2, 2}, {2, -1, 2}, {2, 2, -1}} {
		err := Gemm(d[0], d[1], d[2], a, 4, a, 4, a, 4, nil)
		if !errors.Is(err, ErrArg) || !strings.Contains(err.Error(), "negative dimension") {
			t.Fatalf("%v: err=%v, want ErrArg negative dimension", d, err)
		}
	}
}

func TestAccumulatorBelowOneProduct(t *testing.T) {
	a := []float64{1, 2, 3, 4}
	c := make([]float64, 4)
	err := Gemm(2, 2, 2, a, 2, a, 2, c, 2, &Options{Backend: tinyLambda{}})
	if !errors.Is(err, ErrBackend) || !strings.Contains(err.Error(), "below one product") {
		t.Fatalf("err=%v, want ErrBackend below one product", err)
	}
}

func TestGuardsAsserted(t *testing.T) {
	if MaxModuli(16) != 16 || MaxModuli(8) != 24 {
		t.Fatalf("MaxModuli = %d, %d", MaxModuli(16), MaxModuli(8))
	}
	if n := len(moduliTable(16)); n != 16 {
		t.Fatalf("16-bit table has %d moduli", n)
	}
	if n := len(moduliTable(8)); n != 24 {
		t.Fatalf("8-bit table has %d moduli", n)
	}
	for _, s := range []int{1, 25, -1} {
		if _, err := ScaleBits(&Options{Moduli: s}); !errors.Is(err, ErrArg) {
			t.Fatalf("Moduli=%d: err=%v, want ErrArg", s, err)
		}
	}
	if _, err := ScaleBits(&Options{Moduli: 17, Backend: CPU16{}}); !errors.Is(err, ErrArg) {
		t.Fatalf("17 moduli on 16 bits: err=%v", err)
	}
	if _, err := ScaleBits(&Options{Moduli: 2, MaxWorkBytes: -1}); !errors.Is(err, ErrArg) {
		t.Fatalf("negative work: err=%v", err)
	}

	one := []float64{1}
	c := []float64{0}
	// short slice, huge ld (span overflow), non-finite in A and in B.
	if err := Gemm(1, 1, 2, one, 1, make([]float64, 2), 2, c, 1, nil); !errors.Is(err, ErrArg) {
		t.Fatalf("short A: %v", err)
	}
	if err := Gemm(1, 3, 1, one, 1, make([]float64, 3), math.MaxInt, c, 1, nil); !errors.Is(err, ErrArg) {
		t.Fatalf("overflowing ldb: %v", err)
	}
	nan := []float64{math.NaN()}
	if err := Gemm(1, 1, 1, nan, 1, one, 1, c, 1, nil); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("NaN in A: %v", err)
	}
	if err := Gemm(1, 1, 1, one, 1, nan, 1, c, 1, nil); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("NaN in B: %v", err)
	}
	// empty C: nothing is read, nil is returned even for NaN operands.
	if err := Gemm(0, 1, 1, nan, 1, nan, 1, nil, 1, nil); err != nil {
		t.Fatalf("empty C: %v", err)
	}
	if err := Gemm(1, 0, 1, nan, 1, nan, 1, nil, 1, nil); err != nil {
		t.Fatalf("empty C: %v", err)
	}
}
