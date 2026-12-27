package lapack_test

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
)

// TestFixtureBits pins the bits of the generated test matrices. Outcomes that
// depend on the exact input, such as a failed inverse iteration, are asserted on
// every GOARCH, so the input must not depend on the compiler fusing a product
// and a sum in a generator.
func TestFixtureBits(t *testing.T) {
	sum := func(parts ...[]float64) string {
		h := sha256.New()
		for _, p := range parts {
			for _, v := range p {
				var b [8]byte
				binary.LittleEndian.PutUint64(b[:], math.Float64bits(v))
				h.Write(b[:])
			}
		}
		return fmt.Sprintf("%x", h.Sum(nil)[:8])
	}
	got := map[string]string{}
	for _, n := range []int{50, 100} {
		for _, kind := range tridKinds {
			d, e := tridiag(kind, n, newRNG(13))
			got[fmt.Sprintf("trid/%s/%d", kind, n)] = sum(d, e)
		}
		for _, kind := range spectraKinds {
			rng := newRNG(13)
			got[fmt.Sprintf("dense/%s/%d", kind, n)] = sum(spread(spectrum(kind, n, rng), rng))
		}
	}
	// The other fixtures of TestSyevrNetlibSteinLimit, whose seeds are not 13.
	for _, f := range []struct {
		kind string
		n    int
		seed uint64
	}{{"repeated", 100, 404}, {"clustered", 24, 43}} {
		rng := newRNG(f.seed)
		got[fmt.Sprintf("dense/%s/%d@%d", f.kind, f.n, f.seed)] = sum(spread(spectrum(f.kind, f.n, rng), rng))
	}
	for name, h := range got {
		if h != fixtureBits[name] {
			t.Errorf("%q: %q, pinned %q", name, h, fixtureBits[name])
		}
	}
	if len(got) != len(fixtureBits) {
		t.Errorf("%d fixtures, %d pinned", len(got), len(fixtureBits))
	}
}

var fixtureBits = map[string]string{
	"dense/repeated/100@404": "052648aabfb26b57",
	"dense/clustered/24@43":  "770dc742b141ebe4",
	"trid/random/50":         "09b800c04ee23984",
	"trid/clustered/50":      "16ac02ae21c2a5cc",
	"trid/repeated/50":       "4c2b1776b2217286",
	"trid/graded/50":         "deda0005e6536c44",
	"trid/tinyoff/50":        "b89e53858a0c2d67",
	"trid/wilkinson/50":      "6f39ec1fb6211be8",
	"trid/clement/50":        "53267a42dd8b44d7",
	"trid/zerooff/50":        "bc9a60739855481a",
	"dense/random/50":        "16aff18db329edd2",
	"dense/clustered/50":     "ef486ace0c309745",
	"dense/repeated/50":      "9c1d5143e85ab763",
	"dense/graded/50":        "9f7b46bf0f36633a",
	"trid/random/100":        "54567c5eb36e6cba",
	"trid/clustered/100":     "63d3be61def4fe99",
	"trid/repeated/100":      "2d651865cbe7f50f",
	"trid/graded/100":        "7aa7c4698dcd8b86",
	"trid/tinyoff/100":       "01e1eba157c95d3b",
	"trid/wilkinson/100":     "c43b1d0253cf05d7",
	"trid/clement/100":       "c6bccc5935283f4c",
	"trid/zerooff/100":       "1c3a90e867b78318",
	"dense/random/100":       "90fa1236b7431dcd",
	"dense/clustered/100":    "2fd632f50c307c10",
	"dense/repeated/100":     "d4d53433641d9ebb",
	"dense/graded/100":       "95983628832faf89",
}
