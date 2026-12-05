package ozaki

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"testing"
)

// The golden hashes pin the output of Gemm at the release v0.8.0, the last one
// whose host phases were serial: "the same bits as v0.8.0" is asserted against
// the tag, not against this tree's own serial path.
//
// How they were generated: in a clean worktree of tag v0.8.0, this file with
// goldenWant emptied, plus a test printing goldenName(c)+" "+goldenHash(c) for
// every case of goldenCases (the helpers newRand and colMajor are those of
// oracle_test.go, present at the tag). The inputs are deterministic: a seeded
// math/rand/v2 PCG, entries uniform in (-1, 1) times 2^((i*37+j*11)%40-20), so
// that rows and columns have different scales.
//
// The shapes are kept small on purpose: the CI gate runs -race with atomic
// coverage counters on shared runners, where 129x517x401 and 257x263x37 cases
// (generated and pinned too, then dropped) made this test alone run past the
// 30-minute limit. The parallel path is forced (forceParallel), so small shapes
// still split into ranges.

type goldenCase struct {
	be      Backend
	moduli  int // 0 = default
	m, n, k int
}

func goldenName(c goldenCase) string {
	return fmt.Sprintf("%s/s=%d/%dx%dx%d", c.be.Name(), c.moduli, c.m, c.n, c.k)
}

func goldenCases() []goldenCase {
	var cs []goldenCase
	for _, be := range []Backend{CPU{}, CPU16{}, CPUFP32{}, CPUBatch{}} {
		for _, s := range []int{2, 0} {
			for _, sh := range [][3]int{{61, 67, 37}, {70, 71, 5}, {1, 300, 3}, {301, 1, 2}} {
				cs = append(cs, goldenCase{be, s, sh[0], sh[1], sh[2]})
			}
		}
	}
	return cs
}

// goldenHash is the SHA-256 of the bits of C (column-major, ldc = m) for the
// deterministic operands of the case, computed with opt (Backend and Moduli
// are set from the case).
func goldenHash(c goldenCase, opt Options) (string, error) {
	r := newRand(uint64(c.m)*1000003 + uint64(c.n)*1009 + uint64(c.k))
	f := func(i, j int) float64 {
		return math.Ldexp(2*r.Float64()-1, (i*37+j*11)%40-20)
	}
	a := colMajor(c.m, c.k, c.m, f)
	b := colMajor(c.k, c.n, c.k, f)
	out := make([]float64, c.m*c.n)
	opt.Backend, opt.Moduli = c.be, c.moduli
	if err := Gemm(c.m, c.n, c.k, a, c.m, b, c.k, out, c.m, &opt); err != nil {
		return "", err
	}
	h := sha256.New()
	var buf [8]byte
	for _, x := range out {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(x))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func TestGoldenV080(t *testing.T) {
	forceParallel(t)
	if len(goldenWant) != len(goldenCases()) {
		t.Fatalf("%d golden hashes for %d cases", len(goldenWant), len(goldenCases()))
	}
	for _, c := range goldenCases() {
		name := goldenName(c)
		want, ok := goldenWant[name]
		if !ok {
			t.Fatalf("no golden hash for %s", name)
		}
		// default workers, serial, and an odd count.
		for _, w := range []int{0, 1, 3} {
			got, err := goldenHash(c, Options{Workers: w})
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if got != want {
				t.Fatalf("%s: workers=%d gives %s, v0.8.0 gave %s", name, w, got, want)
			}
		}
	}
}
