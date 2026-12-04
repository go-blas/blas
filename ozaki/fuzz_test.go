package ozaki

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

// FuzzReconstruct drives the fixed-width reconstruction with arbitrary
// residues: the first bytes choose the input width and the number of moduli,
// then two bytes per modulus (reduced into [0, m_t)) and a signed 16-bit
// scaling exponent (in eighths of a bit, so up to 2^+-4096). The result must
// have the bits of the arbitrary-precision oracle.
func FuzzReconstruct(f *testing.F) {
	f.Add([]byte{0, 14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 0x80, 0})
	f.Add([]byte{1, 14, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0xf0, 0xe0})
	f.Add([]byte{0, 22, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 2 {
			return
		}
		bw := 8
		if data[0]&1 == 1 {
			bw = 16
		}
		s := 2 + int(data[1])%(MaxModuli(bw)-1)
		raw := data[2:]
		pl := newPlan(bw, s)
		r := make([]uint16, s)
		for i, m := range pl.ms {
			if len(raw) >= 2 {
				r[i] = uint16(uint64(binary.LittleEndian.Uint16(raw)) % uint64(m))
				raw = raw[2:]
			}
		}
		e := 0
		if len(raw) >= 2 {
			e = int(int16(binary.LittleEndian.Uint16(raw))) / 8
		}
		sameBits(t, pl, newFixedPlan(pl), r, e, "fuzz")
	})
}

// FuzzGemm drives the public entry point with arbitrary bytes: the first
// bytes choose the shape (at most 5 x 5 x 6), the number of moduli, a leading
// dimension padding and the backend; the rest are the raw bits of the
// operands, so every float64 pattern (NaN, Inf, subnormals, huge exponents)
// occurs. The call must not panic; it returns ErrNonFinite exactly when an
// operand holds a non-finite number, and otherwise its result must satisfy the
// stated error bound against the exact product, wherever the bound and the
// exact product are finite and in the normal range.
func FuzzGemm(f *testing.F) {
	f.Add([]byte{3, 2, 4, 0, 0, 1})
	f.Add([]byte{5, 5, 6, 2, 1, 0, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 0x40, 0x08})
	f.Add([]byte{1, 1, 1, 4, 0, 2, 0x7f, 0xf0, 0, 0, 0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) < 6 {
			return
		}
		m, n, k := int(data[0]%6), int(data[1]%6), int(data[2]%7)
		s := 2 + int(data[3]%23)
		pad := int(data[4] % 3)
		var be Backend = CPU{}
		lying := false
		switch data[5] % 5 {
		case 3:
			be = CPUBatch{}
		case 4:
			lying = true
			be = liar{fill: func(ms []int64, res []uint16) { res[len(res)-1] = 65535 }}
		case 1:
			be = CPUFP32{}
		case 2:
			be = CPU16{}
			s = min(s, 16)
		}
		raw := data[6:]
		next := func() float64 {
			if len(raw) < 8 {
				raw = append(raw, make([]byte, 8)...)
				return 0
			}
			v := math.Float64frombits(binary.LittleEndian.Uint64(raw))
			raw = raw[8:]
			return v
		}
		lda, ldb, ldc := max(m, 1)+pad, max(k, 1)+pad, max(m, 1)+pad
		a := colMajor(m, k, lda, func(i, j int) float64 { return next() })
		b := colMajor(k, n, ldb, func(i, j int) float64 { return next() })
		c := make([]float64, ldc*max(n, 1))
		opt := &Options{Moduli: s, Backend: be}
		err := Gemm(m, n, k, a, lda, b, ldb, c, ldc, opt)

		nonFinite := false
		for j := 0; j < k; j++ {
			for i := 0; i < m; i++ {
				nonFinite = nonFinite || math.IsNaN(a[i+j*lda]) || math.IsInf(a[i+j*lda], 0)
			}
		}
		for j := 0; j < n; j++ {
			for i := 0; i < k; i++ {
				nonFinite = nonFinite || math.IsNaN(b[i+j*ldb]) || math.IsInf(b[i+j*ldb], 0)
			}
		}
		// (m == 0 or n == 0 reads nothing.)
		if nonFinite && m > 0 && n > 0 {
			if !errors.Is(err, ErrNonFinite) {
				t.Fatalf("non-finite operand: err = %v", err)
			}
			return
		}
		if m == 0 || n == 0 {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			return
		}
		if lying {
			if !errors.Is(err, ErrBackend) {
				t.Fatalf("a lying batch backend: err = %v, want ErrBackend", err)
			}
			return
		}
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		// The test's own float64 norms need squares in range: check the
		// bound only when no operand is beyond 2^+-300.
		for _, v := range [][]float64{a, b} {
			for _, x := range v {
				if x = math.Abs(x); x != 0 && (x < 0x1p-300 || x > 0x1p300) {
					return
				}
			}
		}
		h, _ := ScaleBits(opt)
		exact := exactGemm(m, n, k, a, lda, b, ldb)
		e := boundE(m, n, k, a, lda, b, ldb, h)
		for j := 0; j < n; j++ {
			for i := 0; i < m; i++ {
				ex, _ := exact[i+j*m].Float64()
				if math.IsInf(e[i+j*m], 0) || math.IsNaN(e[i+j*m]) || math.Abs(ex) > 0x1p1000 || math.Abs(c[i+j*ldc]) > 0x1p1000 {
					continue
				}
				if w := violation(c[j*ldc+i:], ldc, 1, 1, exact[i+j*m:i+j*m+1], e[i+j*m:i+j*m+1], 1); w > 1 {
					t.Fatalf("m=%d n=%d k=%d s=%d (%d,%d): error/bound = %g", m, n, k, s, i, j, w)
				}
			}
		}
	})
}
