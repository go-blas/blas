package ref

import (
	"slices"
	"testing"
)

// TestLaed3EmptyBlock calls Laed3 with every surviving eigenvector in one half:
// the other half of each column must be written as zero. Which matrices lead
// there through Stedc depends on rounding, so the case is built directly.
func TestLaed3EmptyBlock(t *testing.T) {
	for _, tc := range []struct {
		name string
		ctot []int // columns of types 1 to 4: top only, dense, bottom only, deflated
		want []float64
	}{
		{"nothing below", []int{1, 0, 0, 1}, []float64{1, 0}},
		{"nothing above", []int{0, 0, 1, 1}, []float64{0, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const k, n, n1 = 1, 2, 1
			d := []float64{0, 9}
			q := []float64{7, 7, 0, 0}
			info := Laed3(RefKern[float64](), k, n, n1, d, q, n, 0.5,
				[]float64{2}, []float64{1}, []int{1}, tc.ctot, []float64{1}, make([]float64, n*n))
			if info != 0 {
				t.Fatalf("info = %d", info)
			}
			// The root of the secular equation of order 1 is d + rho z^2.
			if d[0] != 2.5 || !slices.Equal(q[:n], tc.want) {
				t.Errorf("eigenvalue %v, vector %v, want 2.5 and %v", d[0], q[:n], tc.want)
			}
		})
	}
}
