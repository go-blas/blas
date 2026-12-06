package lapack_test

import (
	"testing"

	"github.com/go-blas/blas"
	"github.com/go-blas/blas/lapack"
	"github.com/go-blas/blas/netlib"
)

// TestSyevrOrder1 pins the order-1 answer of Dsyevr and Ssyevr (lapack and netlib):
// the one eigenvalue is a itself when selected (all, an interval (vl, vu] holding
// it, index 1..1), none otherwise, and with vectors Z(1,1) = 1 and isuppz = (1, 1)
// whether or not it was selected, as the reference sets them before it looks.
func TestSyevrOrder1(t *testing.T) {
	sels := []struct {
		name   string
		rng    lapack.Range
		vl, vu float64
		in     bool
	}{
		{"all", 'A', 0, 0, true},
		{"inside", lapack.ValueRange, 3, 4, true},
		{"vu = a", lapack.ValueRange, 3, 3.5, true},
		{"vl = a", lapack.ValueRange, 3.5, 4, false},
		{"below", lapack.ValueRange, 0, 3.4, false},
		{"above", lapack.ValueRange, 3.6, 4, false},
		{"index", lapack.IndexRange, 0, 0, true},
	}
	const sent = -7777
	for _, s := range sels {
		for _, jobz := range []lapack.Jobz{lapack.EigenvaluesOnly, lapack.EigenvaluesAndVectors} {
			wantz := jobz == lapack.EigenvaluesAndVectors
			for _, impl := range []string{"lapack64", "netlib64", "lapack32", "netlib32"} {
				var m, info int
				var err error
				var w0, z0 float64
				isuppz := []int{sent, sent}
				switch impl {
				case "lapack64", "netlib64":
					f := lapack.Dsyevr
					if impl == "netlib64" {
						f = netlib.Dsyevr
					}
					w, z := []float64{sent}, []float64{sent}
					m, info, err = f(jobz, s.rng, blas.Upper, 1, []float64{3.5}, 1, s.vl, s.vu, 1, 1, 0, w, z, 1, isuppz)
					w0, z0 = w[0], z[0]
				default:
					f := lapack.Ssyevr
					if impl == "netlib32" {
						f = netlib.Ssyevr
					}
					w, z := []float32{sent}, []float32{sent}
					m, info, err = f(jobz, s.rng, blas.Upper, 1, []float32{3.5}, 1, float32(s.vl), float32(s.vu), 1, 1, 0, w, z, 1, isuppz)
					w0, z0 = float64(w[0]), float64(z[0])
				}
				name := s.name + "/" + string(jobz) + "/" + impl
				if err != nil || info != 0 || (m == 1) != s.in {
					t.Errorf("%s: m %d info %d err %v", name, m, info, err)
				}
				if s.in && w0 != 3.5 || !s.in && w0 != sent {
					t.Errorf("%s: w %v", name, w0)
				}
				if wantz && (z0 != 1 || isuppz[0] != 1 || isuppz[1] != 1) || !wantz && (z0 != sent || isuppz[0] != sent) {
					t.Errorf("%s: z %v isuppz %v", name, z0, isuppz)
				}
			}
		}
	}
}
