package lapack

import (
	"testing"

	"github.com/go-blas/blas/internal/ref"
)

// SetLeaf sets the panel width of the recursion for the rest of the test.
func SetLeaf(t testing.TB, n int) {
	t.Helper()
	old := leaf
	leaf = n
	t.Cleanup(func() { leaf = old })
}

// SetQR sets the block size and the crossover of Geqrf and Orgqr and the block
// size of Ormqr for the rest of the test.
func SetQR(t testing.TB, nb, nx, onb int) {
	t.Helper()
	ob, ox, oo := qrNB, qrNX, ormNB
	qrNB, qrNX, ormNB = nb, nx, onb
	t.Cleanup(func() { qrNB, qrNX, ormNB = ob, ox, oo })
}

// QR is the current block size, crossover and Ormqr block size.
func QR() (nb, nx, onb int) { return qrNB, qrNX, ormNB }

// Leaf is the current panel width.
func Leaf() int { return leaf }

// Must is must, for the test of its panic.
func Must(err error) { must(err) }

// SetEig sets the block size and crossover of Sytrd and of the QL generation of
// Orgtr, and the block size and crossover of the QR generation of Orgtr (qrNB,
// qrNX, shared with Orgqr), for the rest of the test.
func SetEig(t testing.TB, trdNB, trdNX, qlNB, qlNX, qrnb, qrnx int) {
	t.Helper()
	o := [6]int{ref.NBTRD, ref.NXTRD, ref.NBQL, ref.NXQL, qrNB, qrNX}
	ref.NBTRD, ref.NXTRD, ref.NBQL, ref.NXQL, qrNB, qrNX = trdNB, trdNX, qlNB, qlNX, qrnb, qrnx
	t.Cleanup(func() { ref.NBTRD, ref.NXTRD, ref.NBQL, ref.NXQL, qrNB, qrNX = o[0], o[1], o[2], o[3], o[4], o[5] })
}

// SetMaxIt sets MAXIT, the QL or QR iterations per eigenvalue Steqr and Sterf
// allow (30), so that a test can make them fail to converge.
func SetMaxIt(t testing.TB, n int) {
	t.Helper()
	old := ref.MaxIt
	ref.MaxIt = n
	t.Cleanup(func() { ref.MaxIt = old })
}

// SetSmlsiz sets SMLSIZ, the order below which Stedc uses the QL or QR method (25),
// so that a small matrix goes through the divide and conquer.
func SetSmlsiz(t testing.TB, n int) {
	t.Helper()
	old := ref.Smlsiz
	ref.Smlsiz = n
	t.Cleanup(func() { ref.Smlsiz = old })
}

// SetMaxItLaed4 sets the iterations Laed4 allows per root (30) and SetMaxItLaed6
// those of Laed6, so that a test can make the secular equation solvers fail.
func SetMaxItLaed4(t testing.TB, n int) {
	t.Helper()
	old := ref.MaxItLaed4
	ref.MaxItLaed4 = n
	t.Cleanup(func() { ref.MaxItLaed4 = old })
}

// SetMaxItLaed6 is SetMaxItLaed4 for Laed6.
func SetMaxItLaed6(t testing.TB, n int) {
	t.Helper()
	old := ref.MaxItLaed6
	ref.MaxItLaed6 = n
	t.Cleanup(func() { ref.MaxItLaed6 = old })
}

// SetRecomputeW turns the recomputation of the vector z in Laed3 (dlaed3.f:259-275)
// on or off for the rest of the test.
func SetRecomputeW(t testing.TB, on bool) {
	t.Helper()
	old := ref.RecomputeW
	ref.RecomputeW = on
	t.Cleanup(func() { ref.RecomputeW = old })
}

// SetBrd sets the block size and the crossover of Gebrd for the rest of the test.
func SetBrd(t testing.TB, nb, nx int) {
	t.Helper()
	o := [2]int{brdNB, brdNX}
	brdNB, brdNX = nb, nx
	t.Cleanup(func() { brdNB, brdNX = o[0], o[1] })
}

// Brd reports the block size and the crossover of Gebrd.
func Brd() (nb, nx int) { return brdNB, brdNX }

// LabrdFull is DLABRD over every column (row, for m < n) of the matrix.
func LabrdFull(m, n int, a []float64, lda int, d, e, tauq, taup []float64) {
	nb := min(m, n)
	ref.Labrd(dKern, m, n, nb, a, lda, d, e, tauq, taup, make([]float64, m*nb), m, make([]float64, n*nb), n)
}
