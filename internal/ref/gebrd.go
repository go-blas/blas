package ref

// Ports of the reference LAPACK 3.12.0 routines (Reference-LAPACK/lapack, tag
// v3.12.0, SRC) of the reduction to bidiagonal form: dgebrd.f, dgebd2.f,
// dlabrd.f and their single precision twins, written once, generic over float32
// and float64. Same rules as qr.go. The reflectors are generated and applied by
// Larfg and Larf; Larf takes unit increments only, so the row reflectors of P are
// copied into a vector before it applies them (the same arithmetic as DLARF with
// INCV = LDA).

const (
	// NBBRD and NXBRD are what ILAENV answers (ilaenv.f, tag v3.12.0) for DGEBRD
	// and SGEBRD: NB = 32 (ISPEC 1), NX = 128 (ISPEC 3); NBMIN is 2.
	NBBRD = 32
	NXBRD = 128
)

// gemvInc is gemv for vectors with a stride.
func (k *Kern[T]) gemvInc(notA bool, m, n int, alpha T, a []T, lda int, x []T, incx int, beta T, y []T, incy int) {
	if m == 0 || n == 0 || (alpha == 0 && beta == 1) {
		return
	}
	k.Gemv(notA, m, n, alpha, a, lda, x, incx, beta, y, incy)
}

func scal[T Float](alpha T, x []T) {
	for i := range x {
		x[i] = T(alpha * x[i])
	}
}

// rowInto copies the n elements v[0], v[inc], ... into w[:n] and returns it.
func rowInto[T Float](w, v []T, n, inc int) []T {
	for j := 0; j < n; j++ {
		w[j] = v[j*inc]
	}
	return w[:n]
}

// Gebd2 is xGEBD2: the unblocked reduction Q**T * A * P = B of the m x n matrix a
// to upper (m >= n) or lower (m < n) bidiagonal form. d, tauq and taup receive
// min(m, n) elements, e min(m, n) - 1.
func Gebd2[T Float](k *Kern[T], m, n int, a []T, lda int, d, e, tauq, taup []T) {
	work := make([]T, max(m, n))
	row := make([]T, n)
	if m >= n {
		for i := 0; i < n; i++ {
			ii := i + i*lda
			tauq[i] = Larfg(m-i, &a[ii], a[min(i+1, m-1)+i*lda:], 1)
			d[i] = a[ii]
			if i < n-1 {
				a[ii] = 1
				Larf(k, true, m-i, n-i-1, a[ii:], tauq[i], a[i+(i+1)*lda:], lda, work)
			}
			a[ii] = d[i]
			if i == n-1 {
				taup[i] = 0
				continue
			}
			ie := i + (i+1)*lda
			taup[i] = Larfg(n-i-1, &a[ie], a[i+min(i+2, n-1)*lda:], lda)
			e[i] = a[ie]
			a[ie] = 1
			Larf(k, false, m-i-1, n-i-1, rowInto(row, a[ie:], n-i-1, lda), taup[i], a[i+1+(i+1)*lda:], lda, work)
			a[ie] = e[i]
		}
		return
	}
	for i := 0; i < m; i++ {
		ii := i + i*lda
		taup[i] = Larfg(n-i, &a[ii], a[i+min(i+1, n-1)*lda:], lda)
		d[i] = a[ii]
		if i < m-1 {
			a[ii] = 1
			Larf(k, false, m-i-1, n-i, rowInto(row, a[ii:], n-i, lda), taup[i], a[i+1+i*lda:], lda, work)
		}
		a[ii] = d[i]
		if i == m-1 {
			tauq[i] = 0
			continue
		}
		ie := i + 1 + i*lda
		tauq[i] = Larfg(m-i-1, &a[ie], a[min(i+2, m-1)+i*lda:], 1)
		e[i] = a[ie]
		a[ie] = 1
		Larf(k, true, m-i-1, n-i-1, a[ie:], tauq[i], a[i+1+(i+1)*lda:], lda, work)
		a[ie] = e[i]
	}
}

// Labrd is xLABRD: reduces the first nb rows and columns of the m x n matrix a to
// bidiagonal form and returns the m x nb matrix x and the n x nb matrix y that
// update the rest, A := A - V*Y**T - X*U**T. It leaves the reflectors' unit
// elements in a: the caller restores the diagonals from d and e. m, n > 0.
func Labrd[T Float](k *Kern[T], m, n, nb int, a []T, lda int, d, e, tauq, taup, x []T, ldx int, y []T, ldy int) {
	if m >= n {
		for i := 0; i < nb; i++ {
			ii := i + i*lda
			// Update A(i:m,i).
			k.gemvInc(true, m-i, i, -1, a[i:], lda, y[i:], ldy, 1, a[ii:], 1)
			k.gemvInc(true, m-i, i, -1, x[i:], ldx, a[i*lda:], 1, 1, a[ii:], 1)
			// Q(i) annihilates A(i+1:m,i).
			tauq[i] = Larfg(m-i, &a[ii], a[min(i+1, m-1)+i*lda:], 1)
			d[i] = a[ii]
			if i >= n-1 {
				continue
			}
			a[ii] = 1
			ie := i + (i+1)*lda
			yc := y[i+1+i*ldy:]
			// Y(i+1:n,i).
			k.gemvInc(false, m-i, n-i-1, 1, a[ie:], lda, a[ii:], 1, 0, yc, 1)
			k.gemvInc(false, m-i, i, 1, a[i:], lda, a[ii:], 1, 0, y[i*ldy:], 1)
			k.gemvInc(true, n-i-1, i, -1, y[i+1:], ldy, y[i*ldy:], 1, 1, yc, 1)
			k.gemvInc(false, m-i, i, 1, x[i:], ldx, a[ii:], 1, 0, y[i*ldy:], 1)
			k.gemvInc(false, i, n-i-1, -1, a[(i+1)*lda:], lda, y[i*ldy:], 1, 1, yc, 1)
			scal(tauq[i], yc[:n-i-1])
			// Update A(i,i+1:n).
			k.gemvInc(true, n-i-1, i+1, -1, y[i+1:], ldy, a[i:], lda, 1, a[ie:], lda)
			k.gemvInc(false, i, n-i-1, -1, a[(i+1)*lda:], lda, x[i:], ldx, 1, a[ie:], lda)
			// P(i) annihilates A(i,i+2:n).
			taup[i] = Larfg(n-i-1, &a[ie], a[i+min(i+2, n-1)*lda:], lda)
			e[i] = a[ie]
			a[ie] = 1
			xc := x[i+1+i*ldx:]
			// X(i+1:m,i).
			k.gemvInc(true, m-i-1, n-i-1, 1, a[i+1+(i+1)*lda:], lda, a[ie:], lda, 0, xc, 1)
			k.gemvInc(false, n-i-1, i+1, 1, y[i+1:], ldy, a[ie:], lda, 0, x[i*ldx:], 1)
			k.gemvInc(true, m-i-1, i+1, -1, a[i+1:], lda, x[i*ldx:], 1, 1, xc, 1)
			k.gemvInc(true, i, n-i-1, 1, a[(i+1)*lda:], lda, a[ie:], lda, 0, x[i*ldx:], 1)
			k.gemvInc(true, m-i-1, i, -1, x[i+1:], ldx, x[i*ldx:], 1, 1, xc, 1)
			scal(taup[i], xc[:m-i-1])
		}
		return
	}
	for i := 0; i < nb; i++ {
		ii := i + i*lda
		// Update A(i,i:n).
		k.gemvInc(true, n-i, i, -1, y[i:], ldy, a[i:], lda, 1, a[ii:], lda)
		k.gemvInc(false, i, n-i, -1, a[i*lda:], lda, x[i:], ldx, 1, a[ii:], lda)
		// P(i) annihilates A(i,i+1:n).
		taup[i] = Larfg(n-i, &a[ii], a[i+min(i+1, n-1)*lda:], lda)
		d[i] = a[ii]
		if i >= m-1 {
			continue
		}
		a[ii] = 1
		ie := i + 1 + i*lda
		xc := x[i+1+i*ldx:]
		// X(i+1:m,i).
		k.gemvInc(true, m-i-1, n-i, 1, a[ie:], lda, a[ii:], lda, 0, xc, 1)
		k.gemvInc(false, n-i, i, 1, y[i:], ldy, a[ii:], lda, 0, x[i*ldx:], 1)
		k.gemvInc(true, m-i-1, i, -1, a[i+1:], lda, x[i*ldx:], 1, 1, xc, 1)
		k.gemvInc(true, i, n-i, 1, a[i*lda:], lda, a[ii:], lda, 0, x[i*ldx:], 1)
		k.gemvInc(true, m-i-1, i, -1, x[i+1:], ldx, x[i*ldx:], 1, 1, xc, 1)
		scal(taup[i], xc[:m-i-1])
		// Update A(i+1:m,i).
		k.gemvInc(true, m-i-1, i, -1, a[i+1:], lda, y[i:], ldy, 1, a[ie:], 1)
		k.gemvInc(true, m-i-1, i+1, -1, x[i+1:], ldx, a[i*lda:], 1, 1, a[ie:], 1)
		// Q(i) annihilates A(i+2:m,i).
		tauq[i] = Larfg(m-i-1, &a[ie], a[min(i+2, m-1)+i*lda:], 1)
		e[i] = a[ie]
		a[ie] = 1
		yc := y[i+1+i*ldy:]
		// Y(i+1:n,i).
		k.gemvInc(false, m-i-1, n-i-1, 1, a[i+1+(i+1)*lda:], lda, a[ie:], 1, 0, yc, 1)
		k.gemvInc(false, m-i-1, i, 1, a[i+1:], lda, a[ie:], 1, 0, y[i*ldy:], 1)
		k.gemvInc(true, n-i-1, i, -1, y[i+1:], ldy, y[i*ldy:], 1, 1, yc, 1)
		k.gemvInc(false, m-i-1, i+1, 1, x[i+1:], ldx, a[ie:], 1, 0, y[i*ldy:], 1)
		k.gemvInc(false, i+1, n-i-1, -1, a[(i+1)*lda:], lda, y[i*ldy:], 1, 1, yc, 1)
		scal(tauq[i], yc[:n-i-1])
	}
}

// Gebrd is xGEBRD: the blocked reduction to bidiagonal form, panels of nb (Labrd
// and two matrix products) while more than nx rows and columns remain, Gebd2 for
// the rest. min(m, n) > 0.
func Gebrd[T Float](k *Kern[T], nb, nx, m, n int, a []T, lda int, d, e, tauq, taup []T) {
	minmn := min(m, n)
	cross := minmn
	if nb > 1 && nb < minmn {
		cross = max(nb, nx)
	}
	var x, y []T
	if cross < minmn {
		x, y = make([]T, m*nb), make([]T, n*nb)
	}
	i := 0
	for ; i < minmn-cross; i += nb {
		ii := i + i*lda
		Labrd(k, m-i, n-i, nb, a[ii:], lda, d[i:], e[i:], tauq[i:], taup[i:], x, m, y, n)
		rest := a[i+nb+(i+nb)*lda:]
		k.gemm(true, false, m-i-nb, n-i-nb, nb, -1, a[i+nb+i*lda:], lda, y[nb:], n, 1, rest, lda)
		k.gemm(true, true, m-i-nb, n-i-nb, nb, -1, x[nb:], m, a[i+(i+nb)*lda:], lda, 1, rest, lda)
		// Copy the diagonals of B back into A.
		for j := i; j < i+nb; j++ {
			a[j+j*lda] = d[j]
			if m >= n {
				a[j+(j+1)*lda] = e[j]
			} else {
				a[j+1+j*lda] = e[j]
			}
		}
	}
	Gebd2(k, m-i, n-i, a[i+i*lda:], lda, d[i:], e[i:], tauq[i:], taup[i:])
}
