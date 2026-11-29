package ref

import "testing"

// noPanic runs f, turning a panic into a test failure that names the call: the
// degenerate-size guards below are asserted by what they leave untouched, not left
// to a crash of the code behind them.
func noPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("%s did not return normally on a degenerate size", name)
		}
	}()
	f()
}

func TestDegenerateSizes(t *testing.T) {
	t.Run("float64", degenerateSizes[float64])
	t.Run("float32", degenerateSizes[float32])
}

func degenerateSizes[T Float](t *testing.T) {
	// Lagtf, n = 0: nothing is read and nothing written, even with data present.
	a, in := []T{5}, []int{7}
	noPanic(t, "Lagtf n=0", func() { Lagtf(0, a, 2, nil, nil, 0, nil, in) })
	if a[0] != 5 || in[0] != 7 {
		t.Fatalf("Lagtf n=0 wrote: %v %v", a, in)
	}
	// Lagtf, n = 1: only a[0] and in[0] are touched; b, c, d are not read.
	a, in = []T{5}, []int{7}
	b, c, d := []T{9}, []T{9}, []T{9}
	noPanic(t, "Lagtf n=1", func() { Lagtf(1, a, 2, b, c, 0, d, in) })
	if a[0] != 3 || in[0] != 0 || b[0] != 9 || c[0] != 9 || d[0] != 9 {
		t.Fatalf("Lagtf n=1: a %v in %v b %v c %v d %v", a, in, b, c, d)
	}
	// Lagts, n = 0 with a default tolerance requested: tol comes back as given.
	noPanic(t, "Lagts n=0", func() {
		if tol, info := Lagts[T](-1, 0, nil, nil, nil, nil, nil, nil, 0); tol != 0 || info != 0 {
			t.Fatalf("Lagts n=0: %v %d", tol, info)
		}
	})
	// Stebz, n = 0: no eigenvalue, no block, nothing written.
	w, ib, is := []T{3}, []int{4}, []int{5}
	noPanic(t, "Stebz n=0", func() {
		m, ns, info := Stebz[T](1, false, 0, 0, 0, 0, 0, 0, nil, nil, w, ib, is)
		if m != 0 || ns != 0 || info != 0 {
			t.Fatalf("Stebz n=0: %d %d %d", m, ns, info)
		}
	})
	if w[0] != 3 || ib[0] != 4 || is[0] != 5 {
		t.Fatalf("Stebz n=0 wrote: %v %v %v", w, ib, is)
	}
	// Stein, n = 0 and m = 0: success, z and ifail untouched.
	z, f := []T{7, 7, 7}, []int{8, 8, 8}
	noPanic(t, "Stein n=0", func() {
		if info := Stein(0, nil, nil, 0, nil, nil, nil, z, 1, f); info != 0 {
			t.Fatalf("Stein n=0: %d", info)
		}
	})
	noPanic(t, "Stein m=0", func() {
		if info := Stein(3, []T{1, 2, 3}, []T{1, 1}, 0, nil, nil, nil, z, 3, f); info != 0 {
			t.Fatalf("Stein m=0: %d", info)
		}
	})
	for i := range z {
		if z[i] != 7 || f[i] != 8 {
			t.Fatalf("Stein m=0 wrote: z %v ifail %v", z, f)
		}
	}
}
