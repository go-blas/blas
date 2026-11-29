package ref

import (
	"math"
	"math/big"
	"testing"
)

// laruvMult is the multiplier of the generator of dlaruv.f, 33952834046453.
const laruvMult = 33952834046453

func pow48() *big.Int { return new(big.Int).Lsh(big.NewInt(1), 48) }

// limbs48 returns the four 12-bit limbs, most significant first, of v mod 2**48.
func limbs48(v *big.Int) [4]int {
	v = new(big.Int).Mod(v, pow48())
	var l [4]int
	for i := 3; i >= 0; i-- {
		l[i] = int(new(big.Int).And(v, big.NewInt(4095)).Int64())
		v.Rsh(v, 12)
	}
	return l
}

func fromLimbs(l [4]int) *big.Int {
	v := new(big.Int)
	for _, x := range l {
		v.Lsh(v, 12)
		v.Add(v, big.NewInt(int64(x)))
	}
	return v
}

// TestLaruvTable checks the 128 rows of MM against the definition: row i holds
// the limbs of a**i mod 2**48.
func TestLaruvTable(t *testing.T) {
	p := big.NewInt(1)
	for i := 0; i < len(laruvMM); i++ {
		p.Mul(p, big.NewInt(laruvMult))
		p.Mod(p, pow48())
		if got := limbs48(p); got != laruvMM[i] {
			t.Fatalf("row %d: table %v, a**%d mod 2**48 = %v", i+1, laruvMM[i], i+1, got)
		}
	}
}

// laruvModel is the uniform number of the i-th step from a seed, exactly: the
// 48-bit state a**i * seed mod 2**48 over 2**48.
func laruvModel(seed *big.Int, i int) (*big.Int, *big.Float) {
	st := new(big.Int).Mul(seed, new(big.Int).Exp(big.NewInt(laruvMult), big.NewInt(int64(i)), pow48()))
	st.Mod(st, pow48())
	return st, new(big.Float).SetPrec(64).Quo(new(big.Float).SetPrec(64).SetInt(st), new(big.Float).SetPrec(64).SetInt(pow48()))
}

func TestLaruvMatchesModel(t *testing.T) {
	t.Run("float64", laruvModelCheck[float64])
	t.Run("float32", laruvModelCheck[float32])
}

func laruvModelCheck[T Float](t *testing.T) {
	for _, n := range []int{1, 2, 17, 128, 200} {
		seed := [4]int{1, 3, 5, 7}
		x := make([]T, 200)
		Laruv(&seed, n, x)
		s0 := fromLimbs([4]int{1, 3, 5, 7})
		last := min(n, 128)
		for i := 1; i <= last; i++ {
			_, want := laruvModel(s0, i)
			w, _ := want.Float64()
			if got := float64(x[i-1]); math.Abs(got-w) > 1.0/(1<<24) || (bits64[T]() && got != w) {
				t.Fatalf("n=%d x[%d] = %v, want %v", n, i-1, got, w)
			}
		}
		st, _ := laruvModel(s0, last)
		if seed != limbs48(st) {
			t.Fatalf("n=%d: seed after %v, want %v", n, seed, limbs48(st))
		}
		if n < 128 && x[n] != 0 {
			t.Fatalf("n=%d: wrote beyond", n)
		}
	}
	// n < 1 leaves the seed alone.
	seed := [4]int{9, 8, 7, 5}
	Laruv(&seed, 0, []T(nil))
	if seed != [4]int{9, 8, 7, 5} {
		t.Fatalf("n=0 changed the seed: %v", seed)
	}
}

// TestLaruvRetry: a seed whose first number is 1 - 2**-48 rounds to exactly 1 in
// single precision, so the reference draws again from the seed moved by 2 in every
// limb; in double precision it is exact and is kept.
func TestLaruvRetry(t *testing.T) {
	// seed * a mod 2**48 = 2**48 - 1.
	inv := new(big.Int).ModInverse(big.NewInt(laruvMult), pow48())
	s := new(big.Int).Mul(new(big.Int).Sub(pow48(), big.NewInt(1)), inv)
	seed := limbs48(s)

	var x64 [1]float64
	s64 := seed
	Laruv(&s64, 1, x64[:])
	if x64[0] != 1-math.Ldexp(1, -48) {
		t.Fatalf("float64: %v", x64[0])
	}

	var x32 [1]float32
	s32 := seed
	Laruv(&s32, 1, x32[:])
	// The model of the retry: limbs +2 (not normalized), same multiplier.
	moved := fromLimbs(seed)
	moved.Add(moved, new(big.Int).Mul(big.NewInt(2), fromLimbs([4]int{1, 1, 1, 1})))
	st, want := laruvModel(moved, 1)
	w, _ := want.Float32()
	if x32[0] == 1 || x32[0] != w {
		t.Fatalf("float32 retry: got %v, want %v", x32[0], w)
	}
	if s32 != limbs48(st) {
		t.Fatalf("float32 retry: seed %v, want %v", s32, limbs48(st))
	}
}

func TestLarnv(t *testing.T) {
	t.Run("float64", larnvCheck[float64])
	t.Run("float32", larnvCheck[float32])
}

func larnvCheck[T Float](t *testing.T) {
	// Uniform (0,1) and (-1,1): the same stream, cut at 64 as the reference does.
	for _, n := range []int{0, 1, 63, 64, 65, 200} {
		sa, sb, sc := [4]int{1, 1, 1, 1}, [4]int{1, 1, 1, 1}, [4]int{1, 1, 1, 1}
		x1, x2 := make([]T, n), make([]T, n)
		Larnv(1, &sa, n, x1)
		Larnv(2, &sb, n, x2)
		want := make([]T, n)
		for iv := 0; iv < n; iv += 64 {
			il := min(64, n-iv)
			Laruv(&sc, il, want[iv:iv+il])
		}
		for i := range want {
			if x1[i] != want[i] || x2[i] != T(2*want[i])-1 {
				t.Fatalf("n=%d i=%d: %v %v, want %v", n, i, x1[i], x2[i], want[i])
			}
		}
		if sa != sc || sb != sc {
			t.Fatalf("n=%d: seeds %v %v %v", n, sa, sb, sc)
		}
	}
	// Normal (0,1): Box-Muller of pairs of uniforms, 64 pairs at a time.
	n := 300
	seed, su := [4]int{1, 1, 1, 1}, [4]int{1, 1, 1, 1}
	x := make([]T, n)
	Larnv(3, &seed, n, x)
	var sum, sq float64
	for iv := 0; iv < n; iv += 64 {
		il := min(64, n-iv)
		u := make([]T, 2*il)
		Laruv(&su, 2*il, u)
		for i := 0; i < il; i++ {
			w := math.Sqrt(-2*math.Log(float64(u[2*i]))) * math.Cos(2*math.Pi*float64(u[2*i+1]))
			if got := float64(x[iv+i]); math.Abs(got-w) > 1e-5*(1+math.Abs(w)) {
				t.Fatalf("normal %d: %v, want %v", iv+i, got, w)
			}
		}
	}
	if seed != su {
		t.Fatalf("normal: seed %v, want %v", seed, su)
	}
	big := make([]T, 20000)
	sd := [4]int{3, 5, 7, 9}
	Larnv(3, &sd, len(big), big)
	for _, v := range big {
		sum += float64(v)
		sq += float64(v) * float64(v)
	}
	mean, vr := sum/float64(len(big)), sq/float64(len(big))
	if math.Abs(mean) > 0.05 || math.Abs(vr-1) > 0.08 {
		t.Fatalf("normal sample: mean %v, second moment %v", mean, vr)
	}
	// An unknown distribution leaves x alone and still advances the seed.
	sd1, sd4 := [4]int{1, 1, 1, 1}, [4]int{1, 1, 1, 1}
	y := []T{7, 7, 7}
	Larnv(4, &sd4, 3, y)
	Larnv(1, &sd1, 3, make([]T, 3))
	if y[0] != 7 || y[1] != 7 || y[2] != 7 || sd1 != sd4 {
		t.Fatalf("idist 4: %v, seed %v want %v", y, sd4, sd1)
	}
}
