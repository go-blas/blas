package ref

import "math"

// laruvMM is the table MM of dlaruv.f/slaruv.f (Reference-LAPACK 3.12.0): row i
// holds the 12-bit limbs, most significant first, of a**i mod 2**48 for the
// multiplier a = 33952834046453, so that a seed can be advanced by i steps at
// once (TestLaruvTable checks every row against math/big).
var laruvMM = [128][4]int{
	{494, 322, 2508, 2549},
	{2637, 789, 3754, 1145},
	{255, 1440, 1766, 2253},
	{2008, 752, 3572, 305},
	{1253, 2859, 2893, 3301},
	{3344, 123, 307, 1065},
	{4084, 1848, 1297, 3133},
	{1739, 643, 3966, 2913},
	{3143, 2405, 758, 3285},
	{3468, 2638, 2598, 1241},
	{688, 2344, 3406, 1197},
	{1657, 46, 2922, 3729},
	{1238, 3814, 1038, 2501},
	{3166, 913, 2934, 1673},
	{1292, 3649, 2091, 541},
	{3422, 339, 2451, 2753},
	{1270, 3808, 1580, 949},
	{2016, 822, 1958, 2361},
	{154, 2832, 2055, 1165},
	{2862, 3078, 1507, 4081},
	{697, 3633, 1078, 2725},
	{1706, 2970, 3273, 3305},
	{491, 637, 17, 3069},
	{931, 2249, 854, 3617},
	{1444, 2081, 2916, 3733},
	{444, 4019, 3971, 409},
	{3577, 1478, 2889, 2157},
	{3944, 242, 3831, 1361},
	{2184, 481, 2621, 3973},
	{1661, 2075, 1541, 1865},
	{3482, 4058, 893, 2525},
	{657, 622, 736, 1409},
	{3023, 3376, 3992, 3445},
	{3618, 812, 787, 3577},
	{1267, 234, 2125, 77},
	{1828, 641, 2364, 3761},
	{164, 4005, 2460, 2149},
	{3798, 1122, 257, 1449},
	{3087, 3135, 1574, 3005},
	{2400, 2640, 3912, 225},
	{2870, 2302, 1216, 85},
	{3876, 40, 3248, 3673},
	{1905, 1832, 3401, 3117},
	{1593, 2247, 2124, 3089},
	{1797, 2034, 2762, 1349},
	{1234, 2637, 149, 2057},
	{3460, 1287, 2245, 413},
	{328, 1691, 166, 65},
	{2861, 496, 466, 1845},
	{1950, 1597, 4018, 697},
	{617, 2394, 1399, 3085},
	{2070, 2584, 190, 3441},
	{3331, 1843, 2879, 1573},
	{769, 336, 153, 3689},
	{1558, 1472, 2320, 2941},
	{2412, 2407, 18, 929},
	{2800, 433, 712, 533},
	{189, 2096, 2159, 2841},
	{287, 1761, 2318, 4077},
	{2045, 2810, 2091, 721},
	{1227, 566, 3443, 2821},
	{2838, 442, 1510, 2249},
	{209, 41, 449, 2397},
	{2770, 1238, 1956, 2817},
	{3654, 1086, 2201, 245},
	{3993, 603, 3137, 1913},
	{192, 840, 3399, 1997},
	{2253, 3168, 1321, 3121},
	{3491, 1499, 2271, 997},
	{2889, 1084, 3667, 1833},
	{2857, 3438, 2703, 2877},
	{2094, 2408, 629, 1633},
	{1818, 1589, 2365, 981},
	{688, 2391, 2431, 2009},
	{1407, 288, 1113, 941},
	{634, 26, 3922, 2449},
	{3231, 512, 2554, 197},
	{815, 1456, 184, 2441},
	{3524, 171, 2099, 285},
	{1914, 1677, 3228, 1473},
	{516, 2657, 4012, 2741},
	{164, 2270, 1921, 3129},
	{303, 2587, 3452, 909},
	{2144, 2961, 3901, 2801},
	{3480, 1970, 572, 421},
	{119, 1817, 3309, 4073},
	{3357, 676, 3171, 2813},
	{837, 1410, 817, 2337},
	{2826, 3723, 3039, 1429},
	{2332, 2803, 1696, 1177},
	{2089, 3185, 1256, 1901},
	{3780, 184, 3715, 81},
	{1700, 663, 2077, 1669},
	{3712, 499, 3019, 2633},
	{150, 3784, 1497, 2269},
	{2000, 1631, 1101, 129},
	{3375, 1925, 717, 1141},
	{1621, 3912, 51, 249},
	{3090, 1398, 981, 3917},
	{3765, 1349, 1978, 2481},
	{1149, 1441, 1813, 3941},
	{3146, 2224, 3881, 2217},
	{33, 2411, 76, 2749},
	{3082, 1907, 3846, 3041},
	{2741, 3192, 3694, 1877},
	{359, 2786, 1682, 345},
	{3316, 382, 124, 2861},
	{1749, 37, 1660, 1809},
	{185, 759, 3997, 3141},
	{2784, 2948, 479, 2825},
	{2202, 1862, 1141, 157},
	{2199, 3802, 886, 2881},
	{1364, 2423, 3514, 3637},
	{1244, 2051, 1301, 1465},
	{2020, 2295, 3604, 2829},
	{3160, 1332, 1888, 2161},
	{2785, 1832, 1836, 3365},
	{2772, 2405, 1990, 361},
	{1217, 3638, 2058, 2685},
	{1822, 3661, 692, 3745},
	{1245, 327, 1194, 2325},
	{2252, 3660, 20, 3609},
	{3904, 716, 3285, 3821},
	{2774, 1842, 2046, 3537},
	{997, 3987, 2107, 517},
	{2573, 1368, 3508, 3017},
	{1148, 1848, 3525, 2141},
	{545, 2366, 3801, 1537},
}

// Laruv is xLARUV: min(n, 128) uniform (0,1) numbers into x, from the 48-bit linear congruential generator whose state is the four
// 12-bit limbs seed (each in [0, 4095], seed[3] odd), which it advances to the
// state after the last number. The i-th number is the generator i steps ahead of
// the seed, so a call never depends on how a longer request was cut. n < 1
// leaves seed alone. The conversion to T is the reference's, each operation
// rounded to T (a result that rounds to exactly 1 is drawn again from the seed
// moved by 2 in every limb, as the reference does).
func Laruv[T Float](seed *[4]int, n int, x []T) {
	const ipw2 = 4096
	var r T = 1.0 / ipw2
	if n < 1 {
		return
	}
	i1, i2, i3, i4 := seed[0], seed[1], seed[2], seed[3]
	var it1, it2, it3, it4 int
	for i := 0; i < min(n, len(laruvMM)); i++ {
		mm := &laruvMM[i]
		for {
			// Multiply the seed by the i-th power of the multiplier modulo 2**48.
			it4 = i4 * mm[3]
			it3 = it4 / ipw2
			it4 -= ipw2 * it3
			it3 += i3*mm[3] + i4*mm[2]
			it2 = it3 / ipw2
			it3 -= ipw2 * it2
			it2 += i2*mm[3] + i3*mm[2] + i4*mm[1]
			it1 = it2 / ipw2
			it2 -= ipw2 * it1
			it1 += i1*mm[3] + i2*mm[2] + i3*mm[1] + i4*mm[0]
			it1 %= ipw2
			// Convert the 48-bit integer to a number in (0,1), operation by operation.
			v := T(r * (T(it1) + T(r*(T(it2)+T(r*(T(it3)+T(r*T(it4))))))))
			x[i] = v
			if v != 1 {
				break
			}
			// The first bits were all ones and v rounded to exactly 1: draw again.
			i1 += 2
			i2 += 2
			i3 += 2
			i4 += 2
		}
	}
	seed[0], seed[1], seed[2], seed[3] = it1, it2, it3, it4
}

// Larnv is xLARNV: n random numbers into x[:n] from the distribution idist
// (1 uniform (0,1), 2 uniform (-1,1), 3 normal (0,1)), advancing seed. Any other
// idist draws the numbers and leaves x alone, as the reference does. Numbers are
// drawn 64 at a time (128 for idist 3 and its pairs), so the sequence depends only
// on seed.
func Larnv[T Float](idist int, seed *[4]int, n int, x []T) {
	const lv = 128
	const twopi = 6.28318530717958647692528676655900576839
	var u [lv]T
	for iv := 0; iv < n; iv += lv / 2 {
		il := min(lv/2, n-iv)
		il2 := il
		if idist == 3 {
			il2 = 2 * il
		}
		Laruv(seed, il2, u[:])
		switch idist {
		case 1:
			copy(x[iv:iv+il], u[:il])
		case 2:
			for i := 0; i < il; i++ {
				x[iv+i] = T(2*u[i]) - 1
			}
		case 3:
			for i := 0; i < il; i++ {
				m := T(math.Log(float64(u[2*i])))
				s := sqrt(T(-2 * m))
				c := T(math.Cos(float64(T(T(twopi) * u[2*i+1]))))
				x[iv+i] = T(s * c)
			}
		}
	}
}
