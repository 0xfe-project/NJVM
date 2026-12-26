package main

import "fmt"

func fn_0(a, b, n uint64) uint64 {
	x := a ^ 13
	y := b + 29
	z := (a + b) ^ 7
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 2) ^ (i * 1000003)
		if (t & 3) == 0 {
			x = (x + t + 13) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 29
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 7
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_1(a, b, n uint64) uint64 {
	x := a ^ 50
	y := b + 82
	z := (a + b) ^ 14
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 5) ^ (i * 1000100)
		if (t & 3) == 0 {
			x = (x + t + 50) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 82
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 14
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_2(a, b, n uint64) uint64 {
	x := a ^ 87
	y := b + 135
	z := (a + b) ^ 21
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 8) ^ (i * 1000197)
		if (t & 3) == 0 {
			x = (x + t + 87) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 135
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 21
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_3(a, b, n uint64) uint64 {
	x := a ^ 124
	y := b + 188
	z := (a + b) ^ 28
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 11) ^ (i * 1000294)
		if (t & 3) == 0 {
			x = (x + t + 124) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 188
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 28
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_4(a, b, n uint64) uint64 {
	x := a ^ 161
	y := b + 241
	z := (a + b) ^ 35
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 3) ^ (i * 1000391)
		if (t & 3) == 0 {
			x = (x + t + 161) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 241
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 35
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_5(a, b, n uint64) uint64 {
	x := a ^ 198
	y := b + 38
	z := (a + b) ^ 42
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 6) ^ (i * 1000488)
		if (t & 3) == 0 {
			x = (x + t + 198) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 38
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 42
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_6(a, b, n uint64) uint64 {
	x := a ^ 235
	y := b + 91
	z := (a + b) ^ 49
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 9) ^ (i * 1000585)
		if (t & 3) == 0 {
			x = (x + t + 235) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 91
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 49
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_7(a, b, n uint64) uint64 {
	x := a ^ 16
	y := b + 144
	z := (a + b) ^ 56
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 12) ^ (i * 1000682)
		if (t & 3) == 0 {
			x = (x + t + 16) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 144
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 56
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_8(a, b, n uint64) uint64 {
	x := a ^ 53
	y := b + 197
	z := (a + b) ^ 63
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 4) ^ (i * 1000779)
		if (t & 3) == 0 {
			x = (x + t + 53) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 197
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 63
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_9(a, b, n uint64) uint64 {
	x := a ^ 90
	y := b + 250
	z := (a + b) ^ 6
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 7) ^ (i * 1000876)
		if (t & 3) == 0 {
			x = (x + t + 90) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 250
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 6
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_10(a, b, n uint64) uint64 {
	x := a ^ 127
	y := b + 47
	z := (a + b) ^ 13
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 10) ^ (i * 1000973)
		if (t & 3) == 0 {
			x = (x + t + 127) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 47
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 13
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_11(a, b, n uint64) uint64 {
	x := a ^ 164
	y := b + 100
	z := (a + b) ^ 20
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 2) ^ (i * 1001070)
		if (t & 3) == 0 {
			x = (x + t + 164) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 100
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 20
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_12(a, b, n uint64) uint64 {
	x := a ^ 201
	y := b + 153
	z := (a + b) ^ 27
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 5) ^ (i * 1001167)
		if (t & 3) == 0 {
			x = (x + t + 201) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 153
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 27
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_13(a, b, n uint64) uint64 {
	x := a ^ 238
	y := b + 206
	z := (a + b) ^ 34
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 8) ^ (i * 1001264)
		if (t & 3) == 0 {
			x = (x + t + 238) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 206
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 34
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_14(a, b, n uint64) uint64 {
	x := a ^ 19
	y := b + 3
	z := (a + b) ^ 41
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 11) ^ (i * 1001361)
		if (t & 3) == 0 {
			x = (x + t + 19) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 3
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 41
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_15(a, b, n uint64) uint64 {
	x := a ^ 56
	y := b + 56
	z := (a + b) ^ 48
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 3) ^ (i * 1001458)
		if (t & 3) == 0 {
			x = (x + t + 56) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 56
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 48
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_16(a, b, n uint64) uint64 {
	x := a ^ 93
	y := b + 109
	z := (a + b) ^ 55
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 6) ^ (i * 1001555)
		if (t & 3) == 0 {
			x = (x + t + 93) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 109
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 55
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_17(a, b, n uint64) uint64 {
	x := a ^ 130
	y := b + 162
	z := (a + b) ^ 62
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 9) ^ (i * 1001652)
		if (t & 3) == 0 {
			x = (x + t + 130) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 162
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 62
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_18(a, b, n uint64) uint64 {
	x := a ^ 167
	y := b + 215
	z := (a + b) ^ 5
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 12) ^ (i * 1001749)
		if (t & 3) == 0 {
			x = (x + t + 167) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 215
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 5
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_19(a, b, n uint64) uint64 {
	x := a ^ 204
	y := b + 12
	z := (a + b) ^ 12
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 4) ^ (i * 1001846)
		if (t & 3) == 0 {
			x = (x + t + 204) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 12
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 12
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_20(a, b, n uint64) uint64 {
	x := a ^ 241
	y := b + 65
	z := (a + b) ^ 19
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 7) ^ (i * 1001943)
		if (t & 3) == 0 {
			x = (x + t + 241) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 65
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 19
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_21(a, b, n uint64) uint64 {
	x := a ^ 22
	y := b + 118
	z := (a + b) ^ 26
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 10) ^ (i * 1002040)
		if (t & 3) == 0 {
			x = (x + t + 22) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 118
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 26
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_22(a, b, n uint64) uint64 {
	x := a ^ 59
	y := b + 171
	z := (a + b) ^ 33
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 2) ^ (i * 1002137)
		if (t & 3) == 0 {
			x = (x + t + 59) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 171
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 33
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_23(a, b, n uint64) uint64 {
	x := a ^ 96
	y := b + 224
	z := (a + b) ^ 40
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 5) ^ (i * 1002234)
		if (t & 3) == 0 {
			x = (x + t + 96) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 224
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 40
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_24(a, b, n uint64) uint64 {
	x := a ^ 133
	y := b + 21
	z := (a + b) ^ 47
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 8) ^ (i * 1002331)
		if (t & 3) == 0 {
			x = (x + t + 133) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 21
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 47
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_25(a, b, n uint64) uint64 {
	x := a ^ 170
	y := b + 74
	z := (a + b) ^ 54
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 11) ^ (i * 1002428)
		if (t & 3) == 0 {
			x = (x + t + 170) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 74
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 54
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_26(a, b, n uint64) uint64 {
	x := a ^ 207
	y := b + 127
	z := (a + b) ^ 61
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 3) ^ (i * 1002525)
		if (t & 3) == 0 {
			x = (x + t + 207) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 127
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 61
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_27(a, b, n uint64) uint64 {
	x := a ^ 244
	y := b + 180
	z := (a + b) ^ 4
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 6) ^ (i * 1002622)
		if (t & 3) == 0 {
			x = (x + t + 244) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 180
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 4
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_28(a, b, n uint64) uint64 {
	x := a ^ 25
	y := b + 233
	z := (a + b) ^ 11
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 9) ^ (i * 1002719)
		if (t & 3) == 0 {
			x = (x + t + 25) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 233
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 11
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_29(a, b, n uint64) uint64 {
	x := a ^ 62
	y := b + 30
	z := (a + b) ^ 18
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 12) ^ (i * 1002816)
		if (t & 3) == 0 {
			x = (x + t + 62) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 30
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 18
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_30(a, b, n uint64) uint64 {
	x := a ^ 99
	y := b + 83
	z := (a + b) ^ 25
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 4) ^ (i * 1002913)
		if (t & 3) == 0 {
			x = (x + t + 99) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 83
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 25
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_31(a, b, n uint64) uint64 {
	x := a ^ 136
	y := b + 136
	z := (a + b) ^ 32
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 7) ^ (i * 1003010)
		if (t & 3) == 0 {
			x = (x + t + 136) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 136
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 32
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_32(a, b, n uint64) uint64 {
	x := a ^ 173
	y := b + 189
	z := (a + b) ^ 39
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 10) ^ (i * 1003107)
		if (t & 3) == 0 {
			x = (x + t + 173) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 189
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 39
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_33(a, b, n uint64) uint64 {
	x := a ^ 210
	y := b + 242
	z := (a + b) ^ 46
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 2) ^ (i * 1003204)
		if (t & 3) == 0 {
			x = (x + t + 210) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 242
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 46
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_34(a, b, n uint64) uint64 {
	x := a ^ 247
	y := b + 39
	z := (a + b) ^ 53
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 5) ^ (i * 1003301)
		if (t & 3) == 0 {
			x = (x + t + 247) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 39
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 53
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_35(a, b, n uint64) uint64 {
	x := a ^ 28
	y := b + 92
	z := (a + b) ^ 60
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 8) ^ (i * 1003398)
		if (t & 3) == 0 {
			x = (x + t + 28) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 92
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 60
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_36(a, b, n uint64) uint64 {
	x := a ^ 65
	y := b + 145
	z := (a + b) ^ 3
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 11) ^ (i * 1003495)
		if (t & 3) == 0 {
			x = (x + t + 65) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 145
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 3
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_37(a, b, n uint64) uint64 {
	x := a ^ 102
	y := b + 198
	z := (a + b) ^ 10
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 3) ^ (i * 1003592)
		if (t & 3) == 0 {
			x = (x + t + 102) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 198
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 10
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_38(a, b, n uint64) uint64 {
	x := a ^ 139
	y := b + 251
	z := (a + b) ^ 17
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 6) ^ (i * 1003689)
		if (t & 3) == 0 {
			x = (x + t + 139) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 251
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 17
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_39(a, b, n uint64) uint64 {
	x := a ^ 176
	y := b + 48
	z := (a + b) ^ 24
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 9) ^ (i * 1003786)
		if (t & 3) == 0 {
			x = (x + t + 176) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 48
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 24
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_40(a, b, n uint64) uint64 {
	x := a ^ 213
	y := b + 101
	z := (a + b) ^ 31
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 12) ^ (i * 1003883)
		if (t & 3) == 0 {
			x = (x + t + 213) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 101
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 31
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_41(a, b, n uint64) uint64 {
	x := a ^ 250
	y := b + 154
	z := (a + b) ^ 38
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 4) ^ (i * 1003980)
		if (t & 3) == 0 {
			x = (x + t + 250) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 154
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 38
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_42(a, b, n uint64) uint64 {
	x := a ^ 31
	y := b + 207
	z := (a + b) ^ 45
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 7) ^ (i * 1004077)
		if (t & 3) == 0 {
			x = (x + t + 31) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 207
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 45
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_43(a, b, n uint64) uint64 {
	x := a ^ 68
	y := b + 4
	z := (a + b) ^ 52
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 10) ^ (i * 1004174)
		if (t & 3) == 0 {
			x = (x + t + 68) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 4
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 52
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_44(a, b, n uint64) uint64 {
	x := a ^ 105
	y := b + 57
	z := (a + b) ^ 59
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 2) ^ (i * 1004271)
		if (t & 3) == 0 {
			x = (x + t + 105) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 57
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 59
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_45(a, b, n uint64) uint64 {
	x := a ^ 142
	y := b + 110
	z := (a + b) ^ 2
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 5) ^ (i * 1004368)
		if (t & 3) == 0 {
			x = (x + t + 142) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 110
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 2
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_46(a, b, n uint64) uint64 {
	x := a ^ 179
	y := b + 163
	z := (a + b) ^ 9
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 8) ^ (i * 1004465)
		if (t & 3) == 0 {
			x = (x + t + 179) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 163
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 9
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_47(a, b, n uint64) uint64 {
	x := a ^ 216
	y := b + 216
	z := (a + b) ^ 16
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 11) ^ (i * 1004562)
		if (t & 3) == 0 {
			x = (x + t + 216) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 216
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 16
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_48(a, b, n uint64) uint64 {
	x := a ^ 253
	y := b + 13
	z := (a + b) ^ 23
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 3) ^ (i * 1004659)
		if (t & 3) == 0 {
			x = (x + t + 253) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 13
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 23
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_49(a, b, n uint64) uint64 {
	x := a ^ 34
	y := b + 66
	z := (a + b) ^ 30
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 6) ^ (i * 1004756)
		if (t & 3) == 0 {
			x = (x + t + 34) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 66
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 30
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_50(a, b, n uint64) uint64 {
	x := a ^ 71
	y := b + 119
	z := (a + b) ^ 37
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 9) ^ (i * 1004853)
		if (t & 3) == 0 {
			x = (x + t + 71) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 119
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 37
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_51(a, b, n uint64) uint64 {
	x := a ^ 108
	y := b + 172
	z := (a + b) ^ 44
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 12) ^ (i * 1004950)
		if (t & 3) == 0 {
			x = (x + t + 108) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 172
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 44
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_52(a, b, n uint64) uint64 {
	x := a ^ 145
	y := b + 225
	z := (a + b) ^ 51
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 4) ^ (i * 1005047)
		if (t & 3) == 0 {
			x = (x + t + 145) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 225
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 51
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_53(a, b, n uint64) uint64 {
	x := a ^ 182
	y := b + 22
	z := (a + b) ^ 58
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 7) ^ (i * 1005144)
		if (t & 3) == 0 {
			x = (x + t + 182) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 22
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 58
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_54(a, b, n uint64) uint64 {
	x := a ^ 219
	y := b + 75
	z := (a + b) ^ 1
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 10) ^ (i * 1005241)
		if (t & 3) == 0 {
			x = (x + t + 219) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 75
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 1
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_55(a, b, n uint64) uint64 {
	x := a ^ 0
	y := b + 128
	z := (a + b) ^ 8
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 2) ^ (i * 1005338)
		if (t & 3) == 0 {
			x = (x + t + 0) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 128
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 8
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_56(a, b, n uint64) uint64 {
	x := a ^ 37
	y := b + 181
	z := (a + b) ^ 15
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 5) ^ (i * 1005435)
		if (t & 3) == 0 {
			x = (x + t + 37) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 181
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 15
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_57(a, b, n uint64) uint64 {
	x := a ^ 74
	y := b + 234
	z := (a + b) ^ 22
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 8) ^ (i * 1005532)
		if (t & 3) == 0 {
			x = (x + t + 74) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 234
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 22
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_58(a, b, n uint64) uint64 {
	x := a ^ 111
	y := b + 31
	z := (a + b) ^ 29
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 11) ^ (i * 1005629)
		if (t & 3) == 0 {
			x = (x + t + 111) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 31
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 29
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_59(a, b, n uint64) uint64 {
	x := a ^ 148
	y := b + 84
	z := (a + b) ^ 36
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 3) ^ (i * 1005726)
		if (t & 3) == 0 {
			x = (x + t + 148) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 84
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 36
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_60(a, b, n uint64) uint64 {
	x := a ^ 185
	y := b + 137
	z := (a + b) ^ 43
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 6) ^ (i * 1005823)
		if (t & 3) == 0 {
			x = (x + t + 185) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 137
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 43
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_61(a, b, n uint64) uint64 {
	x := a ^ 222
	y := b + 190
	z := (a + b) ^ 50
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 9) ^ (i * 1005920)
		if (t & 3) == 0 {
			x = (x + t + 222) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 190
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 50
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_62(a, b, n uint64) uint64 {
	x := a ^ 3
	y := b + 243
	z := (a + b) ^ 57
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 12) ^ (i * 1006017)
		if (t & 3) == 0 {
			x = (x + t + 3) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 243
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 57
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_63(a, b, n uint64) uint64 {
	x := a ^ 40
	y := b + 40
	z := (a + b) ^ 0
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 4) ^ (i * 1006114)
		if (t & 3) == 0 {
			x = (x + t + 40) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 40
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 0
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_64(a, b, n uint64) uint64 {
	x := a ^ 77
	y := b + 93
	z := (a + b) ^ 7
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 7) ^ (i * 1006211)
		if (t & 3) == 0 {
			x = (x + t + 77) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 93
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 7
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_65(a, b, n uint64) uint64 {
	x := a ^ 114
	y := b + 146
	z := (a + b) ^ 14
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 10) ^ (i * 1006308)
		if (t & 3) == 0 {
			x = (x + t + 114) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 146
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 14
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_66(a, b, n uint64) uint64 {
	x := a ^ 151
	y := b + 199
	z := (a + b) ^ 21
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 2) ^ (i * 1006405)
		if (t & 3) == 0 {
			x = (x + t + 151) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 199
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 21
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_67(a, b, n uint64) uint64 {
	x := a ^ 188
	y := b + 252
	z := (a + b) ^ 28
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 5) ^ (i * 1006502)
		if (t & 3) == 0 {
			x = (x + t + 188) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 252
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 28
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_68(a, b, n uint64) uint64 {
	x := a ^ 225
	y := b + 49
	z := (a + b) ^ 35
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 8) ^ (i * 1006599)
		if (t & 3) == 0 {
			x = (x + t + 225) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 49
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 35
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_69(a, b, n uint64) uint64 {
	x := a ^ 6
	y := b + 102
	z := (a + b) ^ 42
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 11) ^ (i * 1006696)
		if (t & 3) == 0 {
			x = (x + t + 6) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 102
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 42
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_70(a, b, n uint64) uint64 {
	x := a ^ 43
	y := b + 155
	z := (a + b) ^ 49
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 3) ^ (i * 1006793)
		if (t & 3) == 0 {
			x = (x + t + 43) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 155
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 49
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_71(a, b, n uint64) uint64 {
	x := a ^ 80
	y := b + 208
	z := (a + b) ^ 56
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 6) ^ (i * 1006890)
		if (t & 3) == 0 {
			x = (x + t + 80) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 208
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 56
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_72(a, b, n uint64) uint64 {
	x := a ^ 117
	y := b + 5
	z := (a + b) ^ 63
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 9) ^ (i * 1006987)
		if (t & 3) == 0 {
			x = (x + t + 117) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 5
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 63
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_73(a, b, n uint64) uint64 {
	x := a ^ 154
	y := b + 58
	z := (a + b) ^ 6
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 12) ^ (i * 1007084)
		if (t & 3) == 0 {
			x = (x + t + 154) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 58
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 6
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_74(a, b, n uint64) uint64 {
	x := a ^ 191
	y := b + 111
	z := (a + b) ^ 13
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 4) ^ (i * 1007181)
		if (t & 3) == 0 {
			x = (x + t + 191) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 111
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 13
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_75(a, b, n uint64) uint64 {
	x := a ^ 228
	y := b + 164
	z := (a + b) ^ 20
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 7) ^ (i * 1007278)
		if (t & 3) == 0 {
			x = (x + t + 228) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 164
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 20
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_76(a, b, n uint64) uint64 {
	x := a ^ 9
	y := b + 217
	z := (a + b) ^ 27
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 10) ^ (i * 1007375)
		if (t & 3) == 0 {
			x = (x + t + 9) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 217
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 27
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_77(a, b, n uint64) uint64 {
	x := a ^ 46
	y := b + 14
	z := (a + b) ^ 34
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 2) ^ (i * 1007472)
		if (t & 3) == 0 {
			x = (x + t + 46) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 14
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 34
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_78(a, b, n uint64) uint64 {
	x := a ^ 83
	y := b + 67
	z := (a + b) ^ 41
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 5) ^ (i * 1007569)
		if (t & 3) == 0 {
			x = (x + t + 83) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 67
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 41
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_79(a, b, n uint64) uint64 {
	x := a ^ 120
	y := b + 120
	z := (a + b) ^ 48
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 8) ^ (i * 1007666)
		if (t & 3) == 0 {
			x = (x + t + 120) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 120
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 48
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_80(a, b, n uint64) uint64 {
	x := a ^ 157
	y := b + 173
	z := (a + b) ^ 55
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 11) ^ (i * 1007763)
		if (t & 3) == 0 {
			x = (x + t + 157) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 173
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 55
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_81(a, b, n uint64) uint64 {
	x := a ^ 194
	y := b + 226
	z := (a + b) ^ 62
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 3) ^ (i * 1007860)
		if (t & 3) == 0 {
			x = (x + t + 194) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 226
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 62
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_82(a, b, n uint64) uint64 {
	x := a ^ 231
	y := b + 23
	z := (a + b) ^ 5
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 6) ^ (i * 1007957)
		if (t & 3) == 0 {
			x = (x + t + 231) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 23
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 5
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_83(a, b, n uint64) uint64 {
	x := a ^ 12
	y := b + 76
	z := (a + b) ^ 12
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 9) ^ (i * 1008054)
		if (t & 3) == 0 {
			x = (x + t + 12) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 76
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 12
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_84(a, b, n uint64) uint64 {
	x := a ^ 49
	y := b + 129
	z := (a + b) ^ 19
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 12) ^ (i * 1008151)
		if (t & 3) == 0 {
			x = (x + t + 49) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 129
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 19
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_85(a, b, n uint64) uint64 {
	x := a ^ 86
	y := b + 182
	z := (a + b) ^ 26
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 4) ^ (i * 1008248)
		if (t & 3) == 0 {
			x = (x + t + 86) ^ (z >> 11)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 182
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 26
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_86(a, b, n uint64) uint64 {
	x := a ^ 123
	y := b + 235
	z := (a + b) ^ 33
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 7) ^ (i * 1008345)
		if (t & 3) == 0 {
			x = (x + t + 123) ^ (z >> 3)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 235
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 33
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_87(a, b, n uint64) uint64 {
	x := a ^ 160
	y := b + 32
	z := (a + b) ^ 40
	for i := uint64(0); i < n; i++ {
		t := (x << 10) ^ (y >> 10) ^ (i * 1008442)
		if (t & 3) == 0 {
			x = (x + t + 160) ^ (z >> 10)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 32
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 40
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_88(a, b, n uint64) uint64 {
	x := a ^ 197
	y := b + 85
	z := (a + b) ^ 47
	for i := uint64(0); i < n; i++ {
		t := (x << 11) ^ (y >> 2) ^ (i * 1008539)
		if (t & 3) == 0 {
			x = (x + t + 197) ^ (z >> 2)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 85
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 47
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_89(a, b, n uint64) uint64 {
	x := a ^ 234
	y := b + 138
	z := (a + b) ^ 54
	for i := uint64(0); i < n; i++ {
		t := (x << 12) ^ (y >> 5) ^ (i * 1008636)
		if (t & 3) == 0 {
			x = (x + t + 234) ^ (z >> 9)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 138
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 54
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_90(a, b, n uint64) uint64 {
	x := a ^ 15
	y := b + 191
	z := (a + b) ^ 61
	for i := uint64(0); i < n; i++ {
		t := (x << 13) ^ (y >> 8) ^ (i * 1008733)
		if (t & 3) == 0 {
			x = (x + t + 15) ^ (z >> 1)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 191
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 61
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_91(a, b, n uint64) uint64 {
	x := a ^ 52
	y := b + 244
	z := (a + b) ^ 4
	for i := uint64(0); i < n; i++ {
		t := (x << 1) ^ (y >> 11) ^ (i * 1008830)
		if (t & 3) == 0 {
			x = (x + t + 52) ^ (z >> 8)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 244
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 4
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_92(a, b, n uint64) uint64 {
	x := a ^ 89
	y := b + 41
	z := (a + b) ^ 11
	for i := uint64(0); i < n; i++ {
		t := (x << 2) ^ (y >> 3) ^ (i * 1008927)
		if (t & 3) == 0 {
			x = (x + t + 89) ^ (z >> 15)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 41
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 11
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_93(a, b, n uint64) uint64 {
	x := a ^ 126
	y := b + 94
	z := (a + b) ^ 18
	for i := uint64(0); i < n; i++ {
		t := (x << 3) ^ (y >> 6) ^ (i * 1009024)
		if (t & 3) == 0 {
			x = (x + t + 126) ^ (z >> 7)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 94
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 18
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_94(a, b, n uint64) uint64 {
	x := a ^ 163
	y := b + 147
	z := (a + b) ^ 25
	for i := uint64(0); i < n; i++ {
		t := (x << 4) ^ (y >> 9) ^ (i * 1009121)
		if (t & 3) == 0 {
			x = (x + t + 163) ^ (z >> 14)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 147
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 25
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_95(a, b, n uint64) uint64 {
	x := a ^ 200
	y := b + 200
	z := (a + b) ^ 32
	for i := uint64(0); i < n; i++ {
		t := (x << 5) ^ (y >> 12) ^ (i * 1009218)
		if (t & 3) == 0 {
			x = (x + t + 200) ^ (z >> 6)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 200
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 32
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_96(a, b, n uint64) uint64 {
	x := a ^ 237
	y := b + 253
	z := (a + b) ^ 39
	for i := uint64(0); i < n; i++ {
		t := (x << 6) ^ (y >> 4) ^ (i * 1009315)
		if (t & 3) == 0 {
			x = (x + t + 237) ^ (z >> 13)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 253
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 39
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_97(a, b, n uint64) uint64 {
	x := a ^ 18
	y := b + 50
	z := (a + b) ^ 46
	for i := uint64(0); i < n; i++ {
		t := (x << 7) ^ (y >> 7) ^ (i * 1009412)
		if (t & 3) == 0 {
			x = (x + t + 18) ^ (z >> 5)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 50
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 46
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_98(a, b, n uint64) uint64 {
	x := a ^ 55
	y := b + 103
	z := (a + b) ^ 53
	for i := uint64(0); i < n; i++ {
		t := (x << 8) ^ (y >> 10) ^ (i * 1009509)
		if (t & 3) == 0 {
			x = (x + t + 55) ^ (z >> 12)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 103
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 53
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func fn_99(a, b, n uint64) uint64 {
	x := a ^ 92
	y := b + 156
	z := (a + b) ^ 60
	for i := uint64(0); i < n; i++ {
		t := (x << 9) ^ (y >> 2) ^ (i * 1009606)
		if (t & 3) == 0 {
			x = (x + t + 92) ^ (z >> 4)
		} else if (t & 3) == 1 {
			y = (y ^ t) + (x << 1) + 156
		} else if (t & 3) == 2 {
			z = (z + (t ^ y)) ^ (x >> 2)
		} else {
			x ^= y + 60
			y += z ^ i
			z ^= x + t
		}
	}
	return x ^ (y * 31) ^ (z * 131)
}

func main() {
	var acc uint64 = 0x9e3779b97f4a7c15
	for rep := uint64(0); rep < 200; rep++ {
		acc = fn_0(acc, rep+0, 400)
		acc = fn_1(acc, rep+1, 400)
		acc = fn_2(acc, rep+2, 400)
		acc = fn_3(acc, rep+3, 400)
		acc = fn_4(acc, rep+4, 400)
		acc = fn_5(acc, rep+5, 400)
		acc = fn_6(acc, rep+6, 400)
		acc = fn_7(acc, rep+7, 400)
		acc = fn_8(acc, rep+8, 400)
		acc = fn_9(acc, rep+9, 400)
		acc = fn_10(acc, rep+10, 400)
		acc = fn_11(acc, rep+11, 400)
		acc = fn_12(acc, rep+12, 400)
		acc = fn_13(acc, rep+13, 400)
		acc = fn_14(acc, rep+14, 400)
		acc = fn_15(acc, rep+15, 400)
		acc = fn_16(acc, rep+16, 400)
		acc = fn_17(acc, rep+17, 400)
		acc = fn_18(acc, rep+18, 400)
		acc = fn_19(acc, rep+19, 400)
		acc = fn_20(acc, rep+20, 400)
		acc = fn_21(acc, rep+21, 400)
		acc = fn_22(acc, rep+22, 400)
		acc = fn_23(acc, rep+23, 400)
		acc = fn_24(acc, rep+24, 400)
		acc = fn_25(acc, rep+25, 400)
		acc = fn_26(acc, rep+26, 400)
		acc = fn_27(acc, rep+27, 400)
		acc = fn_28(acc, rep+28, 400)
		acc = fn_29(acc, rep+29, 400)
		acc = fn_30(acc, rep+30, 400)
		acc = fn_31(acc, rep+31, 400)
		acc = fn_32(acc, rep+32, 400)
		acc = fn_33(acc, rep+33, 400)
		acc = fn_34(acc, rep+34, 400)
		acc = fn_35(acc, rep+35, 400)
		acc = fn_36(acc, rep+36, 400)
		acc = fn_37(acc, rep+37, 400)
		acc = fn_38(acc, rep+38, 400)
		acc = fn_39(acc, rep+39, 400)
		acc = fn_40(acc, rep+40, 400)
		acc = fn_41(acc, rep+41, 400)
		acc = fn_42(acc, rep+42, 400)
		acc = fn_43(acc, rep+43, 400)
		acc = fn_44(acc, rep+44, 400)
		acc = fn_45(acc, rep+45, 400)
		acc = fn_46(acc, rep+46, 400)
		acc = fn_47(acc, rep+47, 400)
		acc = fn_48(acc, rep+48, 400)
		acc = fn_49(acc, rep+49, 400)
		acc = fn_50(acc, rep+50, 400)
		acc = fn_51(acc, rep+51, 400)
		acc = fn_52(acc, rep+52, 400)
		acc = fn_53(acc, rep+53, 400)
		acc = fn_54(acc, rep+54, 400)
		acc = fn_55(acc, rep+55, 400)
		acc = fn_56(acc, rep+56, 400)
		acc = fn_57(acc, rep+57, 400)
		acc = fn_58(acc, rep+58, 400)
		acc = fn_59(acc, rep+59, 400)
		acc = fn_60(acc, rep+60, 400)
		acc = fn_61(acc, rep+61, 400)
		acc = fn_62(acc, rep+62, 400)
		acc = fn_63(acc, rep+63, 400)
		acc = fn_64(acc, rep+64, 400)
		acc = fn_65(acc, rep+65, 400)
		acc = fn_66(acc, rep+66, 400)
		acc = fn_67(acc, rep+67, 400)
		acc = fn_68(acc, rep+68, 400)
		acc = fn_69(acc, rep+69, 400)
		acc = fn_70(acc, rep+70, 400)
		acc = fn_71(acc, rep+71, 400)
		acc = fn_72(acc, rep+72, 400)
		acc = fn_73(acc, rep+73, 400)
		acc = fn_74(acc, rep+74, 400)
		acc = fn_75(acc, rep+75, 400)
		acc = fn_76(acc, rep+76, 400)
		acc = fn_77(acc, rep+77, 400)
		acc = fn_78(acc, rep+78, 400)
		acc = fn_79(acc, rep+79, 400)
		acc = fn_80(acc, rep+80, 400)
		acc = fn_81(acc, rep+81, 400)
		acc = fn_82(acc, rep+82, 400)
		acc = fn_83(acc, rep+83, 400)
		acc = fn_84(acc, rep+84, 400)
		acc = fn_85(acc, rep+85, 400)
		acc = fn_86(acc, rep+86, 400)
		acc = fn_87(acc, rep+87, 400)
		acc = fn_88(acc, rep+88, 400)
		acc = fn_89(acc, rep+89, 400)
		acc = fn_90(acc, rep+90, 400)
		acc = fn_91(acc, rep+91, 400)
		acc = fn_92(acc, rep+92, 400)
		acc = fn_93(acc, rep+93, 400)
		acc = fn_94(acc, rep+94, 400)
		acc = fn_95(acc, rep+95, 400)
		acc = fn_96(acc, rep+96, 400)
		acc = fn_97(acc, rep+97, 400)
		acc = fn_98(acc, rep+98, 400)
		acc = fn_99(acc, rep+99, 400)
	}
	fmt.Printf("checksum %d\n", int64(acc&0x7fffffffffffffff))
}
