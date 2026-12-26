package main

import "fmt"

const N = 1000000

var x uint32 = 123456789

func next() uint32 {
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	return x
}

var t [N]int32
var tmp [N]int32

func merge(lo, mid, hi int) {
	i, j, k := lo, mid, lo
	for i < mid && j < hi {
		if t[i] <= t[j] {
			tmp[k] = t[i]
			k++
			i++
		} else {
			tmp[k] = t[j]
			k++
			j++
		}
	}
	for i < mid {
		tmp[k] = t[i]
		k++
		i++
	}
	for j < hi {
		tmp[k] = t[j]
		k++
		j++
	}
	for i = lo; i < hi; i++ {
		t[i] = tmp[i]
	}
}

func sortRange(lo, hi int) {
	if hi-lo < 2 {
		return
	}
	mid := lo + (hi-lo)/2
	sortRange(lo, mid)
	sortRange(mid, hi)
	merge(lo, mid, hi)
}

func main() {
	for i := 0; i < N; i++ {
		t[i] = int32(next()>>8) - 8388608
	}
	sortRange(0, N)
	var h uint64 = 1469598103934665603
	for i := 0; i < N; i++ {
		h ^= uint64(uint32(t[i]))
		h *= 1099511628211
	}
	fmt.Printf("checksum %d\n", int64(h&0x7fffffffffffffff))
}
