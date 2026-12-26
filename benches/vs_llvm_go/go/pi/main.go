package main

import "fmt"

const R int64 = 24000

func main() {
	var hits int64 = 0
	rr := R * R
	for x := int64(0); x < R; x++ {
		for y := int64(0); y < R; y++ {
			if x*x+y*y < rr {
				hits++
			}
		}
	}
	fmt.Printf("checksum %d\n", hits)
}
