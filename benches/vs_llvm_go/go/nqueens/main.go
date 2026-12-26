package main

import "fmt"

const N = 14

var count int64
var full uint32

func place(cols, diag1, diag2 uint32) {
	if cols == full {
		count++
		return
	}
	free := full & ^(cols | diag1 | diag2)
	for free != 0 {
		bit := free & (^free + 1)
		free -= bit
		place(cols|bit, (diag1|bit)<<1, (diag2|bit)>>1)
	}
}

func main() {
	full = (uint32(1) << N) - 1
	place(0, 0, 0)
	fmt.Printf("checksum %d\n", count)
}
