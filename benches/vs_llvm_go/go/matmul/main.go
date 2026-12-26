package main

import "fmt"

const N = 512

var a [N][N]float64
var b [N][N]float64
var c [N][N]float64

func main() {
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			a[i][j] = float64((i*7+j*13)%100) / 4.0
			b[i][j] = float64((i*11+j*3)%100) / 8.0
		}
	}
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			s := 0.0
			for k := 0; k < N; k++ {
				s += a[i][k] * b[k][j]
			}
			c[i][j] = s
		}
	}
	sum := 0.0
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			sum += c[i][j]
		}
	}
	v := int64(sum * 1000.0)
	fmt.Printf("checksum %d\n", v)
}
