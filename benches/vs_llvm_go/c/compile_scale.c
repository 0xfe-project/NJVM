// Medium-scale compilation & execution benchmark (100 functions, ~1500 LOC).
#include <stdio.h>
#include <stdint.h>

static uint64_t fn_0(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 13ull;
  uint64_t y = b + 29ull;
  uint64_t z = (a + b) ^ 7ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 2) ^ (i * 1000003ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 13ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 29ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 7ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_1(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 50ull;
  uint64_t y = b + 82ull;
  uint64_t z = (a + b) ^ 14ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 5) ^ (i * 1000100ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 50ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 82ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 14ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_2(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 87ull;
  uint64_t y = b + 135ull;
  uint64_t z = (a + b) ^ 21ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 8) ^ (i * 1000197ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 87ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 135ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 21ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_3(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 124ull;
  uint64_t y = b + 188ull;
  uint64_t z = (a + b) ^ 28ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 11) ^ (i * 1000294ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 124ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 188ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 28ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_4(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 161ull;
  uint64_t y = b + 241ull;
  uint64_t z = (a + b) ^ 35ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 3) ^ (i * 1000391ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 161ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 241ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 35ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_5(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 198ull;
  uint64_t y = b + 38ull;
  uint64_t z = (a + b) ^ 42ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 6) ^ (i * 1000488ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 198ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 38ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 42ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_6(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 235ull;
  uint64_t y = b + 91ull;
  uint64_t z = (a + b) ^ 49ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 9) ^ (i * 1000585ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 235ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 91ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 49ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_7(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 16ull;
  uint64_t y = b + 144ull;
  uint64_t z = (a + b) ^ 56ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 12) ^ (i * 1000682ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 16ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 144ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 56ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_8(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 53ull;
  uint64_t y = b + 197ull;
  uint64_t z = (a + b) ^ 63ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 4) ^ (i * 1000779ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 53ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 197ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 63ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_9(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 90ull;
  uint64_t y = b + 250ull;
  uint64_t z = (a + b) ^ 6ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 7) ^ (i * 1000876ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 90ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 250ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 6ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_10(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 127ull;
  uint64_t y = b + 47ull;
  uint64_t z = (a + b) ^ 13ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 10) ^ (i * 1000973ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 127ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 47ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 13ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_11(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 164ull;
  uint64_t y = b + 100ull;
  uint64_t z = (a + b) ^ 20ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 2) ^ (i * 1001070ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 164ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 100ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 20ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_12(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 201ull;
  uint64_t y = b + 153ull;
  uint64_t z = (a + b) ^ 27ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 5) ^ (i * 1001167ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 201ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 153ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 27ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_13(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 238ull;
  uint64_t y = b + 206ull;
  uint64_t z = (a + b) ^ 34ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 8) ^ (i * 1001264ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 238ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 206ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 34ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_14(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 19ull;
  uint64_t y = b + 3ull;
  uint64_t z = (a + b) ^ 41ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 11) ^ (i * 1001361ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 19ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 3ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 41ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_15(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 56ull;
  uint64_t y = b + 56ull;
  uint64_t z = (a + b) ^ 48ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 3) ^ (i * 1001458ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 56ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 56ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 48ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_16(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 93ull;
  uint64_t y = b + 109ull;
  uint64_t z = (a + b) ^ 55ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 6) ^ (i * 1001555ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 93ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 109ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 55ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_17(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 130ull;
  uint64_t y = b + 162ull;
  uint64_t z = (a + b) ^ 62ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 9) ^ (i * 1001652ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 130ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 162ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 62ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_18(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 167ull;
  uint64_t y = b + 215ull;
  uint64_t z = (a + b) ^ 5ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 12) ^ (i * 1001749ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 167ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 215ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 5ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_19(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 204ull;
  uint64_t y = b + 12ull;
  uint64_t z = (a + b) ^ 12ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 4) ^ (i * 1001846ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 204ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 12ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 12ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_20(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 241ull;
  uint64_t y = b + 65ull;
  uint64_t z = (a + b) ^ 19ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 7) ^ (i * 1001943ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 241ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 65ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 19ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_21(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 22ull;
  uint64_t y = b + 118ull;
  uint64_t z = (a + b) ^ 26ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 10) ^ (i * 1002040ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 22ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 118ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 26ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_22(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 59ull;
  uint64_t y = b + 171ull;
  uint64_t z = (a + b) ^ 33ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 2) ^ (i * 1002137ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 59ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 171ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 33ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_23(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 96ull;
  uint64_t y = b + 224ull;
  uint64_t z = (a + b) ^ 40ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 5) ^ (i * 1002234ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 96ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 224ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 40ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_24(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 133ull;
  uint64_t y = b + 21ull;
  uint64_t z = (a + b) ^ 47ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 8) ^ (i * 1002331ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 133ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 21ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 47ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_25(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 170ull;
  uint64_t y = b + 74ull;
  uint64_t z = (a + b) ^ 54ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 11) ^ (i * 1002428ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 170ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 74ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 54ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_26(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 207ull;
  uint64_t y = b + 127ull;
  uint64_t z = (a + b) ^ 61ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 3) ^ (i * 1002525ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 207ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 127ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 61ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_27(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 244ull;
  uint64_t y = b + 180ull;
  uint64_t z = (a + b) ^ 4ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 6) ^ (i * 1002622ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 244ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 180ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 4ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_28(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 25ull;
  uint64_t y = b + 233ull;
  uint64_t z = (a + b) ^ 11ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 9) ^ (i * 1002719ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 25ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 233ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 11ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_29(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 62ull;
  uint64_t y = b + 30ull;
  uint64_t z = (a + b) ^ 18ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 12) ^ (i * 1002816ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 62ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 30ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 18ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_30(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 99ull;
  uint64_t y = b + 83ull;
  uint64_t z = (a + b) ^ 25ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 4) ^ (i * 1002913ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 99ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 83ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 25ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_31(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 136ull;
  uint64_t y = b + 136ull;
  uint64_t z = (a + b) ^ 32ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 7) ^ (i * 1003010ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 136ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 136ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 32ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_32(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 173ull;
  uint64_t y = b + 189ull;
  uint64_t z = (a + b) ^ 39ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 10) ^ (i * 1003107ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 173ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 189ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 39ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_33(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 210ull;
  uint64_t y = b + 242ull;
  uint64_t z = (a + b) ^ 46ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 2) ^ (i * 1003204ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 210ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 242ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 46ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_34(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 247ull;
  uint64_t y = b + 39ull;
  uint64_t z = (a + b) ^ 53ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 5) ^ (i * 1003301ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 247ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 39ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 53ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_35(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 28ull;
  uint64_t y = b + 92ull;
  uint64_t z = (a + b) ^ 60ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 8) ^ (i * 1003398ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 28ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 92ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 60ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_36(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 65ull;
  uint64_t y = b + 145ull;
  uint64_t z = (a + b) ^ 3ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 11) ^ (i * 1003495ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 65ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 145ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 3ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_37(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 102ull;
  uint64_t y = b + 198ull;
  uint64_t z = (a + b) ^ 10ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 3) ^ (i * 1003592ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 102ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 198ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 10ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_38(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 139ull;
  uint64_t y = b + 251ull;
  uint64_t z = (a + b) ^ 17ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 6) ^ (i * 1003689ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 139ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 251ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 17ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_39(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 176ull;
  uint64_t y = b + 48ull;
  uint64_t z = (a + b) ^ 24ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 9) ^ (i * 1003786ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 176ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 48ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 24ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_40(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 213ull;
  uint64_t y = b + 101ull;
  uint64_t z = (a + b) ^ 31ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 12) ^ (i * 1003883ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 213ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 101ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 31ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_41(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 250ull;
  uint64_t y = b + 154ull;
  uint64_t z = (a + b) ^ 38ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 4) ^ (i * 1003980ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 250ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 154ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 38ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_42(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 31ull;
  uint64_t y = b + 207ull;
  uint64_t z = (a + b) ^ 45ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 7) ^ (i * 1004077ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 31ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 207ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 45ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_43(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 68ull;
  uint64_t y = b + 4ull;
  uint64_t z = (a + b) ^ 52ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 10) ^ (i * 1004174ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 68ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 4ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 52ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_44(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 105ull;
  uint64_t y = b + 57ull;
  uint64_t z = (a + b) ^ 59ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 2) ^ (i * 1004271ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 105ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 57ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 59ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_45(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 142ull;
  uint64_t y = b + 110ull;
  uint64_t z = (a + b) ^ 2ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 5) ^ (i * 1004368ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 142ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 110ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 2ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_46(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 179ull;
  uint64_t y = b + 163ull;
  uint64_t z = (a + b) ^ 9ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 8) ^ (i * 1004465ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 179ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 163ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 9ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_47(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 216ull;
  uint64_t y = b + 216ull;
  uint64_t z = (a + b) ^ 16ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 11) ^ (i * 1004562ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 216ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 216ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 16ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_48(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 253ull;
  uint64_t y = b + 13ull;
  uint64_t z = (a + b) ^ 23ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 3) ^ (i * 1004659ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 253ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 13ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 23ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_49(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 34ull;
  uint64_t y = b + 66ull;
  uint64_t z = (a + b) ^ 30ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 6) ^ (i * 1004756ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 34ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 66ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 30ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_50(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 71ull;
  uint64_t y = b + 119ull;
  uint64_t z = (a + b) ^ 37ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 9) ^ (i * 1004853ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 71ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 119ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 37ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_51(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 108ull;
  uint64_t y = b + 172ull;
  uint64_t z = (a + b) ^ 44ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 12) ^ (i * 1004950ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 108ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 172ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 44ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_52(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 145ull;
  uint64_t y = b + 225ull;
  uint64_t z = (a + b) ^ 51ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 4) ^ (i * 1005047ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 145ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 225ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 51ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_53(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 182ull;
  uint64_t y = b + 22ull;
  uint64_t z = (a + b) ^ 58ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 7) ^ (i * 1005144ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 182ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 22ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 58ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_54(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 219ull;
  uint64_t y = b + 75ull;
  uint64_t z = (a + b) ^ 1ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 10) ^ (i * 1005241ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 219ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 75ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 1ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_55(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 0ull;
  uint64_t y = b + 128ull;
  uint64_t z = (a + b) ^ 8ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 2) ^ (i * 1005338ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 0ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 128ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 8ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_56(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 37ull;
  uint64_t y = b + 181ull;
  uint64_t z = (a + b) ^ 15ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 5) ^ (i * 1005435ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 37ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 181ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 15ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_57(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 74ull;
  uint64_t y = b + 234ull;
  uint64_t z = (a + b) ^ 22ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 8) ^ (i * 1005532ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 74ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 234ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 22ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_58(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 111ull;
  uint64_t y = b + 31ull;
  uint64_t z = (a + b) ^ 29ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 11) ^ (i * 1005629ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 111ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 31ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 29ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_59(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 148ull;
  uint64_t y = b + 84ull;
  uint64_t z = (a + b) ^ 36ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 3) ^ (i * 1005726ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 148ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 84ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 36ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_60(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 185ull;
  uint64_t y = b + 137ull;
  uint64_t z = (a + b) ^ 43ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 6) ^ (i * 1005823ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 185ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 137ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 43ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_61(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 222ull;
  uint64_t y = b + 190ull;
  uint64_t z = (a + b) ^ 50ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 9) ^ (i * 1005920ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 222ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 190ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 50ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_62(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 3ull;
  uint64_t y = b + 243ull;
  uint64_t z = (a + b) ^ 57ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 12) ^ (i * 1006017ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 3ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 243ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 57ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_63(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 40ull;
  uint64_t y = b + 40ull;
  uint64_t z = (a + b) ^ 0ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 4) ^ (i * 1006114ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 40ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 40ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 0ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_64(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 77ull;
  uint64_t y = b + 93ull;
  uint64_t z = (a + b) ^ 7ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 7) ^ (i * 1006211ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 77ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 93ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 7ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_65(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 114ull;
  uint64_t y = b + 146ull;
  uint64_t z = (a + b) ^ 14ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 10) ^ (i * 1006308ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 114ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 146ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 14ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_66(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 151ull;
  uint64_t y = b + 199ull;
  uint64_t z = (a + b) ^ 21ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 2) ^ (i * 1006405ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 151ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 199ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 21ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_67(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 188ull;
  uint64_t y = b + 252ull;
  uint64_t z = (a + b) ^ 28ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 5) ^ (i * 1006502ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 188ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 252ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 28ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_68(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 225ull;
  uint64_t y = b + 49ull;
  uint64_t z = (a + b) ^ 35ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 8) ^ (i * 1006599ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 225ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 49ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 35ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_69(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 6ull;
  uint64_t y = b + 102ull;
  uint64_t z = (a + b) ^ 42ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 11) ^ (i * 1006696ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 6ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 102ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 42ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_70(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 43ull;
  uint64_t y = b + 155ull;
  uint64_t z = (a + b) ^ 49ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 3) ^ (i * 1006793ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 43ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 155ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 49ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_71(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 80ull;
  uint64_t y = b + 208ull;
  uint64_t z = (a + b) ^ 56ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 6) ^ (i * 1006890ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 80ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 208ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 56ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_72(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 117ull;
  uint64_t y = b + 5ull;
  uint64_t z = (a + b) ^ 63ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 9) ^ (i * 1006987ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 117ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 5ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 63ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_73(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 154ull;
  uint64_t y = b + 58ull;
  uint64_t z = (a + b) ^ 6ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 12) ^ (i * 1007084ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 154ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 58ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 6ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_74(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 191ull;
  uint64_t y = b + 111ull;
  uint64_t z = (a + b) ^ 13ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 4) ^ (i * 1007181ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 191ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 111ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 13ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_75(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 228ull;
  uint64_t y = b + 164ull;
  uint64_t z = (a + b) ^ 20ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 7) ^ (i * 1007278ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 228ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 164ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 20ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_76(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 9ull;
  uint64_t y = b + 217ull;
  uint64_t z = (a + b) ^ 27ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 10) ^ (i * 1007375ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 9ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 217ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 27ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_77(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 46ull;
  uint64_t y = b + 14ull;
  uint64_t z = (a + b) ^ 34ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 2) ^ (i * 1007472ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 46ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 14ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 34ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_78(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 83ull;
  uint64_t y = b + 67ull;
  uint64_t z = (a + b) ^ 41ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 5) ^ (i * 1007569ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 83ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 67ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 41ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_79(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 120ull;
  uint64_t y = b + 120ull;
  uint64_t z = (a + b) ^ 48ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 8) ^ (i * 1007666ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 120ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 120ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 48ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_80(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 157ull;
  uint64_t y = b + 173ull;
  uint64_t z = (a + b) ^ 55ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 11) ^ (i * 1007763ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 157ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 173ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 55ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_81(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 194ull;
  uint64_t y = b + 226ull;
  uint64_t z = (a + b) ^ 62ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 3) ^ (i * 1007860ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 194ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 226ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 62ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_82(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 231ull;
  uint64_t y = b + 23ull;
  uint64_t z = (a + b) ^ 5ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 6) ^ (i * 1007957ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 231ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 23ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 5ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_83(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 12ull;
  uint64_t y = b + 76ull;
  uint64_t z = (a + b) ^ 12ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 9) ^ (i * 1008054ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 12ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 76ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 12ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_84(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 49ull;
  uint64_t y = b + 129ull;
  uint64_t z = (a + b) ^ 19ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 12) ^ (i * 1008151ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 49ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 129ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 19ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_85(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 86ull;
  uint64_t y = b + 182ull;
  uint64_t z = (a + b) ^ 26ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 4) ^ (i * 1008248ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 86ull) ^ (z >> 11);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 182ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 26ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_86(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 123ull;
  uint64_t y = b + 235ull;
  uint64_t z = (a + b) ^ 33ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 7) ^ (i * 1008345ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 123ull) ^ (z >> 3);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 235ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 33ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_87(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 160ull;
  uint64_t y = b + 32ull;
  uint64_t z = (a + b) ^ 40ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 10) ^ (y >> 10) ^ (i * 1008442ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 160ull) ^ (z >> 10);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 32ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 40ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_88(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 197ull;
  uint64_t y = b + 85ull;
  uint64_t z = (a + b) ^ 47ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 11) ^ (y >> 2) ^ (i * 1008539ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 197ull) ^ (z >> 2);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 85ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 47ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_89(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 234ull;
  uint64_t y = b + 138ull;
  uint64_t z = (a + b) ^ 54ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 12) ^ (y >> 5) ^ (i * 1008636ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 234ull) ^ (z >> 9);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 138ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 54ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_90(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 15ull;
  uint64_t y = b + 191ull;
  uint64_t z = (a + b) ^ 61ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 13) ^ (y >> 8) ^ (i * 1008733ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 15ull) ^ (z >> 1);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 191ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 61ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_91(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 52ull;
  uint64_t y = b + 244ull;
  uint64_t z = (a + b) ^ 4ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 1) ^ (y >> 11) ^ (i * 1008830ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 52ull) ^ (z >> 8);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 244ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 4ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_92(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 89ull;
  uint64_t y = b + 41ull;
  uint64_t z = (a + b) ^ 11ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 2) ^ (y >> 3) ^ (i * 1008927ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 89ull) ^ (z >> 15);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 41ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 11ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_93(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 126ull;
  uint64_t y = b + 94ull;
  uint64_t z = (a + b) ^ 18ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 3) ^ (y >> 6) ^ (i * 1009024ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 126ull) ^ (z >> 7);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 94ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 18ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_94(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 163ull;
  uint64_t y = b + 147ull;
  uint64_t z = (a + b) ^ 25ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 4) ^ (y >> 9) ^ (i * 1009121ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 163ull) ^ (z >> 14);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 147ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 25ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_95(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 200ull;
  uint64_t y = b + 200ull;
  uint64_t z = (a + b) ^ 32ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 5) ^ (y >> 12) ^ (i * 1009218ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 200ull) ^ (z >> 6);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 200ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 32ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_96(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 237ull;
  uint64_t y = b + 253ull;
  uint64_t z = (a + b) ^ 39ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 6) ^ (y >> 4) ^ (i * 1009315ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 237ull) ^ (z >> 13);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 253ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 39ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_97(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 18ull;
  uint64_t y = b + 50ull;
  uint64_t z = (a + b) ^ 46ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 7) ^ (y >> 7) ^ (i * 1009412ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 18ull) ^ (z >> 5);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 50ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 46ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_98(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 55ull;
  uint64_t y = b + 103ull;
  uint64_t z = (a + b) ^ 53ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 8) ^ (y >> 10) ^ (i * 1009509ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 55ull) ^ (z >> 12);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 103ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 53ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

static uint64_t fn_99(uint64_t a, uint64_t b, uint64_t n) {
  uint64_t x = a ^ 92ull;
  uint64_t y = b + 156ull;
  uint64_t z = (a + b) ^ 60ull;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t t = (x << 9) ^ (y >> 2) ^ (i * 1009606ull);
    if ((t & 3ull) == 0ull) {
      x = (x + t + 92ull) ^ (z >> 4);
    } else if ((t & 3ull) == 1ull) {
      y = (y ^ t) + (x << 1) + 156ull;
    } else if ((t & 3ull) == 2ull) {
      z = (z + (t ^ y)) ^ (x >> 2);
    } else {
      x ^= y + 60ull;
      y += z ^ i;
      z ^= x + t;
    }
  }
  return x ^ (y * 31ull) ^ (z * 131ull);
}

int main(void) {
  uint64_t acc = 0x9e3779b97f4a7c15ull;
  for (int rep = 0; rep < 200; rep++) {
    acc = fn_0(acc, (uint64_t)(rep + 0), 400ull);
    acc = fn_1(acc, (uint64_t)(rep + 1), 400ull);
    acc = fn_2(acc, (uint64_t)(rep + 2), 400ull);
    acc = fn_3(acc, (uint64_t)(rep + 3), 400ull);
    acc = fn_4(acc, (uint64_t)(rep + 4), 400ull);
    acc = fn_5(acc, (uint64_t)(rep + 5), 400ull);
    acc = fn_6(acc, (uint64_t)(rep + 6), 400ull);
    acc = fn_7(acc, (uint64_t)(rep + 7), 400ull);
    acc = fn_8(acc, (uint64_t)(rep + 8), 400ull);
    acc = fn_9(acc, (uint64_t)(rep + 9), 400ull);
    acc = fn_10(acc, (uint64_t)(rep + 10), 400ull);
    acc = fn_11(acc, (uint64_t)(rep + 11), 400ull);
    acc = fn_12(acc, (uint64_t)(rep + 12), 400ull);
    acc = fn_13(acc, (uint64_t)(rep + 13), 400ull);
    acc = fn_14(acc, (uint64_t)(rep + 14), 400ull);
    acc = fn_15(acc, (uint64_t)(rep + 15), 400ull);
    acc = fn_16(acc, (uint64_t)(rep + 16), 400ull);
    acc = fn_17(acc, (uint64_t)(rep + 17), 400ull);
    acc = fn_18(acc, (uint64_t)(rep + 18), 400ull);
    acc = fn_19(acc, (uint64_t)(rep + 19), 400ull);
    acc = fn_20(acc, (uint64_t)(rep + 20), 400ull);
    acc = fn_21(acc, (uint64_t)(rep + 21), 400ull);
    acc = fn_22(acc, (uint64_t)(rep + 22), 400ull);
    acc = fn_23(acc, (uint64_t)(rep + 23), 400ull);
    acc = fn_24(acc, (uint64_t)(rep + 24), 400ull);
    acc = fn_25(acc, (uint64_t)(rep + 25), 400ull);
    acc = fn_26(acc, (uint64_t)(rep + 26), 400ull);
    acc = fn_27(acc, (uint64_t)(rep + 27), 400ull);
    acc = fn_28(acc, (uint64_t)(rep + 28), 400ull);
    acc = fn_29(acc, (uint64_t)(rep + 29), 400ull);
    acc = fn_30(acc, (uint64_t)(rep + 30), 400ull);
    acc = fn_31(acc, (uint64_t)(rep + 31), 400ull);
    acc = fn_32(acc, (uint64_t)(rep + 32), 400ull);
    acc = fn_33(acc, (uint64_t)(rep + 33), 400ull);
    acc = fn_34(acc, (uint64_t)(rep + 34), 400ull);
    acc = fn_35(acc, (uint64_t)(rep + 35), 400ull);
    acc = fn_36(acc, (uint64_t)(rep + 36), 400ull);
    acc = fn_37(acc, (uint64_t)(rep + 37), 400ull);
    acc = fn_38(acc, (uint64_t)(rep + 38), 400ull);
    acc = fn_39(acc, (uint64_t)(rep + 39), 400ull);
    acc = fn_40(acc, (uint64_t)(rep + 40), 400ull);
    acc = fn_41(acc, (uint64_t)(rep + 41), 400ull);
    acc = fn_42(acc, (uint64_t)(rep + 42), 400ull);
    acc = fn_43(acc, (uint64_t)(rep + 43), 400ull);
    acc = fn_44(acc, (uint64_t)(rep + 44), 400ull);
    acc = fn_45(acc, (uint64_t)(rep + 45), 400ull);
    acc = fn_46(acc, (uint64_t)(rep + 46), 400ull);
    acc = fn_47(acc, (uint64_t)(rep + 47), 400ull);
    acc = fn_48(acc, (uint64_t)(rep + 48), 400ull);
    acc = fn_49(acc, (uint64_t)(rep + 49), 400ull);
    acc = fn_50(acc, (uint64_t)(rep + 50), 400ull);
    acc = fn_51(acc, (uint64_t)(rep + 51), 400ull);
    acc = fn_52(acc, (uint64_t)(rep + 52), 400ull);
    acc = fn_53(acc, (uint64_t)(rep + 53), 400ull);
    acc = fn_54(acc, (uint64_t)(rep + 54), 400ull);
    acc = fn_55(acc, (uint64_t)(rep + 55), 400ull);
    acc = fn_56(acc, (uint64_t)(rep + 56), 400ull);
    acc = fn_57(acc, (uint64_t)(rep + 57), 400ull);
    acc = fn_58(acc, (uint64_t)(rep + 58), 400ull);
    acc = fn_59(acc, (uint64_t)(rep + 59), 400ull);
    acc = fn_60(acc, (uint64_t)(rep + 60), 400ull);
    acc = fn_61(acc, (uint64_t)(rep + 61), 400ull);
    acc = fn_62(acc, (uint64_t)(rep + 62), 400ull);
    acc = fn_63(acc, (uint64_t)(rep + 63), 400ull);
    acc = fn_64(acc, (uint64_t)(rep + 64), 400ull);
    acc = fn_65(acc, (uint64_t)(rep + 65), 400ull);
    acc = fn_66(acc, (uint64_t)(rep + 66), 400ull);
    acc = fn_67(acc, (uint64_t)(rep + 67), 400ull);
    acc = fn_68(acc, (uint64_t)(rep + 68), 400ull);
    acc = fn_69(acc, (uint64_t)(rep + 69), 400ull);
    acc = fn_70(acc, (uint64_t)(rep + 70), 400ull);
    acc = fn_71(acc, (uint64_t)(rep + 71), 400ull);
    acc = fn_72(acc, (uint64_t)(rep + 72), 400ull);
    acc = fn_73(acc, (uint64_t)(rep + 73), 400ull);
    acc = fn_74(acc, (uint64_t)(rep + 74), 400ull);
    acc = fn_75(acc, (uint64_t)(rep + 75), 400ull);
    acc = fn_76(acc, (uint64_t)(rep + 76), 400ull);
    acc = fn_77(acc, (uint64_t)(rep + 77), 400ull);
    acc = fn_78(acc, (uint64_t)(rep + 78), 400ull);
    acc = fn_79(acc, (uint64_t)(rep + 79), 400ull);
    acc = fn_80(acc, (uint64_t)(rep + 80), 400ull);
    acc = fn_81(acc, (uint64_t)(rep + 81), 400ull);
    acc = fn_82(acc, (uint64_t)(rep + 82), 400ull);
    acc = fn_83(acc, (uint64_t)(rep + 83), 400ull);
    acc = fn_84(acc, (uint64_t)(rep + 84), 400ull);
    acc = fn_85(acc, (uint64_t)(rep + 85), 400ull);
    acc = fn_86(acc, (uint64_t)(rep + 86), 400ull);
    acc = fn_87(acc, (uint64_t)(rep + 87), 400ull);
    acc = fn_88(acc, (uint64_t)(rep + 88), 400ull);
    acc = fn_89(acc, (uint64_t)(rep + 89), 400ull);
    acc = fn_90(acc, (uint64_t)(rep + 90), 400ull);
    acc = fn_91(acc, (uint64_t)(rep + 91), 400ull);
    acc = fn_92(acc, (uint64_t)(rep + 92), 400ull);
    acc = fn_93(acc, (uint64_t)(rep + 93), 400ull);
    acc = fn_94(acc, (uint64_t)(rep + 94), 400ull);
    acc = fn_95(acc, (uint64_t)(rep + 95), 400ull);
    acc = fn_96(acc, (uint64_t)(rep + 96), 400ull);
    acc = fn_97(acc, (uint64_t)(rep + 97), 400ull);
    acc = fn_98(acc, (uint64_t)(rep + 98), 400ull);
    acc = fn_99(acc, (uint64_t)(rep + 99), 400ull);
  }
  printf("checksum %lld\n", (long long)(acc & 0x7fffffffffffffffll));
  return 0;
}
