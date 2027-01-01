# NJVM Binary IR (`.nir`) Wire Format Specification v1

> **Status**: Active (replaces legacy MessagePack `.mp` completely; `njvm-ir` and `njvm-io` carry zero `serde` / `rmp-serde` dependencies).
> **File Extension**: `.nir`
> **Byte Order**: Little-endian 32-bit word stream (`u32`).

---

## 1. Design Goals

1. **SPIR-V-style 32-bit Word Stream**: Every file is a flat, pointer-free array of little-endian `u32` words (`byte_len % 4 == 0`). Any language (Rust, C, JS, Zig) can encode or decode `.nir` in a few hundred lines without third-party serialization crates.
2. **Self-Delimiting Instructions**: Function bodies use `(word_count << 16) | opcode` headers so unknown extension opcodes or metadata can be skipped in O(1) (`cursor += word_count`).
3. **Section Directory + Function Index**: Random access to sections and per-function byte/word slices enables parallel AOT decoding (`rayon`) and lazy per-function JIT compilation.
4. **Deduplicated String Table (`STRTAB`)**: Symbol names (including long Rust mangled names) are stored once and referenced by `u32 StringId`.
5. **Raw Zero-Copy Data Blobs**: Static data segments (`.data`, `.rodata`, `.tdata`) are stored as 4-byte-padded raw byte slices rather than element-by-element encoded arrays.

---

## 2. File Header (5 Words = 20 Bytes)

| Word | Name | Value / Meaning |
| ---: | --- | --- |
| 0 | `MAGIC` | `0x52494E4A` (ASCII `"NJIR"` in little-endian: `4A 4E 49 52`) |
| 1 | `VERSION` | `0x0001_0000` (`major = 1`, `minor = 0`, packed as `(major << 16) | minor`) |
| 2 | `GENERATOR` | Producer tool ID: `0 = unknown`, `1 = njvm-io (Rust)`, `2 = wcc (C)`, `3 = cg_njvm (Rust)`, `4 = porffor (JS)` |
| 3 | `FLAGS` | Bitfield, reserved (`0` in v1) |
| 4 | `SECTION_COUNT` | Number of entries in the immediately following Section Directory |

Readers MUST reject any file where `byte_len < 20`, `byte_len % 4 != 0`, `MAGIC != 0x52494E4A`, or `VERSION >> 16 != 1`.

---

## 3. Section Directory

Immediately after the 5-word header come `SECTION_COUNT` directory entries. Each entry is **3 words (12 bytes)**:

| Word | Field | Meaning |
| ---: | --- | --- |
| 0 | `section_kind` | `SectionKind` discriminant (`u32`) |
| 1 | `word_offset` | Offset from start of file in **32-bit words** |
| 2 | `word_len` | Length of section payload in **32-bit words** |

Readers MUST validate `word_offset + word_len <= total_words` and skip unknown `section_kind` values cleanly.

### Section Kinds

| ID | Name | Required | Contents |
| ---: | --- | :---: | --- |
| 1 | `STRTAB` | Yes | Deduplicated UTF-8 strings: `count: u32`, followed by `count` entries of `(byte_len: u32, utf8_bytes..., 0..3 zero pad bytes to 4-byte boundary)`. `StringId = 0..count-1`. |
| 2 | `MODULE_META` | Yes | `TargetLayout`, `start`, `stack_pointer`, `tls_base`, `tls_bss_size`, and counts/tables for `types`, `imports`, `tables`, `memories`, `globals`, `tags`, `exports`, `elements`, `weak_exports`, `func_c_abi_sigs`, `extern_tls_globals`, and optionally `inline_hints` (function index, `0` never / `1` always), then optionally `cold_functions` (function indices). |
| 3 | `ABI_INFO` | No | `abi_structs`, `call_c_sigs`, `extern_funcs` (`name: StringId`, `sig: u32`, `flags: u32` where bit 0 = `EXTERN_FUNC_NORETURN`, bit 1 = `EXTERN_FUNC_COLD`; readers ignore other bits), `extern_globals`. |
| 4 | `DATA` | No | `data: Vec<DataSegment>` and `tls_data: Vec<u8>`, each storing raw `byte_len: u32` + raw bytes padded to 4-byte alignment. |
| 5 | `DATA_META` | No | `data_label_fixups`, `data_relocs`, `data_symbols`. |
| 6 | `FUNC_INDEX` | Yes | `func_count: u32`, followed by `func_count` entries of `(body_word_offset: u32, body_word_len: u32)` relative to the start of `FUNC_BODIES`. |
| 7 | `FUNC_BODIES` | Yes | Concatenated function payloads. Each function is independently decodable using its `FUNC_INDEX` slice. |

---

## 4. Primitive & Option Encoding

- `u32` / `i32`: 1 word (little-endian).
- `u64` / `i64` / `f64` bits: 2 words — `lo = (v as u32)`, `hi = ((v >> 32) as u32)`.
- `f32` bits: 1 word (raw IEEE-754 `u32`).
- `v128`: 4 words (16 little-endian bytes).
- `bool`: 1 word (`0` or `1`).
- `Option<u32>` / `Option<StringId>`: `0xFFFF_FFFF` (`NONE_U32`) for `None`, otherwise the value (`< 0xFFFF_FFFF`).
- Packed small fields (e.g. `TargetLayout`, `DataSymbol` flags): packed into 1 word where specified below.

---

## 5. Single-Source Enum Discriminants

Both Rust (`NJVM/njvm-io`) and C (`WCC/wcc/njvm.h`) share identical `u32` discriminants (verified by automated tests).

### 5.1 `TargetKind`
`0 = Wasm32`, `1 = LinuxX86_64`, `2 = LinuxArm64`, `3 = DarwinX86_64`, `4 = DarwinArm64`, `5 = IosArm64`, `6 = WindowsX86_64`, `7 = WindowsArm64`, `8 = Portable64`.

### 5.2 `Type`
`0 = I8`, `1 = U8`, `2 = I16`, `3 = U16`, `4 = I32`, `5 = U32`, `6 = I64`, `7 = U64`, `8 = F32`, `9 = F64`, `10 = Ptr`, `11 = V128`.

### 5.3 `MemType`
`0 = I8`, `1 = U8`, `2 = I16`, `3 = U16`, `4 = I32`, `5 = I64`, `6 = F32`, `7 = F64`, `8 = Ptr`, `9 = V128`.

### 5.4 `BinaryOp`
`0 = Add`, `1 = Sub`, `2 = Mul`, `3 = Div`, `4 = Rem`, `5 = And`, `6 = Or`, `7 = Xor`, `8 = Shl`, `9 = Shr`, `10 = Rotl`, `11 = Rotr`, `12 = Lt`, `13 = Le`, `14 = Gt`, `15 = Ge`, `16 = Eq`, `17 = Ne`, `18 = Min`, `19 = Max`, `20 = Copysign`.

### 5.5 `UnaryOp`
`0 = Neg`, `1 = Not`, `2 = Abs`, `3 = Sqrt`, `4 = Ceil`, `5 = Floor`, `6 = Trunc`, `7 = Nearest`, `8 = Clz`, `9 = Ctz`, `10 = Popcnt`.

### 5.6 `AtomicOp`
`0 = Load`, `1 = Store`, `2 = Add`, `3 = Sub`, `4 = And`, `5 = Or`, `6 = Xor`, `7 = Xchg`, `8 = Cmpxchg`, `9 = Wait`, `10 = Notify`, `11 = Fence`.

### 5.7 `ConstVal` Tag
`0 = I32 (1w)`, `1 = I64 (2w)`, `2 = F32 (1w)`, `3 = F64 (2w)`, `4 = V128 (4w)`.

### 5.8 `AbiType`
`0 = Void`, `1 = I8`, `2 = U8`, `3 = I16`, `4 = U16`, `5 = I32`, `6 = U32`, `7 = I64`, `8 = U64`, `9 = F32`, `10 = F64`, `11 = Ptr`, `12 = V128`, `13 = Struct (followed by AbiStructId: u32)`.

### 5.9 `SimdLaneShape`
`0 = I8x16`, `1 = I16x8`, `2 = I32x4`, `3 = I64x2`, `4 = F32x4`, `5 = F64x2`.

---

## 6. Function Payload & Self-Delimiting Instruction Stream

Each entry in `FUNC_BODIES` begins with a compact function header:

1. `param_count: u32`, followed by `param_count` `Type` words
2. `result_count: u32`, followed by `result_count` `Type` words
3. `local_count: u32`, followed by `local_count` `Type` words
4. `expr_bound: u32` — number of flat expression nodes in this function's expression table (enables single `Vec::with_capacity(expr_bound)` preallocation)
5. `expr_stream` — `expr_bound` self-delimiting `Expr` records, each headed by `(word_count << 16) | expr_opcode`. Child expressions are referenced by `ExprId: u32` (`0..expr_bound-1`, post-order so children always have IDs strictly less than their parent).
6. `op_stream` — flat sequence of self-delimiting `Op` records until the end of the function slice, each headed by `(word_count << 16) | op_opcode`. Structured blocks (`Block`, `Loop`, `If`, `Switch`, `TypeSwitch`, `TryTable`, `Await`) use explicit begin/end markers or sub-slice word counts so any record can be skipped in O(1).

> **Long Records**: If an instruction's `word_count` exceeds `0xFFFF` (e.g., a massive `BrTable`), the header sets the upper 16 bits to `0xFFFF` and the immediately following word carries the full `u32` `word_count`.

### 6.1 `Expr` Opcodes (`0x0001..0x00FF`)
- `0x01 Const` (`ty, const_tag, val_words...`)
- `0x02 Binary` (`op, ty, lhs_id, rhs_id`)
- `0x03 Unary` (`op, ty, val_id`)
- `0x04 Convert` (`from_ty, to_ty, val_id`)
- `0x05 Bitcast` (`from_ty, to_ty, val_id`)
- `0x06 Select` (`cond_id, then_id, else_id`)
- `0x07 Load` (`mem_ty, ptr_id, offset, align`)
- `0x08 LocalGet` (`idx`)
- `0x09 GlobalGet` (`idx`)
- `0x0A LocalTee` (`idx, val_id`)
- `0x0B MemorySize` ()
- `0x0C MemoryGrow` (`delta_id`)
- `0x0D Call` (`func_idx, arg_count, arg_ids...`)
- `0x0E CallIndirect` (`type_idx, table_idx, callee_id, arg_count, arg_ids...`)
- `0x0F LabelAddr` (`label_id`)
- `0x10 ExternGlobalAddr` (`extern_global_idx`)
- `0x11 FuncAddr` (`func_idx`)
- `0x12 CallC` (`func_idx, sig_override_opt, arg_count, arg_ids...`)
- `0x13 CallCIndirect` (`sig_idx, callee_id, arg_count, arg_ids...`)
- `0x20..0x29` SIMD128 expressions (`SimdUnary`, `SimdBinary`, `SimdTernary`, `SimdShift`, `SimdSplat`, `SimdExtractLane`, `SimdReplaceLane`, `SimdShuffle`, `SimdLoadExt`, `SimdLoadLane`).

### 6.2 `Op` Opcodes (`0x0100..0x01FF`)
- `0x100 Nop`
- `0x101 Unreachable`
- `0x102 Label` (`label_id, param_count, param_types...`)
- `0x103 Jmp` (`target_label`)
- `0x104 JmpIf` (`cond_id, target_label`)
- `0x105 BrTable` (`index_id, default_label, target_count, targets...`)
- `0x106 GotoIndirect` (`target_id`)
- `0x107 Store` (`mem_ty, ptr_id, val_id, offset, align`)
- `0x108 SimdStoreLane` (`width_bits_and_lane, ptr_id, vec_id, offset, align`)
- `0x109 Block` / `0x10A Loop` / `0x10B If` / `0x10C Switch` / `0x10D TypeSwitch` / `0x10E TryTable` / `0x10F Await` (with explicit `body_op_count` / branch headers)
- `0x110 Return` (`val_count, val_ids...`)
- `0x111 Call` (`func_idx, arg_count, arg_ids...`)
- `0x112 CallIndirect` (`type_idx, table_idx, callee_id, arg_count, arg_ids...`)
- `0x113 CallC` (`func_idx, sig_override_opt, sret_dst_opt, ret_local_opt, arg_count, arg_ids...`)
- `0x114 CallCIndirect` (`sig_idx, callee_id, sret_dst_opt, ret_local_opt, arg_count, arg_ids...`)
- `0x115 Throw` (`tag_idx, arg_count, arg_ids...`)
- `0x116 Setjmp` (`buf_id, dest_local`)
- `0x117 Longjmp` (`buf_id, val_id`)
- `0x118 Yield` (`val_id`)
- `0x119 LocalSet` (`idx, val_id`)
- `0x11A GlobalSet` (`idx, val_id`)
- `0x11B MemoryCopy` (`dest_id, src_id, len_id`)
- `0x11C MemoryFill` (`dest_id, val_id, len_id`)
- `0x11D MemoryInit` (`data_idx, dest_id, src_id, len_id`)
- `0x11E DataDrop` (`data_idx`)
- `0x11F MemorySize`
- `0x120 MemoryGrow` (`delta_id`)
- `0x121 Atomic` (`op, width, offset, ptr_opt, val_opt, replacement_opt, dest_opt`)
- `0x122` (reserved — raw syscalls are disallowed to keep `.nir` strictly cross-platform)
- `0x123 Const` (`ty, const_tag, val_words...`)
- `0x124 Drop` (`val_id`)
- `0x125 ReturnCall` (`func_idx, arg_count, arg_ids...`)
- `0x126 ReturnCallC` (`func_idx, arg_count, arg_ids...`)
- `0x127 ReturnCallCIndirect` (`sig_idx, callee_id, arg_count, arg_ids...`)
- `0x128 OverflowArith` (`overflow_op, ty, lhs_id, rhs_id, value_local, overflowed_local`)
- `0x129 VolatileLoad` (`mem_ty, ptr_id, dst_local`)
- `0x12A VolatileStore` (`mem_ty, ptr_id, val_id`)
- `0x12B Alloca` (`size_id, align, dst_local`)
- `0x12C StackSave` (`dst_local`)
- `0x12D StackRestore` (`ptr_id`)
- `0x130 GpuBarrier` (`barrier_kind, scope`)

#### Tail calls

`ReturnCall`, `ReturnCallC` and `ReturnCallCIndirect` end a block as `Return` does. `func_idx` and `sig_idx` index what they index in `Call`, `CallC` and `CallCIndirect`. At every optimization level the frame of the caller is gone before control reaches the callee, so a chain of tail calls uses no stack; an address of the caller's frame passed to the callee dangles. A backend that cannot do this refuses the module, it never compiles an ordinary call instead.

The verifier requires that the callee returns what the caller returns:

- a scalar or void callee has the result types of the caller, and the caller has no aggregate C return;
- a callee that returns an aggregate needs a caller whose `func_c_abi_sigs` entry returns an aggregate of the same layout. There is no destination operand: the callee writes to where the caller itself was asked to return;
- the callee of `ReturnCall` has no aggregate parameter or result in `func_c_abi_sigs`. Name such a function with `ReturnCallCIndirect` and `FuncAddr`, as in an ordinary call.

Native targets further refuse a callee whose arguments need more stack than the caller's own parameters, and an aggregate argument that the C ABI passes as a pointer to a copy (AAPCS64 over 16 bytes, Win64 other than 1, 2, 4 or 8 bytes), because the copy would have to live in the caller's frame. Wasm32 has `ReturnCall` only, as the `return_call` instruction. GPU targets have none.

#### Overflow

`OverflowArith` computes `lhs op rhs` with `overflow_op` `0 = Add`, `1 = Sub`, `2 = Mul` and `ty` one of `I32`, `U32`, `I64`, `U64`. Both operands are evaluated, left first, before either local is written. `value_local` (of type `ty`) receives the wrapped result, `overflowed_local` (of type `I32`, another local) receives 1 when the exact result does not fit `ty` and 0 otherwise. When the flag is only branched on, put the `JmpIf` on `LocalGet(overflowed_local)` right after the op to get one flag-setting instruction and one branch.

---

## 7. Migration Policy

- Legacy MessagePack (`.mp`), `rmp-serde`, and `serde` derives on `njvm-ir` are **completely removed**.
- All frontends (`wcc`, `cg_njvm`, future frontends) and tools (`njvm`, `njvm-jit`, `njvm-dump`, `wcc-aot`) exclusively read and write `.nir` v1.
