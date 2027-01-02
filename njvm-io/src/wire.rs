//! Single-source-of-truth constants and enum discriminants for the `.nir` v1
//! SPIR-V-style little-endian 32-bit word stream format.
//!
//! All numeric IDs here are mirrored in `WCC/wcc/njvm.h` and verified by tests.

use njvm_ir::{
    AbiType, AtomicOp, BinaryOp, Endian, ExportKind, GpuBarrierKind, GpuBuiltin, GpuScope,
    InlineHint, MemType, OverflowOp, SimdBinaryOp, SimdLaneShape, SimdLoadKind, SimdShiftOp,
    SimdTernaryOp, SimdUnaryOp, TargetKind, Type, UnaryOp,
};

/// File magic: ASCII `"NJIR"` in little-endian (`0x52494E4A`).
pub const NIR_MAGIC: u32 = 0x5249_4E4A;

/// Packed format version `(major << 16) | minor`: v1.0.
pub const NIR_VERSION_MAJOR: u16 = 1;
pub const NIR_VERSION_MINOR: u16 = 0;
pub const FORMAT_VERSION: u32 = ((NIR_VERSION_MAJOR as u32) << 16) | (NIR_VERSION_MINOR as u32);

/// Header size in 32-bit words (20 bytes).
pub const HEADER_WORDS: usize = 5;

/// Section directory entry size in 32-bit words (12 bytes).
pub const SECTION_ENTRY_WORDS: usize = 3;

/// Sentinel value for `Option<u32>::None` and `Option<StringId>::None`.
pub const NONE_U32: u32 = 0xFFFF_FFFF;

/// Long-record sentinel in the upper 16 bits of an instruction header word.
/// When `(header >> 16) == LONG_RECORD_MARKER`, the next word holds the full
/// `u32` word count (including the header word and the length word).
pub const LONG_RECORD_MARKER: u32 = 0xFFFF;

/// Generator IDs (header word 2).
pub const GEN_UNKNOWN: u32 = 0;
pub const GEN_NJVM_IO: u32 = 1;
pub const GEN_WCC: u32 = 2;
pub const GEN_CG_NJVM: u32 = 3;
pub const GEN_PORFFOR: u32 = 4;

/// Section kind IDs.
pub const SEC_STRTAB: u32 = 1;
pub const SEC_MODULE_META: u32 = 2;
pub const SEC_ABI_INFO: u32 = 3;
pub const SEC_DATA: u32 = 4;
pub const SEC_DATA_META: u32 = 5;
pub const SEC_FUNC_INDEX: u32 = 6;
pub const SEC_FUNC_BODIES: u32 = 7;
pub const SEC_GPU_META: u32 = 8;

/// ImportKind tags.
pub const IMPORT_FUNCTION: u32 = 0;
pub const IMPORT_TABLE: u32 = 1;
pub const IMPORT_MEMORY: u32 = 2;
pub const IMPORT_GLOBAL: u32 = 3;
pub const IMPORT_TAG: u32 = 4;

/// InitExpr tags.
pub const INIT_CONST: u32 = 0;
pub const INIT_GLOBAL_GET: u32 = 1;

/// SegmentMode tags.
pub const SEG_PASSIVE: u32 = 0;
pub const SEG_ACTIVE: u32 = 1;

/// ConstVal tags.
pub const CONST_I32: u32 = 0;
pub const CONST_I64: u32 = 1;
pub const CONST_F32: u32 = 2;
pub const CONST_F64: u32 = 3;
pub const CONST_V128: u32 = 4;

/// DataRelocTarget tags.
pub const RELOC_DATA_OFFSET: u32 = 0;
pub const RELOC_BSS_OFFSET: u32 = 1;
pub const RELOC_LOCAL_FUNC: u32 = 2;
pub const RELOC_EXTERN_SYMBOL: u32 = 3;

/// DataSymbol flag bits.
pub const DATA_SYM_IS_BSS: u32 = 1 << 0;
pub const DATA_SYM_IS_TLS: u32 = 1 << 1;
pub const DATA_SYM_WEAK: u32 = 1 << 2;
pub const DATA_SYM_IS_LOCAL: u32 = 1 << 3;

/// ExternFunc flag bits.
pub const EXTERN_FUNC_NORETURN: u32 = 1 << 0;
pub const EXTERN_FUNC_COLD: u32 = 1 << 1;

/// Expr opcodes (0x0001..0x00FF).
pub const EXPR_CONST: u16 = 0x0001;
pub const EXPR_BINARY: u16 = 0x0002;
pub const EXPR_UNARY: u16 = 0x0003;
pub const EXPR_CONVERT: u16 = 0x0004;
pub const EXPR_BITCAST: u16 = 0x0005;
pub const EXPR_SELECT: u16 = 0x0006;
pub const EXPR_LOAD: u16 = 0x0007;
pub const EXPR_LOCAL_GET: u16 = 0x0008;
pub const EXPR_GLOBAL_GET: u16 = 0x0009;
pub const EXPR_LOCAL_TEE: u16 = 0x000A;
pub const EXPR_MEMORY_SIZE: u16 = 0x000B;
pub const EXPR_MEMORY_GROW: u16 = 0x000C;
pub const EXPR_CALL: u16 = 0x000D;
pub const EXPR_CALL_INDIRECT: u16 = 0x000E;
pub const EXPR_LABEL_ADDR: u16 = 0x000F;
pub const EXPR_EXTERN_GLOBAL_ADDR: u16 = 0x0010;
pub const EXPR_FUNC_ADDR: u16 = 0x0011;
pub const EXPR_CALL_C: u16 = 0x0012;
pub const EXPR_CALL_C_INDIRECT: u16 = 0x0013;

pub const EXPR_SIMD_UNARY: u16 = 0x0020;
pub const EXPR_SIMD_BINARY: u16 = 0x0021;
pub const EXPR_SIMD_TERNARY: u16 = 0x0022;
pub const EXPR_SIMD_SHIFT: u16 = 0x0023;
pub const EXPR_SIMD_SPLAT: u16 = 0x0024;
pub const EXPR_SIMD_EXTRACT_LANE: u16 = 0x0025;
pub const EXPR_SIMD_REPLACE_LANE: u16 = 0x0026;
pub const EXPR_SIMD_SHUFFLE: u16 = 0x0027;
pub const EXPR_SIMD_LOAD_EXT: u16 = 0x0028;
pub const EXPR_SIMD_LOAD_LANE: u16 = 0x0029;

pub const EXPR_GPU_BUILTIN: u16 = 0x0030;
pub const EXPR_GPU_SHARED_ADDR: u16 = 0x0031;

/// Op opcodes (0x0100..0x01FF).
pub const OP_NOP: u16 = 0x0100;
pub const OP_UNREACHABLE: u16 = 0x0101;
pub const OP_LABEL: u16 = 0x0102;
pub const OP_JMP: u16 = 0x0103;
pub const OP_JMP_IF: u16 = 0x0104;
pub const OP_BR_TABLE: u16 = 0x0105;
pub const OP_GOTO_INDIRECT: u16 = 0x0106;
pub const OP_STORE: u16 = 0x0107;
pub const OP_SIMD_STORE_LANE: u16 = 0x0108;
pub const OP_BLOCK: u16 = 0x0109;
pub const OP_LOOP: u16 = 0x010A;
pub const OP_IF: u16 = 0x010B;
pub const OP_SWITCH: u16 = 0x010C;
pub const OP_TYPE_SWITCH: u16 = 0x010D;
pub const OP_TRY_TABLE: u16 = 0x010E;
pub const OP_AWAIT: u16 = 0x010F;
pub const OP_RETURN: u16 = 0x0110;
pub const OP_CALL: u16 = 0x0111;
pub const OP_CALL_INDIRECT: u16 = 0x0112;
pub const OP_CALL_C: u16 = 0x0113;
pub const OP_CALL_C_INDIRECT: u16 = 0x0114;
pub const OP_THROW: u16 = 0x0115;
pub const OP_SETJMP: u16 = 0x0116;
pub const OP_LONGJMP: u16 = 0x0117;
pub const OP_YIELD: u16 = 0x0118;
pub const OP_LOCAL_SET: u16 = 0x0119;
pub const OP_GLOBAL_SET: u16 = 0x011A;
pub const OP_MEMORY_COPY: u16 = 0x011B;
pub const OP_MEMORY_FILL: u16 = 0x011C;
pub const OP_MEMORY_INIT: u16 = 0x011D;
pub const OP_DATA_DROP: u16 = 0x011E;
pub const OP_MEMORY_SIZE: u16 = 0x011F;
pub const OP_MEMORY_GROW: u16 = 0x0120;
pub const OP_ATOMIC: u16 = 0x0121;
// 0x0122 reserved (removed non-portable Op::Syscall)
pub const OP_CONST: u16 = 0x0123;
pub const OP_DROP: u16 = 0x0124;
pub const OP_RETURN_CALL: u16 = 0x0125;
pub const OP_RETURN_CALL_C: u16 = 0x0126;
pub const OP_RETURN_CALL_C_INDIRECT: u16 = 0x0127;
pub const OP_OVERFLOW_ARITH: u16 = 0x0128;
pub const OP_VOLATILE_LOAD: u16 = 0x0129;
pub const OP_VOLATILE_STORE: u16 = 0x012A;
pub const OP_ALLOCA: u16 = 0x012B;
pub const OP_STACK_SAVE: u16 = 0x012C;
pub const OP_STACK_RESTORE: u16 = 0x012D;
pub const OP_GPU_BARRIER: u16 = 0x0130;

// ---- Enum encoding / decoding ----

pub const fn encode_endian(e: Endian) -> u32 {
    match e {
        Endian::Little => 0,
    }
}

pub const fn decode_endian(v: u32) -> Option<Endian> {
    match v {
        0 => Some(Endian::Little),
        _ => None,
    }
}

pub const fn encode_target_kind(k: TargetKind) -> u32 {
    match k {
        TargetKind::Wasm32 => 0,
        TargetKind::LinuxX86_64 => 1,
        TargetKind::LinuxArm64 => 2,
        TargetKind::DarwinX86_64 => 3,
        TargetKind::DarwinArm64 => 4,
        TargetKind::IosArm64 => 5,
        TargetKind::WindowsX86_64 => 6,
        TargetKind::WindowsArm64 => 7,
        TargetKind::Portable64 => 8,
        TargetKind::Gpu64 => 9,
    }
}

pub const fn decode_target_kind(v: u32) -> Option<TargetKind> {
    match v {
        0 => Some(TargetKind::Wasm32),
        1 => Some(TargetKind::LinuxX86_64),
        2 => Some(TargetKind::LinuxArm64),
        3 => Some(TargetKind::DarwinX86_64),
        4 => Some(TargetKind::DarwinArm64),
        5 => Some(TargetKind::IosArm64),
        6 => Some(TargetKind::WindowsX86_64),
        7 => Some(TargetKind::WindowsArm64),
        8 => Some(TargetKind::Portable64),
        9 => Some(TargetKind::Gpu64),
        _ => None,
    }
}

pub const fn encode_type(t: Type) -> u32 {
    match t {
        Type::I8 => 0,
        Type::U8 => 1,
        Type::I16 => 2,
        Type::U16 => 3,
        Type::I32 => 4,
        Type::U32 => 5,
        Type::I64 => 6,
        Type::U64 => 7,
        Type::F32 => 8,
        Type::F64 => 9,
        Type::Ptr => 10,
        Type::V128 => 11,
    }
}

pub const fn decode_type(v: u32) -> Option<Type> {
    match v {
        0 => Some(Type::I8),
        1 => Some(Type::U8),
        2 => Some(Type::I16),
        3 => Some(Type::U16),
        4 => Some(Type::I32),
        5 => Some(Type::U32),
        6 => Some(Type::I64),
        7 => Some(Type::U64),
        8 => Some(Type::F32),
        9 => Some(Type::F64),
        10 => Some(Type::Ptr),
        11 => Some(Type::V128),
        _ => None,
    }
}

pub const fn encode_mem_type(t: MemType) -> u32 {
    match t {
        MemType::I8 => 0,
        MemType::U8 => 1,
        MemType::I16 => 2,
        MemType::U16 => 3,
        MemType::I32 => 4,
        MemType::I64 => 5,
        MemType::F32 => 6,
        MemType::F64 => 7,
        MemType::Ptr => 8,
        MemType::V128 => 9,
    }
}

pub const fn decode_mem_type(v: u32) -> Option<MemType> {
    match v {
        0 => Some(MemType::I8),
        1 => Some(MemType::U8),
        2 => Some(MemType::I16),
        3 => Some(MemType::U16),
        4 => Some(MemType::I32),
        5 => Some(MemType::I64),
        6 => Some(MemType::F32),
        7 => Some(MemType::F64),
        8 => Some(MemType::Ptr),
        9 => Some(MemType::V128),
        _ => None,
    }
}

pub const fn encode_binary_op(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Rem => 4,
        BinaryOp::And => 5,
        BinaryOp::Or => 6,
        BinaryOp::Xor => 7,
        BinaryOp::Shl => 8,
        BinaryOp::Shr => 9,
        BinaryOp::Rotl => 10,
        BinaryOp::Rotr => 11,
        BinaryOp::Lt => 12,
        BinaryOp::Le => 13,
        BinaryOp::Gt => 14,
        BinaryOp::Ge => 15,
        BinaryOp::Eq => 16,
        BinaryOp::Ne => 17,
        BinaryOp::Min => 18,
        BinaryOp::Max => 19,
        BinaryOp::Copysign => 20,
    }
}

pub const fn decode_binary_op(v: u32) -> Option<BinaryOp> {
    match v {
        0 => Some(BinaryOp::Add),
        1 => Some(BinaryOp::Sub),
        2 => Some(BinaryOp::Mul),
        3 => Some(BinaryOp::Div),
        4 => Some(BinaryOp::Rem),
        5 => Some(BinaryOp::And),
        6 => Some(BinaryOp::Or),
        7 => Some(BinaryOp::Xor),
        8 => Some(BinaryOp::Shl),
        9 => Some(BinaryOp::Shr),
        10 => Some(BinaryOp::Rotl),
        11 => Some(BinaryOp::Rotr),
        12 => Some(BinaryOp::Lt),
        13 => Some(BinaryOp::Le),
        14 => Some(BinaryOp::Gt),
        15 => Some(BinaryOp::Ge),
        16 => Some(BinaryOp::Eq),
        17 => Some(BinaryOp::Ne),
        18 => Some(BinaryOp::Min),
        19 => Some(BinaryOp::Max),
        20 => Some(BinaryOp::Copysign),
        _ => None,
    }
}

pub const fn encode_unary_op(op: UnaryOp) -> u32 {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Not => 1,
        UnaryOp::Abs => 2,
        UnaryOp::Sqrt => 3,
        UnaryOp::Ceil => 4,
        UnaryOp::Floor => 5,
        UnaryOp::Trunc => 6,
        UnaryOp::Nearest => 7,
        UnaryOp::Clz => 8,
        UnaryOp::Ctz => 9,
        UnaryOp::Popcnt => 10,
    }
}

pub const fn decode_unary_op(v: u32) -> Option<UnaryOp> {
    match v {
        0 => Some(UnaryOp::Neg),
        1 => Some(UnaryOp::Not),
        2 => Some(UnaryOp::Abs),
        3 => Some(UnaryOp::Sqrt),
        4 => Some(UnaryOp::Ceil),
        5 => Some(UnaryOp::Floor),
        6 => Some(UnaryOp::Trunc),
        7 => Some(UnaryOp::Nearest),
        8 => Some(UnaryOp::Clz),
        9 => Some(UnaryOp::Ctz),
        10 => Some(UnaryOp::Popcnt),
        _ => None,
    }
}

pub const fn encode_overflow_op(op: OverflowOp) -> u32 {
    match op {
        OverflowOp::Add => 0,
        OverflowOp::Sub => 1,
        OverflowOp::Mul => 2,
    }
}

pub const fn decode_overflow_op(v: u32) -> Option<OverflowOp> {
    match v {
        0 => Some(OverflowOp::Add),
        1 => Some(OverflowOp::Sub),
        2 => Some(OverflowOp::Mul),
        _ => None,
    }
}

pub const fn encode_atomic_op(op: AtomicOp) -> u32 {
    match op {
        AtomicOp::Load => 0,
        AtomicOp::Store => 1,
        AtomicOp::Add => 2,
        AtomicOp::Sub => 3,
        AtomicOp::And => 4,
        AtomicOp::Or => 5,
        AtomicOp::Xor => 6,
        AtomicOp::Xchg => 7,
        AtomicOp::Cmpxchg => 8,
        AtomicOp::Wait => 9,
        AtomicOp::Notify => 10,
        AtomicOp::Fence => 11,
    }
}

pub const fn decode_atomic_op(v: u32) -> Option<AtomicOp> {
    match v {
        0 => Some(AtomicOp::Load),
        1 => Some(AtomicOp::Store),
        2 => Some(AtomicOp::Add),
        3 => Some(AtomicOp::Sub),
        4 => Some(AtomicOp::And),
        5 => Some(AtomicOp::Or),
        6 => Some(AtomicOp::Xor),
        7 => Some(AtomicOp::Xchg),
        8 => Some(AtomicOp::Cmpxchg),
        9 => Some(AtomicOp::Wait),
        10 => Some(AtomicOp::Notify),
        11 => Some(AtomicOp::Fence),
        _ => None,
    }
}

pub const fn encode_export_kind(k: ExportKind) -> u32 {
    match k {
        ExportKind::Function => 0,
        ExportKind::Table => 1,
        ExportKind::Memory => 2,
        ExportKind::Global => 3,
        ExportKind::Tag => 4,
    }
}

pub const fn decode_export_kind(v: u32) -> Option<ExportKind> {
    match v {
        0 => Some(ExportKind::Function),
        1 => Some(ExportKind::Table),
        2 => Some(ExportKind::Memory),
        3 => Some(ExportKind::Global),
        4 => Some(ExportKind::Tag),
        _ => None,
    }
}

pub const fn encode_inline_hint(hint: InlineHint) -> u32 {
    match hint {
        InlineHint::Never => 0,
        InlineHint::Always => 1,
    }
}

pub const fn decode_inline_hint(word: u32) -> Option<InlineHint> {
    match word {
        0 => Some(InlineHint::Never),
        1 => Some(InlineHint::Always),
        _ => None,
    }
}

pub const fn encode_abi_type_tag(t: AbiType) -> u32 {
    match t {
        AbiType::Void => 0,
        AbiType::I8 => 1,
        AbiType::U8 => 2,
        AbiType::I16 => 3,
        AbiType::U16 => 4,
        AbiType::I32 => 5,
        AbiType::U32 => 6,
        AbiType::I64 => 7,
        AbiType::U64 => 8,
        AbiType::F32 => 9,
        AbiType::F64 => 10,
        AbiType::Ptr => 11,
        AbiType::V128 => 12,
        AbiType::Struct(_) => 13,
    }
}

pub const fn encode_simd_lane_shape(s: SimdLaneShape) -> u32 {
    match s {
        SimdLaneShape::I8x16 => 0,
        SimdLaneShape::I16x8 => 1,
        SimdLaneShape::I32x4 => 2,
        SimdLaneShape::I64x2 => 3,
        SimdLaneShape::F32x4 => 4,
        SimdLaneShape::F64x2 => 5,
    }
}

pub const fn decode_simd_lane_shape(v: u32) -> Option<SimdLaneShape> {
    match v {
        0 => Some(SimdLaneShape::I8x16),
        1 => Some(SimdLaneShape::I16x8),
        2 => Some(SimdLaneShape::I32x4),
        3 => Some(SimdLaneShape::I64x2),
        4 => Some(SimdLaneShape::F32x4),
        5 => Some(SimdLaneShape::F64x2),
        _ => None,
    }
}

/// Encode `SimdUnaryOp` into a single word: `(shape << 8) | op_tag`.
pub const fn encode_simd_unary_op(op: SimdUnaryOp) -> u32 {
    match op {
        SimdUnaryOp::V128Not => 0,
        SimdUnaryOp::V128AnyTrue => 1,
        SimdUnaryOp::AllTrue(s) => (encode_simd_lane_shape(s) << 8) | 2,
        SimdUnaryOp::Bitmask(s) => (encode_simd_lane_shape(s) << 8) | 3,
        SimdUnaryOp::Abs(s) => (encode_simd_lane_shape(s) << 8) | 4,
        SimdUnaryOp::Neg(s) => (encode_simd_lane_shape(s) << 8) | 5,
        SimdUnaryOp::Sqrt(s) => (encode_simd_lane_shape(s) << 8) | 6,
        SimdUnaryOp::Ceil(s) => (encode_simd_lane_shape(s) << 8) | 7,
        SimdUnaryOp::Floor(s) => (encode_simd_lane_shape(s) << 8) | 8,
        SimdUnaryOp::Trunc(s) => (encode_simd_lane_shape(s) << 8) | 9,
        SimdUnaryOp::Nearest(s) => (encode_simd_lane_shape(s) << 8) | 10,
        SimdUnaryOp::PopcntI8x16 => 11,
        SimdUnaryOp::ExtendLowS(s) => (encode_simd_lane_shape(s) << 8) | 12,
        SimdUnaryOp::ExtendHighS(s) => (encode_simd_lane_shape(s) << 8) | 13,
        SimdUnaryOp::ExtendLowU(s) => (encode_simd_lane_shape(s) << 8) | 14,
        SimdUnaryOp::ExtendHighU(s) => (encode_simd_lane_shape(s) << 8) | 15,
        SimdUnaryOp::TruncSatF32x4S => 16,
        SimdUnaryOp::TruncSatF32x4U => 17,
        SimdUnaryOp::ConvertI32x4S => 18,
        SimdUnaryOp::ConvertI32x4U => 19,
        SimdUnaryOp::DemoteF64x2Zero => 20,
        SimdUnaryOp::PromoteLowF32x4 => 21,
    }
}

pub const fn decode_simd_unary_op(w: u32) -> Option<SimdUnaryOp> {
    let tag = w & 0xFF;
    let shape_bits = w >> 8;
    match tag {
        0 => Some(SimdUnaryOp::V128Not),
        1 => Some(SimdUnaryOp::V128AnyTrue),
        2 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::AllTrue(s)),
            None => None,
        },
        3 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Bitmask(s)),
            None => None,
        },
        4 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Abs(s)),
            None => None,
        },
        5 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Neg(s)),
            None => None,
        },
        6 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Sqrt(s)),
            None => None,
        },
        7 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Ceil(s)),
            None => None,
        },
        8 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Floor(s)),
            None => None,
        },
        9 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Trunc(s)),
            None => None,
        },
        10 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::Nearest(s)),
            None => None,
        },
        11 => Some(SimdUnaryOp::PopcntI8x16),
        12 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::ExtendLowS(s)),
            None => None,
        },
        13 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::ExtendHighS(s)),
            None => None,
        },
        14 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::ExtendLowU(s)),
            None => None,
        },
        15 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdUnaryOp::ExtendHighU(s)),
            None => None,
        },
        16 => Some(SimdUnaryOp::TruncSatF32x4S),
        17 => Some(SimdUnaryOp::TruncSatF32x4U),
        18 => Some(SimdUnaryOp::ConvertI32x4S),
        19 => Some(SimdUnaryOp::ConvertI32x4U),
        20 => Some(SimdUnaryOp::DemoteF64x2Zero),
        21 => Some(SimdUnaryOp::PromoteLowF32x4),
        _ => None,
    }
}

/// Encode `SimdBinaryOp` into a single word: `(shape << 8) | op_tag`.
pub const fn encode_simd_binary_op(op: SimdBinaryOp) -> u32 {
    match op {
        SimdBinaryOp::V128And => 0,
        SimdBinaryOp::V128AndNot => 1,
        SimdBinaryOp::V128Or => 2,
        SimdBinaryOp::V128Xor => 3,
        SimdBinaryOp::Add(s) => (encode_simd_lane_shape(s) << 8) | 4,
        SimdBinaryOp::Sub(s) => (encode_simd_lane_shape(s) << 8) | 5,
        SimdBinaryOp::Mul(s) => (encode_simd_lane_shape(s) << 8) | 6,
        SimdBinaryOp::Div(s) => (encode_simd_lane_shape(s) << 8) | 7,
        SimdBinaryOp::MinS(s) => (encode_simd_lane_shape(s) << 8) | 8,
        SimdBinaryOp::MinU(s) => (encode_simd_lane_shape(s) << 8) | 9,
        SimdBinaryOp::MaxS(s) => (encode_simd_lane_shape(s) << 8) | 10,
        SimdBinaryOp::MaxU(s) => (encode_simd_lane_shape(s) << 8) | 11,
        SimdBinaryOp::MinF(s) => (encode_simd_lane_shape(s) << 8) | 12,
        SimdBinaryOp::MaxF(s) => (encode_simd_lane_shape(s) << 8) | 13,
        SimdBinaryOp::PMin(s) => (encode_simd_lane_shape(s) << 8) | 14,
        SimdBinaryOp::PMax(s) => (encode_simd_lane_shape(s) << 8) | 15,
        SimdBinaryOp::AddSatS(s) => (encode_simd_lane_shape(s) << 8) | 16,
        SimdBinaryOp::AddSatU(s) => (encode_simd_lane_shape(s) << 8) | 17,
        SimdBinaryOp::SubSatS(s) => (encode_simd_lane_shape(s) << 8) | 18,
        SimdBinaryOp::SubSatU(s) => (encode_simd_lane_shape(s) << 8) | 19,
        SimdBinaryOp::Eq(s) => (encode_simd_lane_shape(s) << 8) | 20,
        SimdBinaryOp::Ne(s) => (encode_simd_lane_shape(s) << 8) | 21,
        SimdBinaryOp::LtS(s) => (encode_simd_lane_shape(s) << 8) | 22,
        SimdBinaryOp::LtU(s) => (encode_simd_lane_shape(s) << 8) | 23,
        SimdBinaryOp::LtF(s) => (encode_simd_lane_shape(s) << 8) | 24,
        SimdBinaryOp::LeS(s) => (encode_simd_lane_shape(s) << 8) | 25,
        SimdBinaryOp::LeU(s) => (encode_simd_lane_shape(s) << 8) | 26,
        SimdBinaryOp::LeF(s) => (encode_simd_lane_shape(s) << 8) | 27,
        SimdBinaryOp::GtS(s) => (encode_simd_lane_shape(s) << 8) | 28,
        SimdBinaryOp::GtU(s) => (encode_simd_lane_shape(s) << 8) | 29,
        SimdBinaryOp::GtF(s) => (encode_simd_lane_shape(s) << 8) | 30,
        SimdBinaryOp::GeS(s) => (encode_simd_lane_shape(s) << 8) | 31,
        SimdBinaryOp::GeU(s) => (encode_simd_lane_shape(s) << 8) | 32,
        SimdBinaryOp::GeF(s) => (encode_simd_lane_shape(s) << 8) | 33,
        SimdBinaryOp::SwizzleI8x16 => 34,
        SimdBinaryOp::NarrowI8x16S => 35,
        SimdBinaryOp::NarrowI8x16U => 36,
        SimdBinaryOp::NarrowI16x8S => 37,
        SimdBinaryOp::NarrowI16x8U => 38,
        SimdBinaryOp::DotI32x4I16x8S => 39,
    }
}

pub const fn decode_simd_binary_op(w: u32) -> Option<SimdBinaryOp> {
    let tag = w & 0xFF;
    let shape_bits = w >> 8;
    match tag {
        0 => Some(SimdBinaryOp::V128And),
        1 => Some(SimdBinaryOp::V128AndNot),
        2 => Some(SimdBinaryOp::V128Or),
        3 => Some(SimdBinaryOp::V128Xor),
        4 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Add(s)),
            None => None,
        },
        5 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Sub(s)),
            None => None,
        },
        6 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Mul(s)),
            None => None,
        },
        7 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Div(s)),
            None => None,
        },
        8 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MinS(s)),
            None => None,
        },
        9 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MinU(s)),
            None => None,
        },
        10 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MaxS(s)),
            None => None,
        },
        11 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MaxU(s)),
            None => None,
        },
        12 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MinF(s)),
            None => None,
        },
        13 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::MaxF(s)),
            None => None,
        },
        14 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::PMin(s)),
            None => None,
        },
        15 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::PMax(s)),
            None => None,
        },
        16 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::AddSatS(s)),
            None => None,
        },
        17 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::AddSatU(s)),
            None => None,
        },
        18 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::SubSatS(s)),
            None => None,
        },
        19 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::SubSatU(s)),
            None => None,
        },
        20 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Eq(s)),
            None => None,
        },
        21 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::Ne(s)),
            None => None,
        },
        22 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LtS(s)),
            None => None,
        },
        23 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LtU(s)),
            None => None,
        },
        24 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LtF(s)),
            None => None,
        },
        25 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LeS(s)),
            None => None,
        },
        26 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LeU(s)),
            None => None,
        },
        27 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::LeF(s)),
            None => None,
        },
        28 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GtS(s)),
            None => None,
        },
        29 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GtU(s)),
            None => None,
        },
        30 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GtF(s)),
            None => None,
        },
        31 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GeS(s)),
            None => None,
        },
        32 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GeU(s)),
            None => None,
        },
        33 => match decode_simd_lane_shape(shape_bits) {
            Some(s) => Some(SimdBinaryOp::GeF(s)),
            None => None,
        },
        34 => Some(SimdBinaryOp::SwizzleI8x16),
        35 => Some(SimdBinaryOp::NarrowI8x16S),
        36 => Some(SimdBinaryOp::NarrowI8x16U),
        37 => Some(SimdBinaryOp::NarrowI16x8S),
        38 => Some(SimdBinaryOp::NarrowI16x8U),
        39 => Some(SimdBinaryOp::DotI32x4I16x8S),
        _ => None,
    }
}

pub const fn encode_simd_ternary_op(op: SimdTernaryOp) -> u32 {
    match op {
        SimdTernaryOp::V128Bitselect => 0,
    }
}

pub const fn decode_simd_ternary_op(w: u32) -> Option<SimdTernaryOp> {
    match w {
        0 => Some(SimdTernaryOp::V128Bitselect),
        _ => None,
    }
}

/// Encode `SimdShiftOp` into a single word: `(shape << 8) | op_tag`.
pub const fn encode_simd_shift_op(op: SimdShiftOp) -> u32 {
    match op {
        SimdShiftOp::Shl(s) => (encode_simd_lane_shape(s) << 8) | 0,
        SimdShiftOp::ShrS(s) => (encode_simd_lane_shape(s) << 8) | 1,
        SimdShiftOp::ShrU(s) => (encode_simd_lane_shape(s) << 8) | 2,
    }
}

pub const fn decode_simd_shift_op(w: u32) -> Option<SimdShiftOp> {
    let tag = w & 0xFF;
    let shape_bits = w >> 8;
    let Some(s) = decode_simd_lane_shape(shape_bits) else {
        return None;
    };
    match tag {
        0 => Some(SimdShiftOp::Shl(s)),
        1 => Some(SimdShiftOp::ShrS(s)),
        2 => Some(SimdShiftOp::ShrU(s)),
        _ => None,
    }
}

pub const fn encode_simd_load_kind(k: SimdLoadKind) -> u32 {
    match k {
        SimdLoadKind::Load8x8S => 0,
        SimdLoadKind::Load8x8U => 1,
        SimdLoadKind::Load16x4S => 2,
        SimdLoadKind::Load16x4U => 3,
        SimdLoadKind::Load32x2S => 4,
        SimdLoadKind::Load32x2U => 5,
        SimdLoadKind::Load8Splat => 6,
        SimdLoadKind::Load16Splat => 7,
        SimdLoadKind::Load32Splat => 8,
        SimdLoadKind::Load64Splat => 9,
        SimdLoadKind::Load32Zero => 10,
        SimdLoadKind::Load64Zero => 11,
    }
}

pub const fn decode_simd_load_kind(v: u32) -> Option<SimdLoadKind> {
    match v {
        0 => Some(SimdLoadKind::Load8x8S),
        1 => Some(SimdLoadKind::Load8x8U),
        2 => Some(SimdLoadKind::Load16x4S),
        3 => Some(SimdLoadKind::Load16x4U),
        4 => Some(SimdLoadKind::Load32x2S),
        5 => Some(SimdLoadKind::Load32x2U),
        6 => Some(SimdLoadKind::Load8Splat),
        7 => Some(SimdLoadKind::Load16Splat),
        8 => Some(SimdLoadKind::Load32Splat),
        9 => Some(SimdLoadKind::Load64Splat),
        10 => Some(SimdLoadKind::Load32Zero),
        11 => Some(SimdLoadKind::Load64Zero),
        _ => None,
    }
}

pub const fn encode_gpu_builtin(b: GpuBuiltin) -> u32 {
    match b {
        GpuBuiltin::GlobalInvocationIdX => 0,
        GpuBuiltin::GlobalInvocationIdY => 1,
        GpuBuiltin::GlobalInvocationIdZ => 2,
        GpuBuiltin::LocalInvocationIdX => 3,
        GpuBuiltin::LocalInvocationIdY => 4,
        GpuBuiltin::LocalInvocationIdZ => 5,
        GpuBuiltin::WorkgroupIdX => 6,
        GpuBuiltin::WorkgroupIdY => 7,
        GpuBuiltin::WorkgroupIdZ => 8,
        GpuBuiltin::WorkgroupSizeX => 9,
        GpuBuiltin::WorkgroupSizeY => 10,
        GpuBuiltin::WorkgroupSizeZ => 11,
        GpuBuiltin::NumWorkgroupsX => 12,
        GpuBuiltin::NumWorkgroupsY => 13,
        GpuBuiltin::NumWorkgroupsZ => 14,
        GpuBuiltin::SubgroupId => 15,
        GpuBuiltin::SubgroupLocalInvocationId => 16,
        GpuBuiltin::SubgroupSize => 17,
    }
}

pub const fn decode_gpu_builtin(v: u32) -> Option<GpuBuiltin> {
    match v {
        0 => Some(GpuBuiltin::GlobalInvocationIdX),
        1 => Some(GpuBuiltin::GlobalInvocationIdY),
        2 => Some(GpuBuiltin::GlobalInvocationIdZ),
        3 => Some(GpuBuiltin::LocalInvocationIdX),
        4 => Some(GpuBuiltin::LocalInvocationIdY),
        5 => Some(GpuBuiltin::LocalInvocationIdZ),
        6 => Some(GpuBuiltin::WorkgroupIdX),
        7 => Some(GpuBuiltin::WorkgroupIdY),
        8 => Some(GpuBuiltin::WorkgroupIdZ),
        9 => Some(GpuBuiltin::WorkgroupSizeX),
        10 => Some(GpuBuiltin::WorkgroupSizeY),
        11 => Some(GpuBuiltin::WorkgroupSizeZ),
        12 => Some(GpuBuiltin::NumWorkgroupsX),
        13 => Some(GpuBuiltin::NumWorkgroupsY),
        14 => Some(GpuBuiltin::NumWorkgroupsZ),
        15 => Some(GpuBuiltin::SubgroupId),
        16 => Some(GpuBuiltin::SubgroupLocalInvocationId),
        17 => Some(GpuBuiltin::SubgroupSize),
        _ => None,
    }
}

pub const fn encode_gpu_scope(s: GpuScope) -> u32 {
    match s {
        GpuScope::Workgroup => 0,
        GpuScope::Subgroup => 1,
        GpuScope::Device => 2,
    }
}

pub const fn decode_gpu_scope(v: u32) -> Option<GpuScope> {
    match v {
        0 => Some(GpuScope::Workgroup),
        1 => Some(GpuScope::Subgroup),
        2 => Some(GpuScope::Device),
        _ => None,
    }
}

pub const fn encode_gpu_barrier_kind(k: GpuBarrierKind) -> u32 {
    match k {
        GpuBarrierKind::Control => 0,
        GpuBarrierKind::Memory => 1,
    }
}

pub const fn decode_gpu_barrier_kind(v: u32) -> Option<GpuBarrierKind> {
    match v {
        0 => Some(GpuBarrierKind::Control),
        1 => Some(GpuBarrierKind::Memory),
        _ => None,
    }
}
