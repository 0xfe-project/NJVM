//! Wire-format binary layout assertions for `.nir` v1.

use njvm_io::wire::{
    GEN_NJVM_IO, HEADER_WORDS, NIR_MAGIC, SECTION_ENTRY_WORDS, SEC_ABI_INFO, SEC_DATA,
    SEC_DATA_META, SEC_FUNC_BODIES, SEC_FUNC_INDEX, SEC_MODULE_META, SEC_STRTAB,
};
use njvm_io::{decode_function, decode_module, decode_module_header, write_module, FORMAT_VERSION};
use njvm_link::{ConstVal, Expr, Function, ModuleBuilder, Op, Type};

mod common;

fn read_u32_le(bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[test]
fn header_and_section_directory_layout() {
    let bytes = write_module(&common::add());
    assert_eq!(bytes.len() % 4, 0, ".nir must be 4-byte aligned");
    assert_eq!(&bytes[0..4], b"JNIR");
    assert_eq!(read_u32_le(&bytes, 0), NIR_MAGIC);
    assert_eq!(read_u32_le(&bytes, 1), FORMAT_VERSION);
    assert_eq!(read_u32_le(&bytes, 2), GEN_NJVM_IO);
    assert_eq!(read_u32_le(&bytes, 3), 0);
    let sec_count = read_u32_le(&bytes, 4) as usize;
    assert_eq!(sec_count, 7);

    let hdr = decode_module_header(&bytes).unwrap();
    assert_eq!(hdr.version, FORMAT_VERSION);
    assert_eq!(hdr.generator, GEN_NJVM_IO);
    assert_eq!(hdr.sections.len(), 7);
    for kind in [
        SEC_STRTAB,
        SEC_MODULE_META,
        SEC_ABI_INFO,
        SEC_DATA,
        SEC_DATA_META,
        SEC_FUNC_INDEX,
        SEC_FUNC_BODIES,
    ] {
        assert!(hdr.find_section(kind).is_some(), "missing section {kind}");
    }
    let first_payload_off = (HEADER_WORDS + sec_count * SECTION_ENTRY_WORDS) as u32;
    assert_eq!(hdr.sections[0].word_offset, first_payload_off);
}

#[test]
fn lazy_single_function_decode() {
    let m = common::showcase();
    let bytes = write_module(&m);
    for (idx, expected) in m.functions.iter().enumerate() {
        let decoded = decode_function(&bytes, idx).expect("decode_function");
        assert_eq!(&decoded, expected, "function {idx} mismatch");
    }
    assert!(decode_function(&bytes, m.functions.len()).is_err());
}

#[test]
fn f64_nan_payload_roundtrips_as_raw_bits() {
    let nan_bits: u64 = 0x7ff8_0000_0000_1234;
    let mut mb = ModuleBuilder::new();
    let mut f = Function::new(vec![], vec![Type::F64], vec![]);
    f.body = vec![Op::Return {
        vals: vec![Expr::Const {
            ty: Type::F64,
            val: ConstVal::F64(nan_bits),
        }],
    }];
    mb.add_function(f);
    let m = mb.build();
    let bytes = write_module(&m);
    let decoded = decode_module(&bytes).unwrap();
    assert_eq!(decoded, m);
}
