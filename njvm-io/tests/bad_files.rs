//! Bad files: each failure is reported as the right error kind.

mod common;

use njvm_io::{read_module, write_module, Error, FORMAT_VERSION};
use njvm_link::{Function, ModuleBuilder, Op, VerifyErrorKind};

#[test]
fn truncated_and_unaligned_bytes_are_decode_errors() {
    let bytes = write_module(&common::nested_loop());
    for cut in [
        0,
        1,
        4,
        19,
        21,
        bytes.len() / 2,
        bytes.len() - 1,
        bytes.len() - 4,
    ] {
        match read_module(&bytes[..cut]) {
            Err(Error::Decode(_)) => {}
            other => panic!("cut at {cut}: expected Decode, got {other:?}"),
        }
    }
}

#[test]
fn bad_magic_is_a_decode_error() {
    let mut bytes = write_module(&common::add());
    bytes[0] = b'X';
    match read_module(&bytes) {
        Err(Error::Decode(_)) => {}
        other => panic!("expected Decode for bad magic, got {other:?}"),
    }
}

#[test]
fn wrong_major_version_is_a_version_error() {
    let mut bytes = write_module(&common::add());
    let bad_ver: u32 = (2u32 << 16) | 0;
    bytes[4..8].copy_from_slice(&bad_ver.to_le_bytes());
    match read_module(&bytes) {
        Err(Error::UnsupportedVersion { found, expected }) => {
            assert_eq!(found, bad_ver);
            assert_eq!(expected, FORMAT_VERSION);
        }
        other => panic!("expected UnsupportedVersion, got {other:?}"),
    }
}

#[test]
fn well_formed_but_invalid_is_a_verifier_error() {
    let mut mb = ModuleBuilder::new();
    let mut f = Function::new(vec![], vec![], vec![]);
    f.body = vec![Op::Nop, Op::Jmp { target: 7 }];
    mb.add_function(f);
    let bytes = write_module(&mb.build());
    match read_module(&bytes) {
        Err(Error::Verify(e)) => {
            assert_eq!((e.func, e.at.as_slice()), (0, &[1usize][..]));
            assert_eq!(e.kind, VerifyErrorKind::UndeclaredLabel { label: 7 });
        }
        other => panic!("expected Verify, got {other:?}"),
    }
}
