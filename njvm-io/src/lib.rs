//! NJVM Binary IR (`.nir`) v1 SPIR-V-style 32-bit word stream codec.
//!
//! This crate owns binary serialization and deserialization of
//! `njvm_ir::Module` with zero `serde` or `rmp-serde` dependencies.
//! See `NJVM/docs/NIR_BINARY_FORMAT.md` for the full wire format specification.

use std::fmt;

use njvm_ir::{verify_module, Module, VerifyError};

pub mod decode;
pub mod dump;
pub mod encode;
pub mod merge;
pub mod wire;

pub use decode::{decode_function, decode_module_header, ModuleHeader, SectionEntry};
pub use merge::{merge_nir_bytes, MergeOptions, MergeOutput, MergeStats};
pub use wire::{FORMAT_VERSION, NIR_MAGIC, NIR_VERSION_MAJOR, NIR_VERSION_MINOR};

/// Low-level binary stream decoding error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeError(pub String);

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

/// Why reading a `.nir` module failed.
#[derive(Debug)]
pub enum Error {
    /// The bytes are not a well-formed `.nir` v1 word stream (truncated,
    /// unaligned, bad magic, unknown opcode, out-of-bounds index, ...).
    Decode(DecodeError),
    /// The header's major version does not match [`NIR_VERSION_MAJOR`].
    UnsupportedVersion {
        /// The packed `(major << 16) | minor` version found in the file.
        found: u32,
        /// The packed version this build expects.
        expected: u32,
    },
    /// The module decoded cleanly, but the N3 verifier rejected it.
    Verify(VerifyError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Decode(e) => write!(f, "nir decode error: {e}"),
            Error::UnsupportedVersion { found, expected } => write!(
                f,
                "unsupported NJVM-IR .nir version 0x{found:08x} (this build reads major version {})",
                expected >> 16
            ),
            Error::Verify(e) => write!(f, "verifier rejected the module: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Decode(e) => Some(e),
            Error::Verify(_) | Error::UnsupportedVersion { .. } => None,
        }
    }
}

/// Serialize a `Module` into the `.nir` v1 32-bit word stream.
pub fn write_module(module: &Module) -> Vec<u8> {
    encode::encode_module(module)
}

/// Decode a `Module` from `.nir` bytes **without** running the verifier.
///
/// The magic, alignment, and major version are still checked. Use this for
/// diagnostics (such as `njvm-dump`). For compilation, use [`read_module`].
pub fn decode_module(bytes: &[u8]) -> Result<Module, Error> {
    decode::decode_module_raw(bytes)
}

/// Decode a `Module` from `.nir` bytes and run the N3 verifier on it.
pub fn read_module(bytes: &[u8]) -> Result<Module, Error> {
    let module = decode_module(bytes)?;
    verify_module(&module).map_err(Error::Verify)?;
    Ok(module)
}
