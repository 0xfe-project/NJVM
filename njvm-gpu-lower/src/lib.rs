//! `njvm-gpu-lower`: Pure-Rust Shady-style Restructurizer and GPU lowering middle-end.
//!
//! Sits between architecture-independent NJVM-IR (`.nir`) and GPU codegen backends
//! (`njvm-spirv` for Vulkan 1.2+ SPIR-V 1.5 and future `njvm-metal` for native MSL 3.x).

pub mod cfg;
pub mod ir;
pub mod lower;
pub mod opt;
pub mod structurize;
pub mod verify;

pub use ir::{
    GpuExpr, GpuKernelFn, GpuMemWidth, GpuModule, GpuParam, GpuScalarType, GpuSharedDecl, GpuStmt,
    LoweredKernelStats,
};
pub use lower::{lower_module_to_gpu, LowerError, LowerOptions};
pub use verify::{verify_gpu_module, GpuVerifyError};
