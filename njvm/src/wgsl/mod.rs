//! WebGPU Shading Language (WGSL) backend for NJVM.
//!
//! Consumes the backend-neutral structured GpuModule produced by njvm-gpu-lower
//! and emits core-profile WGSL compute shader source targeting a single linear
//! storage heap (no 64-bit physical addressing in WGSL core).

pub mod emit;

pub use emit::{emit_kernel_wgsl, WgslError};
use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, LowerOptions};
use njvm_ir::Module;

/// Compile an NJVM-IR Module into WGSL source for its first (or named) GPU kernel.
pub fn compile_module_to_wgsl(
    module: &Module,
    kernel_name: Option<&str>,
) -> Result<String, String> {
    let gpu = lower_module_to_gpu(module, &LowerOptions::default()).map_err(|e| e.to_string())?;
    verify_gpu_module(&gpu).map_err(|e| e.to_string())?;
    let idx = match kernel_name {
        Some(name) => gpu
            .kernels
            .iter()
            .position(|k| k.name == name)
            .ok_or_else(|| format!("kernel '{name}' not found"))?,
        None => 0,
    };
    emit_kernel_wgsl(&gpu, idx).map_err(|e| e.to_string())
}
