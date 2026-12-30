//! `njvm-metal`: Native Metal Shading Language (MSL 3.x) backend for NJVM.
//!
//! Consumes the backend-neutral structured `GpuModule` produced by `njvm-gpu-lower`
//! and emits native MSL 3.x source (zero MoltenVK, zero private Metal AIR).

pub mod emit;

pub use emit::{emit_kernel_msl, MetalError};
use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, LowerOptions};
use njvm_ir::Module;

/// Compile an NJVM-IR `Module` into MSL 3.x source for its first (or named) GPU kernel.
pub fn compile_module_to_metal(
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
    emit_kernel_msl(&gpu, idx).map_err(|e| e.to_string())
}
