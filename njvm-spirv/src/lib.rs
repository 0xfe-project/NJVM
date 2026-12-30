//! `njvm-spirv`: Vulkan 1.2+ SPIR-V 1.5 (`PhysicalStorageBuffer64`) backend for NJVM.

pub mod emit;
pub mod spirv;

pub use emit::{emit_kernel_spirv, SpirvError};
use njvm_gpu_lower::{lower_module_to_gpu, verify_gpu_module, LowerOptions};
use njvm_ir::Module;

/// Compile an NJVM-IR `Module` into a SPIR-V 1.5 binary for its first (or named) GPU kernel.
pub fn compile_module_to_spirv(
    module: &Module,
    kernel_name: Option<&str>,
) -> Result<Vec<u8>, String> {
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
    emit_kernel_spirv(&gpu, idx).map_err(|e| e.to_string())
}
