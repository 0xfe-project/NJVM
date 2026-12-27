//! Native execution of trusted NJVM v2 files only.
use std::process::ExitCode;
#[cfg(all(
    any(target_os = "linux", target_os = "windows", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod runner;
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows", target_os = "macos"),
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod runner {
    pub fn run() -> Result<i32, String> {
        Err("requires Linux, Windows, or macOS x86-64/AArch64".into())
    }
}
fn main() -> ExitCode {
    match runner::run() {
        Ok(n) => ExitCode::from(n as u8),
        Err(e) => {
            eprintln!("njvm-jit: {e}");
            ExitCode::FAILURE
        }
    }
}
