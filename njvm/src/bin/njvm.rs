//! Unified NJVM compiler CLI:
//!   `njvm --target wasm|spirv|metal <input.nir> <output> [--kernel <name>]`

use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmitTarget {
    Wasm,
    Spirv,
    Metal,
    Wgsl,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("njvm: {e}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> &'static str {
    "usage: njvm --target <wasm|spirv|metal|wgsl> <input.nir> <output> [--kernel <name>]"
}

fn parse_target(s: &str) -> Result<EmitTarget, String> {
    match s {
        "wasm" | "wasm32" => Ok(EmitTarget::Wasm),
        "spirv" | "spv" => Ok(EmitTarget::Spirv),
        "metal" | "msl" => Ok(EmitTarget::Metal),
        "wgsl" => Ok(EmitTarget::Wgsl),
        other => Err(format!(
            "unsupported --target '{other}' (expected wasm, spirv, metal, or wgsl)"
        )),
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut target: Option<EmitTarget> = None;
    let mut kernel_name: Option<String> = None;
    let mut output_opt: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            "--target" | "-t" => {
                i += 1;
                let val = args.get(i).ok_or("--target requires a value")?;
                target = Some(parse_target(val)?);
            }
            s if s.starts_with("--target=") => {
                target = Some(parse_target(&s["--target=".len()..])?);
            }
            "--kernel" => {
                i += 1;
                let val = args.get(i).ok_or("--kernel requires a value")?;
                kernel_name = Some(val.clone());
            }
            s if s.starts_with("--kernel=") => {
                kernel_name = Some(s["--kernel=".len()..].to_string());
            }
            "-o" | "--output" => {
                i += 1;
                let val = args.get(i).ok_or("-o/--output requires a value")?;
                output_opt = Some(val.clone());
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'\n{}", usage()));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    let target = target.ok_or_else(|| format!("missing --target\n{}", usage()))?;
    let (input_path, output_path) = match (positional.as_slice(), output_opt.as_deref()) {
        ([inp, out], None) => (inp.as_str(), out.as_str()),
        ([inp], Some(out)) => (inp.as_str(), out),
        _ => return Err(usage().into()),
    };

    let bytes = std::fs::read(input_path).map_err(|e| format!("{input_path}: {e}"))?;
    let module = njvm_io::decode_module(&bytes).map_err(|e| format!("{input_path}: {e}"))?;

    let out_bytes: Vec<u8> = match target {
        EmitTarget::Wasm => njvm::wasm::emit(&module)?,
        EmitTarget::Spirv => njvm::spirv::compile_module_to_spirv(&module, kernel_name.as_deref())?,
        EmitTarget::Metal => {
            njvm_metal::compile_module_to_metal(&module, kernel_name.as_deref())?.into_bytes()
        }
        EmitTarget::Wgsl => {
            njvm::wgsl::compile_module_to_wgsl(&module, kernel_name.as_deref())?.into_bytes()
        }
    };

    std::fs::write(output_path, &out_bytes).map_err(|e| format!("{output_path}: {e}"))?;
    Ok(())
}
