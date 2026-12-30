//! `njvm [--target wasm|metal] [--kernel <name>] <module.nir> <out.wasm|out.metal>`
//!
//! Reads an NJVM Binary IR (.nir) module and emits either Wasm (default) or
//! native Metal Shading Language 3.x (.metal).

use std::process::ExitCode;

const USAGE: &str =
    "usage: njvm [--target wasm|metal] [--kernel <name>] <module.nir> <out.wasm|out.metal>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Wasm,
    Metal,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("njvm: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut target: Option<Target> = None;
    let mut kernel_name: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("--target requires a value (wasm|metal)")?;
                target = Some(match val.as_str() {
                    "wasm" => Target::Wasm,
                    "metal" | "msl" => Target::Metal,
                    other => {
                        return Err(format!("unknown target '{other}' (expected wasm or metal)"))
                    }
                });
            }
            "--kernel" => {
                i += 1;
                let val = args.get(i).ok_or("--kernel requires a value")?;
                kernel_name = Some(val.clone());
            }
            "-h" | "--help" => {
                eprintln!("{USAGE}");
                return Ok(ExitCode::SUCCESS);
            }
            _ => positional.push(args[i].clone()),
        }
        i += 1;
    }
    let [input, output] = positional.as_slice() else {
        eprintln!("{USAGE}");
        return Ok(ExitCode::from(2));
    };
    let effective_target = target.unwrap_or_else(|| {
        if output.ends_with(".metal") {
            Target::Metal
        } else {
            Target::Wasm
        }
    });
    let bytes = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let module = njvm_io::decode_module(&bytes).map_err(|e| format!("{input}: {e}"))?;
    match effective_target {
        Target::Wasm => {
            let wasm = njvm_link::emit(&module)?;
            std::fs::write(output, &wasm).map_err(|e| format!("{output}: {e}"))?;
        }
        Target::Metal => {
            let msl = njvm_metal::compile_module_to_metal(&module, kernel_name.as_deref())?;
            std::fs::write(output, msl.as_bytes()).map_err(|e| format!("{output}: {e}"))?;
        }
    }
    Ok(ExitCode::SUCCESS)
}
