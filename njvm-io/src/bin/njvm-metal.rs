//! `njvm-metal <input.nir> <output.metal> [--kernel <name>]`

use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("njvm-metal: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional = Vec::new();
    let mut kernel_name: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--kernel" {
            i += 1;
            let name = args.get(i).ok_or("--kernel requires a value")?;
            kernel_name = Some(name.clone());
        } else {
            positional.push(args[i].clone());
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err("usage: njvm-metal <input.nir> <output.metal> [--kernel <name>]".into());
    }
    let bytes = std::fs::read(&positional[0]).map_err(|e| format!("{}: {e}", positional[0]))?;
    let module = njvm_io::decode_module(&bytes).map_err(|e| format!("{}: {e}", positional[0]))?;
    let msl = njvm_metal::compile_module_to_metal(&module, kernel_name.as_deref())?;
    std::fs::write(&positional[1], msl.as_bytes())
        .map_err(|e| format!("{}: {e}", positional[1]))?;
    Ok(())
}
