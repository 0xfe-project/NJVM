use codegen_core::*;
use njvm_ir::*;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const LEVELS: [OptimizationLevel; 3] = [
    OptimizationLevel::O0,
    OptimizationLevel::O1,
    OptimizationLevel::O2,
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Runner {
    Host,
    UnicornLinuxX86_64,
}

impl Runner {
    pub fn available() -> Vec<Runner> {
        let mut runners = Vec::new();
        if cfg!(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(
                target_os = "linux",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )
        )) {
            runners.push(Runner::Host);
        }
        if std::env::var_os("NJVM_TEST_UNICORN_PYTHON").is_some() {
            runners.push(Runner::UnicornLinuxX86_64);
        }
        runners
    }

    fn is_x86_64(self) -> bool {
        self == Runner::UnicornLinuxX86_64 || cfg!(target_arch = "x86_64")
    }

    fn is_macos(self) -> bool {
        self == Runner::Host && cfg!(target_os = "macos")
    }

    pub fn layout(self) -> TargetLayout {
        match (self.is_macos(), self.is_x86_64()) {
            (true, _) => TargetLayout::darwin_arm64(),
            (false, true) => TargetLayout::linux_x86_64(),
            (false, false) => TargetLayout::linux_arm64(),
        }
    }

    pub fn target(self) -> TargetSpec {
        match (self.is_macos(), self.is_x86_64()) {
            (true, _) => TargetSpec::darwin_arm64_aot(),
            (false, true) => TargetSpec::linux_x86_64_native(),
            (false, false) => TargetSpec::linux_arm64_native(),
        }
    }

    pub fn compile(
        self,
        module: &Module,
        level: OptimizationLevel,
    ) -> Result<Vec<u8>, CodegenError> {
        let artifact = njvm::compile_artifact(self.target(), module, level, None)?;
        Ok(aot_core::emit_artifact_object(&artifact)
            .expect("emit an object")
            .to_vec())
    }

    fn compile_and_link(self, driver: &Path, object: &Path, executable: &Path) {
        let mut linker = match self {
            Runner::Host => Command::new("cc"),
            Runner::UnicornLinuxX86_64 => {
                let mut zig = Command::new("zig");
                zig.args(["cc", "-target", "x86_64-linux-musl", "-static"]);
                zig
            }
        };
        let status = linker
            .args(["-O1", "-w"])
            .args([driver, object])
            .arg("-o")
            .arg(executable)
            .status()
            .expect("run the C compiler");
        assert!(status.success(), "linking {} failed", driver.display());
    }

    fn command(self, executable: &Path) -> Command {
        match self {
            Runner::Host => Command::new(executable),
            Runner::UnicornLinuxX86_64 => {
                let python = std::env::var_os("NJVM_TEST_UNICORN_PYTHON").unwrap();
                let mut command = Command::new(python);
                command
                    .arg(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/tests/support/run_elf.py"
                    ))
                    .arg(executable);
                command
            }
        }
    }

    pub fn run(self, name: &str, module: &Module, level: OptimizationLevel, driver: &str) {
        let object = self
            .compile(module, level)
            .unwrap_or_else(|error| panic!("{name} {self:?} {level:?}: {error:?}"));
        let directory = scratch_directory(name);
        let path = |file: &str| directory.join(file);
        std::fs::write(path("module.o"), object).unwrap();
        std::fs::write(path("driver.c"), driver).unwrap();
        self.compile_and_link(&path("driver.c"), &path("module.o"), &path("check"));
        let output = self.command(&path("check")).output().unwrap();
        assert!(
            output.status.success(),
            "{name} {self:?} {level:?} in {}: {}\n{}{}",
            directory.display(),
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
}

fn scratch_directory(name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let directory =
        std::env::temp_dir().join(format!("njvm-execute-{}-{id}-{name}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    directory
}

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() >> 16) as usize % bound
    }

    pub fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }
}
