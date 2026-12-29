use codegen_core::{CompiledArtifact, ExternSymbol, ExternSymbolKind};
use jit_core::{dlsym::HostProcess, LoadedArtifact, SymbolResolver};

static JIT_DSO_HANDLE: u8 = 0;

struct JitHostResolver<'a> {
    host: &'a HostProcess,
}

impl SymbolResolver for JitHostResolver<'_> {
    fn resolve(&self, symbol: &ExternSymbol) -> Option<usize> {
        if symbol.kind == ExternSymbolKind::Data && symbol.name == "__dso_handle" {
            return Some(std::ptr::addr_of!(JIT_DSO_HANDLE) as usize);
        }
        <HostProcess as SymbolResolver>::resolve(self.host, symbol)
    }
}

pub fn load(artifact: &CompiledArtifact, host: &HostProcess) -> Result<LoadedArtifact, String> {
    let resolver = JitHostResolver { host };
    LoadedArtifact::load(artifact, &resolver)
}
