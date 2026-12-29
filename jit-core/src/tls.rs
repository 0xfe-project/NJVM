//! JIT static-TLS slot allocator for Initial-Exec / Local-Exec TLS relocations
//! (`X64GotTpOff32`, `X64TpOff32`, `Arm64TlsIeAdrpPage21`, `Arm64TlsIeLdPageOff12`).
//!
//! Because `JIT_TLS_SLAB` is a static `#[thread_local]` / `thread_local!` array inside the host
//! binary, its offset relative to the thread pointer (`%fs:0` on x86_64 Linux, `tpidr_el0` on
//! ARM64 Linux) is identical across all threads in the process. Thus allocating a slice inside
//! this slab yields a true per-thread TP-relative offset (`tpoff`) that works identically from
//! every OS thread spawned before or after JIT compilation.

#[cfg(all(
    not(target_os = "none"),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod imp {
    use alloc::collections::BTreeMap;
    use alloc::format;
    use alloc::string::{String, ToString};
    use core::cell::UnsafeCell;
    use std::sync::Mutex;

    /// 16 KiB per-thread static TLS arena (2048 x u64, 16-byte aligned).
    const SLAB_BYTES: usize = 16 * 1024;

    #[repr(C, align(16))]
    struct TlsSlab(UnsafeCell<[u8; SLAB_BYTES]>);

    std::thread_local! {
        static JIT_TLS_SLAB: TlsSlab = const { TlsSlab(UnsafeCell::new([0u8; SLAB_BYTES])) };
    }

    struct Registry {
        next_offset: usize,
        slots: BTreeMap<String, usize>,
    }

    static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

    #[inline]
    fn thread_pointer() -> usize {
        let tp: usize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!("mov {}, fs:0", out(reg) tp, options(nostack, preserves_flags, pure, readonly));
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!("mrs {}, tpidr_el0", out(reg) tp, options(nostack, preserves_flags, pure, readonly));
        }
        tp
    }

    #[inline]
    fn slab_base_tpoff() -> isize {
        let base = JIT_TLS_SLAB.with(|s| s.0.get() as usize);
        let tp = thread_pointer();
        (base as isize).wrapping_sub(tp as isize)
    }

    /// Allocate or look up a thread-local slot by symbol name and return its signed
    /// TP-relative offset (`tpoff`, suitable for `X64GotTpOff32` / `Arm64TlsIe*`).
    pub fn alloc_tpoff(name: &str, size: usize, align: usize) -> Result<isize, String> {
        let mut guard = REGISTRY
            .lock()
            .map_err(|_| "JIT TLS registry poisoned".to_string())?;
        let reg = guard.get_or_insert_with(|| Registry {
            next_offset: 0,
            slots: BTreeMap::new(),
        });
        let rel = if let Some(&existing) = reg.slots.get(name) {
            existing
        } else {
            let a = align.max(8).next_power_of_two();
            let sz = size.max(8);
            let aligned = (reg.next_offset + a - 1) & !(a - 1);
            if aligned + sz > SLAB_BYTES {
                return Err(format!(
                    "JIT TLS slab exhausted allocating '{}' ({} bytes; cap={} bytes)",
                    name, sz, SLAB_BYTES
                ));
            }
            reg.next_offset = aligned + sz;
            reg.slots.insert(name.to_string(), aligned);
            aligned
        };
        Ok(slab_base_tpoff().wrapping_add(rel as isize))
    }

    /// Allocate a fresh anonymous thread-local block (e.g. a module's .tdata/.tbss section)
    /// and return its signed TP-relative offset (`tpoff`).
    pub fn alloc_tls_block(size: usize, align: usize) -> Result<isize, String> {
        let mut guard = REGISTRY
            .lock()
            .map_err(|_| "JIT TLS registry poisoned".to_string())?;
        let reg = guard.get_or_insert_with(|| Registry {
            next_offset: 0,
            slots: BTreeMap::new(),
        });
        let a = align.max(8).next_power_of_two();
        let sz = size.max(8);
        let aligned = (reg.next_offset + a - 1) & !(a - 1);
        if aligned + sz > SLAB_BYTES {
            return Err(format!(
                "JIT TLS slab exhausted allocating {} byte TLS block (cap={} bytes)",
                sz, SLAB_BYTES
            ));
        }
        reg.next_offset = aligned + sz;
        Ok(slab_base_tpoff().wrapping_add(aligned as isize))
    }

    /// Return the current thread's address for a previously allocated JIT TLS slot.
    pub fn current_thread_slot_ptr(tpoff: isize) -> *mut u8 {
        (thread_pointer() as isize).wrapping_add(tpoff) as *mut u8
    }
}

#[cfg(not(all(
    not(target_os = "none"),
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    use alloc::string::{String, ToString};

    pub fn alloc_tpoff(_name: &str, _size: usize, _align: usize) -> Result<isize, String> {
        Err("JIT Initial-Exec TLS is only supported on Linux x86_64/AArch64".to_string())
    }

    pub fn alloc_tls_block(_size: usize, _align: usize) -> Result<isize, String> {
        Err("JIT Initial-Exec TLS is only supported on Linux x86_64/AArch64".to_string())
    }

    pub fn current_thread_slot_ptr(_tpoff: isize) -> *mut u8 {
        core::ptr::null_mut()
    }
}

pub use imp::{alloc_tls_block, alloc_tpoff, current_thread_slot_ptr};

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::code_buf::CodeBuffer;
    use crate::reloc::ObjectLinker;
    use codegen_core::{RelocKind, RelocTarget, Relocation, SectionId, SymbolId};

    #[test]
    fn jit_tls_gottpoff_is_thread_isolated() {
        let tpoff = alloc_tpoff("__jit_test_tls_counter", 8, 8).expect("alloc_tpoff");
        // Emit x86_64 function: fn(delta: i64) -> i64
        //   mov rax, fs:[0]
        //   add rax, qword ptr [rip + sym@GOTTPOFF]
        //   add qword ptr [rax], rdi
        //   mov rax, qword ptr [rax]
        //   ret
        let mut buf = CodeBuffer::with_capacity(4096).expect("code buf");
        buf.begin_write();
        // mov rax, fs:[0] -> 64 48 8b 04 25 00 00 00 00
        buf.emit_bytes(&[0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0]);
        // add rax, [rip + disp32] -> 48 03 05 <disp32>
        buf.emit_bytes(&[0x48, 0x03, 0x05]);
        let reloc_off = buf.len() as u64;
        buf.emit_bytes(&[0, 0, 0, 0]);
        // add [rax], rdi -> 48 01 38
        buf.emit_bytes(&[0x48, 0x01, 0x38]);
        // mov rax, [rax] -> 48 8b 00
        buf.emit_bytes(&[0x48, 0x8b, 0x00]);
        // ret -> c3
        buf.emit_bytes(&[0xc3]);

        let reloc = Relocation {
            section: SectionId(0),
            offset: reloc_off,
            kind: RelocKind::X64GotTpOff32,
            target: RelocTarget::LocalSymbol(SymbolId(0)),
            addend: -4,
        };
        let mut linker = ObjectLinker::new(&mut buf);
        linker
            .apply(0, &reloc, tpoff as usize)
            .expect("apply X64GotTpOff32");
        let len = buf.len();
        buf.finish_write(0, len);

        let fn_addr = buf.as_ptr() as usize;
        let handles: alloc::vec::Vec<_> = (1i64..=4)
            .map(|tid| {
                std::thread::spawn(move || {
                    let f: extern "C" fn(i64) -> i64 = unsafe { core::mem::transmute(fn_addr) };
                    let a = f(tid * 10);
                    let b = f(1);
                    let c = f(2);
                    (a, b, c)
                })
            })
            .collect();
        for (idx, h) in handles.into_iter().enumerate() {
            let tid = (idx + 1) as i64;
            let (a, b, c) = h.join().expect("thread join");
            assert_eq!((a, b, c), (tid * 10, tid * 10 + 1, tid * 10 + 3));
        }
    }
}
