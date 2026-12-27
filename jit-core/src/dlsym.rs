//! Dynamic symbol resolution in the host process (T0 §3.4).
//!
//! Accepts logical unprefixed C symbol names (e.g., "printf", "malloc", "stdout").
//! Both POSIX and Apple `dlsym(RTLD_DEFAULT, name)` take unprefixed C names.

#[cfg(unix)]
mod imp {
    use core::ffi::c_void;

    #[cfg(target_os = "macos")]
    const RTLD_DEFAULT: *mut c_void = -2isize as *mut c_void;
    #[cfg(not(target_os = "macos"))]
    const RTLD_DEFAULT: *mut c_void = core::ptr::null_mut();

    unsafe extern "C" {
        fn dlopen(path: *const i8, flags: i32) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    }

    /// The main program and its globally loaded dependencies, including libc.
    pub struct HostProcess(*mut c_void);
    impl HostProcess {
        pub fn open() -> Option<Self> {
            let handle = unsafe {
                dlopen(core::ptr::null(), 2 /* RTLD_NOW */)
            };
            if handle.is_null() {
                None
            } else {
                Some(Self(handle))
            }
        }
        pub fn resolve(&self, name: &str) -> Option<usize> {
            lookup(self.0, name)
        }
    }
    impl Drop for HostProcess {
        fn drop(&mut self) {
            unsafe {
                dlclose(self.0);
            }
        }
    }
    pub fn resolve_symbol(name: &str) -> Option<usize> {
        lookup(RTLD_DEFAULT, name)
    }
    fn lookup(handle: *mut c_void, name: &str) -> Option<usize> {
        if name.is_empty() || name.as_bytes().contains(&0) {
            return None;
        }
        let mut buf = alloc::vec::Vec::with_capacity(name.len() + 1);
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        let ptr = unsafe { dlsym(handle, buf.as_ptr().cast::<i8>()) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr as usize)
        }
    }
}

#[cfg(unix)]
pub use imp::HostProcess;

#[cfg(windows)]
mod imp {
    use alloc::vec::Vec;
    use core::ffi::c_void;

    unsafe extern "system" {
        fn GetModuleHandleA(name: *const i8) -> *mut c_void;
        fn LoadLibraryA(name: *const i8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
    }

    const DEFAULT_DLLS: &[&[u8]] = &[
        b"msvcrt.dll\0",
        b"ucrtbase.dll\0",
        b"kernel32.dll\0",
    ];

    fn lookup_in(module: *mut c_void, cname: *const i8) -> Option<usize> {
        if module.is_null() {
            return None;
        }
        let ptr = unsafe { GetProcAddress(module, cname) };
        if ptr.is_null() {
            None
        } else {
            Some(ptr as usize)
        }
    }

    /// Windows host process symbol resolver: searches the current executable
    /// followed by standard C runtime and kernel DLLs (msvcrt, ucrtbase, kernel32).
    pub struct HostProcess {
        exe: *mut c_void,
        loaded: Vec<*mut c_void>,
    }

    impl HostProcess {
        pub fn open() -> Option<Self> {
            let exe = unsafe { GetModuleHandleA(core::ptr::null()) };
            let mut loaded = Vec::new();
            for dll in DEFAULT_DLLS {
                let h = unsafe { LoadLibraryA(dll.as_ptr().cast::<i8>()) };
                if !h.is_null() {
                    loaded.push(h);
                }
            }
            if exe.is_null() && loaded.is_empty() {
                None
            } else {
                Some(Self { exe, loaded })
            }
        }

        pub fn resolve(&self, name: &str) -> Option<usize> {
            if name.is_empty() || name.as_bytes().contains(&0) {
                return None;
            }
            let mut buf = Vec::with_capacity(name.len() + 1);
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
            let cname = buf.as_ptr().cast::<i8>();
            if let Some(addr) = lookup_in(self.exe, cname) {
                return Some(addr);
            }
            for &h in &self.loaded {
                if let Some(addr) = lookup_in(h, cname) {
                    return Some(addr);
                }
            }
            None
        }
    }

    impl Drop for HostProcess {
        fn drop(&mut self) {
            for h in self.loaded.drain(..) {
                unsafe {
                    FreeLibrary(h);
                }
            }
        }
    }

    pub fn resolve_symbol(name: &str) -> Option<usize> {
        HostProcess::open()?.resolve(name)
    }
}

#[cfg(windows)]
pub use imp::HostProcess;

#[cfg(not(any(unix, windows)))]
mod imp {
    pub fn resolve_symbol(_name: &str) -> Option<usize> {
        None
    }
}

/// Resolve a logical unprefixed C symbol name in the current process.
pub fn resolve_host_symbol(name: &str) -> Option<usize> {
    imp::resolve_symbol(name)
}

#[cfg(all(test, unix))]
mod tests {
    use super::resolve_host_symbol;

    #[test]
    fn resolves_standard_libc_symbols() {
        assert!(resolve_host_symbol("memcpy").is_some());
        assert!(resolve_host_symbol("strlen").is_some());
        assert!(resolve_host_symbol("__nonexistent_wnjr_jit_symbol_12345").is_none());
        assert!(resolve_host_symbol("").is_none());
    }
}
