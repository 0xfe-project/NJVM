//! End-to-end tests for single-file Wasm32 + WGSL linear-memory embedding
//! (`njvm::wasm::emit` + `njvm::wasm::gpu_embed`).
//!
//! Covers:
//! 1. Heterogeneous Wasm32 module with a GPU kernel and host functions calling
//!    `njvm_gpu_*` via `CallC` + `Expr::ExternGlobalAddr("__njvm_gpu_desc_<sym>")`
//!    + `Expr::ExternGlobalAddr("__njvm_gpu_blob_<sym>")` + static `DataReloc`:
//!    - `njvm::wasm::emit` succeeds and passes `wasmparser::Validator`.
//!    - Host imports `env.njvm_gpu_*` as standard Wasm imports.
//!    - Embedded Active Data Segment sits strictly after existing static data,
//!      is 8-byte aligned, does not overlap stack/heap, and raises `memory.min`
//!      and exported `__heap_base` when present.
//!    - Reading `40B njvm_gpu_desc_t + WGSL` at the linear address from the
//!      Active Data Segment matches `NJVM_GPU_DESC_MAGIC`, `NJVM_GPU_FORMAT_WGSL`,
//!      `blob_offset == 40`, workgroup size, `param_size`, and NUL-terminated WGSL.
//!    - The extracted WGSL parses and validates with `naga`, lowers to SPIR-V 1.3,
//!      and executes on Mesa lavapipe with 0 numeric error.
//! 2. WCC-like shadow-stack layout (`Module::stack_pointer` without exported
//!    `__heap_base`) places embedded descriptors strictly above initial `memory.min`
//!    and grows `memory.min` to cover them so initial heap and `sbrk()` never overlap.
//! 3. Pure CPU Wasm32 module (no `gpu_kernels`) emits zero GPU imports and zero
//!    extra Data Segments.
//! 4. Fixture emitter (`emit_wasm_fixture_for_node_test`) used by
//!    `node njvm-gpu-rt/web/test_njvm_gpu_web.mjs` to run a real `njvm`-emitted
//!    heterogeneous `.wasm` through `WebAssembly.instantiate` + `njvm_gpu_web.mjs`.

#[path = "support/lvp_dispatch.rs"]
mod lvp_dispatch;

use njvm::gpu_embed::{NJVM_GPU_DESC_MAGIC, NJVM_GPU_DESC_SIZE, NJVM_GPU_FORMAT_WGSL};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, DataReloc, DataRelocTarget, DataSegment, Export,
    ExportKind, Expr, ExternFunc, ExternGlobal, Function, Global, GlobalType, GpuBuiltin,
    GpuKernel, InitExpr, MemType, MemoryType, Module, Op, SegmentMode, TargetLayout, Type,
};
use wasmparser::{Operator, Parser, Payload, Validator};

fn require_gpu_or_skip(test_name: &str) -> bool {
    if lvp_dispatch::vulkan_available() {
        return true;
    }
    if std::env::var("NJVM_REQUIRE_GPU_RT").as_deref() == Ok("1") {
        panic!("{test_name}: NJVM_REQUIRE_GPU_RT=1 is set but no Vulkan device is reachable");
    }
    eprintln!("skipping {test_name}: no Vulkan device available (lavapipe ICD not reachable)");
    false
}

fn byte_idx4(elem_index: Expr) -> Expr {
    Expr::binary(
        BinaryOp::Mul,
        elem_index,
        Expr::Const {
            ty: Type::U32,
            val: ConstVal::I32(4),
        },
        Type::U32,
    )
}

fn global_elem_addr(base_ptr: Expr, elem_index: Expr) -> Expr {
    Expr::binary(
        BinaryOp::Add,
        base_ptr,
        Expr::Convert {
            from: Type::U32,
            to: Type::Ptr,
            val: Box::new(byte_idx4(elem_index)),
        },
        Type::Ptr,
    )
}

fn bytemuck_f32_slice(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn add_extern_c_fn(m: &mut Module, name: &str, params: Vec<AbiType>, ret: AbiType) -> u32 {
    let sig_idx = m.call_c_sigs.len() as u32;
    m.call_c_sigs.push(CallCSig {
        params,
        ret,
        fixed_args: None,
    });
    let fn_idx = m.extern_funcs.len() as u32;
    m.extern_funcs.push(ExternFunc {
        name: name.into(),
        sig: sig_idx,
        noreturn: false,
    });
    fn_idx
}

fn ptr_add(base: Expr, off: i32) -> Expr {
    Expr::binary(
        BinaryOp::Add,
        base,
        Expr::Const {
            ty: Type::Ptr,
            val: ConstVal::I32(off),
        },
        Type::Ptr,
    )
}

fn i32_const(v: i32) -> Expr {
    Expr::Const {
        ty: Type::I32,
        val: ConstVal::I32(v),
    }
}

fn u32_const(v: i32) -> Expr {
    Expr::Const {
        ty: Type::U32,
        val: ConstVal::I32(v),
    }
}

fn u64_const(v: i64) -> Expr {
    Expr::Const {
        ty: Type::U64,
        val: ConstVal::I64(v),
    }
}

/// Build a Wasm32 heterogeneous module with:
/// - 1 linear memory (`min_pages`) + static data segment at `initial_data_offset`
///   (including a 4-byte slot relocated to `__njvm_gpu_desc_vec_add`)
/// - func 0: GPU kernel `vec_add(a: ptr, b: ptr, out: ptr, n: u32)`
/// - func 1: exported `run_add(params_ptr: ptr, grid_x: u32) -> i32`
/// - func 2: exported `get_blob_ptr() -> ptr`
/// - func 3: exported `get_desc_ptr() -> ptr`
/// - func 4: exported `run_full_pipeline(scratch, a_host, b_host, out_host, n, do_download) -> i32`
/// - func 5: exported `free_three_bufs(scratch: ptr)`
fn build_heterogeneous_wasm32_module(initial_data_offset: i32, min_pages: u32) -> Module {
    let mut m = Module::with_target_layout(TargetLayout::wasm32());
    m.memories.push(MemoryType {
        min: min_pages,
        max: None,
        shared: false,
    });
    m.exports.push(Export {
        name: "memory".into(),
        kind: ExportKind::Memory,
        index: 0,
    });

    // Static data: 4-byte relocated descriptor pointer + ASCII tag.
    let mut static_bytes = vec![0u8; 4];
    static_bytes.extend_from_slice(b"hello static data");
    m.data.push(DataSegment {
        mode: SegmentMode::Active {
            index: 0,
            offset: InitExpr::i32(initial_data_offset),
        },
        bytes: static_bytes,
    });
    m.data_relocs.push(DataReloc {
        offset: initial_data_offset as u64,
        target: DataRelocTarget::ExternSymbol("__njvm_gpu_desc_vec_add".into()),
        addend: 0,
    });

    // External globals for descriptor and blob symbols.
    m.extern_globals.push(ExternGlobal {
        name: "__njvm_gpu_desc_vec_add".into(),
        ty: Type::U8,
        mutable: false,
        size: NJVM_GPU_DESC_SIZE as u32,
        align: 8,
    });
    m.extern_globals.push(ExternGlobal {
        name: "__njvm_gpu_blob_vec_add".into(),
        ty: Type::U8,
        mutable: false,
        size: 1,
        align: 1,
    });

    let fn_dispatch = add_extern_c_fn(
        &mut m,
        "njvm_gpu_dispatch",
        vec![
            AbiType::Ptr,
            AbiType::U32,
            AbiType::U32,
            AbiType::U32,
            AbiType::Ptr,
            AbiType::U32,
        ],
        AbiType::I32,
    );
    let fn_init = add_extern_c_fn(&mut m, "njvm_gpu_init", vec![], AbiType::I32);
    let fn_available = add_extern_c_fn(&mut m, "njvm_gpu_available", vec![], AbiType::I32);
    let fn_buf_alloc = add_extern_c_fn(
        &mut m,
        "njvm_gpu_buf_alloc",
        vec![AbiType::U64, AbiType::Ptr],
        AbiType::I32,
    );
    let fn_buf_upload = add_extern_c_fn(
        &mut m,
        "njvm_gpu_buf_upload",
        vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::U64],
        AbiType::I32,
    );
    let fn_buf_download = add_extern_c_fn(
        &mut m,
        "njvm_gpu_buf_download",
        vec![AbiType::Ptr, AbiType::Ptr, AbiType::U64, AbiType::U64],
        AbiType::I32,
    );
    let fn_buf_free = add_extern_c_fn(
        &mut m,
        "njvm_gpu_buf_free",
        vec![AbiType::Ptr],
        AbiType::Void,
    );
    let _fn_shutdown = add_extern_c_fn(&mut m, "njvm_gpu_shutdown", vec![], AbiType::Void);

    // func 0: GPU kernel vec_add(a, b, out, n)
    let mut kernel = Function::new(
        vec![Type::Ptr, Type::Ptr, Type::Ptr, Type::U32],
        vec![],
        vec![Type::U32, Type::F32, Type::F32],
    );
    kernel.body = vec![
        Op::LocalSet {
            idx: 4,
            val: Expr::GpuBuiltin(GpuBuiltin::GlobalInvocationIdX),
        },
        Op::If {
            cond: Expr::binary(
                BinaryOp::Ge,
                Expr::LocalGet(4),
                Expr::LocalGet(3),
                Type::U32,
            ),
            then_body: vec![Op::Return { vals: vec![] }],
            else_body: vec![],
        },
        Op::LocalSet {
            idx: 5,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(global_elem_addr(Expr::LocalGet(0), Expr::LocalGet(4))),
                offset: 0,
                align: 4,
            },
        },
        Op::LocalSet {
            idx: 6,
            val: Expr::Load {
                ty: MemType::F32,
                ptr: Box::new(global_elem_addr(Expr::LocalGet(1), Expr::LocalGet(4))),
                offset: 0,
                align: 4,
            },
        },
        Op::Store {
            ty: MemType::F32,
            ptr: global_elem_addr(Expr::LocalGet(2), Expr::LocalGet(4)),
            val: Expr::binary(
                BinaryOp::Add,
                Expr::LocalGet(5),
                Expr::LocalGet(6),
                Type::F32,
            ),
            offset: 0,
            align: 4,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(kernel);
    m.gpu_kernels.push(GpuKernel {
        func_idx: 0,
        name: "vec_add".into(),
        workgroup_size: [64, 1, 1],
    });

    // func 1: host run_add(params_ptr: ptr, grid_x: u32) -> i32
    let mut host_run = Function::new(vec![Type::Ptr, Type::U32], vec![Type::I32], vec![]);
    host_run.body = vec![Op::Return {
        vals: vec![Expr::CallC {
            func_idx: fn_dispatch,
            sig_override: None,
            args: vec![
                Expr::ExternGlobalAddr(0),
                Expr::LocalGet(1),
                u32_const(1),
                u32_const(1),
                Expr::LocalGet(0),
                u32_const(28),
            ],
        }],
    }];
    m.functions.push(host_run);
    m.exports.push(Export {
        name: "run_add".into(),
        kind: ExportKind::Function,
        index: 1,
    });

    // func 2: host get_blob_ptr() -> ptr
    let mut host_blob = Function::new(vec![], vec![Type::Ptr], vec![]);
    host_blob.body = vec![Op::Return {
        vals: vec![Expr::ExternGlobalAddr(1)],
    }];
    m.functions.push(host_blob);
    m.exports.push(Export {
        name: "get_blob_ptr".into(),
        kind: ExportKind::Function,
        index: 2,
    });

    // func 3: host get_desc_ptr() -> ptr
    let mut host_desc = Function::new(vec![], vec![Type::Ptr], vec![]);
    host_desc.body = vec![Op::Return {
        vals: vec![Expr::ExternGlobalAddr(0)],
    }];
    m.functions.push(host_desc);
    m.exports.push(Export {
        name: "get_desc_ptr".into(),
        kind: ExportKind::Function,
        index: 3,
    });

    // func 4: host run_full_pipeline(scratch, a_host, b_host, out_host, n, do_download) -> i32
    // Scratch layout (Wasm32 njvm_gpu_buf_t = 32 bytes each):
    //   scratch +  0: buf_a (device_addr u64 at +8)
    //   scratch + 32: buf_b (device_addr u64 at +40)
    //   scratch + 64: buf_out (device_addr u64 at +72)
    //   scratch + 96: params[28] = { a_dev: u64, b_dev: u64, out_dev: u64, n: u32 }
    let mut pipeline = Function::new(
        vec![
            Type::Ptr,
            Type::Ptr,
            Type::Ptr,
            Type::Ptr,
            Type::U32,
            Type::I32,
        ],
        vec![Type::I32],
        vec![Type::I32, Type::U64, Type::U32],
    );
    let lbl_fail = 1u32;
    let lbl_skip_dl = 2u32;
    let check_rc = || -> Op {
        Op::JmpIf {
            cond: Expr::binary(BinaryOp::Ne, Expr::LocalGet(6), i32_const(0), Type::I32),
            target: lbl_fail,
        }
    };
    pipeline.body = vec![
        Op::Label {
            id: 0,
            params: vec![],
        },
        Op::CallC {
            func_idx: fn_init,
            sig_override: None,
            args: vec![],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_available,
            sig_override: None,
            args: vec![],
            sret_dst: None,
            ret_local: Some(6),
        },
        Op::LocalSet {
            idx: 6,
            val: Expr::binary(BinaryOp::Sub, Expr::LocalGet(6), i32_const(1), Type::I32),
        },
        check_rc(),
        Op::LocalSet {
            idx: 7,
            val: Expr::binary(
                BinaryOp::Mul,
                Expr::Convert {
                    from: Type::U32,
                    to: Type::U64,
                    val: Box::new(Expr::LocalGet(4)),
                },
                u64_const(4),
                Type::U64,
            ),
        },
        Op::CallC {
            func_idx: fn_buf_alloc,
            sig_override: None,
            args: vec![Expr::LocalGet(7), Expr::LocalGet(0)],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_buf_alloc,
            sig_override: None,
            args: vec![Expr::LocalGet(7), ptr_add(Expr::LocalGet(0), 32)],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_buf_alloc,
            sig_override: None,
            args: vec![Expr::LocalGet(7), ptr_add(Expr::LocalGet(0), 64)],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_buf_upload,
            sig_override: None,
            args: vec![
                Expr::LocalGet(0),
                Expr::LocalGet(1),
                Expr::LocalGet(7),
                u64_const(0),
            ],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_buf_upload,
            sig_override: None,
            args: vec![
                ptr_add(Expr::LocalGet(0), 32),
                Expr::LocalGet(2),
                Expr::LocalGet(7),
                u64_const(0),
            ],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::Store {
            ty: MemType::I64,
            ptr: ptr_add(Expr::LocalGet(0), 96),
            val: Expr::Load {
                ty: MemType::I64,
                ptr: Box::new(ptr_add(Expr::LocalGet(0), 8)),
                offset: 0,
                align: 3,
            },
            offset: 0,
            align: 3,
        },
        Op::Store {
            ty: MemType::I64,
            ptr: ptr_add(Expr::LocalGet(0), 104),
            val: Expr::Load {
                ty: MemType::I64,
                ptr: Box::new(ptr_add(Expr::LocalGet(0), 40)),
                offset: 0,
                align: 3,
            },
            offset: 0,
            align: 3,
        },
        Op::Store {
            ty: MemType::I64,
            ptr: ptr_add(Expr::LocalGet(0), 112),
            val: Expr::Load {
                ty: MemType::I64,
                ptr: Box::new(ptr_add(Expr::LocalGet(0), 72)),
                offset: 0,
                align: 3,
            },
            offset: 0,
            align: 3,
        },
        Op::Store {
            ty: MemType::I32,
            ptr: ptr_add(Expr::LocalGet(0), 120),
            val: Expr::LocalGet(4),
            offset: 0,
            align: 2,
        },
        Op::LocalSet {
            idx: 8,
            val: Expr::binary(
                BinaryOp::Div,
                Expr::binary(BinaryOp::Add, Expr::LocalGet(4), u32_const(63), Type::U32),
                u32_const(64),
                Type::U32,
            ),
        },
        Op::CallC {
            func_idx: fn_dispatch,
            sig_override: None,
            args: vec![
                Expr::ExternGlobalAddr(0),
                Expr::LocalGet(8),
                u32_const(1),
                u32_const(1),
                ptr_add(Expr::LocalGet(0), 96),
                u32_const(28),
            ],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::JmpIf {
            cond: Expr::binary(BinaryOp::Eq, Expr::LocalGet(5), i32_const(0), Type::I32),
            target: lbl_skip_dl,
        },
        Op::CallC {
            func_idx: fn_buf_download,
            sig_override: None,
            args: vec![
                ptr_add(Expr::LocalGet(0), 64),
                Expr::LocalGet(3),
                Expr::LocalGet(7),
                u64_const(0),
            ],
            sret_dst: None,
            ret_local: Some(6),
        },
        check_rc(),
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![Expr::LocalGet(0)],
            sret_dst: None,
            ret_local: None,
        },
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![ptr_add(Expr::LocalGet(0), 32)],
            sret_dst: None,
            ret_local: None,
        },
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![ptr_add(Expr::LocalGet(0), 64)],
            sret_dst: None,
            ret_local: None,
        },
        Op::Label {
            id: lbl_skip_dl,
            params: vec![],
        },
        Op::Return {
            vals: vec![i32_const(0)],
        },
        Op::Label {
            id: lbl_fail,
            params: vec![],
        },
        Op::Return {
            vals: vec![Expr::LocalGet(6)],
        },
    ];
    m.functions.push(pipeline);
    m.exports.push(Export {
        name: "run_full_pipeline".into(),
        kind: ExportKind::Function,
        index: 4,
    });

    // func 5: host free_three_bufs(scratch: ptr)
    let mut free_fn = Function::new(vec![Type::Ptr], vec![], vec![]);
    free_fn.body = vec![
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![Expr::LocalGet(0)],
            sret_dst: None,
            ret_local: None,
        },
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![ptr_add(Expr::LocalGet(0), 32)],
            sret_dst: None,
            ret_local: None,
        },
        Op::CallC {
            func_idx: fn_buf_free,
            sig_override: None,
            args: vec![ptr_add(Expr::LocalGet(0), 64)],
            sret_dst: None,
            ret_local: None,
        },
        Op::Return { vals: vec![] },
    ];
    m.functions.push(free_fn);
    m.exports.push(Export {
        name: "free_three_bufs".into(),
        kind: ExportKind::Function,
        index: 5,
    });

    m
}

struct ParsedWasm {
    imports: Vec<(String, String)>,
    memory_min_pages: Option<u64>,
    global_inits: Vec<Option<i32>>,
    exported_globals: Vec<(String, u32)>,
    active_data: Vec<(u32, Vec<u8>)>,
    first_i32_const_by_func: Vec<Option<i32>>,
}

fn parse_and_validate_wasm(bytes: &[u8]) -> ParsedWasm {
    Validator::new()
        .validate_all(bytes)
        .expect("emitted wasm must pass wasmparser::Validator");

    let mut imports = Vec::new();
    let mut memory_min_pages = None;
    let mut global_inits = Vec::new();
    let mut exported_globals = Vec::new();
    let mut active_data = Vec::new();
    let mut first_i32_const_by_func = Vec::new();

    for payload in Parser::new(0).parse_all(bytes) {
        match payload.expect("valid wasm payload") {
            Payload::ImportSection(reader) => {
                for group in reader {
                    match group.expect("valid import group") {
                        wasmparser::Imports::Single(_, imp) => {
                            imports.push((imp.module.to_string(), imp.name.to_string()));
                        }
                        wasmparser::Imports::Compact1 { module, items } => {
                            for item in items {
                                let item = item.expect("valid compact1 item");
                                imports.push((module.to_string(), item.name.to_string()));
                            }
                        }
                        wasmparser::Imports::Compact2 { module, names, .. } => {
                            for name in names {
                                imports.push((
                                    module.to_string(),
                                    name.expect("valid compact2 name").to_string(),
                                ));
                            }
                        }
                    }
                }
            }
            Payload::MemorySection(reader) => {
                for mem in reader {
                    let mem = mem.expect("valid memory");
                    if memory_min_pages.is_none() {
                        memory_min_pages = Some(mem.initial);
                    }
                }
            }
            Payload::GlobalSection(reader) => {
                for g in reader {
                    let g = g.expect("valid global");
                    let mut ops = g.init_expr.get_operators_reader();
                    let init = match ops.read() {
                        Ok(Operator::I32Const { value }) => Some(value),
                        _ => None,
                    };
                    global_inits.push(init);
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp.expect("valid export");
                    if matches!(exp.kind, wasmparser::ExternalKind::Global) {
                        exported_globals.push((exp.name.to_string(), exp.index));
                    }
                }
            }
            Payload::DataSection(reader) => {
                for seg in reader {
                    let seg = seg.expect("valid data segment");
                    if let wasmparser::DataKind::Active {
                        memory_index: 0,
                        offset_expr,
                    } = seg.kind
                    {
                        let mut ops = offset_expr.get_operators_reader();
                        if let Ok(Operator::I32Const { value }) = ops.read() {
                            active_data.push((value as u32, seg.data.to_vec()));
                        }
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut found = None;
                let mut ops = body.get_operators_reader().expect("valid code body");
                while !ops.eof() {
                    if let Operator::I32Const { value } = ops.read().expect("valid op") {
                        found = Some(value);
                        break;
                    }
                }
                first_i32_const_by_func.push(found);
            }
            _ => {}
        }
    }

    ParsedWasm {
        imports,
        memory_min_pages,
        global_inits,
        exported_globals,
        active_data,
        first_i32_const_by_func,
    }
}

fn wgsl_to_spirv(name: &str, wgsl_src: &str) -> Vec<u8> {
    let module = naga::front::wgsl::parse_str(wgsl_src).unwrap_or_else(|e| {
        panic!(
            "{name}: naga failed to parse embedded WGSL: {}
--- WGSL ---
{wgsl_src}",
            e.emit_to_string(wgsl_src)
        )
    });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "{name}: naga validation failed: {}
--- WGSL ---
{wgsl_src}",
            e.emit_to_string(wgsl_src)
        )
    });
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        ..naga::back::spv::Options::default()
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, None)
        .unwrap_or_else(|e| panic!("{name}: naga spv lowering failed: {e}"));
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in &words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

#[test]
fn wasm_wgsl_embed_roundtrip_and_lavapipe_e2e() {
    let m = build_heterogeneous_wasm32_module(1024, 2);
    let wasm_bytes = njvm::wasm::emit(&m).expect("njvm::wasm::emit should succeed");
    let parsed = parse_and_validate_wasm(&wasm_bytes);

    // 1. Standard env.njvm_gpu_* imports are present.
    for expected_imp in [
        "njvm_gpu_init",
        "njvm_gpu_available",
        "njvm_gpu_buf_alloc",
        "njvm_gpu_buf_upload",
        "njvm_gpu_dispatch",
        "njvm_gpu_buf_download",
        "njvm_gpu_buf_free",
    ] {
        assert!(
            parsed
                .imports
                .iter()
                .any(|(mod_name, field)| mod_name == "env" && field == expected_imp),
            "expected env.{expected_imp} import, got {:?}",
            parsed.imports
        );
    }

    // 2. Active Data Segments: static data + embedded desc+WGSL segment.
    assert_eq!(
        parsed.active_data.len(),
        2,
        "expected 2 active data segments (static + 1 kernel)"
    );
    let (static_off, static_bytes) = &parsed.active_data[0];
    let (desc_off, desc_seg) = &parsed.active_data[1];
    assert_eq!(*static_off, 1024);
    assert!(
        *desc_off >= *static_off + static_bytes.len() as u32,
        "embedded desc segment ({desc_off}) must not overlap static data"
    );
    assert_eq!(
        desc_off % 8,
        0,
        "embedded desc segment must be 8-byte aligned"
    );

    // Static data relocation at offset 1024 must have been patched to desc_off.
    let patched_desc_ptr = u32::from_le_bytes(static_bytes[0..4].try_into().unwrap());
    assert_eq!(
        patched_desc_ptr, *desc_off,
        "static DataReloc for __njvm_gpu_desc_vec_add must be patched to embedded linear address"
    );

    // 3. Host functions resolved __njvm_gpu_desc_vec_add and __njvm_gpu_blob_vec_add.
    assert_eq!(parsed.first_i32_const_by_func[1], Some(*desc_off as i32));
    assert_eq!(
        parsed.first_i32_const_by_func[2],
        Some((*desc_off + NJVM_GPU_DESC_SIZE as u32) as i32)
    );
    assert_eq!(parsed.first_i32_const_by_func[3], Some(*desc_off as i32));

    // 4. Decode 40-byte njvm_gpu_desc_t header + NUL-terminated WGSL.
    assert!(desc_seg.len() > NJVM_GPU_DESC_SIZE);
    let magic = u32::from_le_bytes(desc_seg[0..4].try_into().unwrap());
    let format = u32::from_le_bytes(desc_seg[4..8].try_into().unwrap());
    let blob_len = u64::from_le_bytes(desc_seg[8..16].try_into().unwrap());
    let blob_offset = i64::from_le_bytes(desc_seg[16..24].try_into().unwrap());
    let wg_x = u32::from_le_bytes(desc_seg[24..28].try_into().unwrap());
    let wg_y = u32::from_le_bytes(desc_seg[28..32].try_into().unwrap());
    let wg_z = u32::from_le_bytes(desc_seg[32..36].try_into().unwrap());
    let param_size = u32::from_le_bytes(desc_seg[36..40].try_into().unwrap());

    assert_eq!(magic, NJVM_GPU_DESC_MAGIC);
    assert_eq!(format, NJVM_GPU_FORMAT_WGSL);
    assert_eq!(blob_offset, NJVM_GPU_DESC_SIZE as i64);
    assert_eq!((wg_x, wg_y, wg_z), (64, 1, 1));
    assert_eq!(param_size, 28);
    assert_eq!(NJVM_GPU_DESC_SIZE + blob_len as usize, desc_seg.len());

    let blob_slice = &desc_seg[NJVM_GPU_DESC_SIZE..];
    assert_eq!(
        blob_slice.last(),
        Some(&0u8),
        "embedded WGSL must be NUL-terminated"
    );
    let wgsl_src = std::str::from_utf8(&blob_slice[..blob_slice.len() - 1])
        .expect("embedded WGSL must be valid UTF-8");

    // 5. Validate with naga and lower to SPIR-V 1.3.
    let spv = wgsl_to_spirv("vec_add", wgsl_src);

    // 6. Real execution on Mesa lavapipe with 0 numeric error.
    if !require_gpu_or_skip("wasm_wgsl_embed_roundtrip_and_lavapipe_e2e") {
        return;
    }
    const N: u32 = 256;
    let a: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..N).map(|i| (N - i) as f32 * 0.25).collect();
    let a_off: u64 = 0;
    let b_off: u64 = (N as u64) * 4;
    let out_off: u64 = 2 * (N as u64) * 4;
    let mut heap = vec![0u8; (out_off + (N as u64) * 4) as usize];
    heap[a_off as usize..(a_off as usize + a.len() * 4)].copy_from_slice(&bytemuck_f32_slice(&a));
    heap[b_off as usize..(b_off as usize + b.len() * 4)].copy_from_slice(&bytemuck_f32_slice(&b));

    let mut params = Vec::new();
    params.extend_from_slice(&a_off.to_le_bytes());
    params.extend_from_slice(&b_off.to_le_bytes());
    params.extend_from_slice(&out_off.to_le_bytes());
    params.extend_from_slice(&N.to_le_bytes());

    let workgroups = (N.div_ceil(64), 1, 1);
    lvp_dispatch::dispatch_compute(&spv, "vec_add", &mut heap, &params, workgroups)
        .expect("lavapipe dispatch of embedded WGSL failed");

    for i in 0..N as usize {
        let got = f32::from_le_bytes(
            heap[out_off as usize + i * 4..out_off as usize + i * 4 + 4]
                .try_into()
                .unwrap(),
        );
        let want = a[i] + b[i];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "vec_add[{i}]: got {got}, want {want} (0 error required)"
        );
    }
}

#[test]
fn wasm_wgsl_embed_grows_memory_pages_and_raises_heap_base() {
    // 1. Near page-0 boundary without stack/heap globals -> grows memory.min to >= 2.
    let m_spill = build_heterogeneous_wasm32_module(65536 - 32, 1);
    let wasm_spill = njvm::wasm::emit(&m_spill).expect("emit should succeed");
    let parsed_spill = parse_and_validate_wasm(&wasm_spill);
    assert!(
        parsed_spill.memory_min_pages.unwrap_or(0) >= 2,
        "expected memory.min >= 2 after spilling past page 0, got {:?}",
        parsed_spill.memory_min_pages
    );

    // 2. Module with exported __heap_base global -> places embedded segment at >= __heap_base
    //    and raises __heap_base (16-byte aligned) past the embedded segment.
    let mut m_hb = build_heterogeneous_wasm32_module(1024, 2);
    m_hb.globals.push(Global {
        ty: GlobalType {
            ty: Type::I32,
            mutable: false,
        },
        init: InitExpr::i32(65536),
    });
    m_hb.exports.push(Export {
        name: "__heap_base".into(),
        kind: ExportKind::Global,
        index: 0,
    });
    let wasm_hb = njvm::wasm::emit(&m_hb).expect("emit with __heap_base should succeed");
    let parsed_hb = parse_and_validate_wasm(&wasm_hb);
    let (desc_off, desc_seg) = &parsed_hb.active_data[1];
    assert!(
        *desc_off >= 65536,
        "embedded segment must be >= original __heap_base"
    );
    let hb_idx = parsed_hb
        .exported_globals
        .iter()
        .find(|(n, _)| n == "__heap_base")
        .expect("__heap_base export must be preserved")
        .1;
    let new_hb = parsed_hb.global_inits[hb_idx as usize].expect("i32 __heap_base init") as u32;
    assert_eq!(new_hb % 16, 0, "raised __heap_base must be 16-byte aligned");
    assert!(
        new_hb >= *desc_off + desc_seg.len() as u32,
        "raised __heap_base ({new_hb}) must sit strictly past embedded segment"
    );

    // 3. WCC-like shadow-stack module (stack_pointer present, no exported __heap_base):
    //    places embedded segment strictly above initial memory.min (4 pages = 256 KiB)
    //    and raises memory.min to >= 5 so initial heap and sbrk() never overlap descriptors.
    let mut m_wcc = build_heterogeneous_wasm32_module(4096, 4);
    m_wcc.globals.push(Global {
        ty: GlobalType {
            ty: Type::I32,
            mutable: true,
        },
        init: InitExpr::i32(131072),
    });
    m_wcc.stack_pointer = Some(0);
    let wasm_wcc = njvm::wasm::emit(&m_wcc).expect("emit WCC layout should succeed");
    let parsed_wcc = parse_and_validate_wasm(&wasm_wcc);
    let (wcc_desc_off, _) = &parsed_wcc.active_data[1];
    assert!(
        *wcc_desc_off >= 4 * 65536,
        "WCC layout embedded segment ({wcc_desc_off}) must sit above initial 4-page heap"
    );
    assert!(
        parsed_wcc.memory_min_pages.unwrap_or(0) >= 5,
        "WCC layout must raise memory.min to cover embedded segment, got {:?}",
        parsed_wcc.memory_min_pages
    );
}

#[test]
fn wasm_pure_cpu_module_has_zero_gpu_imports_and_zero_extra_segments() {
    let mut m = Module::with_target_layout(TargetLayout::wasm32());
    m.memories.push(MemoryType {
        min: 1,
        max: None,
        shared: false,
    });
    m.data.push(DataSegment {
        mode: SegmentMode::Active {
            index: 0,
            offset: InitExpr::i32(64),
        },
        bytes: b"cpu only".to_vec(),
    });
    let mut add = Function::new(vec![Type::I32, Type::I32], vec![Type::I32], vec![]);
    add.body = vec![Op::Return {
        vals: vec![Expr::binary(
            BinaryOp::Add,
            Expr::LocalGet(0),
            Expr::LocalGet(1),
            Type::I32,
        )],
    }];
    m.functions.push(add);
    m.exports.push(Export {
        name: "add".into(),
        kind: ExportKind::Function,
        index: 0,
    });

    let wasm_bytes = njvm::wasm::emit(&m).expect("pure CPU emit should succeed");
    let parsed = parse_and_validate_wasm(&wasm_bytes);

    assert!(
        parsed.imports.is_empty(),
        "pure CPU module must have 0 imports, got {:?}",
        parsed.imports
    );
    assert_eq!(
        parsed.active_data.len(),
        1,
        "pure CPU module must have 0 extra data segments"
    );
    assert_eq!(parsed.memory_min_pages, Some(1));
}

/// Helper invoked by `njvm-gpu-rt/web/test_njvm_gpu_web.mjs` to emit a real
/// `njvm::wasm::emit` heterogeneous `.wasm` binary to `NJVM_EMIT_WASM_OUT`.
#[test]
#[ignore]
fn emit_wasm_fixture_for_node_test() {
    let out_path = std::env::var("NJVM_EMIT_WASM_OUT")
        .expect("NJVM_EMIT_WASM_OUT must be set when running emit_wasm_fixture_for_node_test");
    let m = build_heterogeneous_wasm32_module(1024, 4);
    let wasm_bytes = njvm::wasm::emit(&m).expect("njvm::wasm::emit fixture must succeed");
    Validator::new()
        .validate_all(&wasm_bytes)
        .expect("emitted fixture wasm must validate");
    std::fs::write(&out_path, &wasm_bytes)
        .unwrap_or_else(|e| panic!("failed to write fixture wasm to {out_path}: {e}"));
}
