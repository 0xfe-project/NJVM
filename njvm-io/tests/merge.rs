//! Tests and latency benchmark for multi-module `.nir` v1 merging (`njvm_io::merge`).

use std::time::Instant;

use njvm_io::{merge_nir_bytes, read_module, write_module, MergeOptions};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, DataReloc, DataRelocTarget, DataSegment, DataSymbol,
    Export, ExportKind, Expr, ExternFunc, ExternGlobal, Function, Module, Op, SegmentMode,
    TargetLayout, Type,
};

fn make_add_fn() -> Function {
    let mut f = Function::new(vec![Type::I32, Type::I32], vec![Type::I32], vec![]);
    f.body = vec![Op::Return {
        vals: vec![Expr::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(Expr::LocalGet(0)),
            rhs: Box::new(Expr::LocalGet(1)),
            ty: Type::I32,
        }],
    }];
    f
}

fn make_const_fn(v: i32) -> Function {
    let mut f = Function::new(vec![], vec![Type::I32], vec![]);
    f.body = vec![Op::Return {
        vals: vec![Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }],
    }];
    f
}

#[test]
fn merge_internalizes_cross_module_call_and_passes_verifier() {
    // Module A: exports `main` calling external `helper(10, 32)` via Op::CallC
    let mut mod_a = Module::with_target_layout(TargetLayout::linux_x86_64());
    mod_a.call_c_sigs.push(CallCSig {
        params: vec![AbiType::I32, AbiType::I32],
        ret: AbiType::I32,
        fixed_args: None,
    });
    mod_a.extern_funcs.push(ExternFunc {
        name: "helper".into(),
        sig: 0,
        noreturn: false,
    });
    let mut main_fn = Function::new(vec![], vec![Type::I32], vec![Type::I32]);
    main_fn.body = vec![
        Op::CallC {
            func_idx: 0,
            sig_override: None,
            args: vec![
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(10),
                },
                Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(32),
                },
            ],
            sret_dst: None,
            ret_local: Some(0),
        },
        Op::Return {
            vals: vec![Expr::LocalGet(0)],
        },
    ];
    mod_a.functions.push(main_fn);
    mod_a.exports.push(Export {
        name: "main".into(),
        kind: ExportKind::Function,
        index: 0,
    });

    // Module B: defines `helper` + an unused `dead_fn`
    let mut mod_b = Module::with_target_layout(TargetLayout::linux_x86_64());
    mod_b.functions.push(make_add_fn());
    mod_b.functions.push(make_const_fn(999));
    mod_b.exports.push(Export {
        name: "helper".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    mod_b.exports.push(Export {
        name: "dead_fn".into(),
        kind: ExportKind::Function,
        index: 1,
    });

    let bytes_a = write_module(&mod_a);
    let bytes_b = write_module(&mod_b);

    let out = merge_nir_bytes(
        &[&bytes_a, &bytes_b],
        &MergeOptions {
            gc_roots: Some(vec!["main".into()]),
            ..Default::default()
        },
    )
    .expect("merge_nir_bytes failed");

    assert_eq!(out.stats.input_modules, 2);
    assert_eq!(out.stats.input_functions, 3);
    assert_eq!(out.stats.live_functions, 2);
    assert_eq!(out.stats.stripped_functions, 1);
    assert_eq!(out.stats.internalized_calls, 1);

    let merged = read_module(&out.bytes).expect("merged module must pass N3 verifier");
    assert_eq!(merged.functions.len(), 2);
    assert!(
        merged.extern_funcs.is_empty(),
        "helper should be internalized"
    );
    assert!(merged.exports.iter().any(|e| e.name == "main"));
    assert!(merged.exports.iter().any(|e| e.name == "helper"));
    assert!(!merged.exports.iter().any(|e| e.name == "dead_fn"));

    // Check that main's Op::CallC was rewritten to Op::CallCIndirect(FuncAddr(1))
    match &merged.functions[0].body[0] {
        Op::CallCIndirect {
            callee: Expr::FuncAddr(fid),
            ..
        } => assert_eq!(*fid, 1),
        other => panic!("expected CallCIndirect(FuncAddr(1)), got {other:?}"),
    }
}

#[test]
fn merge_strong_overrides_weak_and_disambiguates_local_data() {
    // Module A: weak `pick_me` returning 1, plus local data `__const_0` = [1, 2, 3, 4]
    let mut mod_a = Module::with_target_layout(TargetLayout::linux_x86_64());
    mod_a.functions.push(make_const_fn(1));
    mod_a.exports.push(Export {
        name: "pick_me".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    mod_a.weak_exports.push("pick_me".into());
    mod_a.data.push(DataSegment {
        mode: SegmentMode::Passive,
        bytes: vec![1, 2, 3, 4],
    });
    mod_a.data_symbols.push(DataSymbol {
        name: "__const_0".into(),
        offset: 0,
        size: 4,
        is_bss: false,
        is_tls: false,
        weak: false,
        is_local: true,
        align: 4,
        bind_name: Some("__const_0".into()),
    });
    mod_a.extern_globals.push(ExternGlobal {
        name: "__const_0".into(),
        ty: Type::Ptr,
        mutable: false,
        size: 4,
        align: 4,
    });

    // Module B: strong `pick_me` returning 42, plus local data `__const_0` = [9, 8, 7, 6]
    // and a vtable data symbol referencing a local function `vtable_target`
    let mut mod_b = Module::with_target_layout(TargetLayout::linux_x86_64());
    mod_b.functions.push(make_const_fn(42));
    mod_b.functions.push(make_const_fn(77));
    mod_b.exports.push(Export {
        name: "pick_me".into(),
        kind: ExportKind::Function,
        index: 0,
    });
    mod_b.data.push(DataSegment {
        mode: SegmentMode::Passive,
        bytes: vec![9, 8, 7, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    });
    mod_b.data_symbols.push(DataSymbol {
        name: "__const_0".into(),
        offset: 0,
        size: 4,
        is_bss: false,
        is_tls: false,
        weak: false,
        is_local: true,
        align: 4,
        bind_name: Some("__const_0".into()),
    });
    mod_b.data_symbols.push(DataSymbol {
        name: "MY_VTABLE".into(),
        offset: 8,
        size: 8,
        is_bss: false,
        is_tls: false,
        weak: false,
        is_local: false,
        align: 8,
        bind_name: None,
    });
    mod_b.data_relocs.push(DataReloc {
        offset: 8,
        target: DataRelocTarget::LocalFunc(1),
        addend: 0,
    });
    mod_b.extern_globals.push(ExternGlobal {
        name: "__const_0".into(),
        ty: Type::Ptr,
        mutable: false,
        size: 4,
        align: 4,
    });

    let ba = write_module(&mod_a);
    let bb = write_module(&mod_b);

    let out = merge_nir_bytes(
        &[&ba, &bb],
        &MergeOptions {
            gc_roots: Some(vec!["pick_me".into(), "MY_VTABLE".into()]),
            ..Default::default()
        },
    )
    .expect("merge failed");

    let merged = read_module(&out.bytes).expect("verify failed");
    // Strong pick_me (42) + vtable_target (77) kept; weak pick_me (1) stripped
    assert_eq!(merged.functions.len(), 2);
    assert_eq!(merged.functions[0], make_const_fn(42));
    assert_eq!(merged.functions[1], make_const_fn(77));
    assert!(merged.weak_exports.is_empty());

    // Unreferenced local data symbols are stripped under GC; MY_VTABLE is kept and rebased
    let names: Vec<&str> = merged
        .data_symbols
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert!(!names.contains(&"__njvm_m0___const_0"));
    assert!(!names.contains(&"__njvm_m1___const_0"));
    let vt = merged
        .data_symbols
        .iter()
        .find(|s| s.name == "MY_VTABLE")
        .unwrap();

    // Without GC, both local data symbols are preserved and disambiguated
    let out_nogc = merge_nir_bytes(&[&ba, &bb], &MergeOptions::default()).expect("merge no-gc");
    let merged_nogc = read_module(&out_nogc.bytes).expect("verify no-gc");
    let nogc_names: Vec<&str> = merged_nogc
        .data_symbols
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert!(nogc_names.contains(&"__njvm_m0___const_0"));
    assert!(nogc_names.contains(&"__njvm_m1___const_0"));
    assert_eq!(vt.offset, 16 + 8);
    assert_eq!(merged.data_relocs.len(), 1);
    assert_eq!(merged.data_relocs[0].offset, 16 + 8);
    assert_eq!(merged.data_relocs[0].target, DataRelocTarget::LocalFunc(1));
}

#[test]
fn bench_merge_150_modules_3000_functions() {
    // Simulate a 150-crate Cargo graph (~3,000 functions, 70% dead generics)
    let num_mods = 150usize;
    let funcs_per_mod = 20usize;
    let mut raw_mods: Vec<Vec<u8>> = Vec::with_capacity(num_mods);

    for m in 0..num_mods {
        let mut module = Module::with_target_layout(TargetLayout::linux_x86_64());
        module.call_c_sigs.push(CallCSig {
            params: vec![AbiType::I32],
            ret: AbiType::I32,
            fixed_args: None,
        });
        // Each module's f0 calls next module's f0 (chain of 150 live funcs + 450 live helpers = 600 live)
        if m + 1 < num_mods {
            module.extern_funcs.push(ExternFunc {
                name: format!("mod{}_entry", m + 1),
                sig: 0,
                noreturn: false,
            });
        }
        for k in 0..funcs_per_mod {
            let mut f = Function::new(vec![Type::I32], vec![Type::I32], vec![Type::I32]);
            if k == 0 && m + 1 < num_mods {
                f.body = vec![
                    Op::CallC {
                        func_idx: 0,
                        sig_override: None,
                        args: vec![Expr::Binary {
                            op: BinaryOp::Add,
                            lhs: Box::new(Expr::LocalGet(0)),
                            rhs: Box::new(Expr::Const {
                                ty: Type::I32,
                                val: ConstVal::I32(1),
                            }),
                            ty: Type::I32,
                        }],
                        sret_dst: None,
                        ret_local: Some(1),
                    },
                    Op::Call {
                        func_idx: 1,
                        args: vec![Expr::LocalGet(1)],
                    },
                    Op::Return {
                        vals: vec![Expr::LocalGet(1)],
                    },
                ];
            } else if k < 4 {
                f.body = vec![Op::Return {
                    vals: vec![Expr::Binary {
                        op: BinaryOp::Add,
                        lhs: Box::new(Expr::LocalGet(0)),
                        rhs: Box::new(Expr::Const {
                            ty: Type::I32,
                            val: ConstVal::I32(k as i32),
                        }),
                        ty: Type::I32,
                    }],
                }];
            } else {
                // Dead generic instantiations (never called)
                f.body = vec![Op::Return {
                    vals: vec![Expr::Binary {
                        op: BinaryOp::Mul,
                        lhs: Box::new(Expr::LocalGet(0)),
                        rhs: Box::new(Expr::Const {
                            ty: Type::I32,
                            val: ConstVal::I32((m * 31 + k) as i32),
                        }),
                        ty: Type::I32,
                    }],
                }];
            }
            module.functions.push(f);
            let fname = if k == 0 {
                format!("mod{m}_entry")
            } else {
                format!("mod{m}_fn{k}")
            };
            module.exports.push(Export {
                name: fname,
                kind: ExportKind::Function,
                index: k as u32,
            });
        }
        raw_mods.push(write_module(&module));
    }

    let slices: Vec<&[u8]> = raw_mods.iter().map(Vec::as_slice).collect();
    let t0 = Instant::now();
    let out = merge_nir_bytes(
        &slices,
        &MergeOptions {
            gc_roots: Some(vec!["mod0_entry".into()]),
            ..Default::default()
        },
    )
    .expect("merge 150 modules failed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(out.stats.input_functions, 3000);
    assert_eq!(out.stats.live_functions, 299); // 150 entries + 149 fn1 (last module does not call fn1)
    assert_eq!(out.stats.stripped_functions, 2701);
    assert_eq!(out.stats.internalized_calls, 149);

    let merged = read_module(&out.bytes).expect("merged 150-module .nir must verify");
    assert_eq!(merged.functions.len(), 299);
    println!(
        "[njvm-io::merge bench] 150 mods, {} -> {} funcs (stripped {} / {:.1}%), {:.1} KB -> {:.1} KB in {:.2} ms",
        out.stats.input_functions,
        out.stats.live_functions,
        out.stats.stripped_functions,
        (out.stats.stripped_functions as f64 / out.stats.input_functions as f64) * 100.0,
        out.stats.input_bytes as f64 / 1024.0,
        out.stats.output_bytes as f64 / 1024.0,
        elapsed_ms
    );
}

#[test]
fn merge_turns_extern_tail_calls_into_local_ones() {
    let layout = TargetLayout::darwin_arm64();
    let sig = CallCSig {
        params: vec![AbiType::I64],
        ret: AbiType::I64,
        fixed_args: None,
    };
    let unary = |body| Function {
        params: vec![Type::I64],
        results: vec![Type::I64],
        locals: vec![],
        body,
    };
    let export = |name: &str| Export {
        name: name.into(),
        kind: ExportKind::Function,
        index: 0,
    };

    let mut caller = Module::with_target_layout(layout);
    caller.call_c_sigs.push(sig.clone());
    for name in ["callee", "elsewhere"] {
        caller.extern_funcs.push(ExternFunc {
            name: name.into(),
            sig: 0,
            noreturn: false,
        });
    }
    for func_idx in [0, 1] {
        caller.functions.push(unary(vec![Op::ReturnCallC {
            func_idx,
            args: vec![Expr::LocalGet(0)],
        }]));
    }
    caller.exports.push(export("main"));

    let mut callee = Module::with_target_layout(layout);
    callee.functions.push(unary(vec![Op::Return {
        vals: vec![Expr::LocalGet(0)],
    }]));
    callee.exports.push(export("callee"));

    let out = merge_nir_bytes(
        &[&write_module(&caller), &write_module(&callee)],
        &MergeOptions::default(),
    )
    .expect("merge");
    let merged = read_module(&out.bytes).expect("merged module verifies");
    let callee_idx = merged
        .exports
        .iter()
        .find(|e| e.name == "callee")
        .unwrap()
        .index;
    let tails: Vec<&Op> = merged
        .functions
        .iter()
        .flat_map(|f| &f.body)
        .filter(|op| op.is_return_call())
        .collect();
    assert!(tails.iter().any(|op| matches!(
        op,
        Op::ReturnCallCIndirect { callee: Expr::FuncAddr(idx), args, .. }
            if *idx == callee_idx && args.len() == 1
    )));
    assert!(tails.iter().any(|op| matches!(
        op,
        Op::ReturnCallC { func_idx, .. }
            if merged.extern_funcs[*func_idx as usize].name == "elsewhere"
    )));
}

#[test]
fn merge_preserves_extern_func_noreturn_flag() {
    let layout = TargetLayout::linux_x86_64();
    let sig = CallCSig {
        params: vec![],
        ret: AbiType::Void,
        fixed_args: None,
    };
    let make_mod = |export_name: &str, noreturn: bool| {
        let mut m = Module::with_target_layout(layout);
        m.call_c_sigs.push(sig.clone());
        m.extern_funcs.push(ExternFunc {
            name: "die_now".into(),
            sig: 0,
            noreturn,
        });
        let mut f = Function::new(vec![], vec![], vec![]);
        f.body = vec![
            Op::CallC {
                func_idx: 0,
                sig_override: None,
                args: vec![],
                sret_dst: None,
                ret_local: None,
            },
            Op::Unreachable,
        ];
        m.functions.push(f);
        m.exports.push(Export {
            name: export_name.into(),
            kind: ExportKind::Function,
            index: 0,
        });
        write_module(&m)
    };
    let a = make_mod("a", false);
    let b = make_mod("b", true);
    let out = merge_nir_bytes(&[&a, &b], &MergeOptions::default()).expect("merge");
    let merged = read_module(&out.bytes).expect("read merged");
    let ef = merged
        .extern_funcs
        .iter()
        .find(|ef| ef.name == "die_now")
        .expect("die_now extern_func");
    assert!(ef.noreturn);
}

#[test]
fn merge_keeps_which_functions_are_cold() {
    let unit = |cold: bool| {
        let mut m = Module::with_target_layout(TargetLayout::linux_x86_64());
        m.call_c_sigs.push(CallCSig {
            params: vec![],
            ret: AbiType::Void,
            fixed_args: None,
        });
        for name in ["outside", "fail"] {
            m.extern_funcs.push(ExternFunc {
                name: name.into(),
                sig: 0,
                noreturn: false,
            });
        }
        if cold {
            m.cold_extern_funcs.push(1);
        }
        m
    };
    let call = |func_idx| Op::CallC {
        func_idx,
        sig_override: None,
        args: vec![],
        sret_dst: None,
        ret_local: None,
    };
    let mut callers = [unit(false), unit(true)];
    for (i, m) in callers.iter_mut().enumerate() {
        let mut f = Function::new(vec![], vec![], vec![]);
        f.body = vec![call(0), call(1), Op::Return { vals: vec![] }];
        for (function, name) in [(make_const_fn(1), "first"), (f, "second")] {
            m.exports.push(Export {
                name: format!("{name}{i}").into(),
                kind: ExportKind::Function,
                index: m.functions.len() as u32,
            });
            m.functions.push(function);
        }
        m.cold_functions.push(i as u32);
    }
    let bytes: Vec<Vec<u8>> = callers.iter().map(write_module).collect();
    let bytes: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
    let output = merge_nir_bytes(&bytes, &MergeOptions::default()).unwrap();
    let merged = read_module(&output.bytes).unwrap();

    let cold = |index: &u32| merged.extern_funcs[*index as usize].name.to_string();
    let cold: Vec<String> = merged.cold_extern_funcs.iter().map(cold).collect();
    assert_eq!(cold, ["fail"]);
    let name = |index: &u32| {
        let export = merged.exports.iter().find(|export| export.index == *index);
        export.unwrap().name.to_string()
    };
    let cold: Vec<String> = merged.cold_functions.iter().map(name).collect();
    assert_eq!(cold, ["first0", "second1"]);
}

#[test]
fn a_module_without_cold_functions_takes_no_room_for_them() {
    let mut m = Module::with_target_layout(TargetLayout::linux_x86_64());
    m.functions.push(make_const_fn(1));
    let plain = write_module(&m);
    m.cold_functions.push(0);
    let marked = write_module(&m);
    assert!(plain.len() < marked.len());
    assert_eq!(read_module(&marked).unwrap(), m);
}
