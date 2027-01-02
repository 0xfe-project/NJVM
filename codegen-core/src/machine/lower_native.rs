//! Shared SSA-IR -> MachineIR lowering for Native64 modules.
//!
//! Takes a validated `NativeSsaModule` (produced by `native::lower_module_to_ssa`),
//! runs the shared middle optimizer and shared `lower_module_with_table_dispatch_modes`,
//! and returns a `LoweredNativeMachineModule` whose functions carry the exact same
//! `MachineModule` / `MachineFunction` / `MachineBlock` / `MachineInst` IR used by
//! the Wasm frontend.
//!
//! When a public SSA function has more block parameters or simultaneously live
//! values than the target's dynamic register budget (for example, C functions with
//! dozens of locals), a small pre-lowering spilling pass demotes values into
//! `NativeFrameAddr`-relative frame slots using only public SSA instructions
//! (`NativeFrameAddr`, `NativeLoad*`, `NativeStore*`) — no Wasm adapter ops.

use alloc::collections::{BTreeMap, BinaryHeap};
use core::cmp::Reverse;

use crate::collections::{vec, Vec};
use crate::error::WasmError;
use crate::machine::machine_ir::{MachineFuncId, MachineModule, MachineModuleAbi};
use crate::machine::{
    lower_module_with_table_dispatch_modes, optimize_module, LowerFunctionInput, LowerModuleInput,
};
use crate::middle::frame::FrameLayoutPlan;
use crate::middle::ssa_ir::core::{AddressSpace, Type as SsaType};
use crate::middle::ssa_ir::ir::{
    Program, SsaBinding, SsaBlock, SsaCCallee, SsaCallArgs, SsaCallOp, SsaCallOperandLoc, SsaEdge,
    SsaInst, SsaInstView, SsaOp, SsaOperand, SsaScalarResultLoc, SsaTerminator, SsaValue,
};
use crate::middle::ssa_ir::validate_program;
use crate::middle::ssa_passes::{use_values_across_blocks_without_params, visit_term_edges};
use crate::middle::wasm_adapter::WasmSsaProgram;
use crate::native::{NativeSsaFunction, NativeSsaModule, Plan};
use crate::runtime_abi::SelfAbsoluteFunctionRange;
use crate::sir::primitive_op::PrimitiveOpKind as P;
use crate::target::TargetSpec;
use njvm_ir::{AbiStructLayout, CallCSig};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeMachineFunctionMeta {
    pub id: MachineFuncId,
    pub name: alloc::string::String,
    pub exported: bool,
    pub signature: CallCSig,
    pub abi_plan: Plan,
    /// User-declared frame bytes (`__wcc_frame_<N>`).
    pub user_frame_bytes: u32,
    /// Total native frame bytes including any SSA spill slots placed above `user_frame_bytes`.
    pub total_frame_bytes: u32,
    /// Formal parameter spill slot offsets (relative to native frame base) if entry params
    /// were spilled into the native frame during pre-lowering.
    pub param_spill_offsets: Vec<Option<u32>>,
    /// True when whole-function regalloc2 handled call clobbers directly (via callee-saved
    /// registers or spill slots), so `NativeCallC` does not need to bulk-save/restore all
    /// volatile registers around every call site.
    pub regalloc_handled_call_clobbers: bool,
    /// When `signature.ret` is `AbiType::Struct(_)` and returned in registers (not `Place::Sret`),
    /// frame offset of the callee-owned return buffer whose address is passed as IR param 0.
    pub c_abi_ret_buf_offset: Option<u32>,
    /// When `signature.ret` is `AbiType::Struct(_)` and returned via `Place::Sret`,
    /// frame offset storing the incoming hidden sret pointer so the epilogue returns it in RAX/X0.
    pub c_abi_sret_save_offset: Option<u32>,
    /// Parallel to `signature.params`: when param `i` is a by-value `AbiType::Struct(_)` whose
    /// bytes arrive in registers or caller stack (`abi_plan.args[i].copy.is_none()`), frame offset
    /// where the prologue materializes those bytes before passing its address as the IR Ptr param.
    pub c_abi_param_buf_offsets: Vec<Option<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredNativeMachineModule {
    pub target: TargetSpec,
    pub module: MachineModule,
    pub abi: MachineModuleAbi,
    pub functions: Vec<NativeMachineFunctionMeta>,
    pub export_aliases: Vec<(u32, alloc::string::String)>,
    pub extern_funcs: Vec<alloc::string::String>,
    pub extern_globals: Vec<alloc::string::String>,
    pub extern_globals_tls: Vec<bool>,
    pub abi_structs: Vec<AbiStructLayout>,
    pub call_c_sigs: Vec<CallCSig>,
}

/// Lower a validated `NativeSsaModule` through the shared SSA optimizer and
/// shared `lower_module_with_table_dispatch_modes` into `MachineModule`.
pub fn lower_native_ssa_module(
    native_ssa: &NativeSsaModule,
    level: crate::OptimizationLevel,
) -> Result<LoweredNativeMachineModule, WasmError> {
    let mut physical_backend = native_ssa.target.backend_config();
    physical_backend.optimization_level = level;

    // Virtual-register backend config for Native64 lowering: gives lower_module a large
    // virtual GP/FP bank so SSA-to-MachineIR lowering never has to pre-spill values to
    // the stack. Real physical register assignment and selective spilling are then
    // performed by unified regalloc2 (Fastalloc at O0, Ion at O1-O3).
    let mut virtual_backend = physical_backend;
    // Functions calling `setjmp` cannot rely on transient stack-push volatile saving around
    // calls (longjmp unwinds SP after subsequent calls clobber that transient area); route
    // them through Fastalloc whole-function regalloc2 even at O0 so live values stay in
    // frame spill slots or callee-saved registers.
    let returns_twice: Vec<bool> = native_ssa
        .extern_funcs
        .iter()
        .map(|name| {
            matches!(
                name.as_str(),
                "setjmp" | "_setjmp" | "sigsetjmp" | "__sigsetjmp"
            )
        })
        .collect();
    let has_setjmp = returns_twice.contains(&true);
    let use_virtual_regalloc = physical_backend.gp_unit_bytes == 8
        && (level != crate::OptimizationLevel::O0 || has_setjmp);
    if use_virtual_regalloc {
        virtual_backend.gp_volatile_dynamic = 120;
        virtual_backend.gp_preserved_dynamic = 8;
        virtual_backend.gp_internal_scratch = 2;
        virtual_backend.gp_dynamic_budget = 130;
        virtual_backend.fp_volatile_dynamic = 56;
        virtual_backend.fp_preserved_dynamic = 8;
        virtual_backend.fp_dynamic_budget = 64;
    }

    let gp_budget = usize::from(virtual_backend.allocatable_gp_dynamic_budget());
    let fp_budget = usize::from(virtual_backend.allocatable_fp_dynamic_budget());

    let mut inputs = Vec::with_capacity(native_ssa.functions.len());
    let mut metas = Vec::with_capacity(native_ssa.functions.len());

    let mut programs: Vec<Program> = native_ssa
        .functions
        .iter()
        .map(|f| f.program.clone())
        .collect();
    for p in &programs {
        validate_program(p)?;
    }
    if level.pass_schedule().supports(crate::Pass::Inlining) && programs.len() > 1 {
        crate::middle::ssa_passes::inline_small_ssa_functions(&mut programs);
    }

    let prep_one = |func: &crate::native::NativeSsaFunction,
                    mut program: Program|
     -> Result<(LowerFunctionInput, NativeMachineFunctionMeta), WasmError> {
        validate_program(&program)?;
        crate::middle::optimize_ssa_program_for_machine(&mut program, &physical_backend);
        validate_program(&program)?;

        let (spilled_program, mut total_frame_bytes, param_spill_offsets) =
            legalize_native_ssa_for_reg_budget(
                program,
                func.frame_bytes,
                gp_budget,
                fp_budget,
                &returns_twice,
            )?;
        validate_program(&spilled_program)?;

        let result_count = u16::try_from(spilled_program.result_types.len())
            .map_err(|_| WasmError::invalid("native SSA result count exceeds u16"))?;
        let param_count = spilled_program
            .blocks
            .get(spilled_program.entry.as_usize())
            .map_or(0, |b| b.params.len()) as u16;
        let frame = crate::middle::frame::plan_frame_layout(param_count, 0, 0);

        let input = LowerFunctionInput {
            id: MachineFuncId(func.func_index),
            frame,
            result_count,
            ssa: WasmSsaProgram {
                program: spilled_program,
                stack: Default::default(),
            },
        };
        let round16 = |n: u32| (n + 15) & !15;
        if func.signature.ret == njvm_ir::AbiType::V128 {
            total_frame_bytes = total_frame_bytes.max(16);
        }
        let mut c_abi_ret_buf_offset = None;
        let mut c_abi_sret_save_offset = None;
        if let njvm_ir::AbiType::Struct(sid) = func.signature.ret {
            let is_sret = func
                .abi_plan
                .result
                .first()
                .is_some_and(|p| p.place == crate::native::Place::Sret);
            if is_sret {
                let off = round16(total_frame_bytes);
                total_frame_bytes = off + 16;
                c_abi_sret_save_offset = Some(off);
            } else {
                let sz = native_ssa
                    .abi_structs
                    .get(sid.0 as usize)
                    .map_or(16, |s| s.size);
                let off = round16(total_frame_bytes);
                total_frame_bytes = off + round16(sz.max(16));
                c_abi_ret_buf_offset = Some(off);
            }
        }
        let mut c_abi_param_buf_offsets = Vec::with_capacity(func.signature.params.len());
        for (i, &pty) in func.signature.params.iter().enumerate() {
            if let njvm_ir::AbiType::Struct(sid) = pty {
                let indirect_copy = func.abi_plan.args.get(i).is_some_and(|a| a.copy.is_some());
                if indirect_copy {
                    c_abi_param_buf_offsets.push(None);
                } else {
                    let sz = native_ssa
                        .abi_structs
                        .get(sid.0 as usize)
                        .map_or(16, |s| s.size);
                    let off = round16(total_frame_bytes);
                    total_frame_bytes = off + round16(sz.max(16));
                    c_abi_param_buf_offsets.push(Some(off));
                }
            } else {
                c_abi_param_buf_offsets.push(None);
            }
        }
        let meta = NativeMachineFunctionMeta {
            id: MachineFuncId(func.func_index),
            name: func.name.clone(),
            exported: func.exported,
            signature: func.signature.clone(),
            abi_plan: func.abi_plan.clone(),
            user_frame_bytes: func.frame_bytes,
            total_frame_bytes,
            param_spill_offsets,
            regalloc_handled_call_clobbers: false,
            c_abi_ret_buf_offset,
            c_abi_sret_save_offset,
            c_abi_param_buf_offsets,
        };
        Ok((input, meta))
    };

    #[cfg(feature = "parallel")]
    {
        let n = programs.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n);
        if threads > 1 && n >= 16 {
            let chunk = n.div_ceil(threads);
            let mut opt_progs: Vec<Option<Program>> = programs.into_iter().map(Some).collect();
            let mut chunk_results: Vec<
                Result<Vec<(LowerFunctionInput, NativeMachineFunctionMeta)>, WasmError>,
            > = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (f_chunk, p_chunk) in native_ssa
                    .functions
                    .chunks(chunk)
                    .zip(opt_progs.chunks_mut(chunk))
                {
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(f_chunk.len());
                        for (func, slot) in f_chunk.iter().zip(p_chunk.iter_mut()) {
                            let prog = slot.take().unwrap();
                            out.push(prep_one(func, prog)?);
                        }
                        Ok(out)
                    }));
                }
                for h in handles {
                    chunk_results.push(h.join().unwrap());
                }
            });
            for r in chunk_results {
                for (inp, meta) in r? {
                    inputs.push(inp);
                    metas.push(meta);
                }
            }
        } else {
            for (func, program) in native_ssa.functions.iter().zip(programs.into_iter()) {
                let (inp, meta) = prep_one(func, program)?;
                inputs.push(inp);
                metas.push(meta);
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (func, program) in native_ssa.functions.iter().zip(programs.into_iter()) {
        let (inp, meta) = prep_one(func, program)?;
        inputs.push(inp);
        metas.push(meta);
    }

    let local_plans: Vec<Plan> = metas.iter().map(|m| m.abi_plan.clone()).collect();
    let mut lowered = crate::machine::lower_module::lower_module_with_native_local_calls(
        LowerModuleInput {
            backend: virtual_backend,
            functions: inputs,
            use_guard_pages: false,
            use_stack_guard_pages: false,
        },
        &local_plans,
    )?;

    // Run shared MachineIR peepholes, unified regalloc2 (virtual -> real physical regs,
    // Fastalloc at O0, Ion at O1-O3), and preserved-clobber collection.
    lowered.module.config = physical_backend;
    let run_one_regalloc = |func: &mut crate::machine::machine_ir::MachineFunction,
                            meta: &mut NativeMachineFunctionMeta|
     -> Result<(), WasmError> {
        let spill_base = (meta.total_frame_bytes + 15) & !15;
        let outcome = crate::machine::optimize_function_with_regalloc(
            func,
            physical_backend,
            crate::machine::RegallocRunConfig {
                max_gp_regs: None,
                max_fp_regs: None,
                spill_area: crate::machine::SpillArea::NativeFrame {
                    base_offset: spill_base,
                },
                is_native: true,
                input_config: use_virtual_regalloc.then_some(virtual_backend),
                native_abi: native_ssa.target.native_abi_regs().with_entry_params(meta),
                rarely_called: Some(&native_ssa.rarely_called),
            },
        );
        if use_virtual_regalloc && !outcome.record.whole_function {
            return Err(WasmError::internal(
                outcome.record.whole_function_reject.unwrap_or(
                    "whole-function regalloc2 failed on virtual-register native function",
                ),
            ));
        }
        if outcome.spill_frame_bytes > 0 {
            meta.total_frame_bytes = spill_base.saturating_add(outcome.spill_frame_bytes);
        }
        if !outcome.entry_param_spills.is_empty() {
            for (dst, src) in meta
                .param_spill_offsets
                .iter_mut()
                .zip(outcome.entry_param_spills.iter())
            {
                if dst.is_none() && src.is_some() {
                    *dst = *src;
                }
            }
        }
        meta.regalloc_handled_call_clobbers = outcome.record.whole_function;
        Ok(())
    };

    #[cfg(feature = "parallel")]
    {
        let n = lowered.module.functions.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n);
        if threads > 1 && n >= 16 {
            let chunk = n.div_ceil(threads);
            let first_err: std::sync::Mutex<Option<WasmError>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (f_chunk, m_chunk) in lowered
                    .module
                    .functions
                    .chunks_mut(chunk)
                    .zip(metas.chunks_mut(chunk))
                {
                    let err_ref = &first_err;
                    s.spawn(move || {
                        for (func, meta) in f_chunk.iter_mut().zip(m_chunk.iter_mut()) {
                            if let Err(e) = run_one_regalloc(func, meta) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for (func, meta) in lowered.module.functions.iter_mut().zip(metas.iter_mut()) {
                run_one_regalloc(func, meta)?;
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (func, meta) in lowered.module.functions.iter_mut().zip(metas.iter_mut()) {
        run_one_regalloc(func, meta)?;
    }
    lowered.module.functions.shrink_to_fit();
    lowered.module.consts.shrink_to_fit();

    Ok(LoweredNativeMachineModule {
        target: native_ssa.target,
        module: lowered.module,
        abi: lowered.abi,
        functions: metas,
        export_aliases: native_ssa.export_aliases.clone(),
        extern_funcs: native_ssa.extern_funcs.clone(),
        extern_globals: native_ssa.extern_globals.clone(),
        extern_globals_tls: native_ssa.extern_globals_tls.clone(),
        abi_structs: native_ssa.abi_structs.clone(),
        call_c_sigs: native_ssa.call_c_sigs.clone(),
    })
}

fn is_fp_ssa_type(ty: SsaType) -> bool {
    matches!(ty, SsaType::F32 | SsaType::F64 | SsaType::V128)
}

fn needs_reg_budget_spilling(program: &Program, gp_budget: usize, fp_budget: usize) -> bool {
    // Reserve 2 GP and 2 FP regs for transient operands/temporaries inside ops.
    let safe_gp = gp_budget.saturating_sub(2);
    let safe_fp = fp_budget.saturating_sub(2);
    const UNUSED: usize = usize::MAX;
    let mut last_use = vec![UNUSED; program.value_types.len()];

    for block in &program.blocks {
        let mut gp_params = 0usize;
        let mut fp_params = 0usize;
        for &p in &block.params {
            if is_fp_ssa_type(program.value_types[p.0 as usize]) {
                fp_params += 1;
            } else {
                gp_params += 1;
            }
        }
        if gp_params > safe_gp || fp_params > safe_fp {
            return true;
        }
        // Also check peak simultaneous live values inside the block conservatively:
        // if a block has many live values or any CallC/CallDirect with live values
        // crossing it, spilling to native frame slots guarantees lowering succeeds.
        let mut live_gp = gp_params;
        let mut live_fp = fp_params;
        let mut max_gp = gp_params;
        let mut max_fp = fp_params;
        for (i, inst) in block.ops.iter().enumerate() {
            visit_inst_uses(inst, program, block, |v| {
                last_use[v.0 as usize] = i;
            });
        }
        let term_idx = block.ops.len();
        visit_term_uses(&block.terminator, |v| {
            last_use[v.0 as usize] = term_idx;
        });
        for &p in &block.params {
            if last_use[p.0 as usize] == UNUSED {
                if is_fp_ssa_type(program.value_types[p.0 as usize]) {
                    live_fp = live_fp.saturating_sub(1);
                } else {
                    live_gp = live_gp.saturating_sub(1);
                }
            }
        }
        for (i, inst) in block.ops.iter().enumerate() {
            if let SsaInstView::Call(call) = block.view(i, program) {
                let arg_count = match call {
                    SsaCallOp::CallDirect { args, .. }
                    | SsaCallOp::CallIndirect { args, .. }
                    | SsaCallOp::CallRef { args, .. }
                    | SsaCallOp::CallC { args, .. }
                    | SsaCallOp::CallCIndirect { args, .. } => args.live_suffix.len(),
                };
                if arg_count + 2 > safe_gp {
                    return true;
                }
            }
            if inst.result.is_some() && last_use[inst.result.0 as usize] != UNUSED {
                if is_fp_ssa_type(program.value_types[inst.result.0 as usize]) {
                    live_fp += 1;
                    max_fp = max_fp.max(live_fp);
                } else {
                    live_gp += 1;
                    max_gp = max_gp.max(live_gp);
                }
            }
            visit_inst_uses(inst, program, block, |v| {
                let last = &mut last_use[v.0 as usize];
                if *last != i {
                    return;
                }
                *last = UNUSED;
                if is_fp_ssa_type(program.value_types[v.0 as usize]) {
                    live_fp = live_fp.saturating_sub(1);
                } else {
                    live_gp = live_gp.saturating_sub(1);
                }
            });
            if max_gp > safe_gp || max_fp > safe_fp {
                return true;
            }
        }
        visit_term_uses(&block.terminator, |v| last_use[v.0 as usize] = UNUSED);
    }
    false
}

fn visit_inst_uses(
    inst: &SsaInst,
    program: &Program,
    block: &SsaBlock,
    mut f: impl FnMut(SsaValue),
) {
    match inst.view(program, block) {
        SsaInstView::Adapter => {}
        SsaInstView::Value { args, .. } => {
            for op in args.iter() {
                if let Some(v) = op.as_value() {
                    f(v);
                }
            }
        }
        SsaInstView::Call(call) => match call {
            SsaCallOp::CallDirect { args, .. } => {
                for a in &args.live_suffix {
                    f(a.value);
                }
            }
            SsaCallOp::CallIndirect { args, index, .. } => {
                for a in &args.live_suffix {
                    f(a.value);
                }
                if let SsaCallOperandLoc::Live { value, .. } = index {
                    f(*value);
                }
            }
            SsaCallOp::CallRef {
                args, callee_ref, ..
            } => {
                for a in &args.live_suffix {
                    f(a.value);
                }
                if let SsaCallOperandLoc::Live { value, .. } = callee_ref {
                    f(*value);
                }
            }
            SsaCallOp::CallC { args, abi, .. } => {
                for a in &args.live_suffix {
                    f(a.value);
                }
                if let Some(s) = abi.sret_dst {
                    f(s);
                }
            }
            SsaCallOp::CallCIndirect {
                callee_ptr,
                abi,
                args,
                ..
            } => {
                for a in &args.live_suffix {
                    f(a.value);
                }
                if let SsaCallOperandLoc::Live { value, .. } = callee_ptr {
                    f(*value);
                }
                if let Some(s) = abi.sret_dst {
                    f(s);
                }
            }
        },
    }
}

fn visit_term_uses(term: &SsaTerminator, mut f: impl FnMut(SsaValue)) {
    fn visit_edge(edge: &SsaEdge, f: &mut impl FnMut(SsaValue)) {
        for b in &edge.bindings {
            f(b.value);
        }
    }
    match term {
        SsaTerminator::Goto(e) => visit_edge(e, &mut f),
        SsaTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } => {
            f(*cond);
            visit_edge(then_edge, &mut f);
            visit_edge(else_edge, &mut f);
        }
        SsaTerminator::BrTable { index, entries } => {
            f(*index);
            for e in entries {
                visit_edge(e, &mut f);
            }
        }
        SsaTerminator::ReturnScalar { result, .. } => {
            if let SsaScalarResultLoc::Live { value, .. } = result {
                f(*value);
            }
        }
        SsaTerminator::Return { .. }
        | SsaTerminator::TrapUnreachable
        | SsaTerminator::EhThrow { .. }
        | SsaTerminator::EhThrowRef { .. } => {}
        SsaTerminator::TailCallDirect { args, .. } => {
            for a in &args.live_suffix {
                f(a.value);
            }
        }
        SsaTerminator::TailCallIndirect { args, index, .. } => {
            for a in &args.live_suffix {
                f(a.value);
            }
            if let SsaCallOperandLoc::Live { value, .. } = index {
                f(*value);
            }
        }
        SsaTerminator::TailCallRef {
            args, callee_ref, ..
        } => {
            for a in &args.live_suffix {
                f(a.value);
            }
            if let SsaCallOperandLoc::Live { value, .. } = callee_ref {
                f(*value);
            }
        }
    }
}

fn native_ptr_type() -> SsaType {
    SsaType::Ptr {
        address_space: AddressSpace::Native,
        bits: 64,
    }
}

fn load_op_for_type(ty: SsaType) -> P {
    match ty {
        SsaType::I1 | SsaType::I8 | SsaType::I16 | SsaType::I32 => P::NativeLoadI32 { offset: 0 },
        SsaType::I64 => P::NativeLoadI64 { offset: 0 },
        SsaType::F32 => P::NativeLoadF32 { offset: 0 },
        SsaType::F64 => P::NativeLoadF64 { offset: 0 },
        SsaType::Ptr { .. } => P::NativeLoadPtr { offset: 0 },
        SsaType::V128 => P::NativeLoadV128 { offset: 0 },
        SsaType::Ref(_) => P::NativeLoadI64 { offset: 0 },
    }
}

fn store_op_for_type(ty: SsaType) -> P {
    match ty {
        SsaType::I1 | SsaType::I8 | SsaType::I16 | SsaType::I32 => P::NativeStoreI32 { offset: 0 },
        SsaType::I64 => P::NativeStoreI64 { offset: 0 },
        SsaType::F32 => P::NativeStoreF32 { offset: 0 },
        SsaType::F64 => P::NativeStoreF64 { offset: 0 },
        SsaType::Ptr { .. } => P::NativeStorePtr { offset: 0 },
        SsaType::V128 => P::NativeStoreV128 { offset: 0 },
        SsaType::Ref(_) => P::NativeStoreI64 { offset: 0 },
    }
}

struct Legalized {
    program: Program,
    primitive_index: BTreeMap<P, u32>,
}

impl Legalized {
    fn intern(&mut self, kind: P) -> Result<u32, WasmError> {
        if let Some(&index) = self.primitive_index.get(&kind) {
            return Ok(index);
        }
        let idx = self.program.primitive_pool.len();
        if idx + usize::from(SsaOp::PRIMITIVE_BASE) > usize::from(u16::MAX) {
            return Err(WasmError::internal(
                "SSA primitive pool overflow during native spill",
            ));
        }
        self.program.primitive_pool.push(kind.clone());
        self.primitive_index.insert(kind, idx as u32);
        Ok(idx as u32)
    }
}

const SPILL_SLOT_BYTES: u32 = 16;

struct SpillArea {
    end: u32,
}

impl SpillArea {
    fn reserve(&mut self) -> Result<u32, WasmError> {
        let offset = self.end;
        self.end = offset
            .checked_add(SPILL_SLOT_BYTES)
            .ok_or_else(|| WasmError::internal("native spill frame overflow"))?;
        Ok(offset)
    }
}

fn defining_blocks(program: &Program) -> Vec<usize> {
    let mut defined_in = vec![usize::MAX; program.value_types.len()];
    for (index, block) in program.blocks.iter().enumerate() {
        for param in &block.params {
            defined_in[param.0 as usize] = index;
        }
        for inst in &block.ops {
            if inst.result.is_some() {
                defined_in[inst.result.0 as usize] = index;
            }
        }
    }
    defined_in
}

fn predecessors(program: &Program) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); program.blocks.len()];
    for (index, block) in program.blocks.iter().enumerate() {
        visit_term_edges(&block.terminator, &mut |edge| {
            preds[edge.target.as_usize()].push(index);
        });
    }
    preds
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Home {
    Slot(u32),
    FrameAddress(u32),
}

fn frame_addresses(program: &Program) -> Vec<Option<u32>> {
    let mut addresses = vec![None; program.value_types.len()];
    for inst in program.blocks.iter().flat_map(|block| &block.ops) {
        let kind = inst
            .op
            .as_primitive_idx()
            .map(|index| &program.primitive_pool[index as usize]);
        if let Some(P::NativeFrameAddr { offset }) = kind {
            addresses[inst.result.0 as usize] = Some(*offset);
        }
    }
    addresses
}

fn blocks_entered_again_by_longjmp(program: &Program, returns_twice: &[bool]) -> Vec<bool> {
    let calls_setjmp = |block: &SsaBlock| {
        (0..block.ops.len()).any(|at| match block.view(at, program) {
            SsaInstView::Call(SsaCallOp::CallC {
                callee: SsaCCallee::Extern(callee),
                ..
            }) => returns_twice.get(*callee as usize) == Some(&true),
            _ => false,
        })
    };
    program.blocks.iter().map(calls_setjmp).collect()
}

struct BlockSpan {
    value: usize,
    first: usize,
    last: usize,
}

fn spans_of_values_crossing_blocks(
    program: &Program,
    defined_in: &[usize],
    is_entered_again: &[bool],
    mut uses: Vec<(usize, usize)>,
) -> Vec<BlockSpan> {
    let preds = predecessors(program);
    let mut live_in_for = vec![usize::MAX; program.blocks.len()];
    let mut pending = Vec::new();
    let mut spans: Vec<BlockSpan> = Vec::new();
    uses.sort_unstable();
    for (value, using_block) in uses {
        let defining_block = defined_in[value];
        if spans.last().is_none_or(|span| span.value != value) {
            spans.push(BlockSpan {
                value,
                first: defining_block,
                last: defining_block,
            });
        }
        let Some(span) = spans.last_mut() else {
            continue;
        };
        let mut is_kept_for_longjmp = is_entered_again[defining_block];
        pending.push(using_block);
        while let Some(block) = pending.pop() {
            if block == defining_block || live_in_for[block] == value {
                continue;
            }
            live_in_for[block] = value;
            is_kept_for_longjmp |= is_entered_again[block];
            span.first = span.first.min(block);
            span.last = span.last.max(block);
            pending.extend_from_slice(&preds[block]);
        }
        if is_kept_for_longjmp {
            span.first = 0;
            span.last = usize::MAX;
        }
    }
    spans
}

/// A parameter is written on the edge into its block after every value the edge carries was
/// read, so its lifetime starts with its block.
fn assign_spill_slots(
    program: &Program,
    frame_addresses: &[Option<u32>],
    first_offset: u32,
    is_entered_again: &[bool],
) -> Result<(Vec<u32>, u32), WasmError> {
    let value_count = program.value_types.len();
    let defined_in = defining_blocks(program);
    let mut last_use = vec![None; value_count];
    let mut crossing_uses = Vec::new();
    for (index, block) in program.blocks.iter().enumerate() {
        let mut observe = |value: SsaValue, at: usize| {
            let value = value.0 as usize;
            if frame_addresses[value].is_some() {
                return;
            }
            if defined_in[value] == index && !is_entered_again[index] {
                last_use[value] = Some(at);
            } else {
                crossing_uses.push((value, index));
            }
        };
        for (at, inst) in block.ops.iter().enumerate() {
            visit_inst_uses(inst, program, block, |value| observe(value, at));
        }
        visit_term_uses(&block.terminator, |value| observe(value, block.ops.len()));
    }

    let mut area = SpillArea { end: first_offset };
    let mut slots = vec![first_offset; value_count];
    let mut is_confined = vec![true; value_count];
    let mut spans =
        spans_of_values_crossing_blocks(program, &defined_in, is_entered_again, crossing_uses);
    spans.sort_unstable_by_key(|span| span.first);
    let mut occupied: BinaryHeap<Reverse<(usize, u32)>> = Default::default();
    for span in spans {
        is_confined[span.value] = false;
        let reusable = occupied
            .peek()
            .is_some_and(|&Reverse((last, _))| last < span.first);
        let slot = match reusable.then(|| occupied.pop()).flatten() {
            Some(Reverse((_, slot))) => slot,
            None => area.reserve()?,
        };
        slots[span.value] = slot;
        occupied.push(Reverse((span.last, slot)));
    }

    let mut confined_slots: Vec<u32> = Vec::new();
    let mut free = Vec::new();
    for block in &program.blocks {
        free.clone_from(&confined_slots);
        let mut take = |free: &mut Vec<u32>| match free.pop() {
            Some(slot) => Ok(slot),
            None => area.reserve().inspect(|&slot| confined_slots.push(slot)),
        };
        for param in &block.params {
            let param = param.0 as usize;
            if is_confined[param] {
                slots[param] = take(&mut free)?;
            }
        }
        for param in &block.params {
            let param = param.0 as usize;
            if is_confined[param] && last_use[param].is_none() {
                free.push(slots[param]);
            }
        }
        for (at, inst) in block.ops.iter().enumerate() {
            visit_inst_uses(inst, program, block, |value| {
                let value = value.0 as usize;
                if is_confined[value] && last_use[value] == Some(at) {
                    last_use[value] = None;
                    free.push(slots[value]);
                }
            });
            if !inst.result.is_some() {
                continue;
            }
            let result = inst.result.0 as usize;
            if is_confined[result] && frame_addresses[result].is_none() {
                slots[result] = take(&mut free)?;
                if last_use[result].is_none() {
                    free.push(slots[result]);
                }
            }
        }
    }
    Ok((slots, area.end))
}

fn legalize_native_ssa_for_reg_budget(
    mut program: Program,
    user_frame_bytes: u32,
    gp_budget: usize,
    fp_budget: usize,
    returns_twice: &[bool],
) -> Result<(Program, u32, Vec<Option<u32>>), WasmError> {
    let entry_param_count = program
        .blocks
        .get(program.entry.as_usize())
        .map_or(0, |b| b.params.len());
    if !needs_reg_budget_spilling(&program, gp_budget, fp_budget) {
        return Ok((program, user_frame_bytes, vec![None; entry_param_count]));
    }

    use_values_across_blocks_without_params(&mut program);
    let frame_addresses = frame_addresses(&program);
    let (val_slot, mut next_offset) = assign_spill_slots(
        &program,
        &frame_addresses,
        (user_frame_bytes + 15) & !15,
        &blocks_entered_again_by_longjmp(&program, returns_twice),
    )?;
    let home_of = |value: SsaValue| {
        let value = value.0 as usize;
        frame_addresses[value].map_or(Home::Slot(val_slot[value]), Home::FrameAddress)
    };

    // Build a fresh public SSA program with empty non-entry block params (values
    // flow across edges through their assigned frame slots).
    let out = Program {
        entry: program.entry,
        blocks: Vec::with_capacity(program.blocks.len()),
        result_types: program.result_types.clone(),
        value_types: Vec::new(),
        const_pool: program.const_pool.clone(),
        primitive_pool: program.primitive_pool.clone(),
        call_ops: Vec::new(),
        try_scopes: program.try_scopes.clone(),
        block_try_scope: program.block_try_scope.clone(),
    };
    let mut primitive_index = BTreeMap::new();
    for (index, kind) in out.primitive_pool.iter().enumerate() {
        primitive_index.entry(kind.clone()).or_insert(index as u32);
    }
    let mut out = Legalized {
        program: out,
        primitive_index,
    };

    let alloc_val = |out: &mut Legalized, ty: SsaType| -> SsaValue {
        let id = SsaValue(out.program.value_types.len() as u32);
        out.program.value_types.push(ty);
        id
    };

    let emit_load = |out: &mut Legalized,
                     ops: &mut Vec<SsaInst>,
                     home: Home,
                     ty: SsaType|
     -> Result<SsaValue, WasmError> {
        let (Home::Slot(offset) | Home::FrameAddress(offset)) = home;
        let addr_op = out.intern(P::NativeFrameAddr { offset })?;
        let ptr_val = alloc_val(out, native_ptr_type());
        ops.push(SsaInst::primitive(
            addr_op,
            ptr_val,
            [SsaOperand::NONE, SsaOperand::NONE],
            0,
        ));
        if home == Home::FrameAddress(offset) {
            return Ok(ptr_val);
        }
        let load_op = out.intern(load_op_for_type(ty))?;
        let dst = alloc_val(out, ty);
        ops.push(SsaInst::primitive(
            load_op,
            dst,
            [SsaOperand::value(ptr_val), SsaOperand::NONE],
            0,
        ));
        Ok(dst)
    };

    let emit_store_slot = |out: &mut Legalized,
                           ops: &mut Vec<SsaInst>,
                           slot_off: u32,
                           val: SsaValue,
                           ty: SsaType|
     -> Result<(), WasmError> {
        let addr_op = out.intern(P::NativeFrameAddr { offset: slot_off })?;
        let ptr_val = alloc_val(out, native_ptr_type());
        ops.push(SsaInst::primitive(
            addr_op,
            ptr_val,
            [SsaOperand::NONE, SsaOperand::NONE],
            0,
        ));
        let store_op = out.intern(store_op_for_type(ty))?;
        ops.push(SsaInst::primitive(
            store_op,
            SsaValue::NONE,
            [SsaOperand::value(ptr_val), SsaOperand::value(val)],
            0,
        ));
        Ok(())
    };

    let mut param_spill_offsets = vec![None; entry_param_count];
    if let Some(entry_blk) = program.blocks.get(program.entry.as_usize()) {
        for (i, &p) in entry_blk.params.iter().enumerate() {
            param_spill_offsets[i] = Some(val_slot[p.0 as usize]);
        }
    }

    // Reserve a scratch copy area for parallel edge copies (in case an edge has
    // cycles like (a, b) <- (b, a)).
    let max_edge_bindings = program
        .blocks
        .iter()
        .map(|b| match &b.terminator {
            SsaTerminator::Goto(e) => e.bindings.len(),
            SsaTerminator::Branch {
                then_edge,
                else_edge,
                ..
            } => then_edge.bindings.len().max(else_edge.bindings.len()),
            SsaTerminator::BrTable { entries, .. } => {
                entries.iter().map(|e| e.bindings.len()).max().unwrap_or(0)
            }
            _ => 0,
        })
        .max()
        .unwrap_or(0);
    let edge_scratch_base = next_offset;
    next_offset = next_offset
        .checked_add((max_edge_bindings as u32) * 16)
        .ok_or_else(|| WasmError::internal("native edge scratch overflow"))?;

    let max_call_args = program
        .call_ops
        .iter()
        .map(|c| match c {
            SsaCallOp::CallDirect { args, .. }
            | SsaCallOp::CallIndirect { args, .. }
            | SsaCallOp::CallRef { args, .. }
            | SsaCallOp::CallC { args, .. }
            | SsaCallOp::CallCIndirect { args, .. } => usize::from(args.total_params),
        })
        .max()
        .unwrap_or(0);
    let call_arg_area_base = next_offset;
    next_offset = next_offset
        .checked_add((max_call_args as u32) * 16)
        .ok_or_else(|| WasmError::internal("native call arg staging overflow"))?;

    let emit_edge_copies = |out: &mut Legalized,
                            ops: &mut Vec<SsaInst>,
                            bindings: &[SsaBinding]|
     -> Result<(), WasmError> {
        // 1. Copy sources to scratch slots so parallel semantics are preserved.
        let mut active = Vec::new();
        for (idx, b) in bindings.iter().enumerate() {
            let source = home_of(b.value);
            let dst_slot = val_slot[b.param.0 as usize];
            if source == Home::Slot(dst_slot) {
                continue;
            }
            let ty = program.value_types[b.value.0 as usize];
            let tmp_slot = edge_scratch_base + (idx as u32) * 16;
            let loaded = emit_load(out, ops, source, ty)?;
            emit_store_slot(out, ops, tmp_slot, loaded, ty)?;
            active.push((tmp_slot, dst_slot, ty));
        }
        // 2. Copy scratch slots to destination param slots.
        for (tmp_slot, dst_slot, ty) in active {
            let loaded = emit_load(out, ops, Home::Slot(tmp_slot), ty)?;
            emit_store_slot(out, ops, dst_slot, loaded, ty)?;
        }
        Ok(())
    };

    // We may need split trampoline blocks for conditional branches / BrTable
    // edges that carry non-empty bindings.
    let mut trampoline_blocks: Vec<SsaBlock> = Vec::new();
    let base_block_count = program.blocks.len() as u32;

    for block in &program.blocks {
        let mut new_ops: Vec<SsaInst> = Vec::new();
        let mut new_extra: Vec<SsaOperand> = Vec::new();

        for (inst_idx, &inst) in block.ops.iter().enumerate() {
            match block.view(inst_idx, &program) {
                SsaInstView::Adapter => {
                    return Err(WasmError::internal(
                        "unexpected adapter op in public native SSA",
                    ));
                }
                SsaInstView::Value { result, .. }
                    if frame_addresses
                        .get(result.0 as usize)
                        .is_some_and(Option::is_some) => {}
                SsaInstView::Value { op, result, args } => {
                    let mut reloaded = Vec::with_capacity(args.len());
                    for operand in args.iter() {
                        match operand.as_value() {
                            Some(v) => {
                                let ty = program.value_types[v.0 as usize];
                                let r = emit_load(&mut out, &mut new_ops, home_of(v), ty)?;
                                reloaded.push(SsaOperand::value(r));
                            }
                            None => reloaded.push(operand),
                        }
                    }
                    let new_res = if result.is_some() {
                        alloc_val(&mut out, program.value_types[result.0 as usize])
                    } else {
                        SsaValue::NONE
                    };
                    let a0 = reloaded.first().copied().unwrap_or(SsaOperand::NONE);
                    let a1 = reloaded.get(1).copied().unwrap_or(SsaOperand::NONE);
                    let extra_idx = if reloaded.len() > 2 {
                        let start = new_extra.len();
                        new_extra.extend_from_slice(&reloaded[2..]);
                        u16::try_from(start)
                            .map_err(|_| WasmError::internal("SSA extra_args overflow"))?
                    } else {
                        0
                    };
                    let pool_idx = out.intern(op.clone())?;
                    new_ops.push(SsaInst::primitive(pool_idx, new_res, [a0, a1], extra_idx));
                    if result.is_some() {
                        let ty = program.value_types[result.0 as usize];
                        emit_store_slot(
                            &mut out,
                            &mut new_ops,
                            val_slot[result.0 as usize],
                            new_res,
                            ty,
                        )?;
                    }
                }
                SsaInstView::Call(call) => {
                    let reload_call_args = |call_args: &SsaCallArgs,
                                            out: &mut Legalized,
                                            ops: &mut Vec<SsaInst>|
                     -> Result<SsaCallArgs, WasmError> {
                        for a in &call_args.live_suffix {
                            let ty = program.value_types[a.value.0 as usize];
                            let r = emit_load(out, ops, home_of(a.value), ty)?;
                            let dst_off = call_arg_area_base + u32::from(a.param_index) * 16;
                            emit_store_slot(out, ops, dst_off, r, ty)?;
                        }
                        let base_slot = u16::try_from(call_arg_area_base / 16)
                            .map_err(|_| WasmError::internal("native call arg slot overflow"))?;
                        Ok(SsaCallArgs {
                            frame_base: crate::middle::frame::FrameSlot(base_slot),
                            total_params: call_args.total_params,
                            param_types: call_args.param_types.clone(),
                            stack_prefix_count: call_args.total_params,
                            live_suffix: Vec::new(),
                        })
                    };

                    let new_call = match call {
                        SsaCallOp::CallDirect {
                            callee,
                            args,
                            results,
                            result_types,
                        } => SsaCallOp::CallDirect {
                            callee: *callee,
                            args: reload_call_args(args, &mut out, &mut new_ops)?,
                            results: *results,
                            result_types: result_types.clone(),
                        },
                        SsaCallOp::CallC {
                            callee,
                            abi,
                            args,
                            results,
                            result_types,
                        } => {
                            let sret_dst = if let Some(s) = abi.sret_dst {
                                let ty = program.value_types[s.0 as usize];
                                Some(emit_load(&mut out, &mut new_ops, home_of(s), ty)?)
                            } else {
                                None
                            };
                            let new_args = reload_call_args(args, &mut out, &mut new_ops)?;
                            let mut new_abi = abi.clone();
                            new_abi.sret_dst = sret_dst;
                            SsaCallOp::CallC {
                                callee: *callee,
                                abi: new_abi,
                                args: new_args,
                                results: *results,
                                result_types: result_types.clone(),
                            }
                        }
                        SsaCallOp::CallCIndirect {
                            callee_ptr,
                            abi,
                            args,
                            results,
                            result_types,
                        } => {
                            let new_callee = match callee_ptr {
                                SsaCallOperandLoc::Live { value, ty, slot } => {
                                    let vty = program.value_types[value.0 as usize];
                                    let r =
                                        emit_load(&mut out, &mut new_ops, home_of(*value), vty)?;
                                    SsaCallOperandLoc::Live {
                                        value: r,
                                        ty: *ty,
                                        slot: *slot,
                                    }
                                }
                                other => other.clone(),
                            };
                            let sret_dst = if let Some(s) = abi.sret_dst {
                                let ty = program.value_types[s.0 as usize];
                                Some(emit_load(&mut out, &mut new_ops, home_of(s), ty)?)
                            } else {
                                None
                            };
                            let new_args = reload_call_args(args, &mut out, &mut new_ops)?;
                            let mut new_abi = abi.clone();
                            new_abi.sret_dst = sret_dst;
                            SsaCallOp::CallCIndirect {
                                callee_ptr: new_callee,
                                abi: new_abi,
                                args: new_args,
                                results: *results,
                                result_types: result_types.clone(),
                            }
                        }
                        SsaCallOp::CallIndirect { .. } | SsaCallOp::CallRef { .. } => {
                            return Err(WasmError::internal(
                                "Wasm indirect/ref call in native SSA legalization",
                            ));
                        }
                    };
                    let call_idx = out.program.call_ops.len() as u32;
                    if call_idx > u16::MAX as u32 {
                        return Err(WasmError::internal("SSA call_ops overflow"));
                    }
                    out.program.call_ops.push(new_call);
                    if inst.result.is_some() {
                        let ty = program.value_types[inst.result.0 as usize];
                        let new_res = alloc_val(&mut out, ty);
                        new_ops.push(SsaInst::call_result(call_idx, new_res));
                        emit_store_slot(
                            &mut out,
                            &mut new_ops,
                            val_slot[inst.result.0 as usize],
                            new_res,
                            ty,
                        )?;
                    } else {
                        new_ops.push(SsaInst::call(call_idx));
                    }
                }
            }
        }

        let make_trampoline = |edge: &SsaEdge,
                               out: &mut Legalized,
                               trampolines: &mut Vec<SsaBlock>|
         -> Result<SsaEdge, WasmError> {
            if edge.bindings.is_empty() {
                return Ok(SsaEdge {
                    target: edge.target,
                    bindings: Vec::new(),
                });
            }
            let tramp_id = crate::middle::ssa_ir::target::SsaTarget(
                base_block_count + trampolines.len() as u32,
            );
            let mut tramp_ops = Vec::new();
            emit_edge_copies(out, &mut tramp_ops, &edge.bindings)?;
            trampolines.push(SsaBlock {
                id: tramp_id,
                params: Vec::new(),
                ops: tramp_ops,
                extra_args: Vec::new(),
                terminator: SsaTerminator::Goto(SsaEdge {
                    target: edge.target,
                    bindings: Vec::new(),
                }),
            });
            Ok(SsaEdge {
                target: tramp_id,
                bindings: Vec::new(),
            })
        };

        let new_term = match &block.terminator {
            SsaTerminator::Goto(edge) => {
                emit_edge_copies(&mut out, &mut new_ops, &edge.bindings)?;
                SsaTerminator::Goto(SsaEdge {
                    target: edge.target,
                    bindings: Vec::new(),
                })
            }
            SsaTerminator::Branch {
                cond,
                then_edge,
                else_edge,
            } => {
                let cond_ty = program.value_types[cond.0 as usize];
                let new_cond = emit_load(&mut out, &mut new_ops, home_of(*cond), cond_ty)?;
                let new_then = make_trampoline(then_edge, &mut out, &mut trampoline_blocks)?;
                let new_else = make_trampoline(else_edge, &mut out, &mut trampoline_blocks)?;
                SsaTerminator::Branch {
                    cond: new_cond,
                    then_edge: new_then,
                    else_edge: new_else,
                }
            }
            SsaTerminator::BrTable { index, entries } => {
                let idx_ty = program.value_types[index.0 as usize];
                let new_idx = emit_load(&mut out, &mut new_ops, home_of(*index), idx_ty)?;
                let mut new_entries = Vec::with_capacity(entries.len());
                for e in entries {
                    new_entries.push(make_trampoline(e, &mut out, &mut trampoline_blocks)?);
                }
                SsaTerminator::BrTable {
                    index: new_idx,
                    entries: new_entries,
                }
            }
            SsaTerminator::ReturnScalar { result, results } => match result {
                SsaScalarResultLoc::Live { value, ty, slot } => {
                    let vty = program.value_types[value.0 as usize];
                    let new_val = emit_load(&mut out, &mut new_ops, home_of(*value), vty)?;
                    SsaTerminator::ReturnScalar {
                        result: SsaScalarResultLoc::Live {
                            value: new_val,
                            ty: *ty,
                            slot: *slot,
                        },
                        results: *results,
                    }
                }
                SsaScalarResultLoc::Stack { slot, ty } => SsaTerminator::ReturnScalar {
                    result: SsaScalarResultLoc::Stack {
                        slot: *slot,
                        ty: *ty,
                    },
                    results: *results,
                },
            },
            SsaTerminator::Return { results } => SsaTerminator::Return { results: *results },
            SsaTerminator::TrapUnreachable => SsaTerminator::TrapUnreachable,
            other => other.clone(),
        };

        out.program.blocks.push(SsaBlock {
            id: block.id,
            params: Vec::new(),
            ops: new_ops,
            extra_args: new_extra,
            terminator: new_term,
        });
    }

    for tb in trampoline_blocks {
        out.program.blocks.push(tb);
        if !out.program.block_try_scope.is_empty() {
            out.program.block_try_scope.push(None);
        }
    }

    let total_frame_bytes = (next_offset + 15) & !15;
    Ok((out.program, total_frame_bytes, param_spill_offsets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::middle::ssa_ir::SsaBuilder;

    fn primitives(program: &Program) -> impl Iterator<Item = &P> {
        let ops = program.blocks.iter().flat_map(|block| &block.ops);
        ops.filter_map(|inst| inst.op.as_primitive_idx())
            .map(|index| &program.primitive_pool[index as usize])
    }

    #[test]
    fn a_frame_address_is_computed_again_in_each_block_and_not_kept_in_memory() {
        let pointer = native_ptr_type();
        let mut builder = SsaBuilder::new();
        let (first, _) = builder.create_block(&[]);
        let (second, renamed) = builder.create_block(&[pointer]);
        builder.switch_to(first).unwrap();
        let address = builder.value(pointer);
        let none = [SsaOperand::NONE; 2];
        let kind = builder
            .add_primitive(P::NativeFrameAddr { offset: 8 })
            .unwrap();
        builder
            .append_inst(SsaInst::primitive(kind, address, none, 0))
            .unwrap();
        let edge = SsaBuilder::edge(second, &[address], &renamed);
        builder.set_terminator(SsaTerminator::Goto(edge)).unwrap();
        builder.switch_to(second).unwrap();
        let loaded = builder.value(SsaType::I64);
        let kind = builder
            .add_primitive(P::NativeLoadI64 { offset: 0 })
            .unwrap();
        let operands = [SsaOperand::value(renamed[0]), SsaOperand::NONE];
        builder
            .append_inst(SsaInst::primitive(kind, loaded, operands, 0))
            .unwrap();
        builder
            .set_terminator(SsaTerminator::Return { results: None })
            .unwrap();
        let program = builder.finish().unwrap();

        let (legalized, _, _) = legalize_native_ssa_for_reg_budget(program, 16, 2, 2, &[]).unwrap();

        validate_program(&legalized).unwrap();
        let in_second = &legalized.blocks[second.as_usize()].ops[0];
        let kind = in_second.op.as_primitive_idx().unwrap() as usize;
        assert_eq!(
            legalized.primitive_pool[kind],
            P::NativeFrameAddr { offset: 8 }
        );
        assert!(!primitives(&legalized).any(|kind| matches!(kind, P::NativeStorePtr { .. })));
    }
}
