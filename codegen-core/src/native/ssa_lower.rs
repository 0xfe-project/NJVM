//! Direct lowering from verified NJVM-IR v2 Native64 functions/modules into the
//! shared public SSA-IR (`SsaBuilder` / `validate_program`).
//!
//! Design invariants:
//! - No Wasm operand stack simulation and no wrapping of raw `njvm_ir::Expr` nodes.
//! - Mutable locals are converted directly into SSA values with explicit block
//!   parameters at control-flow merge points (loops, diamonds, `BrTable`, mid-block
//!   `JmpIf`).
//! - Call evaluation order matches C/Native lowering: callee (for indirect calls),
//!   then `sret_dst` (if present), then arguments left-to-right before the call
//!   instruction.
//! - Native pointers preserve `Type::Ptr { address_space: AddressSpace::Native, bits: 64 }`.
//! - Leading `__wcc_frame_<size>` local bindings are lowered to `NativeFrameAddr`,
//!   rounded up within a larger reservation when the binding asks for more than
//!   the stack's own alignment.

use super::*;
use crate::collections::{vec, Vec};
use crate::machine::RarelyCalled;
use crate::middle::frame::{FrameSlot, FrameSpan};
use crate::middle::ssa_ir::core::{AddressSpace, Type as SsaType};
use crate::middle::ssa_ir::ir::{
    Program, SsaCCallee, SsaCallArgs, SsaCallCAbi, SsaCallLiveArg, SsaCallOp, SsaCallOperandLoc,
    SsaEdge, SsaInst, SsaOperand, SsaScalarResultLoc, SsaTerminator, SsaValue,
};
use crate::middle::ssa_ir::target::SsaTarget;
use crate::middle::ssa_ir::{validate_program, SsaBuilder};
use crate::simd_op::OpcodeFD;
use crate::sir::primitive_op::PrimitiveOpKind as P;
use alloc::{boxed::Box, collections::BTreeMap, format};
use njvm_ir::{
    AbiType, BinaryOp, CallCSig, ConstVal, Expr, Function, MemType, Module, Op, OverflowOp,
    SimdBinaryOp, SimdLaneShape, SimdShiftOp, SimdTernaryOp, SimdUnaryOp, Type, UnaryOp,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSsaFunction {
    pub func_index: u32,
    /// Exported symbol name or local label (`.Lnjvm_<i>`).
    pub name: alloc::string::String,
    pub exported: bool,
    pub signature: CallCSig,
    pub abi_plan: Plan,
    /// Per-call stack frame reservation in bytes (from leading `__wcc_frame_<N>`).
    pub frame_bytes: u32,
    pub program: Program,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSsaModule {
    pub target: TargetSpec,
    pub functions: Vec<NativeSsaFunction>,
    /// Export aliases pointing to functions that already have a primary export name.
    pub export_aliases: Vec<(u32, alloc::string::String)>,
    /// External function symbol names indexed by `extern_func_idx`.
    pub extern_funcs: Vec<alloc::string::String>,
    pub rarely_called: RarelyCalled,
    /// External global symbol names indexed by `global_idx`.
    pub extern_globals: Vec<alloc::string::String>,
    /// Parallel to `extern_globals`: true when the global is thread-local (`STT_TLS`).
    pub extern_globals_tls: Vec<bool>,
    pub abi_structs: Vec<njvm_ir::AbiStructLayout>,
    pub call_c_sigs: Vec<CallCSig>,
}

/// Map an NJVM-IR value type to the shared SSA-IR type used in instructions and
/// block parameters. Narrow integer types (I8/U8/I16/U16) are represented in
/// shared SSA as I32 (matching Wasm/shared arithmetic widths) with explicit
/// width masking/sign-extension on arithmetic and conversions.
pub fn njvm_type_to_ssa(ty: Type) -> SsaType {
    match ty {
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 => SsaType::I32,
        Type::I64 | Type::U64 => SsaType::I64,
        Type::F32 => SsaType::F32,
        Type::F64 => SsaType::F64,
        Type::Ptr => SsaType::Ptr {
            address_space: AddressSpace::Native,
            bits: 64,
        },
        Type::V128 => SsaType::V128,
    }
}

fn abi_type_to_ssa(ty: AbiType) -> Option<SsaType> {
    match ty {
        AbiType::Void => None,
        AbiType::I8 | AbiType::U8 | AbiType::I16 | AbiType::U16 | AbiType::I32 | AbiType::U32 => {
            Some(SsaType::I32)
        }
        AbiType::I64 | AbiType::U64 => Some(SsaType::I64),
        AbiType::F32 => Some(SsaType::F32),
        AbiType::F64 => Some(SsaType::F64),
        AbiType::Ptr | AbiType::Struct(_) => Some(SsaType::Ptr {
            address_space: AddressSpace::Native,
            bits: 64,
        }),
        AbiType::V128 => Some(SsaType::V128),
    }
}

fn native_ptr_type() -> SsaType {
    SsaType::Ptr {
        address_space: AddressSpace::Native,
        bits: 64,
    }
}

fn round_up_local(local: u32, align: u32) -> Expr {
    let constant = |value| Expr::Const {
        ty: Type::I64,
        val: ConstVal::I64(value),
    };
    let convert = |from, to, val| Expr::Convert {
        from,
        to,
        val: Box::new(val),
    };
    let align = i64::from(align);
    let address = convert(Type::Ptr, Type::I64, Expr::LocalGet(local));
    let past = Expr::binary(BinaryOp::Add, address, constant(align - 1), Type::I64);
    let rounded = Expr::binary(BinaryOp::And, past, constant(-align), Type::I64);
    convert(Type::I64, Type::Ptr, rounded)
}

fn is_signed_int(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
}

fn is_narrow_int(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::U8 | Type::I16 | Type::U16)
}

fn is_int64(ty: Type) -> bool {
    matches!(ty, Type::I64 | Type::U64)
}

fn is_ptr(ty: Type) -> bool {
    matches!(ty, Type::Ptr)
}

fn check_native_target(target: TargetSpec, module: &Module) -> Result<()> {
    let expected_layout = match (target.os, target.arch, target.abi) {
        (TargetOs::Linux, TargetArch::X86_64, TargetAbi::SysV) => TargetLayout::linux_x86_64(),
        (TargetOs::Linux, TargetArch::AArch64, TargetAbi::Aapcs64Linux) => {
            TargetLayout::linux_arm64()
        }
        (TargetOs::Darwin, TargetArch::X86_64, TargetAbi::SysV) => TargetLayout::darwin_x86_64(),
        (TargetOs::Darwin, TargetArch::AArch64, TargetAbi::Aapcs64Darwin) => {
            TargetLayout::darwin_arm64()
        }
        (TargetOs::Ios, TargetArch::AArch64, TargetAbi::Aapcs64Darwin) => TargetLayout::ios_arm64(),
        (TargetOs::Windows, TargetArch::X86_64, TargetAbi::Win64) => TargetLayout::windows_x86_64(),
        (TargetOs::Windows, TargetArch::AArch64, TargetAbi::Aapcs64Windows) => {
            TargetLayout::windows_arm64()
        }
        _ => return Err(bad("unsupported native target")),
    };
    let layout_ok = module.target_layout == expected_layout
        || module.target_layout == TargetLayout::portable64();
    if target.exec_mode != ExecMode::Native64 || target.use_guard_pages || !layout_ok {
        return Err(bad("expected matching Native64 layout"));
    }
    Ok(())
}

/// Lower a verified Native64 NJVM-IR module into validated shared SSA-IR.
pub fn lower_module_to_ssa(
    target: TargetSpec,
    module: &Module,
    level: crate::OptimizationLevel,
) -> Result<NativeSsaModule> {
    check_native_target(target, module)?;
    njvm_ir::verify_module(module).map_err(|_| bad("invalid native module"))?;
    if !module.imports.is_empty()
        || !module.data.is_empty()
        || !module.globals.is_empty()
        || !module.elements.is_empty()
    {
        return Err(bad("unsupported native module state"));
    }

    let mut export_names: Vec<Option<alloc::string::String>> = vec![None; module.functions.len()];
    let mut export_aliases = Vec::new();
    for x in &module.exports {
        if x.kind != njvm_ir::ExportKind::Function {
            return Err(bad("expected function export"));
        }
        let slot = export_names
            .get_mut(x.index as usize)
            .ok_or(bad("invalid export index"))?;
        if slot.is_none() {
            *slot = Some(x.name.clone());
        } else {
            export_aliases.push((x.index, x.name.clone()));
        }
    }

    let mut functions = Vec::with_capacity(module.functions.len());
    #[cfg(feature = "parallel")]
    {
        let n = module.functions.len();
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(n);
        if threads > 1 && n >= 16 {
            let chunk = n.div_ceil(threads);
            let mut chunk_results: Vec<Result<Vec<NativeSsaFunction>>> = Vec::new();
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (ci, (f_chunk, e_chunk)) in module
                    .functions
                    .chunks(chunk)
                    .zip(export_names.chunks(chunk))
                    .enumerate()
                {
                    let base = ci * chunk;
                    handles.push(s.spawn(move || {
                        let mut out = Vec::with_capacity(f_chunk.len());
                        for (off, (func, ename)) in f_chunk.iter().zip(e_chunk.iter()).enumerate() {
                            if func.results.len() > 1 {
                                return Err(bad("multiple native results"));
                            }
                            let idx = base + off;
                            let (name, exported) = match ename {
                                Some(name) => (name.as_str(), true),
                                None => ("", false),
                            };
                            let owned_name;
                            let eff_name = if exported {
                                name
                            } else {
                                owned_name = format!(".Lnjvm_{idx}");
                                owned_name.as_str()
                            };
                            out.push(lower_function_to_ssa(
                                target, module, idx as u32, func, eff_name, exported, level,
                            )?);
                        }
                        Ok(out)
                    }));
                }
                for h in handles {
                    chunk_results.push(h.join().unwrap());
                }
            });
            for r in chunk_results {
                functions.extend(r?);
            }
        } else {
            for (i, func) in module.functions.iter().enumerate() {
                if func.results.len() > 1 {
                    return Err(bad("multiple native results"));
                }
                let (name, exported) = match export_names[i].take() {
                    Some(name) => (name, true),
                    None => (format!(".Lnjvm_{i}"), false),
                };
                let lowered =
                    lower_function_to_ssa(target, module, i as u32, func, &name, exported, level)?;
                functions.push(lowered);
            }
        }
    }
    #[cfg(not(feature = "parallel"))]
    for (i, func) in module.functions.iter().enumerate() {
        if func.results.len() > 1 {
            return Err(bad("multiple native results"));
        }
        let (name, exported) = match export_names[i].take() {
            Some(name) => (name, true),
            None => (format!(".Lnjvm_{i}"), false),
        };
        let lowered =
            lower_function_to_ssa(target, module, i as u32, func, &name, exported, level)?;
        functions.push(lowered);
    }

    let extern_funcs = module.extern_funcs.iter().map(|f| f.name.clone()).collect();
    let extern_globals: Vec<alloc::string::String> = module
        .extern_globals
        .iter()
        .map(|g| g.name.clone())
        .collect();
    let mut extern_globals_tls = vec![false; extern_globals.len()];
    for &idx in &module.extern_tls_globals {
        if let Some(slot) = extern_globals_tls.get_mut(idx as usize) {
            *slot = true;
        }
    }

    let mut call_c_sigs = module.call_c_sigs.clone();
    if has_local_tail_call(module) {
        call_c_sigs.extend(functions.iter().map(|func| func.signature.clone()));
    }

    Ok(NativeSsaModule {
        target,
        functions,
        export_aliases,
        extern_funcs,
        rarely_called: RarelyCalled::in_module(module),
        extern_globals,
        extern_globals_tls,
        abi_structs: module.abi_structs.clone(),
        call_c_sigs,
    })
}

pub fn lower_function_to_ssa(
    target: TargetSpec,
    module: &Module,
    func_index: u32,
    func: &Function,
    name: &str,
    exported: bool,
    level: crate::OptimizationLevel,
) -> Result<NativeSsaFunction> {
    check_native_target(target, module)?;
    if func.results.len() > 1 {
        return Err(bad("multiple native results"));
    }

    // Detect leading wcc per-call frame reservation:
    //   LocalSet { idx, val: ExternGlobalAddr(id) } where name == "__wcc_frame_<size>"
    let mut body = func.body.as_slice();
    let mut frame_storage: Option<FrameStorage> = None;
    if let Some(Op::LocalSet {
        idx,
        val: Expr::ExternGlobalAddr(id),
    }) = body.first()
    {
        if let Some(g) = module.extern_globals.get(*id as usize) {
            if g.name == format!("__wcc_frame_{}", g.size) {
                let storage = FrameStorage {
                    local: *idx,
                    size: g.size,
                    align: g.align.max(STACK_ALIGN),
                };
                if g.size % STACK_ALIGN != 0
                    || !g.align.is_power_of_two()
                    || storage.reserved_bytes() > MAX_FRAME_BYTES
                {
                    return Err(bad("invalid native frame"));
                }
                frame_storage = Some(storage);
                body = &body[1..];
            }
        }
    }

    let has_c_abi_sig = module
        .func_c_abi_sigs
        .iter()
        .any(|&(declared, _)| declared == func_index);
    let sig = local_signature(module, func_index)?;
    let abi_plan = classify(target.abi, &module.abi_structs, &sig)?;
    if has_c_abi_sig {
        let has_agg_ret = matches!(sig.ret, njvm_ir::AbiType::Struct(_));
        let expected_ir_params = usize::from(has_agg_ret) + sig.params.len();
        if func.params.len() != expected_ir_params {
            return Err(bad("func_c_abi_sig parameter count mismatch"));
        }
        if has_agg_ret && !func.results.is_empty() {
            return Err(bad(
                "func_c_abi_sig aggregate return function must have void IR results",
            ));
        }
    }
    let frame_bytes = frame_storage.map_or(0, |frame| frame.reserved_bytes() as u32);

    let program = FunctionLowerer::new(
        target,
        module,
        Some(func_index),
        func,
        body,
        frame_storage,
        level,
    )
    .lower()?;
    validate_program(&program).map_err(|_| bad("lowered native SSA failed validation"))?;

    Ok(NativeSsaFunction {
        func_index,
        name: name.into(),
        exported,
        signature: sig,
        abi_plan,
        frame_bytes,
        program,
    })
}

/// Lower a standalone straight-line native block (matching `compile_block` inputs)
/// directly to validated shared SSA-IR.
pub fn lower_block_to_ssa(
    target: TargetSpec,
    module: &Module,
    local_types: &[Type],
    ops: &[Op],
    level: crate::OptimizationLevel,
) -> Result<Program> {
    check_native_target(target, module)?;
    let func = Function {
        params: local_types.to_vec(),
        locals: Vec::new(),
        results: Vec::new(),
        body: ops.to_vec(),
    };
    let program = FunctionLowerer::new(target, module, None, &func, ops, None, level).lower()?;
    validate_program(&program).map_err(|_| bad("lowered native block SSA failed validation"))?;
    Ok(program)
}

#[derive(Clone, Debug)]
struct BasicBlockRange {
    start: usize,
    end: usize,
    label: Option<u32>,
}

const STACK_ALIGN: u32 = 16;
const MAX_FRAME_BYTES: u64 = 1 << 20;

#[derive(Clone, Copy, Debug)]
struct FrameStorage {
    local: u32,
    size: u32,
    align: u32,
}

impl FrameStorage {
    fn reserved_bytes(self) -> u64 {
        u64::from(self.size) + u64::from(self.align - STACK_ALIGN)
    }
}

struct FunctionLowerer<'a> {
    target: TargetSpec,
    module: &'a Module,
    func_index: Option<u32>,
    func: &'a Function,
    body: &'a [Op],
    frame_storage: Option<FrameStorage>,
    level: crate::OptimizationLevel,
    /// NJVM-IR types for all locals (params ++ locals).
    local_njvm_types: Vec<Type>,
    local_ssa_types: Vec<SsaType>,
    builder: SsaBuilder,
    block_targets: Vec<SsaTarget>,
    block_params: Vec<Vec<SsaValue>>,
    /// Sorted list of local indices that are live-in to each block (parallel to `block_params`).
    block_live_in_locals: Vec<Vec<usize>>,
    /// Map NJVM LabelId -> block index in `block_targets`.
    label_to_block: BTreeMap<u32, usize>,
    env: Vec<SsaValue>,
    /// Next scratch frame slot for CallC/CallDirect metadata spans.
    next_call_slot: u16,
}

impl<'a> FunctionLowerer<'a> {
    fn new(
        target: TargetSpec,
        module: &'a Module,
        func_index: Option<u32>,
        func: &'a Function,
        body: &'a [Op],
        frame_storage: Option<FrameStorage>,
        level: crate::OptimizationLevel,
    ) -> Self {
        let mut local_njvm_types = Vec::with_capacity(func.params.len() + func.locals.len());
        local_njvm_types.extend_from_slice(&func.params);
        local_njvm_types.extend_from_slice(&func.locals);
        let local_ssa_types = local_njvm_types
            .iter()
            .copied()
            .map(njvm_type_to_ssa)
            .collect();

        Self {
            target,
            module,
            func_index,
            func,
            body,
            frame_storage,
            level,
            local_njvm_types,
            local_ssa_types,
            builder: SsaBuilder::new(),
            block_targets: Vec::new(),
            block_params: Vec::new(),
            block_live_in_locals: Vec::new(),
            label_to_block: BTreeMap::new(),
            env: Vec::new(),
            next_call_slot: 0,
        }
    }

    fn lower(mut self) -> Result<Program> {
        let result_types: Vec<SsaType> = self
            .func
            .results
            .iter()
            .copied()
            .map(njvm_type_to_ssa)
            .collect();
        self.builder.set_result_types(result_types);

        let ranges = self.split_basic_blocks();

        let param_ssa_types: Vec<SsaType> = self
            .func
            .params
            .iter()
            .copied()
            .map(njvm_type_to_ssa)
            .collect();
        let (entry_target, entry_params) = self.builder.create_block(&param_ssa_types);

        // Register all labels before computing precise backward liveness.
        for (idx, range) in ranges.iter().enumerate() {
            if let Some(l) = range.label {
                self.label_to_block.insert(l, idx);
            }
        }
        let live_in_locals = self.compute_live_in_locals(&ranges);

        // Create one SSA block per basic block range; each non-entry block receives
        // ONLY the locals that are live-in at that block's entry as SSA block
        // parameters, avoiding bloated block parameter lists that exhaust register
        // budgets.
        for (idx, range) in ranges.iter().enumerate() {
            if idx == 0 && range.label.is_none() {
                self.block_targets.push(entry_target);
                self.block_params.push(Vec::new());
                self.block_live_in_locals.push(Vec::new());
            } else {
                let param_types: Vec<SsaType> = live_in_locals[idx]
                    .iter()
                    .map(|&loc| self.local_ssa_types[loc])
                    .collect();
                let (t, p) = self.builder.create_block(&param_types);
                self.block_targets.push(t);
                self.block_params.push(p);
                self.block_live_in_locals.push(live_in_locals[idx].clone());
            }
        }

        // Populate entry block: initialize non-parameter locals to zero and bind
        // leading `__wcc_frame_<N>` local to `NativeFrameAddr { offset: 0 }`.
        self.builder
            .switch_to(entry_target)
            .map_err(|_| bad("failed to switch to entry block"))?;
        self.env.clear();
        self.env.extend_from_slice(&entry_params);
        for local_idx in self.func.params.len()..self.local_njvm_types.len() {
            let zero = self.emit_zero(self.local_ssa_types[local_idx])?;
            self.env.push(zero);
        }
        if let Some(frame) = self.frame_storage {
            let lowest =
                self.emit_prim(P::NativeFrameAddr { offset: 0 }, &[], native_ptr_type())?;
            self.bind_frame_local(frame, lowest)?;
            if frame.align > STACK_ALIGN {
                let (aligned, _) = self.lower_expr(&round_up_local(frame.local, frame.align))?;
                self.bind_frame_local(frame, aligned)?;
            }
        }

        let block0_has_separate_header = !ranges.is_empty() && ranges[0].label.is_some();
        if block0_has_separate_header {
            let edge = self.edge_to_block(0);
            self.builder
                .set_terminator(SsaTerminator::Goto(edge))
                .map_err(|_| bad("failed to terminate entry block"))?;
        }

        for (idx, range) in ranges.iter().enumerate() {
            if idx > 0 || block0_has_separate_header {
                self.builder
                    .switch_to(self.block_targets[idx])
                    .map_err(|_| bad("failed to switch block"))?;
                self.env.clear();
                self.env.resize(self.local_ssa_types.len(), SsaValue::NONE);
                for (&local_idx, &param_val) in self.block_live_in_locals[idx]
                    .iter()
                    .zip(self.block_params[idx].iter())
                {
                    self.env[local_idx] = param_val;
                }
            }

            let mut terminated = false;
            for op in &self.body[range.start..range.end] {
                if self.lower_op(op, idx, ranges.len())? {
                    terminated = true;
                    break;
                }
            }

            if !terminated {
                if idx + 1 < ranges.len() {
                    let edge = self.edge_to_block(idx + 1);
                    self.builder
                        .set_terminator(SsaTerminator::Goto(edge))
                        .map_err(|_| bad("failed to set fallthrough terminator"))?;
                } else {
                    let term = if self.func.results.is_empty() {
                        SsaTerminator::Return { results: None }
                    } else {
                        SsaTerminator::TrapUnreachable
                    };
                    self.builder
                        .set_terminator(term)
                        .map_err(|_| bad("failed to set exit terminator"))?;
                }
            }
        }

        if ranges.is_empty() {
            let term = if self.func.results.is_empty() {
                SsaTerminator::Return { results: None }
            } else {
                SsaTerminator::TrapUnreachable
            };
            self.builder
                .set_terminator(term)
                .map_err(|_| bad("failed to terminate empty function"))?;
        }

        self.builder
            .finish()
            .map_err(|_| bad("shared SSA builder finish/validation failed"))
    }

    fn split_basic_blocks(&self) -> Vec<BasicBlockRange> {
        let mut ranges = Vec::new();
        let mut start = 0usize;
        let mut current_label: Option<u32> = None;

        let is_term = |op: &Op| {
            matches!(
                op,
                Op::Jmp { .. }
                    | Op::JmpIf { .. }
                    | Op::BrTable { .. }
                    | Op::Return { .. }
                    | Op::ReturnCall { .. }
                    | Op::ReturnCallC { .. }
                    | Op::ReturnCallCIndirect { .. }
                    | Op::Unreachable
            )
        };

        let mut i = 0;
        while i < self.body.len() {
            match &self.body[i] {
                Op::Label { id, .. } => {
                    if i > start || current_label.is_some() {
                        ranges.push(BasicBlockRange {
                            start,
                            end: i,
                            label: current_label,
                        });
                    }
                    current_label = Some(*id);
                    start = i + 1;
                }
                op if is_term(op) => {
                    ranges.push(BasicBlockRange {
                        start,
                        end: i + 1,
                        label: current_label,
                    });
                    current_label = None;
                    start = i + 1;
                }
                _ => {}
            }
            i += 1;
        }

        if start < self.body.len() || current_label.is_some() {
            ranges.push(BasicBlockRange {
                start,
                end: self.body.len(),
                label: current_label,
            });
        }

        ranges
    }

    fn edge_to_block(&self, block_idx: usize) -> SsaEdge {
        let live_locals = &self.block_live_in_locals[block_idx];
        let mut args = Vec::with_capacity(live_locals.len());
        for &loc in live_locals {
            let v = self.env[loc];
            debug_assert!(
                v.is_some(),
                "live-in local {} has no SSA definition on edge to block {}",
                loc,
                block_idx
            );
            args.push(v);
        }
        SsaBuilder::edge(
            self.block_targets[block_idx],
            &args,
            &self.block_params[block_idx],
        )
    }

    /// Compute exact backward liveness (live_in) of NJVM locals for each basic block.
    fn compute_live_in_locals(&self, ranges: &[BasicBlockRange]) -> Vec<Vec<usize>> {
        let n_blocks = ranges.len();
        let n_locals = self.local_ssa_types.len();
        if n_blocks == 0 || n_locals == 0 {
            return vec![Vec::new(); n_blocks];
        }
        let words = (n_locals + 63) / 64;
        let mut use_bits = vec![vec![0u64; words]; n_blocks];
        let mut def_bits = vec![vec![0u64; words]; n_blocks];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];

        #[inline]
        fn mark_use(use_b: &mut [u64], def_b: &[u64], loc: u32, n_locals: usize) {
            let idx = loc as usize;
            if idx < n_locals && (def_b[idx / 64] & (1u64 << (idx % 64))) == 0 {
                use_b[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        #[inline]
        fn mark_def(def_b: &mut [u64], loc: u32, n_locals: usize) {
            let idx = loc as usize;
            if idx < n_locals {
                def_b[idx / 64] |= 1u64 << (idx % 64);
            }
        }

        fn scan_expr(expr: &Expr, use_b: &mut [u64], def_b: &mut [u64], n_locals: usize) {
            match expr {
                Expr::LocalGet(i) => mark_use(use_b, def_b, *i, n_locals),
                Expr::LocalTee { idx, val } => {
                    scan_expr(val, use_b, def_b, n_locals);
                    mark_def(def_b, *idx, n_locals);
                }
                Expr::Const { .. }
                | Expr::GlobalGet(_)
                | Expr::MemorySize
                | Expr::LabelAddr(_)
                | Expr::ExternGlobalAddr(_)
                | Expr::FuncAddr(_)
                | Expr::GpuBuiltin(_)
                | Expr::GpuSharedAddr(_) => {}
                Expr::Unary { val, .. }
                | Expr::Convert { val, .. }
                | Expr::Bitcast { val, .. }
                | Expr::Load { ptr: val, .. }
                | Expr::MemoryGrow { delta: val }
                | Expr::SimdUnary { val, .. }
                | Expr::SimdSplat { val, .. }
                | Expr::SimdExtractLane { vec: val, .. }
                | Expr::SimdLoadExt { ptr: val, .. } => {
                    scan_expr(val, use_b, def_b, n_locals);
                }
                Expr::Binary { lhs, rhs, .. }
                | Expr::SimdBinary { lhs, rhs, .. }
                | Expr::SimdShift {
                    vec: lhs,
                    shift: rhs,
                    ..
                }
                | Expr::SimdReplaceLane {
                    vec: lhs, val: rhs, ..
                }
                | Expr::SimdShuffle { lhs, rhs, .. }
                | Expr::SimdLoadLane {
                    ptr: lhs, vec: rhs, ..
                } => {
                    scan_expr(lhs, use_b, def_b, n_locals);
                    scan_expr(rhs, use_b, def_b, n_locals);
                }
                Expr::Select {
                    cond,
                    then_val,
                    else_val,
                } => {
                    scan_expr(cond, use_b, def_b, n_locals);
                    scan_expr(then_val, use_b, def_b, n_locals);
                    scan_expr(else_val, use_b, def_b, n_locals);
                }
                Expr::SimdTernary { a, b, c, .. } => {
                    scan_expr(a, use_b, def_b, n_locals);
                    scan_expr(b, use_b, def_b, n_locals);
                    scan_expr(c, use_b, def_b, n_locals);
                }
                Expr::Call { args, .. } | Expr::CallC { args, .. } => {
                    for a in args {
                        scan_expr(a, use_b, def_b, n_locals);
                    }
                }
                Expr::CallIndirect { callee, args, .. }
                | Expr::CallCIndirect { callee, args, .. } => {
                    scan_expr(callee, use_b, def_b, n_locals);
                    for a in args {
                        scan_expr(a, use_b, def_b, n_locals);
                    }
                }
            }
        }

        for (bi, range) in ranges.iter().enumerate() {
            let ub = &mut use_bits[bi];
            let db = &mut def_bits[bi];
            let mut terminated = false;
            for op in &self.body[range.start..range.end] {
                match op {
                    Op::Label { .. }
                    | Op::Nop
                    | Op::Const { .. }
                    | Op::MemorySize
                    | Op::DataDrop { .. }
                    | Op::GpuBarrier { .. } => {}
                    Op::Drop { val }
                    | Op::GlobalSet { val, .. }
                    | Op::MemoryGrow { delta: val }
                    | Op::Yield { val } => {
                        scan_expr(val, ub, db, n_locals);
                    }
                    Op::LocalSet { idx, val } => {
                        scan_expr(val, ub, db, n_locals);
                        mark_def(db, *idx, n_locals);
                    }
                    Op::Store { ptr, val, .. }
                    | Op::VolatileStore { ptr, val, .. }
                    | Op::SimdStoreLane { ptr, vec: val, .. } => {
                        scan_expr(ptr, ub, db, n_locals);
                        scan_expr(val, ub, db, n_locals);
                    }
                    Op::VolatileLoad { ptr, dst, .. } => {
                        scan_expr(ptr, ub, db, n_locals);
                        mark_def(db, *dst, n_locals);
                    }
                    Op::Alloca { size, dst, .. } => {
                        scan_expr(size, ub, db, n_locals);
                        mark_def(db, *dst, n_locals);
                    }
                    Op::StackSave { dst } => {
                        mark_def(db, *dst, n_locals);
                    }
                    Op::StackRestore { ptr } => {
                        scan_expr(ptr, ub, db, n_locals);
                    }
                    Op::Call { args, .. } | Op::Throw { args, .. } => {
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                    }
                    Op::ReturnCall { args, .. } | Op::ReturnCallC { args, .. } => {
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                        terminated = true;
                        break;
                    }
                    Op::ReturnCallCIndirect { callee, args, .. } => {
                        scan_expr(callee, ub, db, n_locals);
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                        terminated = true;
                        break;
                    }
                    Op::OverflowArith {
                        lhs,
                        rhs,
                        value,
                        overflowed,
                        ..
                    } => {
                        scan_expr(lhs, ub, db, n_locals);
                        scan_expr(rhs, ub, db, n_locals);
                        mark_def(db, *value, n_locals);
                        mark_def(db, *overflowed, n_locals);
                    }
                    Op::CallIndirect { callee, args, .. } => {
                        scan_expr(callee, ub, db, n_locals);
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                    }
                    Op::CallC {
                        args,
                        sret_dst,
                        ret_local,
                        ..
                    } => {
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                        if let Some(s) = sret_dst {
                            scan_expr(s, ub, db, n_locals);
                        }
                        if let Some(idx) = ret_local {
                            mark_def(db, *idx, n_locals);
                        }
                    }
                    Op::CallCIndirect {
                        callee,
                        args,
                        sret_dst,
                        ret_local,
                        ..
                    } => {
                        scan_expr(callee, ub, db, n_locals);
                        for a in args {
                            scan_expr(a, ub, db, n_locals);
                        }
                        if let Some(s) = sret_dst {
                            scan_expr(s, ub, db, n_locals);
                        }
                        if let Some(idx) = ret_local {
                            mark_def(db, *idx, n_locals);
                        }
                    }
                    Op::MemoryCopy { dest, src, len }
                    | Op::MemoryFill {
                        dest,
                        val: src,
                        len,
                    }
                    | Op::MemoryInit { dest, src, len, .. } => {
                        scan_expr(dest, ub, db, n_locals);
                        scan_expr(src, ub, db, n_locals);
                        scan_expr(len, ub, db, n_locals);
                    }
                    Op::Atomic {
                        ptr,
                        val,
                        replacement,
                        dest,
                        ..
                    } => {
                        if let Some(e) = ptr {
                            scan_expr(e, ub, db, n_locals);
                        }
                        if let Some(e) = val {
                            scan_expr(e, ub, db, n_locals);
                        }
                        if let Some(e) = replacement {
                            scan_expr(e, ub, db, n_locals);
                        }
                        if let Some(idx) = dest {
                            mark_def(db, *idx, n_locals);
                        }
                    }
                    Op::Setjmp { buf, dest } => {
                        scan_expr(buf, ub, db, n_locals);
                        mark_def(db, *dest, n_locals);
                    }
                    Op::Longjmp { buf, val } => {
                        scan_expr(buf, ub, db, n_locals);
                        scan_expr(val, ub, db, n_locals);
                    }
                    Op::Jmp { target } => {
                        if let Some(&t) = self.label_to_block.get(target) {
                            succs[bi].push(t);
                        }
                        terminated = true;
                        break;
                    }
                    Op::JmpIf { cond, target } => {
                        scan_expr(cond, ub, db, n_locals);
                        if let Some(&t) = self.label_to_block.get(target) {
                            succs[bi].push(t);
                        }
                        if bi + 1 < n_blocks {
                            succs[bi].push(bi + 1);
                        }
                        terminated = true;
                        break;
                    }
                    Op::BrTable {
                        index,
                        targets,
                        default,
                    } => {
                        scan_expr(index, ub, db, n_locals);
                        for t_lbl in targets {
                            if let Some(&t) = self.label_to_block.get(t_lbl) {
                                succs[bi].push(t);
                            }
                        }
                        if let Some(&t) = self.label_to_block.get(default) {
                            succs[bi].push(t);
                        }
                        terminated = true;
                        break;
                    }
                    Op::Return { vals } => {
                        for v in vals {
                            scan_expr(v, ub, db, n_locals);
                        }
                        terminated = true;
                        break;
                    }
                    Op::Unreachable => {
                        terminated = true;
                        break;
                    }
                    Op::GotoIndirect { target } => {
                        scan_expr(target, ub, db, n_locals);
                        for t in 0..n_blocks {
                            succs[bi].push(t);
                        }
                        terminated = true;
                        break;
                    }
                    Op::Block { .. }
                    | Op::Loop { .. }
                    | Op::If { .. }
                    | Op::Switch { .. }
                    | Op::TypeSwitch { .. }
                    | Op::TryTable { .. }
                    | Op::Await { .. } => {
                        for w in ub.iter_mut() {
                            *w = u64::MAX;
                        }
                    }
                }
            }
            if !terminated && bi + 1 < n_blocks {
                succs[bi].push(bi + 1);
            }
        }

        // Iterative backward dataflow: live_in[b] = use[b] | (live_out[b] & !def[b]).
        let mut live_in = vec![vec![0u64; words]; n_blocks];
        let mut live_out = vec![vec![0u64; words]; n_blocks];
        loop {
            let mut changed = false;
            for bi in (0..n_blocks).rev() {
                live_out[bi].fill(0);
                for &s in &succs[bi] {
                    for w in 0..words {
                        live_out[bi][w] |= live_in[s][w];
                    }
                }
                for w in 0..words {
                    let new_in = use_bits[bi][w] | (live_out[bi][w] & !def_bits[bi][w]);
                    if new_in != live_in[bi][w] {
                        live_in[bi][w] = new_in;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut result = Vec::with_capacity(n_blocks);
        for bi in 0..n_blocks {
            let mut locals = Vec::new();
            for loc in 0..n_locals {
                if (live_in[bi][loc / 64] & (1u64 << (loc % 64))) != 0 {
                    locals.push(loc);
                }
            }
            result.push(locals);
        }
        result
    }

    fn edge_to_label(&self, label: u32) -> Result<SsaEdge> {
        let &block_idx = self
            .label_to_block
            .get(&label)
            .ok_or(bad("unknown branch label"))?;
        Ok(self.edge_to_block(block_idx))
    }

    fn emit_prim(&mut self, kind: P, args: &[SsaValue], result_ty: SsaType) -> Result<SsaValue> {
        let pool_idx = self
            .builder
            .add_primitive(kind)
            .map_err(|_| bad("SSA primitive pool overflow"))?;
        let dst = self.builder.value(result_ty);
        let (inline, extra_idx) = self.pack_operands(args)?;
        self.builder
            .append_inst(SsaInst::primitive(pool_idx, dst, inline, extra_idx))
            .map_err(|_| bad("failed to append SSA instruction"))?;
        Ok(dst)
    }

    fn emit_prim_void(&mut self, kind: P, args: &[SsaValue]) -> Result<()> {
        let pool_idx = self
            .builder
            .add_primitive(kind)
            .map_err(|_| bad("SSA primitive pool overflow"))?;
        let (inline, extra_idx) = self.pack_operands(args)?;
        self.builder
            .append_inst(SsaInst::primitive(
                pool_idx,
                SsaValue::NONE,
                inline,
                extra_idx,
            ))
            .map_err(|_| bad("failed to append SSA instruction"))?;
        Ok(())
    }

    fn pack_operands(&mut self, args: &[SsaValue]) -> Result<([SsaOperand; 2], u16)> {
        let a0 = args
            .first()
            .copied()
            .map_or(SsaOperand::NONE, SsaOperand::value);
        let a1 = args
            .get(1)
            .copied()
            .map_or(SsaOperand::NONE, SsaOperand::value);
        let extra_idx = if args.len() > 2 {
            let extra: Vec<SsaOperand> = args[2..].iter().copied().map(SsaOperand::value).collect();
            self.builder
                .push_extra_args(&extra)
                .map_err(|_| bad("SSA extra_args overflow"))?
        } else {
            0
        };
        Ok(([a0, a1], extra_idx))
    }

    fn bind_frame_local(&mut self, frame: FrameStorage, address: SsaValue) -> Result<()> {
        *self
            .env
            .get_mut(frame.local as usize)
            .ok_or(bad("frame local out of range"))? = address;
        Ok(())
    }

    fn emit_i32_const(&mut self, value: i32) -> Result<SsaValue> {
        self.emit_prim(
            P::I32Const {
                value: value as u32,
            },
            &[],
            SsaType::I32,
        )
    }

    fn emit_i64_const(&mut self, value: i64) -> Result<SsaValue> {
        self.emit_prim(
            P::I64Const {
                value: value as u64,
            },
            &[],
            SsaType::I64,
        )
    }

    fn emit_zero(&mut self, ty: SsaType) -> Result<SsaValue> {
        match ty {
            SsaType::I1 | SsaType::I8 | SsaType::I16 | SsaType::I32 => self.emit_i32_const(0),
            SsaType::I64 => self.emit_i64_const(0),
            SsaType::F32 => self.emit_prim(P::F32Const { value: 0 }, &[], SsaType::F32),
            SsaType::F64 => self.emit_prim(P::F64Const { value: 0 }, &[], SsaType::F64),
            SsaType::V128 => self.emit_prim(P::V128Const { value: [0; 16] }, &[], SsaType::V128),
            SsaType::Ptr {
                address_space: AddressSpace::Native,
                bits: 64,
            } => {
                let z = self.emit_i64_const(0)?;
                self.emit_prim(P::NativeIntToPtr, &[z], native_ptr_type())
            }
            _ => Err(bad("unsupported local zero type")),
        }
    }

    fn alloc_call_slots(&mut self, count: u16) -> FrameSpan {
        let start = FrameSlot(self.next_call_slot);
        self.next_call_slot = self.next_call_slot.saturating_add(count);
        FrameSpan::new(start, count)
    }

    fn mask_narrow(&mut self, val: SsaValue, ty: Type) -> Result<SsaValue> {
        match ty {
            Type::I8 | Type::U8 => {
                let mask = self.emit_i32_const(0xff)?;
                self.emit_prim(P::I32And, &[val, mask], SsaType::I32)
            }
            Type::I16 | Type::U16 => {
                let mask = self.emit_i32_const(0xffff)?;
                self.emit_prim(P::I32And, &[val, mask], SsaType::I32)
            }
            _ => Ok(val),
        }
    }

    /// Peels constant byte offsets from `ptr + const` chains so loads/stores use the
    /// hardware displacement directly instead of materializing an extra pointer value.
    fn lower_atomic_pair(
        &mut self,
        op: njvm_ir::AtomicOp,
        offset: u32,
        object: &Expr,
        value: Option<&Expr>,
        replacement: Option<&Expr>,
        dest: Option<u32>,
    ) -> Result<()> {
        use njvm_ir::AtomicOp;
        let object = Expr::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(object.clone()),
            rhs: Box::new(Expr::Const {
                ty: Type::U64,
                val: ConstVal::I64(i64::from(offset)),
            }),
            ty: Type::Ptr,
        };
        let (object, _) = self.lower_expr(&object)?;
        let (value, _) =
            self.lower_expr(value.ok_or(bad("16-byte atomic misses the value's address"))?)?;
        match (op, replacement, dest) {
            (AtomicOp::Load, None, None) => {
                self.emit_prim_void(P::NativeAtomicCopyPair, &[value, object])
            }
            (AtomicOp::Store, None, None) => {
                self.emit_prim_void(P::NativeAtomicCopyPair, &[object, value])
            }
            (AtomicOp::Cmpxchg, Some(replacement), Some(dest)) => {
                let (replacement, _) = self.lower_expr(replacement)?;
                let exchanged = self.emit_prim(
                    P::NativeAtomicCmpxchgPair,
                    &[object, value, replacement],
                    SsaType::I32,
                )?;
                *self
                    .env
                    .get_mut(dest as usize)
                    .ok_or(bad("atomic dest out of range"))? = exchanged;
                Ok(())
            }
            _ => Err(bad("unsupported 16-byte atomic op")),
        }
    }

    fn decompose_ptr_offset<'b>(mut ptr: &'b Expr, base_offset: u32) -> (&'b Expr, u32) {
        let mut total = u64::from(base_offset);
        fn const_u64_offset(e: &Expr) -> Option<u64> {
            match e {
                Expr::Const {
                    val: ConstVal::I64(v),
                    ..
                } if *v >= 0 => Some(*v as u64),
                Expr::Const {
                    val: ConstVal::I32(v),
                    ..
                } if *v >= 0 => Some(*v as u64),
                Expr::Convert {
                    from: Type::U64 | Type::I64 | Type::U32 | Type::I32,
                    to: Type::Ptr | Type::U64 | Type::I64,
                    val,
                } => const_u64_offset(val),
                _ => None,
            }
        }
        loop {
            let Expr::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
                ty: Type::Ptr,
            } = ptr
            else {
                break;
            };
            if let Some(k) = const_u64_offset(rhs) {
                if let Some(next) = total.checked_add(k) {
                    if next <= i32::MAX as u64 {
                        total = next;
                        ptr = lhs;
                        continue;
                    }
                }
            } else if let Some(k) = const_u64_offset(lhs) {
                if let Some(next) = total.checked_add(k) {
                    if next <= i32::MAX as u64 {
                        total = next;
                        ptr = rhs;
                        continue;
                    }
                }
            }
            break;
        }
        (ptr, total as u32)
    }

    fn normalize_narrow(&mut self, val: SsaValue, ty: Type) -> Result<SsaValue> {
        match ty {
            Type::I8 => self.emit_prim(P::I32Extend8S, &[val], SsaType::I32),
            Type::I16 => self.emit_prim(P::I32Extend16S, &[val], SsaType::I32),
            Type::U8 | Type::U16 => self.mask_narrow(val, ty),
            _ => Ok(val),
        }
    }

    /// Lower one NJVM-IR statement. Returns `true` if it terminated the block.
    fn lower_op(&mut self, op: &Op, block_idx: usize, block_count: usize) -> Result<bool> {
        match op {
            Op::Label { .. } | Op::Nop | Op::Const { .. } => Ok(false),
            Op::Drop { val } => {
                let _ = self.lower_expr(val)?;
                Ok(false)
            }
            Op::LocalSet { idx, val } => {
                let (v, _) = self.lower_expr(val)?;
                let slot = self
                    .env
                    .get_mut(*idx as usize)
                    .ok_or(bad("local index out of range"))?;
                *slot = v;
                Ok(false)
            }
            Op::Store {
                ty,
                ptr,
                val,
                offset,
                ..
            } => {
                if let Expr::ExternGlobalAddr(i) = ptr {
                    if !self
                        .module
                        .extern_globals
                        .get(*i as usize)
                        .is_some_and(|g| g.mutable)
                    {
                        return Err(bad("invalid external store"));
                    }
                }
                let (base_ptr, folded_off) = Self::decompose_ptr_offset(ptr, *offset);
                let (p, _) = self.lower_expr(base_ptr)?;
                let (v, _) = self.lower_expr(val)?;
                let off =
                    i32::try_from(folded_off).map_err(|_| bad("native store offset overflow"))?;
                let prim = match ty {
                    MemType::I8 | MemType::U8 => P::NativeStoreI8 { offset: off },
                    MemType::I16 | MemType::U16 => P::NativeStoreI16 { offset: off },
                    MemType::I32 => P::NativeStoreI32 { offset: off },
                    MemType::I64 => P::NativeStoreI64 { offset: off },
                    MemType::F32 => P::NativeStoreF32 { offset: off },
                    MemType::F64 => P::NativeStoreF64 { offset: off },
                    MemType::Ptr => P::NativeStorePtr { offset: off },
                    MemType::V128 => P::NativeStoreV128 { offset: off },
                };
                self.emit_prim_void(prim, &[p, v])?;
                Ok(false)
            }
            Op::Alloca { size, align, dst } => {
                let (sz, sz_ty) = self.lower_expr(size)?;
                let sz64 = match sz_ty {
                    SsaType::I64 => sz,
                    SsaType::I32 => self.emit_prim(P::I64ExtendI32U, &[sz], SsaType::I64)?,
                    _ => return Err(bad("native alloca size must be integer")),
                };
                let ptr = self.emit_prim(
                    P::NativeAlloca { align: *align },
                    &[sz64],
                    native_ptr_type(),
                )?;
                let slot = self
                    .env
                    .get_mut(*dst as usize)
                    .ok_or(bad("alloca dst out of range"))?;
                *slot = ptr;
                Ok(false)
            }
            Op::StackSave { dst } => {
                let ptr = self.emit_prim(P::NativeStackSave, &[], native_ptr_type())?;
                let slot = self
                    .env
                    .get_mut(*dst as usize)
                    .ok_or(bad("stack save dst out of range"))?;
                *slot = ptr;
                Ok(false)
            }
            Op::StackRestore { ptr } => {
                let (p, _) = self.lower_expr(ptr)?;
                self.emit_prim_void(P::NativeStackRestore, &[p])?;
                Ok(false)
            }
            Op::VolatileLoad { ptr, ty, dst } => {
                let (base_ptr, folded_off) = Self::decompose_ptr_offset(ptr, 0);
                let (p, _) = self.lower_expr(base_ptr)?;
                let off = i32::try_from(folded_off)
                    .map_err(|_| bad("native volatile load offset overflow"))?;
                let (prim, res_ty) = match ty {
                    MemType::I8 => (P::NativeVolatileLoadI8S { offset: off }, SsaType::I32),
                    MemType::U8 => (P::NativeVolatileLoadI8U { offset: off }, SsaType::I32),
                    MemType::I16 => (P::NativeVolatileLoadI16S { offset: off }, SsaType::I32),
                    MemType::U16 => (P::NativeVolatileLoadI16U { offset: off }, SsaType::I32),
                    MemType::I32 => (P::NativeVolatileLoadI32 { offset: off }, SsaType::I32),
                    MemType::I64 => (P::NativeVolatileLoadI64 { offset: off }, SsaType::I64),
                    MemType::F32 => (P::NativeVolatileLoadF32 { offset: off }, SsaType::F32),
                    MemType::F64 => (P::NativeVolatileLoadF64 { offset: off }, SsaType::F64),
                    MemType::Ptr => (P::NativeVolatileLoadPtr { offset: off }, native_ptr_type()),
                    MemType::V128 => (P::NativeVolatileLoadV128 { offset: off }, SsaType::V128),
                };
                let v = self.emit_prim(prim, &[p], res_ty)?;
                let slot = self
                    .env
                    .get_mut(*dst as usize)
                    .ok_or(bad("volatile load dst out of range"))?;
                *slot = v;
                Ok(false)
            }
            Op::VolatileStore { ptr, ty, val } => {
                if let Expr::ExternGlobalAddr(i) = ptr {
                    if !self
                        .module
                        .extern_globals
                        .get(*i as usize)
                        .is_some_and(|g| g.mutable)
                    {
                        return Err(bad("invalid external volatile store"));
                    }
                }
                let (base_ptr, folded_off) = Self::decompose_ptr_offset(ptr, 0);
                let (p, _) = self.lower_expr(base_ptr)?;
                let (v, _) = self.lower_expr(val)?;
                let off = i32::try_from(folded_off)
                    .map_err(|_| bad("native volatile store offset overflow"))?;
                let prim = match ty {
                    MemType::I8 | MemType::U8 => P::NativeVolatileStoreI8 { offset: off },
                    MemType::I16 | MemType::U16 => P::NativeVolatileStoreI16 { offset: off },
                    MemType::I32 => P::NativeVolatileStoreI32 { offset: off },
                    MemType::I64 => P::NativeVolatileStoreI64 { offset: off },
                    MemType::F32 => P::NativeVolatileStoreF32 { offset: off },
                    MemType::F64 => P::NativeVolatileStoreF64 { offset: off },
                    MemType::Ptr => P::NativeVolatileStorePtr { offset: off },
                    MemType::V128 => P::NativeVolatileStoreV128 { offset: off },
                };
                self.emit_prim_void(prim, &[p, v])?;
                Ok(false)
            }
            Op::SimdStoreLane {
                width_bits,
                lane,
                ptr,
                vec,
                offset,
                ..
            } => {
                let _ = super::lane_size(*width_bits, *lane)?;
                let (p, _) = self.lower_expr(ptr)?;
                let (v, _) = self.lower_expr(vec)?;
                let off =
                    i32::try_from(*offset).map_err(|_| bad("native store offset overflow"))?;
                self.emit_prim_void(
                    P::NativeStoreLaneV128 {
                        width_bits: *width_bits,
                        lane: *lane,
                        offset: off,
                    },
                    &[p, v],
                )?;
                Ok(false)
            }
            Op::Call { func_idx, args } => {
                let _ = self.lower_internal_call(*func_idx, args, false)?;
                Ok(false)
            }
            Op::CallC {
                func_idx,
                sig_override,
                args,
                sret_dst,
                ret_local,
            } => {
                let res = self.lower_call_c(
                    CallCKind::Direct {
                        func_idx: *func_idx,
                        sig_override: *sig_override,
                    },
                    args,
                    sret_dst.as_ref(),
                    ret_local.is_some(),
                    false,
                )?;
                if let Some(idx) = *ret_local {
                    let v = res.ok_or(bad("CallC ret_local missing scalar result"))?;
                    let slot = self
                        .env
                        .get_mut(idx as usize)
                        .ok_or(bad("ret_local out of range"))?;
                    *slot = v;
                }
                Ok(false)
            }
            Op::CallCIndirect {
                sig_idx,
                callee,
                args,
                sret_dst,
                ret_local,
            } => {
                let res = self.lower_call_c(
                    CallCKind::Indirect {
                        sig_idx: *sig_idx,
                        callee,
                    },
                    args,
                    sret_dst.as_ref(),
                    ret_local.is_some(),
                    false,
                )?;
                if let Some(idx) = *ret_local {
                    let v = res.ok_or(bad("CallCIndirect ret_local missing scalar result"))?;
                    let slot = self
                        .env
                        .get_mut(idx as usize)
                        .ok_or(bad("ret_local out of range"))?;
                    *slot = v;
                }
                Ok(false)
            }
            Op::ReturnCall { func_idx, args } => {
                self.lower_tail_call(CallCKind::Local(*func_idx), args)?;
                Ok(true)
            }
            Op::ReturnCallC { func_idx, args } => {
                let kind = CallCKind::Direct {
                    func_idx: *func_idx,
                    sig_override: None,
                };
                self.lower_tail_call(kind, args)?;
                Ok(true)
            }
            Op::ReturnCallCIndirect {
                sig_idx,
                callee,
                args,
            } => {
                let kind = CallCKind::Indirect {
                    sig_idx: *sig_idx,
                    callee,
                };
                self.lower_tail_call(kind, args)?;
                Ok(true)
            }
            Op::OverflowArith {
                op,
                ty,
                lhs,
                rhs,
                value,
                overflowed,
            } => {
                let (lhs, _) = self.lower_expr(lhs)?;
                let (rhs, _) = self.lower_expr(rhs)?;
                let wide = matches!(ty, Type::I64 | Type::U64);
                let signed = matches!(ty, Type::I32 | Type::I64);
                let flag = P::IntOverflows {
                    op: *op,
                    wide,
                    signed,
                };
                let (wrapping, result) = match (op, wide) {
                    (OverflowOp::Add, false) => (P::I32Add, SsaType::I32),
                    (OverflowOp::Sub, false) => (P::I32Sub, SsaType::I32),
                    (OverflowOp::Mul, false) => (P::I32Mul, SsaType::I32),
                    (OverflowOp::Add, true) => (P::I64Add, SsaType::I64),
                    (OverflowOp::Sub, true) => (P::I64Sub, SsaType::I64),
                    (OverflowOp::Mul, true) => (P::I64Mul, SsaType::I64),
                };
                let result = self.emit_prim(wrapping, &[lhs, rhs], result)?;
                let flag = self.emit_prim(flag, &[lhs, rhs], SsaType::I32)?;
                for (idx, val) in [(*value, result), (*overflowed, flag)] {
                    *self
                        .env
                        .get_mut(idx as usize)
                        .ok_or(bad("local index out of range"))? = val;
                }
                Ok(false)
            }
            Op::Jmp { target } => {
                let edge = self.edge_to_label(*target)?;
                self.builder
                    .set_terminator(SsaTerminator::Goto(edge))
                    .map_err(|_| bad("failed to set Jmp terminator"))?;
                Ok(true)
            }
            Op::JmpIf { cond, target } => {
                if let Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(value),
                } = cond
                {
                    if self.level.folds_constant_branches() {
                        let edge = if *value == 0 {
                            if block_idx + 1 >= block_count {
                                return Err(bad("JmpIf fallthrough out of range"));
                            }
                            self.edge_to_block(block_idx + 1)
                        } else {
                            self.edge_to_label(*target)?
                        };
                        self.builder
                            .set_terminator(SsaTerminator::Goto(edge))
                            .map_err(|_| bad("failed to set folded JmpIf terminator"))?;
                        return Ok(true);
                    }
                }
                let (cond_val, cond_ty) = self.lower_expr(cond)?;
                let cond_i32 = self.coerce_branch_cond_i32(cond_val, cond_ty)?;
                let then_edge = self.edge_to_label(*target)?;
                if block_idx + 1 >= block_count {
                    return Err(bad("JmpIf fallthrough block missing"));
                }
                let else_edge = self.edge_to_block(block_idx + 1);
                self.builder
                    .set_terminator(SsaTerminator::Branch {
                        cond: cond_i32,
                        then_edge,
                        else_edge,
                    })
                    .map_err(|_| bad("failed to set Branch terminator"))?;
                Ok(true)
            }
            Op::BrTable {
                index,
                targets,
                default,
            } => {
                let (idx_val, idx_ty) = self.lower_expr(index)?;
                let idx_i32 = match idx_ty {
                    SsaType::I32 => idx_val,
                    SsaType::I64 => self.emit_prim(P::I32WrapI64, &[idx_val], SsaType::I32)?,
                    _ => return Err(bad("BrTable index must be integer")),
                };
                let mut entries = Vec::with_capacity(targets.len() + 1);
                for &t in targets {
                    entries.push(self.edge_to_label(t)?);
                }
                entries.push(self.edge_to_label(*default)?);
                self.builder
                    .set_terminator(SsaTerminator::BrTable {
                        index: idx_i32,
                        entries,
                    })
                    .map_err(|_| bad("failed to set BrTable terminator"))?;
                Ok(true)
            }
            Op::Return { vals } => {
                let term = if let Some(expr) = vals.first() {
                    let (v, ty) = self.lower_expr(expr)?;
                    let v = self.normalize_narrow(v, self.func.results[0])?;
                    let span = FrameSpan::new(FrameSlot(0), 1);
                    SsaTerminator::ReturnScalar {
                        result: SsaScalarResultLoc::Live {
                            value: v,
                            ty,
                            slot: FrameSlot(0),
                        },
                        results: span,
                    }
                } else {
                    SsaTerminator::Return { results: None }
                };
                self.builder
                    .set_terminator(term)
                    .map_err(|_| bad("failed to set Return terminator"))?;
                Ok(true)
            }
            Op::MemoryCopy { dest, src, len } => {
                let (dst_v, _) = self.lower_expr(dest)?;
                let (src_v, _) = self.lower_expr(src)?;
                let size = match len {
                    Expr::Const {
                        val: ConstVal::I32(n),
                        ..
                    } if *n >= 0 => *n as u32,
                    Expr::Const {
                        val: ConstVal::I64(n),
                        ..
                    } if *n >= 0 && *n <= i64::from(u32::MAX) => *n as u32,
                    _ => return Err(bad("native MemoryCopy requires constant non-negative len")),
                };
                self.emit_prim_void(P::NativeMemcpy { size }, &[dst_v, src_v])?;
                Ok(false)
            }
            Op::Atomic {
                op,
                width,
                offset,
                ptr,
                val,
                replacement,
                dest,
            } => {
                use njvm_ir::AtomicOp;
                if *op == AtomicOp::Fence {
                    self.emit_prim_void(P::AtomicFence, &[])?;
                    return Ok(false);
                }
                let ptr_expr = ptr.as_ref().ok_or(bad("native atomic missing ptr"))?;
                if *width == 16 {
                    self.lower_atomic_pair(
                        *op,
                        *offset,
                        ptr_expr,
                        val.as_ref(),
                        replacement.as_ref(),
                        *dest,
                    )?;
                    return Ok(false);
                }
                let (base_ptr, folded_off) = Self::decompose_ptr_offset(ptr_expr, *offset);
                let (p, _) = self.lower_expr(base_ptr)?;
                let off =
                    i32::try_from(folded_off).map_err(|_| bad("native atomic offset overflow"))?;
                let res_ty = if *width == 8 {
                    SsaType::I64
                } else {
                    SsaType::I32
                };
                let result_val = match op {
                    AtomicOp::Load => Some(self.emit_prim(
                        P::NativeAtomicLoad {
                            width: *width,
                            offset: off,
                        },
                        &[p],
                        res_ty,
                    )?),
                    AtomicOp::Store => {
                        let v_expr = val.as_ref().ok_or(bad("native atomic store missing val"))?;
                        let (v, _) = self.lower_expr(v_expr)?;
                        self.emit_prim_void(
                            P::NativeAtomicStore {
                                width: *width,
                                offset: off,
                            },
                            &[p, v],
                        )?;
                        None
                    }
                    AtomicOp::Add
                    | AtomicOp::Sub
                    | AtomicOp::And
                    | AtomicOp::Or
                    | AtomicOp::Xor
                    | AtomicOp::Xchg => {
                        let rmw_code: u8 = match op {
                            AtomicOp::Add => 0,
                            AtomicOp::Sub => 1,
                            AtomicOp::And => 2,
                            AtomicOp::Or => 3,
                            AtomicOp::Xor => 4,
                            AtomicOp::Xchg => 5,
                            _ => unreachable!(),
                        };
                        let v_expr = val.as_ref().ok_or(bad("native atomic rmw missing val"))?;
                        let (v, _) = self.lower_expr(v_expr)?;
                        Some(self.emit_prim(
                            P::NativeAtomicRmw {
                                op: rmw_code,
                                width: *width,
                                offset: off,
                            },
                            &[p, v],
                            res_ty,
                        )?)
                    }
                    AtomicOp::Cmpxchg => {
                        let exp_expr = val
                            .as_ref()
                            .ok_or(bad("native atomic cmpxchg missing expected"))?;
                        let rep_expr = replacement
                            .as_ref()
                            .ok_or(bad("native atomic cmpxchg missing replacement"))?;
                        let (exp_v, _) = self.lower_expr(exp_expr)?;
                        let (rep_v, _) = self.lower_expr(rep_expr)?;
                        Some(self.emit_prim(
                            P::NativeAtomicCmpxchg {
                                width: *width,
                                offset: off,
                            },
                            &[p, exp_v, rep_v],
                            res_ty,
                        )?)
                    }
                    _ => return Err(bad("unsupported native atomic op")),
                };
                if let (Some(idx), Some(v)) = (*dest, result_val) {
                    let target_ty = self.local_ssa_types[idx as usize];
                    let coerced = if target_ty == res_ty {
                        v
                    } else if target_ty == SsaType::I64 && res_ty == SsaType::I32 {
                        self.emit_prim(P::I64ExtendI32U, &[v], SsaType::I64)?
                    } else if target_ty == SsaType::I32 && res_ty == SsaType::I64 {
                        self.emit_prim(P::I32WrapI64, &[v], SsaType::I32)?
                    } else {
                        v
                    };
                    let slot = self
                        .env
                        .get_mut(idx as usize)
                        .ok_or(bad("atomic dest out of range"))?;
                    *slot = coerced;
                }
                Ok(false)
            }
            Op::Unreachable => {
                self.builder
                    .set_terminator(SsaTerminator::TrapUnreachable)
                    .map_err(|_| bad("failed to set Unreachable terminator"))?;
                Ok(true)
            }
            _ => Err(bad("unsupported native statement")),
        }
    }

    fn coerce_branch_cond_i32(&mut self, val: SsaValue, ty: SsaType) -> Result<SsaValue> {
        match ty {
            SsaType::I32 => Ok(val),
            SsaType::I64 => {
                let zero = self.emit_i64_const(0)?;
                self.emit_prim(P::I64Ne, &[val, zero], SsaType::I32)
            }
            SsaType::Ptr { .. } => {
                let as_i64 = self.emit_prim(P::NativePtrToInt, &[val], SsaType::I64)?;
                let zero = self.emit_i64_const(0)?;
                self.emit_prim(P::I64Ne, &[as_i64, zero], SsaType::I32)
            }
            _ => Err(bad("branch condition must be integer or pointer")),
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<(SsaValue, SsaType)> {
        match expr {
            Expr::LocalGet(idx) => {
                let &v = self
                    .env
                    .get(*idx as usize)
                    .ok_or(bad("local index out of range"))?;
                let ty = self.local_ssa_types[*idx as usize];
                Ok((v, ty))
            }
            Expr::LocalTee { idx, val } => {
                let (v, ty) = self.lower_expr(val)?;
                let slot = self
                    .env
                    .get_mut(*idx as usize)
                    .ok_or(bad("local index out of range"))?;
                *slot = v;
                Ok((v, ty))
            }
            Expr::Const { ty, val } => self.lower_const(*ty, *val),
            Expr::ExternGlobalAddr(idx) => {
                if self.module.extern_globals.get(*idx as usize).is_none() {
                    return Err(bad("unknown external global"));
                }
                let address = if self.module.extern_tls_globals.contains(idx) {
                    self.thread_local_address(*idx)?
                } else {
                    P::NativeExternGlobalAddr { global_idx: *idx }
                };
                let ptr = self.emit_prim(address, &[], native_ptr_type())?;
                Ok((ptr, native_ptr_type()))
            }
            Expr::FuncAddr(idx) => {
                if self.module.functions.get(*idx as usize).is_none() {
                    return Err(bad("unknown local function"));
                }
                let ptr = self.emit_prim(
                    P::NativeLocalFuncAddr { func_idx: *idx },
                    &[],
                    native_ptr_type(),
                )?;
                Ok((ptr, native_ptr_type()))
            }
            Expr::Load {
                ty, ptr, offset, ..
            } => {
                let (base_ptr, folded_off) = Self::decompose_ptr_offset(ptr, *offset);
                let (p, _) = self.lower_expr(base_ptr)?;
                let off =
                    i32::try_from(folded_off).map_err(|_| bad("native load offset overflow"))?;
                let (prim, res_ty) = match ty {
                    MemType::I8 => (P::NativeLoadI8S { offset: off }, SsaType::I32),
                    MemType::U8 => (P::NativeLoadI8U { offset: off }, SsaType::I32),
                    MemType::I16 => (P::NativeLoadI16S { offset: off }, SsaType::I32),
                    MemType::U16 => (P::NativeLoadI16U { offset: off }, SsaType::I32),
                    MemType::I32 => (P::NativeLoadI32 { offset: off }, SsaType::I32),
                    MemType::I64 => (P::NativeLoadI64 { offset: off }, SsaType::I64),
                    MemType::F32 => (P::NativeLoadF32 { offset: off }, SsaType::F32),
                    MemType::F64 => (P::NativeLoadF64 { offset: off }, SsaType::F64),
                    MemType::Ptr => (P::NativeLoadPtr { offset: off }, native_ptr_type()),
                    MemType::V128 => (P::NativeLoadV128 { offset: off }, SsaType::V128),
                };
                let v = self.emit_prim(prim, &[p], res_ty)?;
                Ok((v, res_ty))
            }
            Expr::SimdLoadLane {
                width_bits,
                lane,
                ptr,
                vec,
                offset,
                ..
            } => {
                let _ = super::lane_size(*width_bits, *lane)?;
                let (p, _) = self.lower_expr(ptr)?;
                let (v, _) = self.lower_expr(vec)?;
                let off = i32::try_from(*offset).map_err(|_| bad("native load offset overflow"))?;
                let res = self.emit_prim(
                    P::NativeLoadLaneV128 {
                        width_bits: *width_bits,
                        lane: *lane,
                        offset: off,
                    },
                    &[p, v],
                    SsaType::V128,
                )?;
                Ok((res, SsaType::V128))
            }
            Expr::Binary { op, lhs, rhs, ty } => self.lower_binary(*op, lhs, rhs, *ty),
            Expr::Unary { op, val, ty } => self.lower_unary(*op, val, *ty),
            Expr::Convert { from, to, val } => self.lower_convert(*from, *to, val),
            Expr::Bitcast { from, to, val } => {
                let (v, _) = self.lower_expr(val)?;
                let (op, res_ty) = match (*from, *to) {
                    (Type::F64, Type::I64 | Type::U64) => (P::I64ReinterpretF64, SsaType::I64),
                    (Type::I64 | Type::U64, Type::F64) => (P::F64ReinterpretI64, SsaType::F64),
                    (Type::F32, Type::I32 | Type::U32) => (P::I32ReinterpretF32, SsaType::I32),
                    (Type::I32 | Type::U32, Type::F32) => (P::F32ReinterpretI32, SsaType::F32),
                    _ => return Err(bad("unsupported bitcast types")),
                };
                let res = self.emit_prim(op, &[v], res_ty)?;
                Ok((res, res_ty))
            }
            Expr::Select {
                cond,
                then_val,
                else_val,
            } => {
                // Evaluate in deterministic order: then_val, else_val, cond (Wasm Select order is val1, val2, cond).
                let (t_val, t_ty) = self.lower_expr(then_val)?;
                let (e_val, _) = self.lower_expr(else_val)?;
                let (c_val, c_ty) = self.lower_expr(cond)?;
                let c_i32 = self.coerce_branch_cond_i32(c_val, c_ty)?;
                let res = self.emit_prim(P::Select, &[t_val, e_val, c_i32], t_ty)?;
                Ok((res, t_ty))
            }
            Expr::SimdSplat { shape, val } => {
                let (v, _) = self.lower_expr(val)?;
                let prim = match shape {
                    SimdLaneShape::I8x16 => P::I8x16Splat,
                    SimdLaneShape::I16x8 => P::I16x8Splat,
                    SimdLaneShape::I32x4 => P::I32x4Splat,
                    SimdLaneShape::I64x2 => P::I64x2Splat,
                    SimdLaneShape::F32x4 => P::F32x4Splat,
                    SimdLaneShape::F64x2 => P::F64x2Splat,
                };
                let res = self.emit_prim(prim, &[v], SsaType::V128)?;
                Ok((res, SsaType::V128))
            }
            Expr::SimdExtractLane {
                shape,
                signed,
                lane,
                vec,
            } => {
                let (v, _) = self.lower_expr(vec)?;
                let (prim, ty) = match (shape, *signed) {
                    (SimdLaneShape::I8x16, true) => {
                        (P::I8x16ExtractLaneS { lane: *lane }, SsaType::I32)
                    }
                    (SimdLaneShape::I8x16, false) => {
                        (P::I8x16ExtractLaneU { lane: *lane }, SsaType::I32)
                    }
                    (SimdLaneShape::I16x8, true) => {
                        (P::I16x8ExtractLaneS { lane: *lane }, SsaType::I32)
                    }
                    (SimdLaneShape::I16x8, false) => {
                        (P::I16x8ExtractLaneU { lane: *lane }, SsaType::I32)
                    }
                    (SimdLaneShape::I32x4, _) => {
                        (P::I32x4ExtractLane { lane: *lane }, SsaType::I32)
                    }
                    (SimdLaneShape::I64x2, _) => {
                        (P::I64x2ExtractLane { lane: *lane }, SsaType::I64)
                    }
                    (SimdLaneShape::F32x4, _) => {
                        (P::F32x4ExtractLane { lane: *lane }, SsaType::F32)
                    }
                    (SimdLaneShape::F64x2, _) => {
                        (P::F64x2ExtractLane { lane: *lane }, SsaType::F64)
                    }
                };
                let res = self.emit_prim(prim, &[v], ty)?;
                Ok((res, ty))
            }
            Expr::SimdReplaceLane {
                shape,
                lane,
                vec,
                val,
            } => {
                let (v, _) = self.lower_expr(vec)?;
                let (x, _) = self.lower_expr(val)?;
                let opcode = match shape {
                    SimdLaneShape::I8x16 => OpcodeFD::I8X16_REPLACE_LANE as u32,
                    SimdLaneShape::I16x8 => OpcodeFD::I16X8_REPLACE_LANE as u32,
                    SimdLaneShape::I32x4 => OpcodeFD::I32X4_REPLACE_LANE as u32,
                    SimdLaneShape::I64x2 => OpcodeFD::I64X2_REPLACE_LANE as u32,
                    SimdLaneShape::F32x4 => OpcodeFD::F32X4_REPLACE_LANE as u32,
                    SimdLaneShape::F64x2 => OpcodeFD::F64X2_REPLACE_LANE as u32,
                };
                let res = self.emit_prim(
                    P::SimdReplaceLane {
                        opcode,
                        lane: *lane,
                    },
                    &[v, x],
                    SsaType::V128,
                )?;
                Ok((res, SsaType::V128))
            }
            Expr::SimdShuffle { lanes, lhs, rhs } => {
                let (l, _) = self.lower_expr(lhs)?;
                let (r, _) = self.lower_expr(rhs)?;
                let res =
                    self.emit_prim(P::I8x16Shuffle { lanes: *lanes }, &[l, r], SsaType::V128)?;
                Ok((res, SsaType::V128))
            }
            Expr::SimdUnary { op, val } => self.lower_simd_unary(*op, val),
            Expr::SimdBinary { op, lhs, rhs } => self.lower_simd_binary(*op, lhs, rhs),
            Expr::SimdTernary { op, a, b, c } => self.lower_simd_ternary(*op, a, b, c),
            Expr::SimdShift { op, vec, shift } => self.lower_simd_shift(*op, vec, shift),
            Expr::Call { func_idx, args } => {
                let (val, ty) = self
                    .lower_internal_call(*func_idx, args, true)?
                    .ok_or(bad("expression call has no result"))?;
                Ok((val, ty))
            }
            Expr::CallC {
                func_idx,
                sig_override,
                args,
            } => {
                let f = self
                    .module
                    .extern_funcs
                    .get(*func_idx as usize)
                    .ok_or(bad("unknown external function"))?;
                let sig_idx = sig_override.unwrap_or(f.sig);
                let sig = self
                    .module
                    .call_c_sigs
                    .get(sig_idx as usize)
                    .ok_or(bad("unknown C signature"))?;
                let ty = abi_type_to_ssa(sig.ret).ok_or(bad("void CallC used as expression"))?;
                let val = self
                    .lower_call_c(
                        CallCKind::Direct {
                            func_idx: *func_idx,
                            sig_override: *sig_override,
                        },
                        args,
                        None,
                        true,
                        false,
                    )?
                    .ok_or(bad("CallC expression produced no value"))?;
                Ok((val, ty))
            }
            Expr::CallCIndirect {
                sig_idx,
                callee,
                args,
            } => {
                let sig = self
                    .module
                    .call_c_sigs
                    .get(*sig_idx as usize)
                    .ok_or(bad("unknown C signature"))?;
                let ty =
                    abi_type_to_ssa(sig.ret).ok_or(bad("void CallCIndirect used as expression"))?;
                let val = self
                    .lower_call_c(
                        CallCKind::Indirect {
                            sig_idx: *sig_idx,
                            callee,
                        },
                        args,
                        None,
                        true,
                        false,
                    )?
                    .ok_or(bad("CallCIndirect expression produced no value"))?;
                Ok((val, ty))
            }
            _ => Err(bad("unsupported native operand")),
        }
    }

    fn thread_local_address(&self, global_idx: u32) -> Result<P> {
        match (self.target.os, self.target.arch) {
            (TargetOs::Linux, _) => Ok(P::NativeExternGlobalAddr { global_idx }),
            (TargetOs::Darwin | TargetOs::Ios, TargetArch::AArch64) => {
                Ok(P::NativeThreadLocalLookup { global_idx })
            }
            _ => Err(bad(
                "thread-local variables are not supported on this target",
            )),
        }
    }

    fn lower_const(&mut self, ty: Type, val: ConstVal) -> Result<(SsaValue, SsaType)> {
        match (ty, val) {
            (
                Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32,
                ConstVal::I32(x),
            ) => {
                let v = self.emit_i32_const(x)?;
                Ok((v, SsaType::I32))
            }
            (Type::I64 | Type::U64, ConstVal::I64(x)) => {
                let v = self.emit_i64_const(x)?;
                Ok((v, SsaType::I64))
            }
            (Type::Ptr, ConstVal::I64(x)) => {
                let raw = self.emit_i64_const(x)?;
                let ptr = self.emit_prim(P::NativeIntToPtr, &[raw], native_ptr_type())?;
                Ok((ptr, native_ptr_type()))
            }
            (Type::Ptr, ConstVal::I32(x)) => {
                let raw = self.emit_i64_const(x as u32 as i64)?;
                let ptr = self.emit_prim(P::NativeIntToPtr, &[raw], native_ptr_type())?;
                Ok((ptr, native_ptr_type()))
            }
            (Type::F32, ConstVal::F32(bits)) => {
                let v = self.emit_prim(P::F32Const { value: bits }, &[], SsaType::F32)?;
                Ok((v, SsaType::F32))
            }
            (Type::F64, ConstVal::F64(bits)) => {
                let v = self.emit_prim(P::F64Const { value: bits }, &[], SsaType::F64)?;
                Ok((v, SsaType::F64))
            }
            (Type::V128, ConstVal::V128(bytes)) => {
                let v = self.emit_prim(P::V128Const { value: bytes }, &[], SsaType::V128)?;
                Ok((v, SsaType::V128))
            }
            _ => Err(bad("mismatched constant type")),
        }
    }

    fn lower_binary(
        &mut self,
        op: BinaryOp,
        lhs: &Expr,
        rhs: &Expr,
        ty: Type,
    ) -> Result<(SsaValue, SsaType)> {
        let (mut l, l_ty) = self.lower_expr(lhs)?;
        let (mut r, r_ty) = self.lower_expr(rhs)?;

        if matches!(ty, Type::F32 | Type::F64) {
            let wide = ty == Type::F64;
            let (prim, res_ty) = match op {
                BinaryOp::Add => (
                    if wide { P::F64Add } else { P::F32Add },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Sub => (
                    if wide { P::F64Sub } else { P::F32Sub },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Mul => (
                    if wide { P::F64Mul } else { P::F32Mul },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Div => (
                    if wide { P::F64Div } else { P::F32Div },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Min => (
                    if wide { P::F64Min } else { P::F32Min },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Max => (
                    if wide { P::F64Max } else { P::F32Max },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Copysign => (
                    if wide { P::F64Copysign } else { P::F32Copysign },
                    njvm_type_to_ssa(ty),
                ),
                BinaryOp::Eq => (if wide { P::F64Eq } else { P::F32Eq }, SsaType::I32),
                BinaryOp::Ne => (if wide { P::F64Ne } else { P::F32Ne }, SsaType::I32),
                BinaryOp::Lt => (if wide { P::F64Lt } else { P::F32Lt }, SsaType::I32),
                BinaryOp::Le => (if wide { P::F64Le } else { P::F32Le }, SsaType::I32),
                BinaryOp::Gt => (if wide { P::F64Gt } else { P::F32Gt }, SsaType::I32),
                BinaryOp::Ge => (if wide { P::F64Ge } else { P::F32Ge }, SsaType::I32),
                _ => return Err(bad("unsupported float binary op")),
            };
            let v = self.emit_prim(prim, &[l, r], res_ty)?;
            return Ok((v, res_ty));
        }

        // Pointer arithmetic & comparisons: convert Ptr <-> I64 cleanly so shared SSA
        // keeps pointer address spaces distinct from plain integers.
        if is_ptr(ty) {
            let l_i64 = if matches!(l_ty, SsaType::Ptr { .. }) {
                self.emit_prim(P::NativePtrToInt, &[l], SsaType::I64)?
            } else {
                l
            };
            let r_i64 = if matches!(r_ty, SsaType::Ptr { .. }) {
                self.emit_prim(P::NativePtrToInt, &[r], SsaType::I64)?
            } else {
                r
            };
            let is_cmp = matches!(
                op,
                BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
            );
            if is_cmp {
                let prim = match op {
                    BinaryOp::Eq => P::I64Eq,
                    BinaryOp::Ne => P::I64Ne,
                    BinaryOp::Lt => P::I64LtU,
                    BinaryOp::Le => P::I64LeU,
                    BinaryOp::Gt => P::I64GtU,
                    BinaryOp::Ge => P::I64GeU,
                    _ => unreachable!(),
                };
                let v = self.emit_prim(prim, &[l_i64, r_i64], SsaType::I32)?;
                return Ok((v, SsaType::I32));
            }
            if op == BinaryOp::Add && matches!(l_ty, SsaType::Ptr { .. }) {
                let v = self.emit_prim(P::NativePtrAdd, &[l, r_i64], native_ptr_type())?;
                return Ok((v, native_ptr_type()));
            }
            if op == BinaryOp::Sub && matches!(l_ty, SsaType::Ptr { .. }) {
                let v = self.emit_prim(P::NativePtrSub, &[l, r_i64], native_ptr_type())?;
                return Ok((v, native_ptr_type()));
            }
            let prim = match op {
                BinaryOp::Add => P::I64Add,
                BinaryOp::Sub => P::I64Sub,
                BinaryOp::And => P::I64And,
                BinaryOp::Or => P::I64Or,
                BinaryOp::Xor => P::I64Xor,
                _ => return Err(bad("unsupported pointer binary op")),
            };
            let raw = self.emit_prim(prim, &[l_i64, r_i64], SsaType::I64)?;
            let ptr = self.emit_prim(P::NativeIntToPtr, &[raw], native_ptr_type())?;
            return Ok((ptr, native_ptr_type()));
        }

        let wide = is_int64(ty);
        let signed = is_signed_int(ty);
        let is_cmp = matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        );

        if is_narrow_int(ty)
            && matches!(
                op,
                BinaryOp::Div
                    | BinaryOp::Rem
                    | BinaryOp::Shr
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge
                    | BinaryOp::Eq
                    | BinaryOp::Ne
            )
        {
            l = self.normalize_narrow(l, ty)?;
            r = self.normalize_narrow(r, ty)?;
        }

        let prim = match (op, wide, signed) {
            (BinaryOp::Add, false, _) => P::I32Add,
            (BinaryOp::Sub, false, _) => P::I32Sub,
            (BinaryOp::Mul, false, _) => P::I32Mul,
            (BinaryOp::Div, false, true) => P::I32DivS,
            (BinaryOp::Div, false, false) => P::I32DivU,
            (BinaryOp::Rem, false, true) => P::I32RemS,
            (BinaryOp::Rem, false, false) => P::I32RemU,
            (BinaryOp::And, false, _) => P::I32And,
            (BinaryOp::Or, false, _) => P::I32Or,
            (BinaryOp::Xor, false, _) => P::I32Xor,
            (BinaryOp::Shl, false, _) => P::I32Shl,
            (BinaryOp::Shr, false, true) => P::I32ShrS,
            (BinaryOp::Shr, false, false) => P::I32ShrU,
            (BinaryOp::Rotl, false, _) => P::I32Rotl,
            (BinaryOp::Rotr, false, _) => P::I32Rotr,
            (BinaryOp::Eq, false, _) => P::I32Eq,
            (BinaryOp::Ne, false, _) => P::I32Ne,
            (BinaryOp::Lt, false, true) => P::I32LtS,
            (BinaryOp::Lt, false, false) => P::I32LtU,
            (BinaryOp::Le, false, true) => P::I32LeS,
            (BinaryOp::Le, false, false) => P::I32LeU,
            (BinaryOp::Gt, false, true) => P::I32GtS,
            (BinaryOp::Gt, false, false) => P::I32GtU,
            (BinaryOp::Ge, false, true) => P::I32GeS,
            (BinaryOp::Ge, false, false) => P::I32GeU,
            (BinaryOp::Add, true, _) => P::I64Add,
            (BinaryOp::Sub, true, _) => P::I64Sub,
            (BinaryOp::Mul, true, _) => P::I64Mul,
            (BinaryOp::Div, true, true) => P::I64DivS,
            (BinaryOp::Div, true, false) => P::I64DivU,
            (BinaryOp::Rem, true, true) => P::I64RemS,
            (BinaryOp::Rem, true, false) => P::I64RemU,
            (BinaryOp::And, true, _) => P::I64And,
            (BinaryOp::Or, true, _) => P::I64Or,
            (BinaryOp::Xor, true, _) => P::I64Xor,
            (BinaryOp::Shl, true, _) => P::I64Shl,
            (BinaryOp::Shr, true, true) => P::I64ShrS,
            (BinaryOp::Shr, true, false) => P::I64ShrU,
            (BinaryOp::Rotl, true, _) => P::I64Rotl,
            (BinaryOp::Rotr, true, _) => P::I64Rotr,
            (BinaryOp::Eq, true, _) => P::I64Eq,
            (BinaryOp::Ne, true, _) => P::I64Ne,
            (BinaryOp::Lt, true, true) => P::I64LtS,
            (BinaryOp::Lt, true, false) => P::I64LtU,
            (BinaryOp::Le, true, true) => P::I64LeS,
            (BinaryOp::Le, true, false) => P::I64LeU,
            (BinaryOp::Gt, true, true) => P::I64GtS,
            (BinaryOp::Gt, true, false) => P::I64GtU,
            (BinaryOp::Ge, true, true) => P::I64GeS,
            (BinaryOp::Ge, true, false) => P::I64GeU,
            _ => return Err(bad("unsupported integer binary op")),
        };

        let res_ty = if is_cmp {
            SsaType::I32
        } else if wide {
            SsaType::I64
        } else {
            SsaType::I32
        };
        let mut res = self.emit_prim(prim, &[l, r], res_ty)?;
        if !is_cmp && is_narrow_int(ty) {
            res = self.mask_narrow(res, ty)?;
        }
        Ok((res, res_ty))
    }

    fn lower_unary(&mut self, op: UnaryOp, val: &Expr, ty: Type) -> Result<(SsaValue, SsaType)> {
        let (v, _) = self.lower_expr(val)?;
        if matches!(ty, Type::F32 | Type::F64) {
            let wide = ty == Type::F64;
            let res_ty = njvm_type_to_ssa(ty);
            let prim = match op {
                UnaryOp::Neg => {
                    if wide {
                        P::F64Neg
                    } else {
                        P::F32Neg
                    }
                }
                UnaryOp::Abs => {
                    if wide {
                        P::F64Abs
                    } else {
                        P::F32Abs
                    }
                }
                UnaryOp::Sqrt => {
                    if wide {
                        P::F64Sqrt
                    } else {
                        P::F32Sqrt
                    }
                }
                UnaryOp::Ceil => {
                    if wide {
                        P::F64Ceil
                    } else {
                        P::F32Ceil
                    }
                }
                UnaryOp::Floor => {
                    if wide {
                        P::F64Floor
                    } else {
                        P::F32Floor
                    }
                }
                UnaryOp::Trunc => {
                    if wide {
                        P::F64Trunc
                    } else {
                        P::F32Trunc
                    }
                }
                UnaryOp::Nearest => {
                    if wide {
                        P::F64Nearest
                    } else {
                        P::F32Nearest
                    }
                }
                _ => return Err(bad("unsupported float unary op")),
            };
            let res = self.emit_prim(prim, &[v], res_ty)?;
            return Ok((res, res_ty));
        }

        let wide = is_int64(ty);
        let res_ty = if wide { SsaType::I64 } else { SsaType::I32 };
        let mut res = match op {
            UnaryOp::Neg => {
                if wide {
                    let z = self.emit_i64_const(0)?;
                    self.emit_prim(P::I64Sub, &[z, v], SsaType::I64)?
                } else {
                    let z = self.emit_i32_const(0)?;
                    self.emit_prim(P::I32Sub, &[z, v], SsaType::I32)?
                }
            }
            UnaryOp::Not => {
                if wide {
                    let ones = self.emit_i64_const(-1)?;
                    self.emit_prim(P::I64Xor, &[v, ones], SsaType::I64)?
                } else {
                    let ones = self.emit_i32_const(-1)?;
                    self.emit_prim(P::I32Xor, &[v, ones], SsaType::I32)?
                }
            }
            UnaryOp::Clz => {
                self.emit_prim(if wide { P::I64Clz } else { P::I32Clz }, &[v], res_ty)?
            }
            UnaryOp::Ctz => {
                self.emit_prim(if wide { P::I64Ctz } else { P::I32Ctz }, &[v], res_ty)?
            }
            UnaryOp::Popcnt => {
                self.emit_prim(if wide { P::I64Popcnt } else { P::I32Popcnt }, &[v], res_ty)?
            }
            _ => return Err(bad("unsupported integer unary op")),
        };
        if is_narrow_int(ty) {
            res = self.mask_narrow(res, ty)?;
        }
        Ok((res, res_ty))
    }

    fn lower_convert(&mut self, from: Type, to: Type, val: &Expr) -> Result<(SsaValue, SsaType)> {
        let (v, _) = self.lower_expr(val)?;
        let to_ssa = njvm_type_to_ssa(to);
        if from == to {
            return Ok((v, to_ssa));
        }

        if from == Type::Ptr {
            let as_i64 = self.emit_prim(P::NativePtrToInt, &[v], SsaType::I64)?;
            return self.convert_non_ptr(Type::U64, to, as_i64);
        }
        if to == Type::Ptr {
            let (as_i64, _) = self.convert_non_ptr(from, Type::U64, v)?;
            let ptr = self.emit_prim(P::NativeIntToPtr, &[as_i64], native_ptr_type())?;
            return Ok((ptr, native_ptr_type()));
        }

        // Unsigned narrow loads (`MemType::U8` / `MemType::U16`) are already zero-extended
        // in `i32` by `NativeLoadI8U` / `NativeLoadI16U`, so widening to `u32`/`i32` needs no
        // redundant `& 0xff` / `& 0xffff` mask.
        let already_zero_ext = matches!(
            (from, val),
            (
                Type::U8,
                Expr::Load {
                    ty: MemType::U8,
                    ..
                }
            ) | (
                Type::U16,
                Expr::Load {
                    ty: MemType::U16,
                    ..
                }
            )
        );
        if already_zero_ext && matches!(to, Type::U32 | Type::I32) {
            return Ok((v, to_ssa));
        }
        if already_zero_ext && matches!(to, Type::U64 | Type::I64) {
            let ext = self.emit_prim(P::I64ExtendI32U, &[v], SsaType::I64)?;
            return Ok((ext, to_ssa));
        }

        self.convert_non_ptr(from, to, v)
    }

    fn convert_non_ptr(
        &mut self,
        from: Type,
        to: Type,
        v: SsaValue,
    ) -> Result<(SsaValue, SsaType)> {
        let to_ssa = njvm_type_to_ssa(to);
        let from_float = matches!(from, Type::F32 | Type::F64);
        let to_float = matches!(to, Type::F32 | Type::F64);

        if from_float && to_float {
            let res = match (from, to) {
                (Type::F32, Type::F64) => self.emit_prim(P::F64PromoteF32, &[v], SsaType::F64)?,
                (Type::F64, Type::F32) => self.emit_prim(P::F32DemoteF64, &[v], SsaType::F32)?,
                _ => v,
            };
            return Ok((res, to_ssa));
        }

        if !from_float && to_float {
            let v_norm = if is_narrow_int(from) {
                self.normalize_narrow(v, from)?
            } else {
                v
            };
            let prim = match (from, to) {
                (Type::I8 | Type::I16 | Type::I32, Type::F32) => P::F32ConvertI32S,
                (Type::U8 | Type::U16 | Type::U32, Type::F32) => P::F32ConvertI32U,
                (Type::I64, Type::F32) => P::F32ConvertI64S,
                (Type::U64, Type::F32) => P::F32ConvertI64U,
                (Type::I8 | Type::I16 | Type::I32, Type::F64) => P::F64ConvertI32S,
                (Type::U8 | Type::U16 | Type::U32, Type::F64) => P::F64ConvertI32U,
                (Type::I64, Type::F64) => P::F64ConvertI64S,
                (Type::U64, Type::F64) => P::F64ConvertI64U,
                _ => return Err(bad("unsupported int-to-float conversion")),
            };
            let res = self.emit_prim(prim, &[v_norm], to_ssa)?;
            return Ok((res, to_ssa));
        }

        if from_float && !to_float {
            let prim = match (from, to) {
                (Type::F32, Type::I8 | Type::I16 | Type::I32) => P::I32TruncF32S,
                (Type::F32, Type::U8 | Type::U16 | Type::U32) => P::I32TruncF32U,
                (Type::F32, Type::I64) => P::I64TruncF32S,
                (Type::F32, Type::U64) => P::I64TruncF32U,
                (Type::F64, Type::I8 | Type::I16 | Type::I32) => P::I32TruncF64S,
                (Type::F64, Type::U8 | Type::U16 | Type::U32) => P::I32TruncF64U,
                (Type::F64, Type::I64) => P::I64TruncF64S,
                (Type::F64, Type::U64) => P::I64TruncF64U,
                _ => return Err(bad("unsupported float-to-int conversion")),
            };
            let mut res = self.emit_prim(prim, &[v], to_ssa)?;
            if is_narrow_int(to) {
                res = self.mask_narrow(res, to)?;
            }
            return Ok((res, to_ssa));
        }

        let from_wide = is_int64(from);
        let to_wide = is_int64(to);
        let res = match (from_wide, to_wide) {
            (false, true) => {
                let norm = self.normalize_narrow(v, from)?;
                let prim = if is_signed_int(from) {
                    P::I64ExtendI32S
                } else {
                    P::I64ExtendI32U
                };
                self.emit_prim(prim, &[norm], SsaType::I64)?
            }
            (true, false) => {
                let wrapped = self.emit_prim(P::I32WrapI64, &[v], SsaType::I32)?;
                self.mask_narrow(wrapped, to)?
            }
            (false, false) => {
                let norm = self.normalize_narrow(v, from)?;
                self.mask_narrow(norm, to)?
            }
            (true, true) => v,
        };
        Ok((res, to_ssa))
    }

    fn lower_simd_unary(&mut self, op: SimdUnaryOp, val: &Expr) -> Result<(SsaValue, SsaType)> {
        let (v, _) = self.lower_expr(val)?;
        let (prim, ty) = match op {
            SimdUnaryOp::V128Not => (P::V128Not, SsaType::V128),
            SimdUnaryOp::V128AnyTrue => (P::V128AnyTrue, SsaType::I32),
            SimdUnaryOp::AllTrue(SimdLaneShape::I8x16) => (P::I8x16AllTrue, SsaType::I32),
            SimdUnaryOp::AllTrue(SimdLaneShape::I16x8) => (P::I16x8AllTrue, SsaType::I32),
            SimdUnaryOp::AllTrue(SimdLaneShape::I32x4) => (P::I32x4AllTrue, SsaType::I32),
            SimdUnaryOp::AllTrue(SimdLaneShape::I64x2) => (P::I64x2AllTrue, SsaType::I32),
            SimdUnaryOp::Bitmask(SimdLaneShape::I8x16) => (P::I8x16Bitmask, SsaType::I32),
            SimdUnaryOp::Bitmask(SimdLaneShape::I16x8) => (P::I16x8Bitmask, SsaType::I32),
            SimdUnaryOp::Bitmask(SimdLaneShape::I32x4) => (P::I32x4Bitmask, SsaType::I32),
            SimdUnaryOp::Bitmask(SimdLaneShape::I64x2) => (P::I64x2Bitmask, SsaType::I32),
            other => {
                let opcode = match other {
                    SimdUnaryOp::Abs(SimdLaneShape::I8x16) => OpcodeFD::I8X16_ABS as u32,
                    SimdUnaryOp::Abs(SimdLaneShape::I16x8) => OpcodeFD::I16X8_ABS as u32,
                    SimdUnaryOp::Abs(SimdLaneShape::I32x4) => OpcodeFD::I32X4_ABS as u32,
                    SimdUnaryOp::Abs(SimdLaneShape::I64x2) => OpcodeFD::I64X2_ABS as u32,
                    SimdUnaryOp::Abs(SimdLaneShape::F32x4) => OpcodeFD::F32X4_ABS as u32,
                    SimdUnaryOp::Abs(SimdLaneShape::F64x2) => OpcodeFD::F64X2_ABS as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::I8x16) => OpcodeFD::I8X16_NEG as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::I16x8) => OpcodeFD::I16X8_NEG as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::I32x4) => OpcodeFD::I32X4_NEG as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::I64x2) => OpcodeFD::I64X2_NEG as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::F32x4) => OpcodeFD::F32X4_NEG as u32,
                    SimdUnaryOp::Neg(SimdLaneShape::F64x2) => OpcodeFD::F64X2_NEG as u32,
                    SimdUnaryOp::Sqrt(SimdLaneShape::F32x4) => OpcodeFD::F32X4_SQRT as u32,
                    SimdUnaryOp::Sqrt(SimdLaneShape::F64x2) => OpcodeFD::F64X2_SQRT as u32,
                    SimdUnaryOp::Ceil(SimdLaneShape::F32x4) => OpcodeFD::F32X4_CEIL as u32,
                    SimdUnaryOp::Ceil(SimdLaneShape::F64x2) => OpcodeFD::F64X2_CEIL as u32,
                    SimdUnaryOp::Floor(SimdLaneShape::F32x4) => OpcodeFD::F32X4_FLOOR as u32,
                    SimdUnaryOp::Floor(SimdLaneShape::F64x2) => OpcodeFD::F64X2_FLOOR as u32,
                    SimdUnaryOp::Trunc(SimdLaneShape::F32x4) => OpcodeFD::F32X4_TRUNC as u32,
                    SimdUnaryOp::Trunc(SimdLaneShape::F64x2) => OpcodeFD::F64X2_TRUNC as u32,
                    SimdUnaryOp::Nearest(SimdLaneShape::F32x4) => OpcodeFD::F32X4_NEAREST as u32,
                    SimdUnaryOp::Nearest(SimdLaneShape::F64x2) => OpcodeFD::F64X2_NEAREST as u32,
                    SimdUnaryOp::PopcntI8x16 => OpcodeFD::I8X16_POPCNT as u32,
                    _ => return Err(bad("unsupported SIMD unary op")),
                };
                (P::SimdUnaryV128 { opcode }, SsaType::V128)
            }
        };
        let res = self.emit_prim(prim, &[v], ty)?;
        Ok((res, ty))
    }

    fn lower_simd_binary(
        &mut self,
        op: SimdBinaryOp,
        lhs: &Expr,
        rhs: &Expr,
    ) -> Result<(SsaValue, SsaType)> {
        let (l, _) = self.lower_expr(lhs)?;
        let (r, _) = self.lower_expr(rhs)?;
        let prim = match op {
            SimdBinaryOp::V128And => P::V128And,
            SimdBinaryOp::V128AndNot => P::V128AndNot,
            SimdBinaryOp::V128Or => P::V128Or,
            SimdBinaryOp::V128Xor => P::V128Xor,
            SimdBinaryOp::Add(SimdLaneShape::I32x4) => P::I32x4Add,
            SimdBinaryOp::Add(SimdLaneShape::I64x2) => P::I64x2Add,
            other => {
                let opcode = match other {
                    SimdBinaryOp::Add(SimdLaneShape::I8x16) => OpcodeFD::I8X16_ADD as u32,
                    SimdBinaryOp::Add(SimdLaneShape::I16x8) => OpcodeFD::I16X8_ADD as u32,
                    SimdBinaryOp::Add(SimdLaneShape::F32x4) => OpcodeFD::F32X4_ADD as u32,
                    SimdBinaryOp::Add(SimdLaneShape::F64x2) => OpcodeFD::F64X2_ADD as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SUB as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SUB as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::I32x4) => OpcodeFD::I32X4_SUB as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::I64x2) => OpcodeFD::I64X2_SUB as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::F32x4) => OpcodeFD::F32X4_SUB as u32,
                    SimdBinaryOp::Sub(SimdLaneShape::F64x2) => OpcodeFD::F64X2_SUB as u32,
                    SimdBinaryOp::Mul(SimdLaneShape::I16x8) => OpcodeFD::I16X8_MUL as u32,
                    SimdBinaryOp::Mul(SimdLaneShape::I32x4) => OpcodeFD::I32X4_MUL as u32,
                    SimdBinaryOp::Mul(SimdLaneShape::I64x2) => OpcodeFD::I64X2_MUL as u32,
                    SimdBinaryOp::Mul(SimdLaneShape::F32x4) => OpcodeFD::F32X4_MUL as u32,
                    SimdBinaryOp::Mul(SimdLaneShape::F64x2) => OpcodeFD::F64X2_MUL as u32,
                    SimdBinaryOp::Div(SimdLaneShape::F32x4) => OpcodeFD::F32X4_DIV as u32,
                    SimdBinaryOp::Div(SimdLaneShape::F64x2) => OpcodeFD::F64X2_DIV as u32,
                    SimdBinaryOp::AddSatS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_ADD_SAT_S as u32,
                    SimdBinaryOp::AddSatU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_ADD_SAT_U as u32,
                    SimdBinaryOp::SubSatS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SUB_SAT_S as u32,
                    SimdBinaryOp::SubSatU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SUB_SAT_U as u32,
                    SimdBinaryOp::AddSatS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_ADD_SAT_S as u32,
                    SimdBinaryOp::AddSatU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_ADD_SAT_U as u32,
                    SimdBinaryOp::SubSatS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SUB_SAT_S as u32,
                    SimdBinaryOp::SubSatU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SUB_SAT_U as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::I8x16) => OpcodeFD::I8X16_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::I8x16) => OpcodeFD::I8X16_NE as u32,
                    SimdBinaryOp::LtS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_LT_S as u32,
                    SimdBinaryOp::LtU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_LT_U as u32,
                    SimdBinaryOp::GtS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_GT_S as u32,
                    SimdBinaryOp::GtU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_GT_U as u32,
                    SimdBinaryOp::LeS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_LE_S as u32,
                    SimdBinaryOp::LeU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_LE_U as u32,
                    SimdBinaryOp::GeS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_GE_S as u32,
                    SimdBinaryOp::GeU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_GE_U as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::I16x8) => OpcodeFD::I16X8_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::I16x8) => OpcodeFD::I16X8_NE as u32,
                    SimdBinaryOp::LtS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_LT_S as u32,
                    SimdBinaryOp::LtU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_LT_U as u32,
                    SimdBinaryOp::GtS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_GT_S as u32,
                    SimdBinaryOp::GtU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_GT_U as u32,
                    SimdBinaryOp::LeS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_LE_S as u32,
                    SimdBinaryOp::LeU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_LE_U as u32,
                    SimdBinaryOp::GeS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_GE_S as u32,
                    SimdBinaryOp::GeU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_GE_U as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::I32x4) => OpcodeFD::I32X4_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::I32x4) => OpcodeFD::I32X4_NE as u32,
                    SimdBinaryOp::LtS(SimdLaneShape::I32x4) => OpcodeFD::I32X4_LT_S as u32,
                    SimdBinaryOp::LtU(SimdLaneShape::I32x4) => OpcodeFD::I32X4_LT_U as u32,
                    SimdBinaryOp::GtS(SimdLaneShape::I32x4) => OpcodeFD::I32X4_GT_S as u32,
                    SimdBinaryOp::GtU(SimdLaneShape::I32x4) => OpcodeFD::I32X4_GT_U as u32,
                    SimdBinaryOp::LeS(SimdLaneShape::I32x4) => OpcodeFD::I32X4_LE_S as u32,
                    SimdBinaryOp::LeU(SimdLaneShape::I32x4) => OpcodeFD::I32X4_LE_U as u32,
                    SimdBinaryOp::GeS(SimdLaneShape::I32x4) => OpcodeFD::I32X4_GE_S as u32,
                    SimdBinaryOp::GeU(SimdLaneShape::I32x4) => OpcodeFD::I32X4_GE_U as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::I64x2) => OpcodeFD::I64X2_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::I64x2) => OpcodeFD::I64X2_NE as u32,
                    SimdBinaryOp::LtS(SimdLaneShape::I64x2) => OpcodeFD::I64X2_LT_S as u32,
                    SimdBinaryOp::GtS(SimdLaneShape::I64x2) => OpcodeFD::I64X2_GT_S as u32,
                    SimdBinaryOp::LeS(SimdLaneShape::I64x2) => OpcodeFD::I64X2_LE_S as u32,
                    SimdBinaryOp::GeS(SimdLaneShape::I64x2) => OpcodeFD::I64X2_GE_S as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::F32x4) => OpcodeFD::F32X4_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::F32x4) => OpcodeFD::F32X4_NE as u32,
                    SimdBinaryOp::LtF(SimdLaneShape::F32x4) => OpcodeFD::F32X4_LT as u32,
                    SimdBinaryOp::GtF(SimdLaneShape::F32x4) => OpcodeFD::F32X4_GT as u32,
                    SimdBinaryOp::LeF(SimdLaneShape::F32x4) => OpcodeFD::F32X4_LE as u32,
                    SimdBinaryOp::GeF(SimdLaneShape::F32x4) => OpcodeFD::F32X4_GE as u32,
                    SimdBinaryOp::Eq(SimdLaneShape::F64x2) => OpcodeFD::F64X2_EQ as u32,
                    SimdBinaryOp::Ne(SimdLaneShape::F64x2) => OpcodeFD::F64X2_NE as u32,
                    SimdBinaryOp::LtF(SimdLaneShape::F64x2) => OpcodeFD::F64X2_LT as u32,
                    SimdBinaryOp::GtF(SimdLaneShape::F64x2) => OpcodeFD::F64X2_GT as u32,
                    SimdBinaryOp::LeF(SimdLaneShape::F64x2) => OpcodeFD::F64X2_LE as u32,
                    SimdBinaryOp::GeF(SimdLaneShape::F64x2) => OpcodeFD::F64X2_GE as u32,
                    _ => return Err(bad("unsupported SIMD binary op")),
                };
                P::SimdBinaryV128 { opcode }
            }
        };
        let res = self.emit_prim(prim, &[l, r], SsaType::V128)?;
        Ok((res, SsaType::V128))
    }

    fn lower_simd_ternary(
        &mut self,
        op: SimdTernaryOp,
        a: &Expr,
        b: &Expr,
        c: &Expr,
    ) -> Result<(SsaValue, SsaType)> {
        let (va, _) = self.lower_expr(a)?;
        let (vb, _) = self.lower_expr(b)?;
        let (vc, _) = self.lower_expr(c)?;
        let prim = match op {
            SimdTernaryOp::V128Bitselect => P::V128Bitselect,
        };
        let res = self.emit_prim(prim, &[va, vb, vc], SsaType::V128)?;
        Ok((res, SsaType::V128))
    }

    fn lower_simd_shift(
        &mut self,
        op: SimdShiftOp,
        vec: &Expr,
        shift: &Expr,
    ) -> Result<(SsaValue, SsaType)> {
        let (v, _) = self.lower_expr(vec)?;
        let (s, _) = self.lower_expr(shift)?;
        let opcode = match op {
            SimdShiftOp::Shl(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SHL as u32,
            SimdShiftOp::Shl(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SHL as u32,
            SimdShiftOp::Shl(SimdLaneShape::I32x4) => OpcodeFD::I32X4_SHL as u32,
            SimdShiftOp::Shl(SimdLaneShape::I64x2) => OpcodeFD::I64X2_SHL as u32,
            SimdShiftOp::ShrS(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SHR_S as u32,
            SimdShiftOp::ShrS(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SHR_S as u32,
            SimdShiftOp::ShrS(SimdLaneShape::I32x4) => OpcodeFD::I32X4_SHR_S as u32,
            SimdShiftOp::ShrS(SimdLaneShape::I64x2) => OpcodeFD::I64X2_SHR_S as u32,
            SimdShiftOp::ShrU(SimdLaneShape::I8x16) => OpcodeFD::I8X16_SHR_U as u32,
            SimdShiftOp::ShrU(SimdLaneShape::I16x8) => OpcodeFD::I16X8_SHR_U as u32,
            SimdShiftOp::ShrU(SimdLaneShape::I32x4) => OpcodeFD::I32X4_SHR_U as u32,
            SimdShiftOp::ShrU(SimdLaneShape::I64x2) => OpcodeFD::I64X2_SHR_U as u32,
            _ => return Err(bad("unsupported SIMD shift op")),
        };
        let res = self.emit_prim(P::SimdShiftV128 { opcode }, &[v, s], SsaType::V128)?;
        Ok((res, SsaType::V128))
    }

    fn lower_internal_call(
        &mut self,
        func_idx: u32,
        args: &[Expr],
        expect_result: bool,
    ) -> Result<Option<(SsaValue, SsaType)>> {
        let callee = self
            .module
            .functions
            .get(func_idx as usize)
            .ok_or(bad("unknown function"))?;
        if args.len() != callee.params.len() {
            return Err(bad("invalid internal call argument count"));
        }
        let mut live_suffix = Vec::with_capacity(args.len());
        let mut param_types = Vec::with_capacity(args.len());
        let call_span = self.alloc_call_slots(args.len() as u16);
        for (i, arg_expr) in args.iter().enumerate() {
            let (v, ty) = self.lower_expr(arg_expr)?;
            param_types.push(ty);
            live_suffix.push(SsaCallLiveArg {
                param_index: i as u16,
                value: v,
                ty,
                frame_slot: FrameSlot(call_span.start.0 + i as u16),
            });
        }
        let result_types: Vec<SsaType> = callee
            .results
            .iter()
            .copied()
            .map(njvm_type_to_ssa)
            .collect();
        let results = FrameSpan::new(call_span.start, result_types.len() as u16);
        let call_op = SsaCallOp::CallDirect {
            callee: func_idx,
            args: SsaCallArgs {
                frame_base: call_span.start,
                total_params: args.len() as u16,
                param_types,
                stack_prefix_count: 0,
                live_suffix,
            },
            results,
            result_types: result_types.clone(),
        };
        let call_idx = self
            .builder
            .add_call(call_op)
            .map_err(|_| bad("SSA call_ops overflow"))?;
        if expect_result {
            let ty = *result_types.first().ok_or(bad("call has no result"))?;
            let dst = self.builder.value(ty);
            self.builder
                .append_inst(SsaInst::call_result(call_idx, dst))
                .map_err(|_| bad("failed to append CallDirect"))?;
            Ok(Some((dst, ty)))
        } else {
            self.builder
                .append_inst(SsaInst::call(call_idx))
                .map_err(|_| bad("failed to append CallDirect"))?;
            Ok(None)
        }
    }

    fn lower_tail_call(&mut self, kind: CallCKind<'_>, args: &[Expr]) -> Result<()> {
        self.lower_call_c(kind, args, None, false, true)?;
        self.builder
            .set_terminator(SsaTerminator::TrapUnreachable)
            .map_err(|_| bad("failed to end a block at a tail call"))
    }

    fn check_tail_call(&self, callee: &super::Plan) -> Result<()> {
        if callee.args.iter().any(|argument| argument.copy.is_some()) {
            return Err(bad(
                "tail call passes an aggregate through a copy in the caller's frame",
            ));
        }
        if callee.align > STACK_ALIGN {
            return Err(bad(
                "tail call passes an aggregate the stack its caller received may misalign",
            ));
        }
        let func_index = self.func_index.ok_or(bad("tail call outside a function"))?;
        let caller_sig = local_signature(self.module, func_index)?;
        let caller = classify(self.target.abi, &self.module.abi_structs, &caller_sig)?;
        if callee.frame > caller.frame {
            return Err(bad(
                "tail call needs more stack for arguments than its caller received",
            ));
        }
        Ok(())
    }

    fn lower_call_c(
        &mut self,
        kind: CallCKind<'_>,
        args: &[Expr],
        sret_dst: Option<&Expr>,
        wants_scalar_result: bool,
        is_tail: bool,
    ) -> Result<Option<SsaValue>> {
        let local_sig;
        let (sig_idx, direct_callee, callee_expr) = match kind {
            CallCKind::Local(func_idx) => (
                self.module.call_c_sigs.len() as u32 + func_idx,
                Some(SsaCCallee::Local(func_idx)),
                None,
            ),
            CallCKind::Direct {
                func_idx,
                sig_override,
            } => {
                let f = self
                    .module
                    .extern_funcs
                    .get(func_idx as usize)
                    .ok_or(bad("unknown external function"))?;
                (
                    sig_override.unwrap_or(f.sig),
                    Some(SsaCCallee::Extern(func_idx)),
                    None,
                )
            }
            CallCKind::Indirect {
                sig_idx,
                callee: Expr::FuncAddr(func_idx),
            } => (sig_idx, Some(SsaCCallee::Local(*func_idx)), None),
            CallCKind::Indirect { sig_idx, callee } => (sig_idx, None, Some(callee)),
        };

        let sig = if let CallCKind::Local(func_idx) = kind {
            local_sig = local_signature(self.module, func_idx)?;
            &local_sig
        } else {
            self.module
                .call_c_sigs
                .get(sig_idx as usize)
                .ok_or(bad("unknown C signature"))?
        };
        let aggregate_ret = matches!(sig.ret, AbiType::Struct(_));
        if args.len() != sig.params.len()
            || (aggregate_ret && !is_tail) != sret_dst.is_some()
            || (aggregate_ret || sig.ret == AbiType::Void) && wants_scalar_result
        {
            return Err(bad("invalid CallC arguments or result"));
        }

        let plan = classify(self.target.abi, &self.module.abi_structs, sig)?;
        if plan.frame > 1024 * 1024 {
            return Err(bad("native call frame exceeds 1 MiB"));
        }
        if is_tail {
            self.check_tail_call(&plan)?;
        }

        // Strict C evaluation order matching native::Emitter::call:
        // 1. indirect callee pointer (if indirect)
        // 2. sret destination pointer (if aggregate return)
        // 3. arguments left-to-right (with C variadic default promotions applied in SSA)
        let callee_loc = if let Some(expr) = callee_expr {
            let (v, ty) = self.lower_expr(expr)?;
            let slot = self.alloc_call_slots(1).start;
            Some(SsaCallOperandLoc::Live { value: v, ty, slot })
        } else {
            None
        };

        let sret_val = if let Some(dst_expr) = sret_dst {
            let (v, _) = self.lower_expr(dst_expr)?;
            Some(v)
        } else {
            None
        };

        let call_span = self.alloc_call_slots(args.len() as u16);
        let mut param_types = Vec::with_capacity(args.len());
        let mut live_suffix = Vec::with_capacity(args.len());

        for (i, arg_expr) in args.iter().enumerate() {
            let (mut v, mut ty) = self.lower_expr(arg_expr)?;
            let abi_ty = sig.params[i];
            let is_variadic_arg = sig.fixed_args.is_some_and(|n| i >= n as usize);
            if is_variadic_arg && abi_ty == AbiType::F32 {
                // C default argument promotion: float -> double in variadic tail.
                v = self.emit_prim(P::F64PromoteF32, &[v], SsaType::F64)?;
                ty = SsaType::F64;
            } else if matches!(abi_ty, AbiType::I8 | AbiType::I16) {
                v = self.emit_prim(
                    if abi_ty == AbiType::I8 {
                        P::I32Extend8S
                    } else {
                        P::I32Extend16S
                    },
                    &[v],
                    SsaType::I32,
                )?;
                ty = SsaType::I32;
            } else if matches!(abi_ty, AbiType::U8 | AbiType::U16) {
                let mask =
                    self.emit_i32_const(if abi_ty == AbiType::U8 { 0xff } else { 0xffff })?;
                v = self.emit_prim(P::I32And, &[v, mask], SsaType::I32)?;
                ty = SsaType::I32;
            }
            param_types.push(ty);
            live_suffix.push(SsaCallLiveArg {
                param_index: i as u16,
                value: v,
                ty,
                frame_slot: FrameSlot(call_span.start.0 + i as u16),
            });
        }

        let result_types = if aggregate_ret || sig.ret == AbiType::Void {
            Vec::new()
        } else {
            vec![abi_type_to_ssa(sig.ret).ok_or(bad("invalid scalar CallC return"))?]
        };
        let results = FrameSpan::new(call_span.start, result_types.len() as u16);
        let call_args = SsaCallArgs {
            frame_base: call_span.start,
            total_params: args.len() as u16,
            param_types,
            stack_prefix_count: 0,
            live_suffix,
        };
        let abi = SsaCallCAbi {
            sig_idx,
            fixed_args: sig.fixed_args,
            plan,
            sret_dst: sret_val,
            is_tail,
        };

        let call_op = match (direct_callee, callee_loc) {
            (Some(callee), None) => SsaCallOp::CallC {
                callee,
                abi,
                args: call_args,
                results,
                result_types: result_types.clone(),
            },
            (None, Some(callee_ptr)) => SsaCallOp::CallCIndirect {
                callee_ptr,
                abi,
                args: call_args,
                results,
                result_types: result_types.clone(),
            },
            _ => unreachable!(),
        };

        let call_idx = self
            .builder
            .add_call(call_op)
            .map_err(|_| bad("SSA call_ops overflow"))?;

        if wants_scalar_result {
            let res_ty = result_types[0];
            let dst = self.builder.value(res_ty);
            self.builder
                .append_inst(SsaInst::call_result(call_idx, dst))
                .map_err(|_| bad("failed to append CallC"))?;
            Ok(Some(dst))
        } else {
            self.builder
                .append_inst(SsaInst::call(call_idx))
                .map_err(|_| bad("failed to append CallC"))?;
            Ok(None)
        }
    }
}

fn local_signature(module: &Module, func_idx: u32) -> Result<CallCSig> {
    let func = module
        .functions
        .get(func_idx as usize)
        .ok_or(bad("unknown function"))?;
    let declared = module
        .func_c_abi_sigs
        .iter()
        .find(|&&(declared, _)| declared == func_idx);
    match declared {
        Some(&(_, sig)) => module
            .call_c_sigs
            .get(sig as usize)
            .cloned()
            .ok_or(bad("unknown func_c_abi_sig index")),
        None => Ok(super::function_signature(func)),
    }
}

fn has_local_tail_call(module: &Module) -> bool {
    module.functions.iter().any(|func| {
        func.body
            .iter()
            .any(|op| matches!(op, Op::ReturnCall { .. }))
    })
}

#[derive(Clone, Copy)]
enum CallCKind<'a> {
    Local(u32),
    Direct {
        func_idx: u32,
        sig_override: Option<u32>,
    },
    Indirect {
        sig_idx: u32,
        callee: &'a Expr,
    },
}
