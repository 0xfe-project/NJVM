mod support;

use codegen_core::{OptimizationLevel, RelocKind, RelocTarget, TargetSpec};
use njvm_ir::*;
use support::{Runner, LEVELS};
use tracked_alloc::{vec, Vec};
use Expr::LocalGet as get;
use Type::{Ptr, I64};

const PAIR: AbiType = AbiType::Struct(AbiStructId(0));
const ROTATE: u32 = 0;

fn field(offset: u32, ty: AbiType) -> AbiField {
    AbiField { offset, ty }
}

fn load(ty: MemType, ptr: Expr, offset: u32) -> Expr {
    Expr::Load {
        ty,
        ptr: ptr.boxed(),
        offset,
        align: 8,
    }
}

fn store(ty: MemType, ptr: Expr, offset: u32, val: Expr) -> Op {
    Op::Store {
        ty,
        ptr,
        val,
        offset,
        align: 8,
    }
}

fn set(idx: u32, val: Expr) -> Op {
    Op::LocalSet { idx, val }
}

fn constant(value: i64) -> Expr {
    Expr::Const {
        ty: I64,
        val: ConstVal::I64(value),
    }
}

fn frame(module: &mut Module, size: u32) -> Expr {
    let name = format!("__wcc_frame_{size}");
    let known = module.extern_globals.iter().position(|g| g.name == name);
    let id = known.unwrap_or_else(|| {
        module.extern_globals.push(ExternGlobal {
            name: name.as_str().into(),
            ty: Ptr,
            mutable: true,
            size,
            align: 16,
        });
        module.extern_globals.len() - 1
    });
    Expr::ExternGlobalAddr(id as u32)
}

fn function(module: &mut Module, name: &str, sig: CallCSig, locals: Vec<Type>, body: Vec<Op>) {
    let is_aggregate = |ty: &AbiType| matches!(ty, AbiType::Struct(_));
    let ir_type = |ty: &AbiType| ty.to_ir_type().unwrap_or(Ptr);
    let hidden = is_aggregate(&sig.ret).then_some(Ptr);
    let index = module.functions.len() as u32;
    module.exports.push(Export {
        name: name.into(),
        index,
        kind: ExportKind::Function,
    });
    module.functions.push(Function {
        params: hidden
            .into_iter()
            .chain(sig.params.iter().map(ir_type))
            .collect(),
        locals,
        results: sig.ret.to_ir_type().into_iter().collect(),
        body,
    });
    module
        .func_c_abi_sigs
        .push((index, module.call_c_sigs.len() as u32));
    module.call_c_sigs.push(sig);
}

fn call_through_a_named_pointer(
    callee: u32,
    pointer: u32,
    args: Vec<Expr>,
    sret_dst: Option<Expr>,
    ret_local: Option<u32>,
) -> [Op; 2] {
    [
        set(pointer, Expr::FuncAddr(callee)),
        Op::CallCIndirect {
            sig_idx: callee,
            callee: get(pointer),
            args,
            sret_dst,
            ret_local,
        },
    ]
}

fn recursive_module(layout: TargetLayout) -> Module {
    let mut module = Module::with_target_layout(layout);
    module.abi_structs.push(AbiStructLayout {
        size: 16,
        align: 8,
        fields: vec![field(0, AbiType::I64), field(8, AbiType::I64)],
    });
    let (result, pair, pointer, own_frame) = (0, 1, 2, 3);
    let (left, right) = (
        load(MemType::I64, get(pair), 0),
        load(MemType::I64, get(pair), 8),
    );
    let frame = frame(&mut module, 16);
    let mut body = vec![
        set(own_frame, frame),
        Op::JmpIf {
            cond: Expr::binary(BinaryOp::Gt, left.clone(), constant(0), I64),
            target: 1,
        },
        store(MemType::I64, get(result), 0, right.clone()),
        store(MemType::I64, get(result), 8, left.clone()),
        Op::Return { vals: vec![] },
        Op::Label {
            id: 1,
            params: vec![],
        },
        store(
            MemType::I64,
            get(own_frame),
            0,
            Expr::binary(BinaryOp::Sub, left.clone(), constant(1), I64),
        ),
        store(
            MemType::I64,
            get(own_frame),
            8,
            Expr::binary(BinaryOp::Add, right, left, I64),
        ),
    ];
    body.extend(call_through_a_named_pointer(
        ROTATE,
        pointer,
        vec![get(own_frame)],
        Some(get(result)),
        None,
    ));
    body.push(Op::Return { vals: vec![] });
    function(
        &mut module,
        "rotate",
        CallCSig {
            params: vec![PAIR],
            ret: PAIR,
            fixed_args: None,
        },
        vec![Ptr, Ptr],
        body,
    );
    verify_module(&module).expect("a valid module");
    module
}

#[test]
fn a_function_of_this_module_is_called_directly_even_through_a_local() {
    for (layout, target) in [
        (
            TargetLayout::linux_x86_64(),
            TargetSpec::linux_x86_64_native(),
        ),
        (
            TargetLayout::linux_arm64(),
            TargetSpec::linux_arm64_native(),
        ),
    ] {
        let module = recursive_module(layout);
        for level in [OptimizationLevel::O1, OptimizationLevel::O2] {
            let object = njvm::compile_with_optimization(target, &module, level).unwrap();
            let rotate = object
                .symbols
                .iter()
                .position(|s| s.name == "rotate")
                .unwrap();
            let kinds: std::vec::Vec<RelocKind> = object
                .relocations
                .iter()
                .filter(
                    |r| matches!(r.target, RelocTarget::LocalSymbol(id) if id.0 as usize == rotate),
                )
                .map(|r| r.kind)
                .collect();
            assert!(
                matches!(
                    kinds[..],
                    [RelocKind::X64CallRel32 | RelocKind::Arm64Call26]
                ),
                "{target:?} {level:?}: {kinds:?}"
            );
        }
    }
}

const SWAPPED: u32 = 0;
const OVERWRITES: u32 = 1;

fn inlinable_module(layout: TargetLayout, fields: Vec<AbiField>) -> Module {
    let mut module = Module::with_target_layout(layout);
    module.abi_structs.push(AbiStructLayout {
        size: 16,
        align: 8,
        fields,
    });
    let word = |ptr, offset| load(MemType::I64, ptr, offset);
    let put = |ptr, offset, val| store(MemType::I64, ptr, offset, val);
    let signature = |params, ret| CallCSig {
        params,
        ret,
        fixed_args: None,
    };

    let (result, own, kept) = (0, 1, 2);
    function(
        &mut module,
        "swapped",
        signature(vec![PAIR], PAIR),
        vec![I64],
        vec![
            set(kept, word(get(own), 0)),
            put(get(own), 0, word(get(own), 8)),
            put(get(own), 8, get(kept)),
            put(get(result), 0, word(get(own), 0)),
            put(get(result), 8, word(get(own), 8)),
            Op::Return { vals: vec![] },
        ],
    );
    let (own, original) = (0, 1);
    function(
        &mut module,
        "overwrites",
        signature(vec![PAIR, AbiType::Ptr], AbiType::I64),
        vec![],
        vec![
            put(get(original), 0, constant(99)),
            put(get(own), 8, constant(1)),
            Op::Return {
                vals: vec![Expr::binary(
                    BinaryOp::Add,
                    word(get(own), 0),
                    word(get(own), 8),
                    I64,
                )],
            },
        ],
    );

    let (object, pointer, answer) = (0, 1, 2);
    let mut body = vec![];
    body.extend(call_through_a_named_pointer(
        SWAPPED,
        pointer,
        vec![get(object)],
        Some(get(object)),
        None,
    ));
    body.extend(call_through_a_named_pointer(
        OVERWRITES,
        pointer,
        vec![get(object), get(object)],
        None,
        Some(answer),
    ));
    body.push(Op::Return {
        vals: vec![get(answer)],
    });
    function(
        &mut module,
        "caller",
        signature(vec![AbiType::Ptr], AbiType::I64),
        vec![Ptr, I64],
        body,
    );
    verify_module(&module).expect("a valid module");
    module
}

fn layouts_of_sixteen_bytes() -> [Vec<AbiField>; 3] {
    [
        vec![field(0, AbiType::I64), field(8, AbiType::I64)],
        vec![
            field(0, AbiType::I64),
            field(0, AbiType::F64),
            field(8, AbiType::I64),
        ],
        vec![
            field(0, AbiType::I32),
            field(4, AbiType::I32),
            field(8, AbiType::I64),
        ],
    ]
}

#[test]
fn a_small_function_with_struct_parameters_is_inlined() {
    for (layout, target) in [
        (
            TargetLayout::linux_x86_64(),
            TargetSpec::linux_x86_64_native(),
        ),
        (
            TargetLayout::linux_arm64(),
            TargetSpec::linux_arm64_native(),
        ),
    ] {
        for fields in layouts_of_sixteen_bytes() {
            let module = inlinable_module(layout, fields);
            let level = OptimizationLevel::O2;
            let object = njvm::compile_with_optimization(target, &module, level).unwrap();
            assert!(object.relocations.is_empty(), "{:?}", object.relocations);
        }
    }
}

#[test]
fn an_inlined_function_owns_its_struct_parameters() {
    let driver = "
struct pair { long long left, right; };
long long caller(struct pair *);
int main(void) {
  struct pair object = {5, 70};
  return caller(&object) != 71 || object.left != 99 || object.right != 5;
}
";
    for runner in Runner::available() {
        for fields in layouts_of_sixteen_bytes() {
            let module = inlinable_module(runner.layout(), fields);
            for level in LEVELS {
                runner.run("inlined-aggregate", &module, level, driver);
            }
        }
    }
}

#[test]
fn a_recursive_function_passes_and_returns_a_struct() {
    let driver = "
struct pair { long long left, right; };
struct pair rotate(struct pair);
int main(void) {
  struct pair small = rotate((struct pair){0, 9}), large = rotate((struct pair){1000, 7});
  return small.left != 9 || small.right != 0 || large.left != 7 + 1000 * 1001 / 2 || large.right != 0;
}
";
    for runner in Runner::available() {
        let module = recursive_module(runner.layout());
        for level in LEVELS {
            runner.run("recursive-aggregate", &module, level, driver);
        }
    }
}
