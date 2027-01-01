use codegen_core::middle::frame::{FrameSlot, FrameSpan};
use codegen_core::middle::optimize_ssa_program;
use codegen_core::middle::ssa_ir::ir::{DecodedOperand, SsaInstView};
use codegen_core::middle::ssa_ir::{
    validate_program, SsaBlock, SsaBuilder, SsaInst, SsaOperand, SsaProgram, SsaScalarResultLoc,
    SsaTerminator, SsaType, SsaValue,
};
use codegen_core::sir::primitive_op::PrimitiveOpKind as P;
use codegen_core::OptimizationLevel;

fn compute(
    b: &mut SsaBuilder,
    kind: P,
    ty: SsaType,
    lhs: impl Into<Option<SsaValue>>,
    rhs: impl Into<Option<SsaValue>>,
) -> SsaValue {
    let result = b.value(ty);
    let index = b.add_primitive(kind).unwrap();
    let operand = |value: Option<SsaValue>| value.map_or(SsaOperand::NONE, SsaOperand::value);
    let args = [operand(lhs.into()), operand(rhs.into())];
    b.append_inst(SsaInst::primitive(index, result, args, 0))
        .unwrap();
    result
}

fn return_value(value: SsaValue) -> SsaTerminator {
    SsaTerminator::ReturnScalar {
        result: SsaScalarResultLoc::Live {
            value,
            ty: SsaType::I32,
            slot: FrameSlot(0),
        },
        results: FrameSpan::new(FrameSlot(0), 1),
    }
}

fn computes(program: &SsaProgram, block: &SsaBlock, wanted: impl Fn(&P) -> bool) -> bool {
    block.ops.iter().any(
        |inst| matches!(inst.view(program, block), SsaInstView::Value { op, .. } if wanted(op)),
    )
}

fn assert_values_cross_blocks_only_as_params(program: &SsaProgram) {
    for block in &program.blocks {
        let mut defined = block.params.clone();
        for inst in &block.ops {
            for arg in inst.args {
                let DecodedOperand::Value(used) = arg.decode() else {
                    continue;
                };
                assert!(defined.contains(&used), "{used:?} is not local: {block:#?}");
            }
            defined.push(inst.result);
        }
        let edges = match &block.terminator {
            SsaTerminator::Goto(edge) => vec![edge],
            SsaTerminator::Branch {
                then_edge,
                else_edge,
                ..
            } => vec![then_edge, else_edge],
            _ => vec![],
        };
        for binding in edges.iter().flat_map(|edge| &edge.bindings) {
            assert!(
                defined.contains(&binding.value),
                "{binding:?} is not local: {block:#?}"
            );
        }
    }
}

#[test]
fn a_value_hoisted_from_a_loop_that_carries_nothing_enters_it_as_a_param() {
    let mut b = SsaBuilder::new();
    b.set_result_types(vec![SsaType::I32]);
    let pointer = SsaType::Ptr {
        address_space: codegen_core::middle::ssa_ir::core::AddressSpace::Native,
        bits: 64,
    };
    let (entry, _) = b.create_block(&[]);
    let (header, _) = b.create_block(&[]);
    let (exit, exit_params) = b.create_block(&[SsaType::I32]);

    b.switch_to(entry).unwrap();
    b.set_terminator(SsaTerminator::Goto(SsaBuilder::edge(header, &[], &[])))
        .unwrap();

    b.switch_to(header).unwrap();
    let address = compute(
        &mut b,
        P::NativeExternGlobalAddr { global_idx: 0 },
        pointer,
        None,
        None,
    );
    let polled = compute(
        &mut b,
        P::NativeLoadI32 { offset: 0 },
        SsaType::I32,
        address,
        None,
    );
    b.set_terminator(SsaTerminator::Branch {
        cond: polled,
        then_edge: SsaBuilder::edge(header, &[], &[]),
        else_edge: SsaBuilder::edge(exit, &[polled], &exit_params),
    })
    .unwrap();

    b.switch_to(exit).unwrap();
    b.set_terminator(return_value(exit_params[0])).unwrap();
    let mut program = b.finish().unwrap();

    optimize_ssa_program(&mut program, OptimizationLevel::O2);
    validate_program(&program).unwrap();
    let takes_address = |op: &P| matches!(op, P::NativeExternGlobalAddr { .. });
    assert!(computes(&program, &program.blocks[0], takes_address));
    assert!(!computes(&program, &program.blocks[1], takes_address));
    assert_values_cross_blocks_only_as_params(&program);
}
