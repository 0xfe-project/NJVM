use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use codegen_core::middle::frame::{FrameSlot, FrameSpan};
use codegen_core::middle::optimize_ssa_program;
use codegen_core::middle::ssa_ir::ir::{DecodedOperand, SsaInstView};
use codegen_core::middle::ssa_ir::{
    validate_program, SsaBlock, SsaBuilder, SsaInst, SsaOperand, SsaProgram, SsaScalarResultLoc,
    SsaTerminator, SsaType, SsaValue,
};
use codegen_core::sir::primitive_op::PrimitiveOpKind as P;
use codegen_core::OptimizationLevel;

struct CountingAllocator;

thread_local! {
    static ALLOCATED_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATED_BYTES.try_with(|bytes| bytes.set(bytes.get() + layout.size()));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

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

fn loops_in_a_row(count: u32) -> SsaProgram {
    const I32: SsaType = SsaType::I32;
    let mut b = SsaBuilder::new();
    b.set_result_types(vec![I32]);
    let (mut before, mut carried) = b.create_block(&[I32, I32, I32]);
    for factor in 3..count + 3 {
        let (header, in_header) = b.create_block(&[I32; 4]);
        let (body, in_body) = b.create_block(&[I32; 4]);
        let (after, in_after) = b.create_block(&[I32; 3]);

        b.switch_to(before).unwrap();
        let zero = compute(&mut b, P::I32Const { value: 0 }, I32, None, None);
        let start = [zero, carried[0], carried[1], carried[2]];
        b.set_terminator(SsaTerminator::Goto(SsaBuilder::edge(
            header, &start, &in_header,
        )))
        .unwrap();

        b.switch_to(header).unwrap();
        let more = compute(&mut b, P::I32LtS, I32, in_header[0], in_header[2]);
        b.set_terminator(SsaTerminator::Branch {
            cond: more,
            then_edge: SsaBuilder::edge(body, &in_header, &in_body),
            else_edge: SsaBuilder::edge(after, &in_header[1..], &in_after),
        })
        .unwrap();

        b.switch_to(body).unwrap();
        let [i, sum, limit, seed] = in_body[..] else {
            unreachable!()
        };
        let factor = compute(&mut b, P::I32Const { value: factor }, I32, None, None);
        let scaled = compute(&mut b, P::I32Mul, I32, seed, factor);
        let sum = compute(&mut b, P::I32Add, I32, sum, scaled);
        let one = compute(&mut b, P::I32Const { value: 1 }, I32, None, None);
        let i = compute(&mut b, P::I32Add, I32, i, one);
        b.set_terminator(SsaTerminator::Goto(SsaBuilder::edge(
            header,
            &[i, sum, limit, seed],
            &in_header,
        )))
        .unwrap();
        (before, carried) = (after, in_after);
    }
    b.switch_to(before).unwrap();
    b.set_terminator(return_value(carried[0])).unwrap();
    b.finish().unwrap()
}

fn bytes_allocated_to_optimize(loops: u32) -> usize {
    let mut program = loops_in_a_row(loops);
    let before = ALLOCATED_BYTES.get();
    optimize_ssa_program(&mut program, OptimizationLevel::O2);
    let allocated = ALLOCATED_BYTES.get() - before;

    validate_program(&program).unwrap();
    assert_values_cross_blocks_only_as_params(&program);
    let hoisted = |block: &&SsaBlock| {
        computes(&program, block, |op| *op == P::I32Mul)
            && matches!(block.terminator, SsaTerminator::Goto(_))
            && !computes(&program, block, |op| *op == P::I32Add)
    };
    assert_eq!(
        program.blocks.iter().filter(hoisted).count(),
        loops as usize
    );
    allocated
}

#[test]
fn hoisting_from_twice_as_many_loops_does_not_take_eight_times_the_memory() {
    let (small, large) = (
        bytes_allocated_to_optimize(64),
        bytes_allocated_to_optimize(128),
    );
    assert!(large < 4 * small, "{small} bytes grew to {large}");
}

#[test]
fn a_value_computed_in_two_arms_of_a_loop_is_hoisted_once() {
    let pointer = SsaType::Ptr {
        address_space: codegen_core::middle::ssa_ir::core::AddressSpace::Native,
        bits: 64,
    };
    let mut b = SsaBuilder::new();
    b.set_result_types(vec![SsaType::I32]);
    let (entry, base) = b.create_block(&[pointer]);
    let (header, in_header) = b.create_block(&[pointer]);
    let (arms, in_arms): (Vec<_>, Vec<_>) = (0..2).map(|_| b.create_block(&[pointer])).unzip();
    let (exit, exit_params) = b.create_block(&[SsaType::I32]);

    b.switch_to(entry).unwrap();
    b.set_terminator(SsaTerminator::Goto(SsaBuilder::edge(
        header, &base, &in_header,
    )))
    .unwrap();

    let load_at = |b: &mut SsaBuilder, base: SsaValue, offset: u64| {
        let address = b.value(pointer);
        let add = b.add_primitive(P::NativePtrAdd).unwrap();
        let args = [SsaOperand::value(base), b.constant(offset)];
        b.append_inst(SsaInst::primitive(add, address, args, 0))
            .unwrap();
        let load = P::NativeLoadI32 { offset: 0 };
        compute(b, load, SsaType::I32, address, None)
    };
    let hoisted_in_one_round = 8;
    b.switch_to(header).unwrap();
    let mut polled = load_at(&mut b, in_header[0], 64);
    for field in 2..=hoisted_in_one_round {
        let loaded = load_at(&mut b, in_header[0], 64 * field);
        polled = compute(&mut b, P::I32Add, SsaType::I32, polled, loaded);
    }
    b.set_terminator(SsaTerminator::Branch {
        cond: polled,
        then_edge: SsaBuilder::edge(arms[0], &in_header, &in_arms[0]),
        else_edge: SsaBuilder::edge(arms[1], &in_header, &in_arms[1]),
    })
    .unwrap();

    for (arm, params) in arms.into_iter().zip(&in_arms) {
        b.switch_to(arm).unwrap();
        let polled = load_at(&mut b, params[0], 32);
        b.set_terminator(SsaTerminator::Branch {
            cond: polled,
            then_edge: SsaBuilder::edge(header, params, &in_header),
            else_edge: SsaBuilder::edge(exit, &[polled], &exit_params),
        })
        .unwrap();
    }

    b.switch_to(exit).unwrap();
    b.set_terminator(return_value(exit_params[0])).unwrap();
    let mut program = b.finish().unwrap();

    optimize_ssa_program(&mut program, OptimizationLevel::O2);
    validate_program(&program).unwrap();
    let sums = program.blocks.iter().flat_map(|block| {
        let is_sum = |inst: &&SsaInst| {
            matches!(
                inst.view(&program, block),
                SsaInstView::Value {
                    op: P::NativePtrAdd,
                    ..
                }
            )
        };
        block.ops.iter().filter(is_sum)
    });
    assert_eq!(
        sums.count() as u64,
        hoisted_in_one_round + 1,
        "{program:#?}"
    );
}
