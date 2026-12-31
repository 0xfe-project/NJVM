use njvm_ir::OverflowOp;

use crate::machine::machine_ir::{
    MachineBranchCond, MachineCompareKind, MachineInst, MachineInstKind, MachineIntBinaryOp,
    MachineIntWidth, MachineReg, MachineSign, MachineTerminator, MachineValue,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OverflowChecked {
    pub op: OverflowOp,
    pub width: MachineIntWidth,
    pub sign: MachineSign,
    pub dst: MachineReg,
    pub lhs: MachineValue,
    pub rhs: MachineValue,
}

pub(crate) fn overflow_checked_arithmetic(
    last: &MachineInst,
    terminator: &MachineTerminator,
) -> Option<OverflowChecked> {
    let MachineInstKind::IntBinary {
        width,
        op: arithmetic,
        dst,
        lhs,
        rhs,
    } = last.kind
    else {
        return None;
    };
    let MachineTerminator::Branch {
        cond:
            MachineBranchCond::IntCompare {
                width: compared_width,
                kind: MachineCompareKind::Overflows(op),
                sign,
                lhs: compared_lhs,
                rhs: compared_rhs,
            },
        ..
    } = terminator
    else {
        return None;
    };
    let same_arithmetic = matches!(
        (op, arithmetic),
        (OverflowOp::Add, MachineIntBinaryOp::Add)
            | (OverflowOp::Sub, MachineIntBinaryOp::Sub)
            | (OverflowOp::Mul, MachineIntBinaryOp::Mul)
    );
    let overwrites_operand = [lhs, rhs].contains(&MachineValue::Reg(dst));
    (same_arithmetic
        && !overwrites_operand
        && width == *compared_width
        && lhs == *compared_lhs
        && rhs == *compared_rhs)
        .then_some(OverflowChecked {
            op: *op,
            width,
            sign: *sign,
            dst,
            lhs,
            rhs,
        })
}
