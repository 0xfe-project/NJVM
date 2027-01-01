use crate::machine::machine_ir::{
    MachineBlock, MachineInst, MachineInstKind, MachineIntBinaryOp, MachineIntWidth, MachineReg,
    MachineTerminator, MachineValue,
};

use super::helpers::{inst_defines, inst_uses_value, reg_live_after};

const FARTHEST_ACCESS: usize = 32;

pub(super) fn sink_address_parts(block: &mut MachineBlock) {
    for at in (0..block.ops.len()).rev() {
        if let Some(user) = access_waiting_for(&block.ops, &block.terminator, at) {
            block.ops[at..user].rotate_left(1);
        }
    }
}

fn access_waiting_for(
    ops: &[MachineInst],
    terminator: &MachineTerminator,
    at: usize,
) -> Option<usize> {
    let MachineInstKind::IntBinary {
        width: MachineIntWidth::I64,
        op,
        dst,
        lhs: MachineValue::Reg(lhs),
        rhs,
    } = ops[at].kind
    else {
        return None;
    };
    let is_sum = match (op, rhs) {
        (MachineIntBinaryOp::Add, MachineValue::Reg(_)) => true,
        (MachineIntBinaryOp::Shl, MachineValue::Imm64(1..=3))
        | (MachineIntBinaryOp::Mul, MachineValue::Imm64(2 | 4 | 8)) => false,
        _ => return None,
    };
    let inputs = [Some(lhs), rhs_reg(rhs)];
    let between = &ops[at + 1..];
    let distance = between
        .iter()
        .take(FARTHEST_ACCESS)
        .position(|inst| inst_uses_value(&inst.kind, dst) || inst_defines(&inst.kind, dst))?;
    let changes_an_input = |inst: &MachineInst| {
        let defines = |reg: &MachineReg| inst_defines(&inst.kind, *reg);
        inputs.iter().flatten().any(defines)
    };
    if distance == 0 || between[..distance].iter().any(changes_an_input) {
        return None;
    }
    let user = at + 1 + distance;
    let completes_address = if is_sum {
        accesses(&ops[user], dst)
    } else {
        match (&ops[user].kind, ops.get(user + 1)) {
            (
                MachineInstKind::IntBinary {
                    width: MachineIntWidth::I64,
                    op: MachineIntBinaryOp::Add,
                    dst: sum,
                    rhs: MachineValue::Reg(_),
                    ..
                },
                Some(access),
            ) => accesses(access, *sum),
            _ => false,
        }
    };
    let is_last_use =
        inst_defines(&ops[user].kind, dst) || !reg_live_after(&ops[user + 1..], terminator, dst);
    (completes_address && is_last_use).then_some(user)
}

fn rhs_reg(rhs: MachineValue) -> Option<MachineReg> {
    match rhs {
        MachineValue::Reg(reg) => Some(reg),
        _ => None,
    }
}

fn accesses(inst: &MachineInst, address: MachineReg) -> bool {
    match &inst.kind {
        MachineInstKind::Load { addr, .. } => addr.base == address && addr.offset == 0,
        MachineInstKind::Store { addr, src, .. } => {
            addr.base == address && addr.offset == 0 && *src != MachineValue::Reg(address)
        }
        _ => false,
    }
}
