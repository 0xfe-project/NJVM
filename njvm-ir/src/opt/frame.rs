use super::cfg::{self, Block};
use crate::collections::{vec, Vec};
use crate::computed_goto::{for_each_expr, for_each_expr_mut, visit_expr};
use crate::expr::Expr;
use crate::module::{ExternGlobal, Function};
use crate::op::Op;
use crate::types::{BinaryOp, ConstVal, MemType, Type};

pub(crate) struct FrameBinding {
    pub local: u32,
    pub global: u32,
    pub size: u32,
    pub align: u32,
}

pub(crate) fn frame_binding(f: &Function, globals: &[ExternGlobal]) -> Option<FrameBinding> {
    let Some(Op::LocalSet {
        idx,
        val: Expr::ExternGlobalAddr(global),
    }) = f.body.first()
    else {
        return None;
    };
    let g = globals.get(*global as usize)?;
    let size = g.name.strip_prefix("__wcc_frame_")?.parse::<u32>().ok()?;
    (size == g.size && size > 0 && size % 16 == 0).then_some(FrameBinding {
        local: *idx,
        global: *global,
        size,
        align: g.align,
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Address {
    Unreached,
    Elsewhere,
    Frame(i64),
    Ambiguous,
}

impl Address {
    fn join(self, other: Address) -> Address {
        match (self, other) {
            (Address::Unreached, x) | (x, Address::Unreached) => x,
            (a, b) if a == b => a,
            _ => Address::Ambiguous,
        }
    }

    fn may_be_in_frame(self) -> bool {
        matches!(self, Address::Frame(_) | Address::Ambiguous)
    }
}

#[derive(Clone, Copy)]
struct Access {
    start: i64,
    ty: MemType,
}

struct Slot {
    start: i64,
    end: i64,
    ty: MemType,
    held_as: Type,
    local: u32,
}

#[derive(Default)]
struct Uses {
    accesses: Vec<Access>,
    untyped: Vec<(i64, i64)>,
    escapes: bool,
}

enum Mode<'a> {
    Trace,
    Collect(&'a mut Uses),
    Rewrite(&'a [Slot]),
}

struct AddressLocals {
    places: Vec<Option<usize>>,
    count: usize,
}

impl AddressLocals {
    fn of(ops: &[Op], frame: u32, locals: usize) -> Self {
        let mut found = AddressLocals {
            places: vec![None; locals],
            count: 0,
        };
        loop {
            let before = found.count;
            for o in ops {
                if let Op::LocalSet { idx, val } = o {
                    found.assigned(*idx, val, frame);
                }
                for_each_expr(o, &mut |e| {
                    visit_expr(e, &mut |x| {
                        if let Expr::LocalTee { idx, val } = x {
                            found.assigned(*idx, val, frame);
                        }
                    })
                });
            }
            if found.count == before {
                return found;
            }
        }
    }

    fn place(&self, local: u32) -> Option<usize> {
        self.places.get(local as usize).copied().flatten()
    }

    fn assigned(&mut self, local: u32, val: &Expr, frame: u32) {
        if self.place(local).is_none() && self.may_be_in_frame(val, frame) {
            self.places[local as usize] = Some(self.count);
            self.count += 1;
        }
    }

    fn may_be_in_frame(&self, e: &Expr, frame: u32) -> bool {
        match e {
            Expr::LocalGet(i) => self.place(*i).is_some(),
            Expr::ExternGlobalAddr(global) => *global == frame,
            Expr::LocalTee { val, .. } => self.may_be_in_frame(val, frame),
            Expr::Binary {
                op: BinaryOp::Add | BinaryOp::Sub,
                lhs,
                ty: Type::Ptr,
                ..
            } => self.may_be_in_frame(lhs, frame),
            _ => false,
        }
    }
}

struct Walker<'a, 'b> {
    frame: u32,
    address_locals: &'a AddressLocals,
    locals: &'a [Type],
    addresses: &'b mut [Address],
    mode: Mode<'a>,
}

pub(crate) fn width(ty: MemType) -> i64 {
    match ty {
        MemType::I8 | MemType::U8 => 1,
        MemType::I16 | MemType::U16 => 2,
        MemType::I32 | MemType::F32 => 4,
        MemType::I64 | MemType::F64 | MemType::Ptr => 8,
        MemType::V128 => 16,
    }
}

pub(crate) fn loaded_type(ty: MemType) -> Type {
    match ty {
        MemType::I8 => Type::I8,
        MemType::U8 => Type::U8,
        MemType::I16 => Type::I16,
        MemType::U16 => Type::U16,
        MemType::I32 => Type::I32,
        MemType::I64 => Type::I64,
        MemType::F32 => Type::F32,
        MemType::F64 => Type::F64,
        MemType::Ptr => Type::Ptr,
        MemType::V128 => Type::V128,
    }
}

fn register_type(ty: MemType) -> Type {
    match ty {
        MemType::I8 | MemType::U8 | MemType::I16 | MemType::U16 => Type::I32,
        _ => loaded_type(ty),
    }
}

fn convert(e: Expr, from: Type, to: Type) -> Expr {
    let val = |e| alloc::boxed::Box::new(e);
    match (from, to) {
        _ if from == to => e,
        (Type::F32, _) => Expr::Bitcast {
            from,
            to: Type::I32,
            val: val(e),
        },
        (_, Type::F32) => Expr::Bitcast {
            from: Type::I32,
            to,
            val: val(convert(e, from, Type::I32)),
        },
        (Type::F64, _) => {
            let bits = Expr::Bitcast {
                from,
                to: Type::I64,
                val: val(e),
            };
            convert(bits, Type::I64, to)
        }
        (_, Type::F64) => Expr::Bitcast {
            from: Type::I64,
            to,
            val: val(convert(e, from, Type::I64)),
        },
        _ => Expr::Convert {
            from,
            to,
            val: val(e),
        },
    }
}

pub(crate) fn type_of(e: &Expr, locals: &[Type]) -> Option<Type> {
    Some(match e {
        Expr::Const { ty, .. } | Expr::Unary { ty, .. } => *ty,
        Expr::Binary { op, ty, .. } => match op {
            BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Ne => Type::I32,
            _ => *ty,
        },
        Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => *to,
        Expr::Select { then_val, .. } => type_of(then_val, locals)?,
        Expr::Load { ty, .. } => loaded_type(*ty),
        Expr::LocalGet(i) | Expr::LocalTee { idx: i, .. } => *locals.get(*i as usize)?,
        Expr::ExternGlobalAddr(_) | Expr::FuncAddr(_) | Expr::LabelAddr(_) => Type::Ptr,
        Expr::SimdUnary { .. }
        | Expr::SimdBinary { .. }
        | Expr::SimdTernary { .. }
        | Expr::SimdShift { .. }
        | Expr::SimdSplat { .. }
        | Expr::SimdReplaceLane { .. }
        | Expr::SimdShuffle { .. }
        | Expr::SimdLoadExt { .. }
        | Expr::SimdLoadLane { .. } => Type::V128,
        _ => return None,
    })
}

fn pointer_constant(e: &Expr) -> Option<i64> {
    match e {
        Expr::Const {
            ty: Type::Ptr,
            val: ConstVal::I64(v),
        } => Some(*v),
        _ => None,
    }
}

pub(crate) fn length_constant(e: &Expr) -> Option<i64> {
    match e {
        Expr::Const {
            val: ConstVal::I64(v),
            ..
        } => Some(*v),
        Expr::Const {
            val: ConstVal::I32(v),
            ..
        } => Some(i64::from(*v as u32)),
        _ => None,
    }
}

impl Walker<'_, '_> {
    fn address_of(&self, local: u32) -> Address {
        self.address_locals
            .place(local)
            .map_or(Address::Elsewhere, |place| self.addresses[place])
    }

    fn assign(&mut self, local: u32, address: Address) {
        if let Some(place) = self.address_locals.place(local) {
            self.addresses[place] = address;
        }
    }

    fn slot_at(&self, start: i64) -> Option<&Slot> {
        let Mode::Rewrite(slots) = &self.mode else {
            return None;
        };
        slots
            .binary_search_by_key(&start, |slot| slot.start)
            .ok()
            .map(|i| &slots[i])
    }

    fn access(&mut self, start: i64, ty: MemType) {
        if let Mode::Collect(uses) = &mut self.mode {
            uses.accesses.push(Access { start, ty });
        }
    }

    fn untyped(&mut self, start: i64, end: i64) {
        if let Mode::Collect(uses) = &mut self.mode {
            uses.untyped.push((start, end));
        }
    }

    fn escape(&mut self, address: Address) {
        if let Mode::Collect(uses) = &mut self.mode {
            uses.escapes |= address.may_be_in_frame();
        }
    }

    fn operand(&mut self, e: &mut Expr) {
        let address = self.expr(e);
        self.escape(address);
    }

    fn expr(&mut self, e: &mut Expr) -> Address {
        match e {
            Expr::LocalGet(i) => self.address_of(*i),
            Expr::ExternGlobalAddr(global) if *global == self.frame => Address::Frame(0),
            Expr::LocalTee { idx, val } => {
                let address = self.expr(val);
                self.assign(*idx, address);
                address
            }
            Expr::Binary {
                op: op @ (BinaryOp::Add | BinaryOp::Sub),
                lhs,
                rhs,
                ty: Type::Ptr,
            } => {
                let (left, right) = (self.expr(lhs), self.expr(rhs));
                match (left, right, pointer_constant(rhs)) {
                    (Address::Frame(at), _, Some(by)) if *op == BinaryOp::Add => {
                        Address::Frame(at.wrapping_add(by))
                    }
                    (Address::Frame(at), _, Some(by)) => Address::Frame(at.wrapping_sub(by)),
                    _ => {
                        self.escape(left);
                        self.escape(right);
                        Address::Elsewhere
                    }
                }
            }
            Expr::Load {
                ty, ptr, offset, ..
            } => {
                let (ty, offset) = (*ty, i64::from(*offset));
                match self.expr(ptr) {
                    Address::Frame(at) => {
                        self.access(at + offset, ty);
                        if let Some(slot) = self.slot_at(at + offset) {
                            let value = Expr::LocalGet(slot.local);
                            *e = convert(value, slot.held_as, loaded_type(ty));
                        }
                    }
                    address => self.escape(address),
                }
                Address::Elsewhere
            }
            other => {
                other.visit_operands_mut(&mut |operand| self.operand(operand));
                Address::Elsewhere
            }
        }
    }

    fn range(&mut self, ptr: &mut Expr, len: Option<i64>) {
        let address = self.expr(ptr);
        match (address, len) {
            (Address::Frame(at), Some(len)) => self.untyped(at, at.saturating_add(len)),
            _ => self.escape(address),
        }
    }

    fn op(&mut self, o: &mut Op) {
        match o {
            Op::LocalSet { idx, val } => {
                let address = self.expr(val);
                self.assign(*idx, address);
                return;
            }
            Op::Drop { val } => {
                self.expr(val);
            }
            Op::Store {
                ty,
                ptr,
                val,
                offset,
                ..
            } => {
                let address = self.expr(ptr);
                self.operand(val);
                let Address::Frame(at) = address else {
                    self.escape(address);
                    return;
                };
                let start = at + i64::from(*offset);
                let Some(from) = type_of(val, self.locals) else {
                    self.untyped(start, start + width(*ty));
                    return;
                };
                self.access(start, *ty);
                if let Some(slot) = self.slot_at(start) {
                    *o = Op::LocalSet {
                        idx: slot.local,
                        val: convert(
                            core::mem::replace(val, Expr::MemorySize),
                            from,
                            slot.held_as,
                        ),
                    };
                }
                return;
            }
            Op::MemoryCopy { dest, src, len } => {
                self.operand(len);
                let len = length_constant(len);
                self.range(dest, len);
                self.range(src, len);
            }
            Op::MemoryFill { dest, val, len } => {
                self.operand(len);
                self.operand(val);
                let len = length_constant(len);
                self.range(dest, len);
            }
            _ => for_each_expr_mut(o, &mut |e| self.operand(e)),
        }
        for written in o.written_locals().into_iter().flatten() {
            self.assign(written, Address::Elsewhere);
        }
    }
}

struct Flow {
    frame: u32,
    address_locals: AddressLocals,
    blocks: Vec<Block>,
    entry: Vec<Vec<Address>>,
}

impl Flow {
    fn of(ops: &mut [Op], frame: u32, locals: &[Type]) -> Flow {
        let blocks = cfg::split_basic(ops);
        let successors = cfg::successors(ops, &blocks);
        let address_locals = AddressLocals::of(ops, frame, locals.len());
        let mut entry = vec![vec![Address::Unreached; address_locals.count]; blocks.len()];
        entry[0] = vec![Address::Elsewhere; address_locals.count];
        let mut reached = vec![false; blocks.len()];
        reached[0] = true;
        let mut flow = Flow {
            frame,
            address_locals,
            blocks,
            entry,
        };
        let mut pending: Vec<usize> = vec![0];
        let mut queued = vec![false; flow.blocks.len()];
        while let Some(b) = pending.pop() {
            queued[b] = false;
            let leaving = flow.walk(ops, b, locals, Mode::Trace);
            for s in successors[b].iter().copied() {
                let mut changed = !core::mem::replace(&mut reached[s], true);
                for (known, incoming) in flow.entry[s].iter_mut().zip(&leaving) {
                    let joined = known.join(*incoming);
                    changed |= joined != *known;
                    *known = joined;
                }
                if changed && !core::mem::replace(&mut queued[s], true) {
                    pending.push(s);
                }
            }
        }
        flow
    }

    fn walk(&self, ops: &mut [Op], block: usize, locals: &[Type], mode: Mode) -> Vec<Address> {
        let mut addresses = self.entry[block].clone();
        let mut walker = Walker {
            frame: self.frame,
            address_locals: &self.address_locals,
            locals,
            addresses: &mut addresses,
            mode,
        };
        for o in &mut ops[self.blocks[block].start..self.blocks[block].end] {
            walker.op(o);
        }
        addresses
    }
}

fn promotable_slots(mut uses: Uses, first_local: u32) -> Vec<Slot> {
    uses.accesses.sort_by_key(|access| access.start);
    uses.untyped.sort_unstable();
    let mut slots: Vec<(Slot, bool)> = Vec::new();
    for access in &uses.accesses {
        let end = access.start + width(access.ty);
        match slots.last_mut() {
            Some((slot, whole)) if access.start < slot.end => {
                *whole &= access.start == slot.start && end == slot.end;
                slot.end = slot.end.max(end);
                if slot.ty != access.ty {
                    *whole &= slot.ty != MemType::V128;
                    slot.held_as = match (slot.held_as, register_type(access.ty)) {
                        (Type::F64, _) | (_, Type::F64) => Type::F64,
                        (Type::F32, _) | (_, Type::F32) => Type::F32,
                        _ if width(access.ty) == 8 => Type::I64,
                        _ => Type::I32,
                    };
                }
            }
            _ => slots.push((
                Slot {
                    start: access.start,
                    end,
                    ty: access.ty,
                    held_as: register_type(access.ty),
                    local: 0,
                },
                true,
            )),
        }
    }
    let mut promoted: Vec<Slot> = slots
        .into_iter()
        .filter(|(slot, whole)| {
            *whole
                && !uses
                    .untyped
                    .iter()
                    .any(|&(start, end)| start < slot.end && slot.start < end)
        })
        .map(|(slot, _)| slot)
        .collect();
    for (local, slot) in (first_local..).zip(&mut promoted) {
        slot.local = local;
    }
    promoted
}

pub(crate) fn promote(f: &mut Function, globals: &[ExternGlobal]) -> bool {
    let Some(FrameBinding { global: frame, .. }) = frame_binding(f, globals) else {
        return false;
    };
    let rejoins_saved_state = |o: &Op| matches!(o, Op::Setjmp { .. } | Op::GotoIndirect { .. });
    if !cfg::is_flat(&f.body) || f.body.iter().any(rejoins_saved_state) {
        return false;
    }
    let mut locals: Vec<Type> = f.params.iter().chain(f.locals.iter()).copied().collect();
    let flow = Flow::of(&mut f.body, frame, &locals);
    let mut uses = Uses::default();
    for block in 0..flow.blocks.len() {
        flow.walk(&mut f.body, block, &locals, Mode::Collect(&mut uses));
        if uses.escapes {
            return false;
        }
    }
    let slots = promotable_slots(uses, locals.len() as u32);
    if slots.is_empty() {
        return false;
    }
    locals.extend(slots.iter().map(|slot| slot.held_as));
    f.locals.extend(slots.iter().map(|slot| slot.held_as));
    for block in 0..flow.blocks.len() {
        flow.walk(&mut f.body, block, &locals, Mode::Rewrite(&slots));
    }
    true
}
