//! Value propagation over NJVM-IR locals.
//!
//! What is known about a local (a constant, another local holding the same
//! value, or the expression computed into it) flows along the control-flow
//! graph and is kept where every way in agrees. Reads of a known value are
//! replaced, and an expression already held by a local is read, not computed
//! again.
//!
//! What a load or store says about memory only flows into a block with one way
//! in, so a loop that polls memory reads it on every iteration. Locals are not
//! addressable in NJVM-IR, so a store can never alias one.

use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use core::hash::{Hash, Hasher};

use super::cfg;
use super::fold;
use super::frame::{loaded_type, type_of, width};
use super::liveness::{self, LocalSet};
use crate::collections::{vec, Vec};
use crate::computed_goto::{
    child_bodies, child_bodies_mut, for_each_expr, for_each_expr_mut, visit_expr,
};
use crate::expr::Expr;
use crate::module::Function;
use crate::op::Op;
use crate::types::{BinaryOp, ConstVal, MemType, Type};

const MAX_REMEMBERED_MEMORY: usize = 16;
const WORTH_KEEPING_ACROSS_BLOCKS: usize = 5;

#[derive(Clone, PartialEq)]
enum Fact {
    Const(ConstVal),
    Alias(u32),
    Computed(Rc<Expr>),
}

#[derive(Clone, PartialEq)]
struct MemoryFact {
    ty: MemType,
    base: Expr,
    offset: i64,
    value: Expr,
}

#[derive(Clone)]
struct EntryFacts {
    locals: Vec<(u32, Fact)>,
    memory: Vec<MemoryFact>,
}

struct Facts<'a> {
    types: &'a [Type],
    known: Vec<Option<Fact>>,
    mentioned_by: Vec<Vec<u32>>,
    holders: Option<BTreeMap<u64, Vec<u32>>>,
    recorded: Vec<u32>,
    memory: Vec<MemoryFact>,
}

struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn hash_of(e: &Expr) -> u64 {
    let mut hasher = Fnv(0xcbf2_9ce4_8422_2325);
    e.hash(&mut hasher);
    hasher.finish()
}

fn mentions(e: &Expr, local: u32) -> bool {
    let mut found = false;
    visit_expr(
        e,
        &mut |x| {
            found |= matches!(x, Expr::LocalGet(i) | Expr::LocalTee { idx: i, .. } if *i == local)
        },
    );
    found
}

impl Fact {
    fn mentions(&self, local: u32) -> bool {
        match self {
            Fact::Const(_) => false,
            Fact::Alias(root) => *root == local,
            Fact::Computed(e) => mentions(e, local),
        }
    }
}

impl MemoryFact {
    fn mentions(&self, local: u32) -> bool {
        mentions(&self.base, local) || mentions(&self.value, local)
    }

    fn survives_store_to(&self, base: &Expr, start: i64, end: i64) -> bool {
        if self.base == *base {
            return end <= self.offset || self.offset + width(self.ty) <= start;
        }
        matches!(
            (&self.base, base),
            (Expr::ExternGlobalAddr(_), Expr::ExternGlobalAddr(_))
        )
    }
}

impl<'a> Facts<'a> {
    fn for_rewriting(types: &'a [Type]) -> Self {
        Facts {
            holders: Some(BTreeMap::new()),
            ..Self::for_tracing(types)
        }
    }

    fn for_tracing(types: &'a [Type]) -> Self {
        Facts {
            types,
            known: vec![None; types.len()],
            mentioned_by: vec![Vec::new(); types.len()],
            holders: None,
            recorded: Vec::new(),
            memory: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for local in core::mem::take(&mut self.recorded) {
            match self.known[local as usize].take() {
                Some(Fact::Alias(root)) => self.mentioned_by[root as usize].clear(),
                Some(Fact::Computed(e)) => visit_expr(&e, &mut |x| {
                    if let Expr::LocalGet(i) = x {
                        self.mentioned_by[*i as usize].clear();
                    }
                }),
                Some(Fact::Const(_)) | None => {}
            }
        }
        if let Some(holders) = &mut self.holders {
            holders.clear();
        }
        self.memory.clear();
    }

    fn enter(&mut self, facts: &EntryFacts) {
        self.clear();
        for (local, fact) in facts.locals.iter() {
            self.record(*local, fact.clone());
        }
        self.memory.extend(facts.memory.iter().cloned());
    }

    fn leaving(&self, live: &LocalSet) -> EntryFacts {
        let mut locals: Vec<(u32, Fact)> = self
            .recorded
            .iter()
            .filter(|local| live.contains(**local))
            .filter_map(|local| {
                let fact = self.known[*local as usize].clone()?;
                let kept = match &fact {
                    Fact::Const(_) | Fact::Alias(_) => true,
                    Fact::Computed(e) => {
                        is_free_view(e)
                            || is_address_of_field(e)
                            || names_a_function(e)
                            || size(e) >= WORTH_KEEPING_ACROSS_BLOCKS
                    }
                };
                kept.then_some((*local, fact))
            })
            .collect();
        locals.sort_unstable_by_key(|(local, _)| *local);
        locals.dedup_by_key(|(local, _)| *local);
        EntryFacts {
            locals,
            memory: self.memory.clone(),
        }
    }

    fn get(&self, local: u32) -> Option<&Fact> {
        self.known.get(local as usize)?.as_ref()
    }

    fn forget(&mut self, local: u32) {
        let Some(known) = self.known.get_mut(local as usize) else {
            return;
        };
        *known = None;
        for other in core::mem::take(&mut self.mentioned_by[local as usize]) {
            let fact = &mut self.known[other as usize];
            if fact.as_ref().is_some_and(|fact| fact.mentions(local)) {
                *fact = None;
            }
        }
        self.memory.retain(|fact| !fact.mentions(local));
    }

    fn record(&mut self, local: u32, fact: Fact) {
        if local as usize >= self.known.len() {
            return;
        }
        match &fact {
            Fact::Const(_) => {}
            Fact::Alias(root) => self.mentioned_by[*root as usize].push(local),
            Fact::Computed(e) => {
                visit_expr(e, &mut |x| {
                    if let Expr::LocalGet(i) = x {
                        self.mentioned_by[*i as usize].push(local);
                    }
                });
                if let Some(holders) = &mut self.holders {
                    holders.entry(hash_of(e)).or_default().push(local);
                }
            }
        }
        self.known[local as usize] = Some(fact);
        self.recorded.push(local);
    }

    fn holder_of(&self, e: &Expr) -> Option<u32> {
        let holds =
            |local: &&u32| matches!(self.get(**local), Some(Fact::Computed(held)) if **held == *e);
        let holders = self.holders.as_ref()?;
        holders.get(&hash_of(e))?.iter().find(holds).copied()
    }

    fn value_in_memory(&self, ty: MemType, ptr: &Expr, offset: u32) -> Option<&Expr> {
        let (base, start) = address(ptr, offset);
        self.memory
            .iter()
            .find(|fact| fact.ty == ty && fact.offset == start && fact.base == *base)
            .map(|fact| &fact.value)
    }

    fn remember_memory(&mut self, ty: MemType, ptr: &Expr, offset: u32, value: Expr) {
        let (base, offset) = address(ptr, offset);
        if !(is_pure(base) && is_memory_free(base)) {
            return;
        }
        if self.memory.len() == MAX_REMEMBERED_MEMORY {
            self.memory.remove(0);
        }
        self.memory.push(MemoryFact {
            ty,
            base: base.clone(),
            offset,
            value,
        });
    }

    fn assign(&mut self, local: u32, val: &Expr, reuse: bool) {
        let fact = match val {
            Expr::Const { val, .. } => Some(Fact::Const(*val)),
            Expr::LocalGet(from) if *from == local => return,
            Expr::LocalGet(from) => Some(match self.get(*from) {
                Some(fact @ (Fact::Const(_) | Fact::Alias(_))) => fact.clone(),
                _ => Fact::Alias(*from),
            }),
            _ if is_free_view(val)
                || names_a_function(val)
                || (reuse && is_pure(val) && is_memory_free(val)) =>
            {
                Some(Fact::Computed(Rc::new(val.clone())))
            }
            _ => None,
        };
        self.forget(local);
        if let Some(fact) = fact.filter(|fact| !fact.mentions(local)) {
            self.record(local, fact);
        }
    }

    fn after(&mut self, o: &Op, reuse: bool) {
        let mut calls = false;
        for_each_expr(o, &mut |e| {
            visit_expr(e, &mut |x| match x {
                Expr::LocalTee { idx, .. } => self.forget(*idx),
                Expr::Call { .. }
                | Expr::CallIndirect { .. }
                | Expr::CallC { .. }
                | Expr::CallCIndirect { .. }
                | Expr::MemoryGrow { .. } => calls = true,
                _ => {}
            })
        });
        match o {
            Op::Store {
                ty,
                ptr,
                val,
                offset,
                ..
            } if !calls => {
                let (base, start) = address(ptr, *offset);
                let end = start + width(*ty);
                self.memory
                    .retain(|fact| fact.survives_store_to(base, start, end));
                let reads_back = is_plain_value(val)
                    && width(*ty) >= 4
                    && type_of(val, self.types) == Some(loaded_type(*ty));
                if reuse && reads_back {
                    self.remember_memory(*ty, ptr, *offset, val.clone());
                }
            }
            _ if calls || clobbers_memory(o) => self.memory.clear(),
            _ => {}
        }
        match o {
            Op::LocalSet { idx, val } => {
                self.assign(*idx, val, reuse);
                if let Expr::Load {
                    ty, ptr, offset, ..
                } = val
                {
                    if reuse && !calls && !mentions(ptr, *idx) {
                        self.remember_memory(*ty, ptr, *offset, Expr::LocalGet(*idx));
                    }
                }
            }
            _ => {
                for written in o.written_locals().into_iter().flatten() {
                    self.forget(written);
                }
            }
        }
    }
}

fn address(ptr: &Expr, offset: u32) -> (&Expr, i64) {
    let offset = i64::from(offset);
    match ptr {
        Expr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ty: Type::Ptr,
        } => match &**rhs {
            Expr::Const {
                val: ConstVal::I64(by),
                ..
            } => (lhs, offset.wrapping_add(*by)),
            _ => (ptr, offset),
        },
        _ => (ptr, offset),
    }
}

fn size(e: &Expr) -> usize {
    let mut nodes = 0;
    visit_expr(e, &mut |x| {
        nodes += match x {
            Expr::Binary {
                op: BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem,
                ..
            } => WORTH_KEEPING_ACROSS_BLOCKS,
            _ => 1,
        }
    });
    nodes
}

fn is_same_width_convert(from: Type, to: Type) -> bool {
    let bits = |ty| fold::int_bits(ty).filter(|bits| *bits >= 32);
    bits(from).is_some() && bits(from) == bits(to)
}

fn constant_bits(e: &Expr, ty: Type) -> Option<u64> {
    let (_, val) = fold::as_const(e)?;
    fold::read_int(val, ty)
}

fn is_plain_value(e: &Expr) -> bool {
    match e {
        Expr::Const { .. } | Expr::LocalGet(_) => true,
        Expr::Convert { from, to, val } => {
            is_same_width_convert(*from, *to) && matches!(**val, Expr::LocalGet(_))
        }
        _ => false,
    }
}

fn is_free_view(e: &Expr) -> bool {
    matches!(e, Expr::Convert { .. }) && is_plain_value(e)
}

fn names_a_function(e: &Expr) -> bool {
    matches!(e, Expr::FuncAddr(_))
}

fn is_address_of_field(e: &Expr) -> bool {
    match e {
        Expr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ty: Type::Ptr,
        } => {
            matches!(**rhs, Expr::Const { .. })
                && (is_plain_value(lhs) || matches!(**lhs, Expr::ExternGlobalAddr(_)))
        }
        _ => false,
    }
}

pub(crate) fn is_pure(e: &Expr) -> bool {
    let mut pure = true;
    visit_expr(e, &mut |x| {
        pure &= !matches!(
            x,
            Expr::Load { .. }
                | Expr::SimdLoadExt { .. }
                | Expr::SimdLoadLane { .. }
                | Expr::LocalTee { .. }
                | Expr::MemoryGrow { .. }
                | Expr::Call { .. }
                | Expr::CallIndirect { .. }
                | Expr::CallC { .. }
                | Expr::CallCIndirect { .. }
        )
    });
    pure
}

pub(crate) fn is_memory_free(e: &Expr) -> bool {
    let mut free = true;
    visit_expr(e, &mut |x| {
        free &= !matches!(
            x,
            Expr::Load { .. }
                | Expr::SimdLoadExt { .. }
                | Expr::SimdLoadLane { .. }
                | Expr::GlobalGet(_)
                | Expr::MemorySize
        )
    });
    free
}

/// Can this statement change memory, ending knowledge taken from it?
pub(crate) fn clobbers_memory(o: &Op) -> bool {
    matches!(
        o,
        Op::Store { .. }
            | Op::SimdStoreLane { .. }
            | Op::Call { .. }
            | Op::CallIndirect { .. }
            | Op::CallC { .. }
            | Op::CallCIndirect { .. }
            | Op::MemoryCopy { .. }
            | Op::MemoryFill { .. }
            | Op::MemoryInit { .. }
            | Op::MemoryGrow { .. }
            | Op::Atomic { .. }
            | Op::VolatileLoad { .. }
            | Op::VolatileStore { .. }
            | Op::Alloca { .. }
            | Op::StackSave { .. }
            | Op::StackRestore { .. }
            | Op::GpuBarrier { .. }
            | Op::Setjmp { .. }
            | Op::Longjmp { .. }
            | Op::Await { .. }
            | Op::Throw { .. }
    )
}

struct Rewriter<'a> {
    facts: &'a Facts<'a>,
    reads_memory_first: bool,
}

impl Rewriter<'_> {
    fn expr(&self, e: &mut Expr) -> bool {
        if let Expr::LocalGet(i) = e {
            let replacement = match self.facts.get(*i) {
                Some(Fact::Const(val)) => Expr::Const {
                    ty: self.facts.types[*i as usize],
                    val: *val,
                },
                Some(Fact::Alias(root)) => Expr::LocalGet(*root),
                Some(Fact::Computed(held)) if is_free_view(held) => (**held).clone(),
                _ => return false,
            };
            *e = replacement;
            return true;
        }
        let mut changed = false;
        match e {
            Expr::Load { ptr, .. } => changed |= self.held_as(ptr, is_address_of_field),
            Expr::CallCIndirect { callee, .. } => changed |= self.held_as(callee, names_a_function),
            _ => {}
        }
        e.visit_operands_mut(&mut |operand| changed |= self.expr(operand));
        if let Some(original) = self.before_round_trip(e) {
            *e = original;
            return true;
        }
        if let Some(simpler) = self
            .decided_by_set_bits(e)
            .or_else(|| self.before_tagging(e))
        {
            *e = simpler;
            return true;
        }
        if let Expr::Load {
            ty, ptr, offset, ..
        } = e
        {
            if self.reads_memory_first {
                if let Some(value) = self.facts.value_in_memory(*ty, ptr, *offset) {
                    *e = value.clone();
                    return true;
                }
            }
        }
        changed
    }

    fn held<'e>(&'e self, e: &'e Expr) -> &'e Expr {
        match e {
            Expr::LocalGet(i) => match self.facts.get(*i) {
                Some(Fact::Computed(held)) => held,
                _ => e,
            },
            _ => e,
        }
    }

    fn always_set_bits(&self, e: &Expr) -> u64 {
        match self.held(e) {
            Expr::Binary {
                op: BinaryOp::Or,
                rhs,
                ty,
                ..
            } => constant_bits(rhs, *ty).unwrap_or(0),
            Expr::Convert { from, to, val } if is_same_width_convert(*from, *to) => {
                match self.held(val) {
                    Expr::Binary {
                        op: BinaryOp::Or,
                        rhs,
                        ty,
                        ..
                    } => constant_bits(rhs, *ty).unwrap_or(0),
                    _ => 0,
                }
            }
            _ => 0,
        }
    }

    fn decided_by_set_bits(&self, e: &Expr) -> Option<Expr> {
        let Expr::Binary { op, lhs, rhs, ty } = e else {
            return None;
        };
        match op {
            BinaryOp::And if is_pure(lhs) => {
                let mask = constant_bits(rhs, *ty)?;
                (mask & !self.always_set_bits(lhs) == 0).then(|| (**rhs).clone())
            }
            BinaryOp::Eq | BinaryOp::Ne if is_pure(lhs) && constant_bits(rhs, *ty)? == 0 => {
                let Expr::Binary {
                    op: BinaryOp::And,
                    lhs: tested,
                    rhs: mask,
                    ty,
                } = self.held(lhs)
                else {
                    return None;
                };
                let mask = constant_bits(mask, *ty)?;
                (mask & self.always_set_bits(tested) != 0).then(|| Expr::Const {
                    ty: Type::I32,
                    val: ConstVal::I32(i32::from(*op == BinaryOp::Ne)),
                })
            }
            _ => None,
        }
    }

    fn before_tagging(&self, e: &Expr) -> Option<Expr> {
        let Expr::Binary {
            op: BinaryOp::Shr,
            lhs: tagged,
            rhs: by,
            ty: Type::I64,
        } = e
        else {
            return None;
        };
        let by = constant_bits(by, Type::I64).filter(|by| (1..=32).contains(by))?;
        let tagged = match self.held(tagged) {
            Expr::Convert {
                from: Type::U64,
                to: Type::I64,
                val,
            } => self.held(val),
            other => other,
        };
        let Expr::Binary {
            op: BinaryOp::Or,
            lhs: shifted,
            rhs: tag,
            ty: Type::I64 | Type::U64,
        } = tagged
        else {
            return None;
        };
        let Expr::Binary {
            op: BinaryOp::Shl,
            lhs: value,
            rhs: shifted_by,
            ty: Type::I64 | Type::U64,
        } = self.held(shifted)
        else {
            return None;
        };
        let fits = constant_bits(tag, Type::I64)? >> by == 0
            && constant_bits(shifted_by, Type::I64)? == by;
        let widened = match self.held(value) {
            Expr::Convert {
                from: Type::I64,
                to: Type::U64,
                val,
            } => self.held(val),
            other => other,
        };
        match widened {
            Expr::Convert {
                from: Type::I32,
                to: Type::I64,
                val,
            } if fits && matches!(**val, Expr::LocalGet(_)) => Some(widened.clone()),
            _ => None,
        }
    }

    fn before_round_trip(&self, e: &Expr) -> Option<Expr> {
        let Expr::Bitcast { to, val, .. } = e else {
            return None;
        };
        let Expr::LocalGet(bits) = **val else {
            return None;
        };
        match self.facts.get(bits) {
            Some(Fact::Computed(held)) => match &**held {
                Expr::Bitcast { from, val, .. } if from == to && is_plain_value(val) => {
                    Some((**val).clone())
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn held_as(&self, operand: &mut Expr, wanted: fn(&Expr) -> bool) -> bool {
        if let Expr::LocalGet(i) = operand {
            if let Some(Fact::Computed(held)) = self.facts.get(*i) {
                if wanted(held) {
                    *operand = (**held).clone();
                    return true;
                }
            }
        }
        false
    }

    fn op(&self, o: &mut Op) -> bool {
        let mut changed = false;
        match o {
            Op::Store { ptr, .. } => changed |= self.held_as(ptr, is_address_of_field),
            Op::CallCIndirect { callee, .. } | Op::ReturnCallCIndirect { callee, .. } => {
                changed |= self.held_as(callee, names_a_function);
            }
            _ => {}
        }
        for_each_expr_mut(o, &mut |e| changed |= self.expr(e));
        changed
    }
}

fn is_order_sensitive(o: &Op) -> (bool, bool) {
    let (mut assigns, mut calls) = (false, false);
    for_each_expr(o, &mut |e| {
        visit_expr(e, &mut |x| match x {
            Expr::LocalTee { .. } => assigns = true,
            Expr::Call { .. }
            | Expr::CallIndirect { .. }
            | Expr::CallC { .. }
            | Expr::CallCIndirect { .. }
            | Expr::MemoryGrow { .. } => calls = true,
            _ => {}
        })
    });
    (assigns, calls)
}

fn rewrite_op(o: &mut Op, facts: &mut Facts, reuse: bool) -> bool {
    let (assigns_inside, calls_inside) = is_order_sensitive(o);
    let mut changed = false;
    if !assigns_inside {
        let rewriter = Rewriter {
            facts,
            reads_memory_first: !calls_inside,
        };
        changed |= rewriter.op(o);
    }
    for_each_expr_mut(o, &mut |e| changed |= fold::expr(e));
    if let Op::LocalSet { idx, val } = o {
        let holder = match val {
            Expr::Const { .. } | Expr::LocalGet(_) => None,
            _ if is_free_view(val) || is_address_of_field(val) => None,
            _ if reuse && !assigns_inside => facts.holder_of(val),
            _ => None,
        };
        if let Some(holder) = holder {
            changed = true;
            *val = Expr::LocalGet(holder);
            if holder == *idx {
                return true;
            }
        }
    }
    facts.after(o, reuse);
    changed
}

fn run_nested(ops: &mut Vec<Op>, types: &[Type], reuse: bool) -> bool {
    let mut facts = Facts::for_rewriting(types);
    let mut changed = false;
    for o in ops.iter_mut() {
        if matches!(o, Op::Label { .. }) {
            facts.clear();
        }
        changed |= rewrite_op(o, &mut facts, reuse);
        let bodies = child_bodies_mut(o);
        let has_bodies = !bodies.is_empty();
        for body in bodies {
            changed |= run_nested(body, types, reuse);
        }
        if has_bodies
            || cfg::ends_transfer(o)
            || matches!(o, Op::Setjmp { .. } | Op::Longjmp { .. })
        {
            facts.clear();
        }
    }
    changed
}

fn agreed(known: &mut Option<EntryFacts>, incoming: &EntryFacts, only_way_in: bool) -> bool {
    let Some(known) = known else {
        let mut first = incoming.clone();
        if !only_way_in {
            first.memory.clear();
        }
        *known = Some(first);
        return true;
    };
    if only_way_in {
        let changed = known.locals != incoming.locals || known.memory != incoming.memory;
        *known = incoming.clone();
        return changed;
    }
    let before = known.locals.len();
    known.locals.retain(|(local, fact)| {
        incoming
            .locals
            .binary_search_by_key(local, |(local, _)| *local)
            .is_ok_and(|at| incoming.locals[at].1 == *fact)
    });
    known.locals.len() != before
}

fn run_flat(f: &mut Function, types: &[Type], reuse: bool) -> bool {
    let blocks = cfg::split_basic(&f.body);
    let successors = cfg::successors(&f.body, &blocks);
    let live_in = liveness::live_in(&f.body, &blocks, &successors, types.len());
    let mut ways_in = vec![0usize; blocks.len()];
    ways_in[0] = 1;
    for s in successors.iter().flatten() {
        ways_in[*s] += 1;
    }
    let mut entry: Vec<Option<EntryFacts>> = vec![None; blocks.len()];
    entry[0] = Some(EntryFacts {
        locals: Vec::new(),
        memory: Vec::new(),
    });
    let mut facts = Facts::for_tracing(types);
    let mut stale = vec![false; blocks.len()];
    stale[0] = true;
    while stale.contains(&true) {
        for b in 0..blocks.len() {
            let Some(known) = entry[b].as_ref().filter(|_| stale[b]) else {
                continue;
            };
            stale[b] = false;
            facts.enter(known);
            for o in &f.body[blocks[b].start..blocks[b].end] {
                facts.after(o, reuse);
                if matches!(o, Op::Setjmp { .. } | Op::Longjmp { .. }) {
                    facts.clear();
                }
            }
            for s in successors[b].iter().copied() {
                let leaving = facts.leaving(&live_in[s]);
                stale[s] |= agreed(&mut entry[s], &leaving, ways_in[s] == 1);
            }
        }
    }
    let mut facts = Facts::for_rewriting(types);
    let mut changed = false;
    for (block, known) in blocks.iter().zip(entry.iter()) {
        let Some(known) = known else { continue };
        facts.enter(known);
        for o in &mut f.body[block.start..block.end] {
            changed |= rewrite_op(o, &mut facts, reuse);
            if matches!(o, Op::Setjmp { .. } | Op::Longjmp { .. }) {
                facts.clear();
            }
        }
    }
    changed
}

pub(crate) fn name_loads(f: &mut Function) -> bool {
    if !cfg::is_flat(&f.body) {
        return false;
    }
    let mut next = (f.params.len() + f.locals.len()) as u32;
    let statements = f.body.len();
    let mut out: Vec<Op> = Vec::with_capacity(statements);
    for mut o in core::mem::take(&mut f.body) {
        if is_order_sensitive(&o) == (false, false) {
            let is_whole_value = matches!(
                o,
                Op::LocalSet {
                    val: Expr::Load { .. },
                    ..
                }
            );
            let locals = &mut f.locals;
            for_each_expr_mut(&mut o, &mut |e| {
                if is_whole_value {
                    e.visit_operands_mut(&mut |ptr| {
                        name_loads_in(ptr, &mut next, locals, &mut out)
                    });
                } else {
                    name_loads_in(e, &mut next, locals, &mut out);
                }
            });
        }
        out.push(o);
    }
    f.body = out;
    f.body.len() != statements
}

fn name_loads_in(e: &mut Expr, next: &mut u32, locals: &mut Vec<Type>, out: &mut Vec<Op>) {
    e.visit_operands_mut(&mut |operand| name_loads_in(operand, next, locals, out));
    if let Expr::Load { ty, .. } = e {
        let idx = *next;
        *next += 1;
        locals.push(loaded_type(*ty));
        let val = core::mem::replace(e, Expr::LocalGet(idx));
        out.push(Op::LocalSet { idx, val });
    }
}

fn gather_reads(ops: &[Op], counts: &mut [u32]) {
    for o in ops {
        for_each_expr(o, &mut |e| {
            visit_expr(e, &mut |x| {
                if let Expr::LocalGet(i) = x {
                    if let Some(count) = counts.get_mut(*i as usize) {
                        *count += 1;
                    }
                }
            })
        });
        for body in child_bodies(o) {
            gather_reads(body, counts);
        }
    }
}

pub(crate) fn prune(ops: &mut Vec<Op>, locals: usize) -> bool {
    let mut changed = false;
    loop {
        let mut counts = vec![0u32; locals];
        gather_reads(ops, &mut counts);
        let mut removed = false;
        let mut out: Vec<Op> = Vec::with_capacity(ops.len());
        for o in core::mem::take(ops) {
            let o = match o {
                Op::LocalSet { idx, val }
                    if counts.get(idx as usize).copied().unwrap_or(1) == 0 =>
                {
                    removed = true;
                    if is_pure(&val) && is_memory_free(&val) {
                        continue;
                    }
                    Op::Drop { val }
                }
                Op::OverflowArith {
                    op,
                    ty,
                    lhs,
                    rhs,
                    value,
                    overflowed,
                } if counts.get(overflowed as usize) == Some(&0) => {
                    removed = true;
                    Op::LocalSet {
                        idx: value,
                        val: Expr::binary(op.wrapping(), lhs, rhs, ty),
                    }
                }
                Op::Drop { val } if is_pure(&val) && is_memory_free(&val) => {
                    removed = true;
                    continue;
                }
                other => other,
            };
            out.push(o);
        }
        *ops = out;
        changed |= removed;
        if !removed {
            break;
        }
    }
    changed
}

pub(crate) fn simplify(f: &mut Function, reuse: bool) -> bool {
    let types: Vec<Type> = f.params.iter().chain(f.locals.iter()).copied().collect();
    let resumes_anywhere = |o: &Op| matches!(o, Op::GotoIndirect { .. });
    let follows_graph =
        !f.body.is_empty() && cfg::is_flat(&f.body) && !f.body.iter().any(resumes_anywhere);
    let mut changed = false;
    for _ in 0..4 {
        let round = if follows_graph {
            run_flat(f, &types, reuse) | liveness::remove_dead_stores(f)
        } else {
            run_nested(&mut f.body, &types, reuse) | prune(&mut f.body, types.len())
        };
        changed |= round;
        if !round {
            break;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;

    fn binary(op: BinaryOp, lhs: Expr, rhs: i64, ty: Type) -> Expr {
        Expr::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(Expr::Const {
                ty,
                val: ConstVal::I64(rhs),
            }),
            ty,
        }
    }

    fn convert(from: Type, to: Type, val: Expr) -> Expr {
        Expr::Convert {
            from,
            to,
            val: Box::new(val),
        }
    }

    fn tagged(value: Expr, by: i64, tag: i64) -> Expr {
        let shifted = binary(BinaryOp::Shl, value, by, Type::U64);
        binary(BinaryOp::Or, shifted, tag, Type::U64)
    }

    fn result_of(value: Type, tagged: Expr, asked: Expr, result: Type) -> Expr {
        let mut f = Function::new(vec![value], vec![result], vec![Type::U64, result]);
        f.body = vec![
            Op::LocalSet {
                idx: 1,
                val: tagged,
            },
            Op::LocalSet { idx: 2, val: asked },
            Op::Return {
                vals: vec![Expr::LocalGet(1), Expr::LocalGet(2)],
            },
        ];
        simplify(&mut f, true);
        match f.body.last() {
            Some(Op::Return { vals }) => match &vals[1] {
                Expr::LocalGet(2) => match &f.body[1] {
                    Op::LocalSet { val, .. } => val.clone(),
                    other => panic!("{other:?}"),
                },
                known => known.clone(),
            },
            other => panic!("{other:?}"),
        }
    }

    fn widened() -> Expr {
        convert(
            Type::I64,
            Type::U64,
            convert(Type::I32, Type::I64, Expr::LocalGet(0)),
        )
    }

    fn untagged(by: i64) -> Expr {
        let value = convert(Type::U64, Type::I64, Expr::LocalGet(1));
        binary(BinaryOp::Shr, value, by, Type::I64)
    }

    fn test_of(op: BinaryOp, mask: i64) -> Expr {
        let masked = binary(BinaryOp::And, Expr::LocalGet(1), mask, Type::U64);
        binary(op, masked, 0, Type::U64)
    }

    fn truth(v: i32) -> Expr {
        Expr::Const {
            ty: Type::I32,
            val: ConstVal::I32(v),
        }
    }

    #[test]
    fn a_tag_just_set_is_not_tested() {
        let ask = |asked| result_of(Type::U64, tagged(Expr::LocalGet(0), 1, 1), asked, Type::I32);
        assert_eq!(ask(test_of(BinaryOp::Ne, 1)), truth(1));
        assert_eq!(ask(test_of(BinaryOp::Eq, 3)), truth(0));
        assert!(!matches!(ask(test_of(BinaryOp::Eq, 2)), Expr::Const { .. }));
    }

    #[test]
    fn untagging_a_widened_int_gives_it_back() {
        let ask = |tagged, asked| result_of(Type::I32, tagged, asked, Type::I64);
        let value = convert(Type::I32, Type::I64, Expr::LocalGet(0));
        assert_eq!(ask(tagged(widened(), 1, 1), untagged(1)), value);
        assert_ne!(ask(tagged(widened(), 2, 1), untagged(1)), value);
        assert_ne!(ask(tagged(widened(), 1, 3), untagged(1)), value);
    }

    #[test]
    fn untagging_a_value_that_may_have_lost_its_top_bit_stays() {
        let asked = result_of(
            Type::U64,
            tagged(Expr::LocalGet(0), 1, 1),
            untagged(1),
            Type::I64,
        );
        assert!(matches!(asked, Expr::Binary { .. }), "{asked:?}");
    }

    #[test]
    fn a_decided_tag_keeps_the_call_it_is_made_from() {
        let called = Expr::Call {
            func_idx: 0,
            args: vec![],
        };
        let tested = binary(
            BinaryOp::And,
            binary(BinaryOp::Or, called, 1, Type::U64),
            1,
            Type::U64,
        );
        let mut f = Function::new(vec![], vec![Type::U64], vec![]);
        f.body = vec![Op::Return { vals: vec![tested] }];
        let before = f.body.clone();
        simplify(&mut f, true);
        assert_eq!(f.body, before);
    }
}
