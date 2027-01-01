//! Reducible CFG native structurizer for `njvm-gpu-lower`.
//!
//! Converts reducible, call-free CFGs with uniform barriers into native structured
//! `GpuStmt::If`, `GpuStmt::Switch`, and `GpuStmt::Loop` without a top-level
//! `while (true) { switch (state) }` state machine.
//!
//! Any kernel that is irreducible, has calls/recursion/fn-pointers, has multi-exit
//! loops that cannot be cleanly structured, or has potentially divergent barriers
//! automatically returns `None` so `lower_kernel` falls back to the general Shady
//! restructurizer.

use std::collections::{BTreeMap, HashMap, HashSet};

use njvm_ir::{BinaryOp, Expr, GpuBuiltin, UnaryOp};

use crate::cfg::{succs, BasicBlock, FlatFunction, FlatOp, Terminator};
use crate::ir::{GpuExpr, GpuScalarType, GpuStmt};
use crate::lower::{coerce_expr, expr_origin, lower_flat_op, ExprLowerCtx, PtrOrigin};

/// Attempt to structurize a call-free, reducible `FlatFunction` into native
/// structured `GpuStmt`s. Returns `None` if the CFG requires the Shady fallback.
pub(crate) fn try_structurize_kernel(
    ff: &FlatFunction,
    origins: &[Vec<PtrOrigin>],
    local_base: u32,
    fn_table: &BTreeMap<u32, u32>,
) -> Option<Vec<GpuStmt>> {
    if ff.is_irreducible || ff.blocks.is_empty() {
        return None;
    }

    let n = ff.blocks.len();
    let entry = ff.entry_bb as usize;
    if entry >= n {
        return None;
    }

    // 1. Compute reachable blocks and RPO order.
    let (reachable, rpo) = compute_rpo(&ff.blocks, entry);

    // 2. Compute predecessors among reachable blocks.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &rpo {
        for v_u32 in succs(&ff.blocks[u].term) {
            let v = v_u32 as usize;
            if v < n && reachable[v] {
                preds[v].push(u);
            }
        }
    }

    // 3. Compute immediate dominators (Cooper-Harvey-Kennedy).
    let idom = compute_idom(&rpo, &preds, entry, n);

    // 4. Compute immediate post-dominators using virtual exit node `n`.
    let ipdom = compute_ipdom(&ff.blocks, &reachable, n);

    // 5. Identify natural loops via back-edges (u -> h where h dominates u).
    let mut loops: HashMap<usize, NaturalLoop> = HashMap::new();
    for &u in &rpo {
        for v_u32 in succs(&ff.blocks[u].term) {
            let h = v_u32 as usize;
            if h < n && reachable[h] && dominates(&idom, h, u) {
                let entry_loop = loops.entry(h).or_insert_with(|| NaturalLoop {
                    header: h,
                    nodes: HashSet::new(),
                    exit: None,
                    uniform: false,
                });
                entry_loop.nodes.insert(h);
                let mut work = vec![u];
                while let Some(w) = work.pop() {
                    if entry_loop.nodes.insert(w) {
                        for &p in &preds[w] {
                            if !entry_loop.nodes.contains(&p) {
                                work.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Identify pure-return subgraphs (acyclic blocks that only reach Return/Unreachable
    //    without entering any loop or containing barriers).
    let pure_return = compute_pure_return_blocks(&ff.blocks, &loops, n);

    // 7. Determine single exit for each natural loop; bail out to Shady if a loop has >1 non-return exit.
    for lp in loops.values_mut() {
        let mut exits: Vec<usize> = Vec::new();
        for &u in &lp.nodes {
            for v_u32 in succs(&ff.blocks[u].term) {
                let v = v_u32 as usize;
                if v < n && !lp.nodes.contains(&v) && !exits.contains(&v) {
                    exits.push(v);
                }
            }
        }
        let non_ret_exits: Vec<usize> =
            exits.iter().copied().filter(|&e| !pure_return[e]).collect();
        if non_ret_exits.len() > 1 {
            return None;
        }
        if non_ret_exits.len() == 1 {
            lp.exit = Some(non_ret_exits[0]);
        } else if exits.len() == 1 {
            lp.exit = Some(exits[0]);
        } else {
            lp.exit = None;
        }
    }

    // 8. Workgroup-uniformity analysis for locals and loop exit conditions.
    let uniform_locals = analyze_uniform_locals(ff, &rpo, &ipdom, n);
    for lp in loops.values_mut() {
        lp.uniform = is_loop_uniform(lp, &ff.blocks, &uniform_locals);
    }

    // 9. Structurize recursively from entry.
    let mut ctx = StructCtx {
        ff,
        origins,
        local_base,
        fn_table,
        ipdom: &ipdom,
        loops: &loops,
        pure_return: &pure_return,
        budget: n.saturating_mul(8).saturating_add(64),
    };

    let mut out = Vec::new();
    let mut active_loops: Vec<ActiveLoop> = Vec::new();
    ctx.emit_region(entry, None, &mut active_loops, None, &mut out)?;

    // 10. Safety check: if the kernel contains barriers, verify every barrier is strictly
    //     at a uniform position (never inside If/Switch/non-uniform Loop, and never after
    //     a divergent Return/Break/Continue).
    if ff.has_barriers {
        let mut uniform_gpu_locals = vec![false; (local_base as usize) + ff.local_types.len()];
        for (i, &u) in uniform_locals.iter().enumerate() {
            uniform_gpu_locals[local_base as usize + i] = u;
        }
        if !verify_structured_barriers(&out, &uniform_gpu_locals) {
            return None;
        }
    }

    Some(out)
}

#[derive(Clone, Debug)]
struct NaturalLoop {
    header: usize,
    nodes: HashSet<usize>,
    exit: Option<usize>,
    uniform: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActiveLoop {
    header: usize,
    exit: Option<usize>,
}

struct StructCtx<'a> {
    ff: &'a FlatFunction,
    origins: &'a [Vec<PtrOrigin>],
    local_base: u32,
    fn_table: &'a BTreeMap<u32, u32>,
    ipdom: &'a [Option<usize>],
    loops: &'a HashMap<usize, NaturalLoop>,
    pure_return: &'a [bool],
    budget: usize,
}

impl<'a> StructCtx<'a> {
    fn emit_region(
        &mut self,
        mut cur: usize,
        stop: Option<usize>,
        active_loops: &mut Vec<ActiveLoop>,
        mut just_entered_header: Option<usize>,
        out: &mut Vec<GpuStmt>,
    ) -> Option<()> {
        loop {
            if Some(cur) == stop {
                return Some(());
            }

            // Check if `cur` jumps back to an active loop header or exits an active loop.
            if let Some(&top) = active_loops.last() {
                if cur == top.header && just_entered_header != Some(cur) {
                    out.push(GpuStmt::Continue);
                    return Some(());
                }
                if Some(cur) == top.exit {
                    out.push(GpuStmt::Break);
                    return Some(());
                }
                // If `cur` is outside the innermost active loop (and not a pure-return block),
                // bail out to Shady (multi-level break / cross-loop jump).
                if let Some(lp) = self.loops.get(&top.header) {
                    if !lp.nodes.contains(&cur) && !self.pure_return[cur] {
                        return None;
                    }
                }
            }

            // If `cur` is a natural loop header we haven't just entered, emit a structured Loop.
            if just_entered_header != Some(cur) {
                if let Some(lp) = self.loops.get(&cur) {
                    if self.budget == 0 {
                        return None;
                    }
                    self.budget -= 1;

                    let mut loop_body = Vec::new();
                    active_loops.push(ActiveLoop {
                        header: lp.header,
                        exit: lp.exit,
                    });
                    self.emit_region(
                        lp.header,
                        None,
                        active_loops,
                        Some(lp.header),
                        &mut loop_body,
                    )?;
                    active_loops.pop();

                    // Trim redundant trailing `Continue` at the end of a loop body.
                    if matches!(loop_body.last(), Some(GpuStmt::Continue)) {
                        loop_body.pop();
                    }

                    out.push(GpuStmt::Loop {
                        uniform: lp.uniform,
                        body: loop_body,
                    });

                    if let Some(exit_bb) = lp.exit {
                        cur = exit_bb;
                        just_entered_header = None;
                        continue;
                    }
                    return Some(());
                }
            }

            just_entered_header = None;

            if self.budget == 0 {
                return None;
            }
            self.budget -= 1;

            let bb = self.ff.blocks.get(cur)?;
            let bb_origins = self.emit_bb_ops(bb, out);
            let expr_ctx = ExprLowerCtx {
                local_base: self.local_base,
                local_types: &self.ff.local_types,
                origins: &bb_origins,
                fn_table: self.fn_table,
            };

            match &bb.term {
                Terminator::Jump(target) => {
                    cur = *target as usize;
                }
                Terminator::Barrier {
                    kind,
                    scope,
                    cont_bb,
                } => {
                    out.push(GpuStmt::Barrier {
                        kind: *kind,
                        scope: *scope,
                    });
                    cur = *cont_bb as usize;
                }
                Terminator::Return(_) | Terminator::Unreachable => {
                    out.push(GpuStmt::Return);
                    return Some(());
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let t_bb = *then_bb as usize;
                    let e_bb = *else_bb as usize;
                    let (c_expr, c_ty) = expr_ctx.lower_expr(cond);
                    let c_bool = coerce_expr(c_expr, c_ty, GpuScalarType::Bool);

                    // Fast-path for loop exit / continue branches: keep the loop body flat
                    // (not nested inside `If`), which is critical for uniform barriers in loops.
                    if let Some(&top) = active_loops.last() {
                        if Some(e_bb) == top.exit && Some(t_bb) != top.exit {
                            out.push(GpuStmt::If {
                                cond: negate_bool(c_bool),
                                then_body: vec![GpuStmt::Break],
                                else_body: vec![],
                            });
                            cur = t_bb;
                            continue;
                        }
                        if Some(t_bb) == top.exit && Some(e_bb) != top.exit {
                            out.push(GpuStmt::If {
                                cond: c_bool,
                                then_body: vec![GpuStmt::Break],
                                else_body: vec![],
                            });
                            cur = e_bb;
                            continue;
                        }
                        if t_bb == top.header && e_bb != top.header {
                            out.push(GpuStmt::If {
                                cond: c_bool,
                                then_body: vec![GpuStmt::Continue],
                                else_body: vec![],
                            });
                            cur = e_bb;
                            continue;
                        }
                        if e_bb == top.header && t_bb != top.header {
                            out.push(GpuStmt::If {
                                cond: negate_bool(c_bool),
                                then_body: vec![GpuStmt::Continue],
                                else_body: vec![],
                            });
                            cur = t_bb;
                            continue;
                        }
                    }

                    let merge = self.valid_merge(cur, stop, active_loops);

                    if merge == Some(e_bb) {
                        let mut then_body = Vec::new();
                        self.emit_region(t_bb, Some(e_bb), active_loops, None, &mut then_body)?;
                        out.push(GpuStmt::If {
                            cond: c_bool,
                            then_body,
                            else_body: vec![],
                        });
                        cur = e_bb;
                        continue;
                    }
                    if merge == Some(t_bb) {
                        let mut else_body = Vec::new();
                        self.emit_region(e_bb, Some(t_bb), active_loops, None, &mut else_body)?;
                        out.push(GpuStmt::If {
                            cond: negate_bool(c_bool),
                            then_body: else_body,
                            else_body: vec![],
                        });
                        cur = t_bb;
                        continue;
                    }

                    let arm_stop = merge.or(stop);
                    let mut then_body = Vec::new();
                    let mut else_body = Vec::new();
                    self.emit_region(t_bb, arm_stop, active_loops, None, &mut then_body)?;
                    self.emit_region(e_bb, arm_stop, active_loops, None, &mut else_body)?;
                    out.push(GpuStmt::If {
                        cond: c_bool,
                        then_body,
                        else_body,
                    });

                    if let Some(m) = merge {
                        cur = m;
                        continue;
                    }
                    return Some(());
                }
                Terminator::BrTable {
                    index,
                    targets,
                    default,
                } => {
                    let (idx_e, idx_ty) = expr_ctx.lower_expr(index);
                    let idx_u32 = coerce_expr(idx_e, idx_ty, GpuScalarType::U32);
                    let merge = self.valid_merge(cur, stop, active_loops);
                    let arm_stop = merge.or(stop);

                    let mut cases = Vec::with_capacity(targets.len());
                    for (i, &t) in targets.iter().enumerate() {
                        let mut body = Vec::new();
                        self.emit_region(t as usize, arm_stop, active_loops, None, &mut body)?;
                        cases.push((i as u32, body));
                    }
                    let mut def_body = Vec::new();
                    self.emit_region(
                        *default as usize,
                        arm_stop,
                        active_loops,
                        None,
                        &mut def_body,
                    )?;

                    out.push(GpuStmt::Switch {
                        scrutinee: idx_u32,
                        cases,
                        default: def_body,
                    });

                    if let Some(m) = merge {
                        cur = m;
                        continue;
                    }
                    return Some(());
                }
                Terminator::Call { .. } | Terminator::CallIndirect { .. } => {
                    return None;
                }
            }
        }
    }

    fn valid_merge(
        &self,
        cur: usize,
        stop: Option<usize>,
        active_loops: &[ActiveLoop],
    ) -> Option<usize> {
        let m = self.ipdom.get(cur).copied().flatten()?;
        if Some(m) == stop {
            return None;
        }
        if let Some(&top) = active_loops.last() {
            if let Some(lp) = self.loops.get(&top.header) {
                if !lp.nodes.contains(&m) && Some(m) != top.exit {
                    return None;
                }
            }
        }
        Some(m)
    }

    fn emit_bb_ops(&self, bb: &BasicBlock, out: &mut Vec<GpuStmt>) -> Vec<PtrOrigin> {
        let mut bb_origins = self.origins[bb.id as usize].clone();
        for op in &bb.ops {
            {
                let expr_ctx = ExprLowerCtx {
                    local_base: self.local_base,
                    local_types: &self.ff.local_types,
                    origins: &bb_origins,
                    fn_table: self.fn_table,
                };
                lower_flat_op(op, &expr_ctx, out);
            }
            if let FlatOp::LocalSet { idx, val } = op {
                let o = expr_origin(val, &bb_origins);
                if (*idx as usize) < bb_origins.len() {
                    bb_origins[*idx as usize] = o;
                }
            }
        }
        bb_origins
    }
}

fn negate_bool(e: GpuExpr) -> GpuExpr {
    match e {
        GpuExpr::BoolConst(b) => GpuExpr::BoolConst(!b),
        GpuExpr::Unary {
            op: UnaryOp::Not,
            val,
            ty: GpuScalarType::Bool,
        } => *val,
        GpuExpr::Binary {
            op,
            lhs,
            rhs,
            op_ty,
            res_ty: GpuScalarType::Bool,
        } if !op_ty.is_float() => {
            let inv = match op {
                BinaryOp::Eq => Some(BinaryOp::Ne),
                BinaryOp::Ne => Some(BinaryOp::Eq),
                BinaryOp::Lt => Some(BinaryOp::Ge),
                BinaryOp::Le => Some(BinaryOp::Gt),
                BinaryOp::Gt => Some(BinaryOp::Le),
                BinaryOp::Ge => Some(BinaryOp::Lt),
                _ => None,
            };
            if let Some(inv_op) = inv {
                GpuExpr::Binary {
                    op: inv_op,
                    lhs,
                    rhs,
                    op_ty,
                    res_ty: GpuScalarType::Bool,
                }
            } else {
                GpuExpr::Unary {
                    op: UnaryOp::Not,
                    val: Box::new(GpuExpr::Binary {
                        op,
                        lhs,
                        rhs,
                        op_ty,
                        res_ty: GpuScalarType::Bool,
                    }),
                    ty: GpuScalarType::Bool,
                }
            }
        }
        other => GpuExpr::Unary {
            op: UnaryOp::Not,
            val: Box::new(other),
            ty: GpuScalarType::Bool,
        },
    }
}

fn compute_rpo(blocks: &[BasicBlock], entry: usize) -> (Vec<bool>, Vec<usize>) {
    let n = blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);

    fn dfs(u: usize, blocks: &[BasicBlock], visited: &mut [bool], postorder: &mut Vec<usize>) {
        if u >= blocks.len() || visited[u] {
            return;
        }
        visited[u] = true;
        for v in succs(&blocks[u].term) {
            dfs(v as usize, blocks, visited, postorder);
        }
        postorder.push(u);
    }

    dfs(entry, blocks, &mut visited, &mut postorder);
    postorder.reverse();
    (visited, postorder)
}

fn compute_idom(rpo: &[usize], preds: &[Vec<usize>], entry: usize, n: usize) -> Vec<Option<usize>> {
    let mut rpo_num = vec![usize::MAX; n];
    for (idx, &b) in rpo.iter().enumerate() {
        rpo_num[b] = idx;
    }

    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[entry] = Some(entry);

    let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = idom[b1].unwrap();
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = idom[b2].unwrap();
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom),
                    });
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        match idom.get(b).copied().flatten() {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
}

fn compute_ipdom(blocks: &[BasicBlock], reachable: &[bool], n: usize) -> Vec<Option<usize>> {
    let vexit = n;
    let total = n + 1;
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];

    for u in 0..n {
        if !reachable[u] {
            continue;
        }
        let s = succs(&blocks[u].term);
        if s.is_empty() {
            rev_succs[vexit].push(u);
            rev_preds[u].push(vexit);
        } else {
            for v_u32 in s {
                let v = v_u32 as usize;
                if v < n && reachable[v] {
                    rev_succs[v].push(u);
                    rev_preds[u].push(v);
                }
            }
        }
    }

    let mut vis = vec![false; total];
    let mut post = Vec::with_capacity(total);
    fn dfs_rev(u: usize, rev_succs: &[Vec<usize>], vis: &mut [bool], post: &mut Vec<usize>) {
        if vis[u] {
            return;
        }
        vis[u] = true;
        for &v in &rev_succs[u] {
            dfs_rev(v, rev_succs, vis, post);
        }
        post.push(u);
    }
    dfs_rev(vexit, &rev_succs, &mut vis, &mut post);
    post.reverse();

    let mut rpo_num = vec![usize::MAX; total];
    for (idx, &b) in post.iter().enumerate() {
        rpo_num[b] = idx;
    }

    let mut ipdom_all: Vec<Option<usize>> = vec![None; total];
    ipdom_all[vexit] = Some(vexit);

    let intersect = |mut b1: usize, mut b2: usize, dom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = dom[b1].unwrap();
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = dom[b2].unwrap();
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post {
            if b == vexit {
                continue;
            }
            let mut new_dom: Option<usize> = None;
            for &p in &rev_preds[b] {
                if ipdom_all[p].is_some() {
                    new_dom = Some(match new_dom {
                        None => p,
                        Some(cur) => intersect(p, cur, &ipdom_all),
                    });
                }
            }
            if new_dom != ipdom_all[b] {
                ipdom_all[b] = new_dom;
                changed = true;
            }
        }
    }

    ipdom_all[..n]
        .iter()
        .map(|&d| d.filter(|&x| x != vexit))
        .collect()
}

fn compute_pure_return_blocks(
    blocks: &[BasicBlock],
    loops: &HashMap<usize, NaturalLoop>,
    n: usize,
) -> Vec<bool> {
    let mut in_any_loop = vec![false; n];
    for lp in loops.values() {
        for &u in &lp.nodes {
            in_any_loop[u] = true;
        }
    }
    let mut pure = vec![false; n];
    for _ in 0..n.min(16) {
        let mut changed = false;
        for u in 0..n {
            if pure[u] || in_any_loop[u] {
                continue;
            }
            let ok = match &blocks[u].term {
                Terminator::Return(_) | Terminator::Unreachable => true,
                Terminator::Jump(t) => (*t as usize) < n && pure[*t as usize],
                _ => false,
            };
            if ok {
                pure[u] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    pure
}

fn expr_is_uniform_ir(e: &Expr, uniform_locals: &[bool]) -> bool {
    match e {
        Expr::Const { .. } | Expr::GpuSharedAddr(_) | Expr::FuncAddr(_) => true,
        Expr::LocalGet(i) => uniform_locals.get(*i as usize).copied().unwrap_or(false),
        Expr::GpuBuiltin(b) => matches!(
            b,
            GpuBuiltin::WorkgroupIdX
                | GpuBuiltin::WorkgroupIdY
                | GpuBuiltin::WorkgroupIdZ
                | GpuBuiltin::WorkgroupSizeX
                | GpuBuiltin::WorkgroupSizeY
                | GpuBuiltin::WorkgroupSizeZ
                | GpuBuiltin::NumWorkgroupsX
                | GpuBuiltin::NumWorkgroupsY
                | GpuBuiltin::NumWorkgroupsZ
                | GpuBuiltin::SubgroupSize
        ),
        Expr::Binary { lhs, rhs, .. } => {
            expr_is_uniform_ir(lhs, uniform_locals) && expr_is_uniform_ir(rhs, uniform_locals)
        }
        Expr::Unary { val, .. } | Expr::Convert { val, .. } | Expr::Bitcast { val, .. } => {
            expr_is_uniform_ir(val, uniform_locals)
        }
        Expr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_is_uniform_ir(cond, uniform_locals)
                && expr_is_uniform_ir(then_val, uniform_locals)
                && expr_is_uniform_ir(else_val, uniform_locals)
        }
        _ => false,
    }
}

fn analyze_uniform_locals(
    ff: &FlatFunction,
    rpo: &[usize],
    ipdom: &[Option<usize>],
    n: usize,
) -> Vec<bool> {
    let nloc = ff.local_types.len();
    let mut uniform = vec![true; nloc];
    let mut bb_divergent = vec![false; n];

    for _ in 0..16 {
        let mut changed = false;

        for &u in rpo {
            let is_div_branch = match &ff.blocks[u].term {
                Terminator::Branch { cond, .. } => !expr_is_uniform_ir(cond, &uniform),
                Terminator::BrTable { index, .. } => !expr_is_uniform_ir(index, &uniform),
                _ => false,
            };
            if is_div_branch || bb_divergent[u] {
                let stop = ipdom[u];
                for v_u32 in succs(&ff.blocks[u].term) {
                    let v = v_u32 as usize;
                    if v < n && Some(v) != stop && !bb_divergent[v] {
                        bb_divergent[v] = true;
                        changed = true;
                    }
                }
            }
        }

        for &u in rpo {
            for op in &ff.blocks[u].ops {
                match op {
                    FlatOp::LocalSet { idx, val } => {
                        let i = *idx as usize;
                        if i < nloc
                            && uniform[i]
                            && (bb_divergent[u] || !expr_is_uniform_ir(val, &uniform))
                        {
                            uniform[i] = false;
                            changed = true;
                        }
                    }
                    FlatOp::Atomic { dest: Some(d), .. } | FlatOp::VolatileLoad { dst: d, .. } => {
                        let i = *d as usize;
                        if i < nloc && uniform[i] {
                            uniform[i] = false;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        if !changed {
            break;
        }
    }

    uniform
}

fn is_loop_uniform(lp: &NaturalLoop, blocks: &[BasicBlock], uniform_locals: &[bool]) -> bool {
    for &u in &lp.nodes {
        match &blocks[u].term {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let t_exits = !lp.nodes.contains(&(*then_bb as usize));
                let e_exits = !lp.nodes.contains(&(*else_bb as usize));
                if (t_exits || e_exits) && !expr_is_uniform_ir(cond, uniform_locals) {
                    return false;
                }
            }
            Terminator::BrTable {
                index,
                targets,
                default,
            } => {
                let any_exits = !lp.nodes.contains(&(*default as usize))
                    || targets.iter().any(|&t| !lp.nodes.contains(&(t as usize)));
                if any_exits && !expr_is_uniform_ir(index, uniform_locals) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn expr_is_uniform_gpu(e: &GpuExpr, uniform_locals: &[bool]) -> bool {
    match e {
        GpuExpr::Const { .. } | GpuExpr::BoolConst(_) | GpuExpr::ParamGet(_) => true,
        GpuExpr::LocalGet(i) => uniform_locals.get(*i as usize).copied().unwrap_or(false),
        GpuExpr::Builtin(b) => matches!(
            b,
            GpuBuiltin::WorkgroupIdX
                | GpuBuiltin::WorkgroupIdY
                | GpuBuiltin::WorkgroupIdZ
                | GpuBuiltin::WorkgroupSizeX
                | GpuBuiltin::WorkgroupSizeY
                | GpuBuiltin::WorkgroupSizeZ
                | GpuBuiltin::NumWorkgroupsX
                | GpuBuiltin::NumWorkgroupsY
                | GpuBuiltin::NumWorkgroupsZ
                | GpuBuiltin::SubgroupSize
        ),
        GpuExpr::Binary { lhs, rhs, .. } => {
            expr_is_uniform_gpu(lhs, uniform_locals) && expr_is_uniform_gpu(rhs, uniform_locals)
        }
        GpuExpr::Unary { val, .. }
        | GpuExpr::Convert { val, .. }
        | GpuExpr::Bitcast { val, .. } => expr_is_uniform_gpu(val, uniform_locals),
        GpuExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            expr_is_uniform_gpu(cond, uniform_locals)
                && expr_is_uniform_gpu(then_val, uniform_locals)
                && expr_is_uniform_gpu(else_val, uniform_locals)
        }
        _ => false,
    }
}

fn stmts_contain_exit(stmts: &[GpuStmt]) -> bool {
    for s in stmts {
        match s {
            GpuStmt::Return | GpuStmt::Break | GpuStmt::Continue => return true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_contain_exit(then_body) || stmts_contain_exit(else_body) {
                    return true;
                }
            }
            GpuStmt::Switch { cases, default, .. } => {
                if cases.iter().any(|(_, b)| stmts_contain_exit(b)) || stmts_contain_exit(default) {
                    return true;
                }
            }
            GpuStmt::Loop { body, .. } if stmts_contain_return(body) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn stmts_contain_return(stmts: &[GpuStmt]) -> bool {
    for s in stmts {
        match s {
            GpuStmt::Return => return true,
            GpuStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_contain_return(then_body) || stmts_contain_return(else_body) {
                    return true;
                }
            }
            GpuStmt::Switch { cases, default, .. } => {
                if cases.iter().any(|(_, b)| stmts_contain_return(b))
                    || stmts_contain_return(default)
                {
                    return true;
                }
            }
            GpuStmt::Loop { body, .. } if stmts_contain_return(body) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn verify_structured_barriers(stmts: &[GpuStmt], uniform_locals: &[bool]) -> bool {
    fn walk(
        stmts: &[GpuStmt],
        uniform_locals: &[bool],
        in_uniform: bool,
        divergent_exited: &mut bool,
    ) -> bool {
        for s in stmts {
            match s {
                GpuStmt::Barrier { .. } => {
                    if !in_uniform || *divergent_exited {
                        return false;
                    }
                }
                GpuStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let cond_uniform = expr_is_uniform_gpu(cond, uniform_locals);
                    let branch_uniform = in_uniform && cond_uniform && !*divergent_exited;
                    let mut dummy1 = *divergent_exited;
                    let mut dummy2 = *divergent_exited;
                    if !walk(then_body, uniform_locals, branch_uniform, &mut dummy1)
                        || !walk(else_body, uniform_locals, branch_uniform, &mut dummy2)
                    {
                        return false;
                    }
                    if !cond_uniform
                        && (stmts_contain_exit(then_body) || stmts_contain_exit(else_body))
                    {
                        *divergent_exited = true;
                    }
                }
                GpuStmt::Switch {
                    scrutinee,
                    cases,
                    default,
                } => {
                    let scr_uniform = expr_is_uniform_gpu(scrutinee, uniform_locals);
                    let branch_uniform = in_uniform && scr_uniform && !*divergent_exited;
                    for (_, b) in cases {
                        let mut d = *divergent_exited;
                        if !walk(b, uniform_locals, branch_uniform, &mut d) {
                            return false;
                        }
                        if !scr_uniform && stmts_contain_exit(b) {
                            *divergent_exited = true;
                        }
                    }
                    let mut d = *divergent_exited;
                    if !walk(default, uniform_locals, branch_uniform, &mut d) {
                        return false;
                    }
                    if !scr_uniform && stmts_contain_exit(default) {
                        *divergent_exited = true;
                    }
                }
                GpuStmt::Loop { uniform, body } => {
                    let loop_uniform = in_uniform && *uniform && !*divergent_exited;
                    let mut body_div_exit = false;
                    if !walk(body, uniform_locals, loop_uniform, &mut body_div_exit) {
                        return false;
                    }
                    if (!*uniform || body_div_exit) && stmts_contain_return(body) {
                        *divergent_exited = true;
                    }
                }
                _ => {}
            }
        }
        true
    }

    let mut div = false;
    walk(stmts, uniform_locals, true, &mut div)
}
