//! Rewrites `Op::OverflowArith` into ordinary arithmetic and comparisons, for
//! targets without an overflow flag.

use alloc::boxed::Box;

use crate::collections::Vec;
use crate::computed_goto::child_bodies_mut;
use crate::expr::Expr;
use crate::module::{Function, Module};
use crate::op::Op;
use crate::types::{BinaryOp, ConstVal, OverflowOp, Type};

pub fn expand_module(module: &mut Module) {
    for function in &mut module.functions {
        expand_function(function);
    }
}

pub fn expand_function(function: &mut Function) {
    let mut temporaries = Temporaries {
        next: (function.params.len() + function.locals.len()) as u32,
        types: Vec::new(),
    };
    expand_body(&mut function.body, &mut temporaries);
    function.locals.extend(temporaries.types);
}

struct Temporaries {
    next: u32,
    types: Vec<Type>,
}

impl Temporaries {
    fn hold(&mut self, ty: Type, val: Expr, out: &mut Vec<Op>) -> Expr {
        let idx = self.next;
        self.next += 1;
        self.types.push(ty);
        out.push(Op::LocalSet { idx, val });
        Expr::LocalGet(idx)
    }
}

fn expand_body(body: &mut Vec<Op>, temporaries: &mut Temporaries) {
    let has_nested = |op: &mut Op| !child_bodies_mut(op).is_empty();
    if !body
        .iter_mut()
        .any(|op| matches!(op, Op::OverflowArith { .. }) || has_nested(op))
    {
        return;
    }
    for mut op in core::mem::take(body) {
        for nested in child_bodies_mut(&mut op) {
            expand_body(nested, temporaries);
        }
        let Op::OverflowArith {
            op,
            ty,
            lhs,
            rhs,
            value,
            overflowed,
        } = op
        else {
            body.push(op);
            continue;
        };
        let lhs = temporaries.hold(ty, lhs, body);
        let rhs = temporaries.hold(ty, rhs, body);
        let result = temporaries.hold(
            ty,
            Expr::binary(op.wrapping(), lhs.clone(), rhs.clone(), ty),
            body,
        );
        let flag = overflow_flag(op, ty, lhs, rhs, result.clone(), temporaries, body);
        body.push(Op::LocalSet {
            idx: value,
            val: result,
        });
        body.push(Op::LocalSet {
            idx: overflowed,
            val: flag,
        });
    }
}

fn constant(ty: Type, value: i64) -> Expr {
    let val = match ty {
        Type::I32 | Type::U32 => ConstVal::I32(value as i32),
        _ => ConstVal::I64(value),
    };
    Expr::Const { ty, val }
}

fn convert(from: Type, to: Type, val: Expr) -> Expr {
    Expr::Convert {
        from,
        to,
        val: Box::new(val),
    }
}

fn select(cond: Expr, then_val: Expr, else_val: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(cond),
        then_val: Box::new(then_val),
        else_val: Box::new(else_val),
    }
}

fn overflow_flag(
    op: OverflowOp,
    ty: Type,
    lhs: Expr,
    rhs: Expr,
    result: Expr,
    temporaries: &mut Temporaries,
    out: &mut Vec<Op>,
) -> Expr {
    let differs = |a: &Expr, b: &Expr| Expr::binary(BinaryOp::Xor, a.clone(), b.clone(), ty);
    let both_negative = |a: Expr, b: Expr| {
        Expr::binary(
            BinaryOp::Lt,
            Expr::binary(BinaryOp::And, a, b, ty),
            constant(ty, 0),
            ty,
        )
    };
    match (op, ty) {
        (OverflowOp::Add, Type::U32 | Type::U64) => Expr::binary(BinaryOp::Lt, result, lhs, ty),
        (OverflowOp::Sub, Type::U32 | Type::U64) => Expr::binary(BinaryOp::Lt, lhs, rhs, ty),
        (OverflowOp::Add, _) => both_negative(differs(&lhs, &result), differs(&rhs, &result)),
        (OverflowOp::Sub, _) => both_negative(differs(&lhs, &rhs), differs(&lhs, &result)),
        (OverflowOp::Mul, Type::I32 | Type::U32) => {
            let wide = if ty == Type::I32 {
                Type::I64
            } else {
                Type::U64
            };
            let product = Expr::binary(
                BinaryOp::Mul,
                convert(ty, wide, lhs),
                convert(ty, wide, rhs),
                wide,
            );
            Expr::binary(BinaryOp::Ne, product, convert(ty, wide, result), wide)
        }
        (OverflowOp::Mul, Type::U64) => unsigned_product_overflows(lhs, rhs, result),
        (OverflowOp::Mul, _) => {
            let negative =
                |x: &Expr| Expr::binary(BinaryOp::Lt, x.clone(), constant(Type::I64, 0), Type::I64);
            let magnitude = |x: &Expr| {
                convert(
                    Type::I64,
                    Type::U64,
                    select(
                        negative(x),
                        Expr::binary(BinaryOp::Sub, constant(Type::I64, 0), x.clone(), Type::I64),
                        x.clone(),
                    ),
                )
            };
            let lhs_magnitude = temporaries.hold(Type::U64, magnitude(&lhs), out);
            let rhs_magnitude = temporaries.hold(Type::U64, magnitude(&rhs), out);
            let product = temporaries.hold(
                Type::U64,
                Expr::binary(
                    BinaryOp::Mul,
                    lhs_magnitude.clone(),
                    rhs_magnitude.clone(),
                    Type::U64,
                ),
                out,
            );
            let signs_differ =
                Expr::binary(BinaryOp::Ne, negative(&lhs), negative(&rhs), Type::I32);
            let greatest_magnitude = Expr::binary(
                BinaryOp::Add,
                constant(Type::U64, i64::MAX),
                convert(Type::I32, Type::U64, signs_differ),
                Type::U64,
            );
            Expr::binary(
                BinaryOp::Or,
                unsigned_product_overflows(lhs_magnitude, rhs_magnitude, product.clone()),
                Expr::binary(BinaryOp::Gt, product, greatest_magnitude, Type::U64),
                Type::I32,
            )
        }
    }
}

fn unsigned_product_overflows(lhs: Expr, rhs: Expr, product: Expr) -> Expr {
    let rhs_is_zero = Expr::binary(BinaryOp::Eq, rhs.clone(), constant(Type::U64, 0), Type::U64);
    let divisor = select(rhs_is_zero.clone(), constant(Type::U64, 1), rhs);
    let quotient_differs = Expr::binary(
        BinaryOp::Ne,
        Expr::binary(BinaryOp::Div, product, divisor, Type::U64),
        lhs,
        Type::U64,
    );
    select(rhs_is_zero, constant(Type::I32, 0), quotient_differs)
}
