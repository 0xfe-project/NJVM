use super::frame::{length_constant, loaded_type, width};
use crate::collections::Vec;
use crate::expr::Expr;
use crate::module::{ExternFunc, Function};
use crate::op::Op;
use crate::types::{BinaryOp, ConstVal, MemType, Type};

const MOST_PIECES: usize = 8;

enum Contents {
    CopiedFrom(Expr),
    Repeated(u8),
}

struct BlockWrite {
    dest: Expr,
    contents: Contents,
    pieces: Vec<(i64, MemType)>,
    address_kept_in: Option<u32>,
}

impl BlockWrite {
    fn of(o: &Op, functions: &[ExternFunc], vectors: bool) -> Option<Self> {
        let (dest, contents, len, address_kept_in, copies) = match o {
            Op::MemoryCopy { dest, src, len } => (dest, src, len, None, true),
            Op::MemoryFill { dest, val, len } => (dest, val, len, None, false),
            Op::CallC {
                func_idx,
                args,
                sret_dst: None,
                ret_local,
                ..
            } => {
                let copies = match functions.get(*func_idx as usize)?.name.as_str() {
                    "memcpy" | "memmove" => true,
                    "memset" => false,
                    _ => return None,
                };
                let [dest, contents, len] = &args[..] else {
                    return None;
                };
                (dest, contents, len, *ret_local, copies)
            }
            _ => return None,
        };
        Some(BlockWrite {
            pieces: pieces(length_constant(len)?, vectors)?,
            contents: if copies {
                Contents::CopiedFrom(contents.clone())
            } else {
                Contents::Repeated(length_constant(contents)? as u8)
            },
            dest: dest.clone(),
            address_kept_in,
        })
    }
}

fn pieces(len: i64, vectors: bool) -> Option<Vec<(i64, MemType)>> {
    let widest = if vectors && len > 8 * MOST_PIECES as i64 {
        MemType::V128
    } else {
        MemType::I64
    };
    let mut pieces = Vec::new();
    let mut at = 0;
    for ty in [
        widest,
        MemType::I64,
        MemType::I32,
        MemType::U16,
        MemType::U8,
    ] {
        while len - at >= width(ty) {
            if pieces.len() == MOST_PIECES {
                return None;
            }
            pieces.push((at, ty));
            at += width(ty);
        }
    }
    Some(pieces)
}

fn repeated_byte(byte: u8, ty: MemType) -> Expr {
    let word = u64::from_le_bytes([byte; 8]);
    let val = match ty {
        MemType::V128 => ConstVal::V128([byte; 16]),
        MemType::I64 => ConstVal::I64(word as i64),
        MemType::I32 => ConstVal::I32(word as i32),
        MemType::U16 => ConstVal::I32(i32::from(word as u16)),
        _ => ConstVal::I32(i32::from(byte)),
    };
    Expr::Const {
        ty: loaded_type(ty),
        val,
    }
}

fn is_repeatable(address: &Expr) -> bool {
    match address {
        Expr::LocalGet(_) | Expr::ExternGlobalAddr(_) => true,
        Expr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ty: Type::Ptr,
        } => matches!(**rhs, Expr::Const { .. }) && is_repeatable(lhs),
        _ => false,
    }
}

struct Expansion<'a> {
    first_new_local: u32,
    locals: &'a mut Vec<Type>,
    out: Vec<Op>,
}

impl Expansion<'_> {
    fn name(&mut self, ty: Type, val: Expr) -> Expr {
        let idx = self.first_new_local + self.locals.len() as u32;
        self.locals.push(ty);
        self.out.push(Op::LocalSet { idx, val });
        Expr::LocalGet(idx)
    }

    fn address(&mut self, address: Expr) -> Expr {
        if is_repeatable(&address) {
            address
        } else {
            self.name(Type::Ptr, address)
        }
    }

    fn write(&mut self, block: BlockWrite) {
        let dest = self.address(block.dest);
        let values: Vec<Expr> = match block.contents {
            Contents::CopiedFrom(src) => {
                let src = self.address(src);
                let mut load = |&(at, ty): &(i64, MemType)| {
                    let load = Expr::Load {
                        ty,
                        ptr: src.clone().into(),
                        offset: at as u32,
                        align: 1,
                    };
                    self.name(loaded_type(ty), load)
                };
                block.pieces.iter().map(&mut load).collect()
            }
            Contents::Repeated(byte) => {
                let repeated = |&(_, ty): &(i64, MemType)| repeated_byte(byte, ty);
                block.pieces.iter().map(repeated).collect()
            }
        };
        for ((at, ty), val) in block.pieces.into_iter().zip(values) {
            self.out.push(Op::Store {
                ty,
                ptr: dest.clone(),
                val,
                offset: at as u32,
                align: 1,
            });
        }
        if let Some(idx) = block.address_kept_in {
            self.out.push(Op::LocalSet { idx, val: dest });
        }
    }
}

pub(crate) fn expand(f: &mut Function, functions: &[ExternFunc], vectors: bool) -> bool {
    let block_write = |o: &Op| BlockWrite::of(o, functions, vectors);
    if !f.body.iter().any(|o| block_write(o).is_some()) {
        return false;
    }
    let mut expansion = Expansion {
        first_new_local: f.params.len() as u32,
        locals: &mut f.locals,
        out: Vec::with_capacity(f.body.len()),
    };
    for o in core::mem::take(&mut f.body) {
        match block_write(&o) {
            Some(block) => expansion.write(block),
            None => expansion.out.push(o),
        }
    }
    f.body = expansion.out;
    true
}
