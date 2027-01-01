use super::*;
use njvm_ir::{AbiStructLayout, CallCSig};
use AbiType::*;

/// Register indices are relative to the ABI's argument or result bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Gp(u8),
    Fp(u8),
    Stack(u32),
    Sret,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub place: Place,
    pub offset: u32,
    pub bytes: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Argument {
    pub pieces: Vec<Piece>,
    /// AAPCS64 caller-owned copy, addressed relative to outgoing SP.
    pub copy: Option<u32>,
    pub size: u32,
    pub is_aggregate: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub args: Vec<Argument>,
    pub result: Vec<Piece>,
    pub frame: u32,
    pub align: u32,
    pub xmm: Option<u8>,
}

pub const STACK_ALIGN: u32 = 16;
const MAX_ALIGN: u32 = 65536;

pub(super) fn round(n: u32, a: u32) -> u32 {
    (n + a - 1) & !(a - 1)
}
fn layout(ls: &[AbiStructLayout], t: AbiType) -> Result<(u32, u32)> {
    let n = match t {
        Void => return Err(bad("void argument")),
        I8 | U8 => 1,
        I16 | U16 => 2,
        I32 | U32 | F32 => 4,
        V128 => 16,
        Struct(id) => {
            let l = ls.get(id.0 as usize).ok_or(bad("unknown struct"))?;
            if l.size == 0 || l.size > 65536 || !l.align.is_power_of_two() || l.align > MAX_ALIGN {
                return Err(bad("unsupported aggregate size or alignment"));
            }
            return Ok((l.size, l.align));
        }
        _ => 8,
    };
    Ok((n, n))
}
#[derive(Default)]
struct Fields {
    integer: [bool; 2],
    occupied: [bool; 2],
    vector: bool,
    packed: bool,
    homogeneous: Option<AbiType>,
    mixed: bool,
    leaves: u32,
}
impl Fields {
    fn scan(&mut self, ls: &[AbiStructLayout], t: AbiType, base: u32, depth: u32) -> Result<()> {
        let (n, a) = layout(ls, t)?;
        self.packed |= base % a != 0;
        if let Struct(id) = t {
            if depth > 64 || self.leaves > 65536 {
                return Err(bad("recursive or excessive layout"));
            }
            let fields = &ls[id.0 as usize].fields;
            if fields.is_empty() {
                return Err(bad("missing ABI fields"));
            }
            for f in fields {
                if f.offset.saturating_add(layout(ls, f.ty)?.0) > n {
                    return Err(bad("field outside aggregate"));
                }
                self.scan(ls, f.ty, base + f.offset, depth + 1)?
            }
            return Ok(());
        }
        self.leaves += 1;
        let fp = matches!(t, F32 | F64 | V128);
        self.mixed |= !fp || *self.homogeneous.get_or_insert(t) != t;
        self.vector |= t == V128;
        for i in base / 8..=(base + n - 1) / 8 {
            if i < 2 {
                self.integer[i as usize] |= !fp;
                self.occupied[i as usize] = true
            }
        }
        Ok(())
    }
}
// None means MEMORY on SysV, or an indirect argument/result on AAPCS64.
fn classes(ls: &[AbiStructLayout], t: AbiType, arm: bool) -> Result<Option<Vec<Piece>>> {
    let (n, _) = layout(ls, t)?;
    let mut fields = Fields::default();
    fields.scan(ls, t, 0, 0)?;
    let mut pieces = Vec::new();
    let (mut g, mut v) = (0, 0);
    let mut push = |fp: bool, offset, bytes| {
        let place = if fp {
            v += 1;
            Place::Fp(v - 1)
        } else {
            g += 1;
            Place::Gp(g - 1)
        };
        pieces.push(Piece {
            place,
            offset,
            bytes,
        })
    };
    if arm && !fields.mixed {
        let unit = layout(ls, fields.homogeneous.unwrap())?.0;
        if n % unit == 0 && n / unit <= 4 && n / unit <= fields.leaves {
            for i in 0..n / unit {
                push(true, i * unit, unit)
            }
            return Ok(Some(pieces));
        }
    }
    if n > 16 || (!arm && fields.packed) {
        return Ok(None);
    }
    // SSEUP shares the preceding XMM lane (unless merged with INTEGER).
    if !arm && fields.vector && !fields.integer[0] && !fields.integer[1] {
        push(true, 0, 16)
    } else {
        for i in 0..n.div_ceil(8) {
            if arm || fields.occupied[i as usize] {
                push(
                    !arm && !fields.integer[i as usize],
                    i * 8,
                    (n - i * 8).min(8),
                )
            }
        }
    }
    Ok(Some(pieces))
}

fn place_copies(
    ls: &[AbiStructLayout],
    sig: &CallCSig,
    args: &mut [Argument],
    stack: &mut u32,
) -> Result<u32> {
    let mut widest = STACK_ALIGN;
    for (argument, &ty) in args.iter_mut().zip(&sig.params) {
        if argument.copy.is_some() {
            let align = layout(ls, ty)?.1.max(STACK_ALIGN);
            widest = widest.max(align);
            *stack = round(*stack, align);
            argument.copy = Some(*stack);
            *stack = stack
                .checked_add(round(argument.size, STACK_ALIGN))
                .ok_or(bad("frame overflow"))?;
        }
    }
    Ok(widest)
}

/// Classify a Win64 (Microsoft x64) call-site signature.
///
/// Key Win64 rules:
/// - First 4 argument slots share positions 0..4 across GP (RCX/RDX/R8/R9) and FP (XMM0..3).
/// - Hidden sret pointer (structs not of size 1/2/4/8) occupies slot 0 (RCX).
/// - Structs of size 1/2/4/8 are passed by value in GP; other structs are passed by pointer
///   to a caller-allocated copy (`copy: Some(off)`).
/// - Caller always reserves 32-byte shadow space (`[RSP..RSP+32]`), and stack args start at
///   `RSP + 32`, each 8-byte aligned.
/// - Variadic floating-point args in slots 0..4 are passed in both XMMi and GPi (represented
///   here by two `Piece` entries for the same argument, both with offset 0).
fn classify_win64(ls: &[AbiStructLayout], sig: &CallCSig) -> Result<Plan> {
    if sig.params.len() > 65535
        || sig
            .fixed_args
            .is_some_and(|n| n as usize > sig.params.len())
    {
        return Err(bad("bad argument count"));
    }
    let mut slot: u8 = 0;
    let mut stack: u32 = 32; // 32-byte Win64 home/shadow space
    let result = match sig.ret {
        Void => Vec::new(),
        F32 => vec![Piece {
            place: Place::Fp(0),
            offset: 0,
            bytes: 4,
        }],
        F64 => vec![Piece {
            place: Place::Fp(0),
            offset: 0,
            bytes: 8,
        }],
        V128 => vec![Piece {
            place: Place::Fp(0),
            offset: 0,
            bytes: 16,
        }],
        Struct(id) => {
            let (sz, _) = layout(ls, Struct(id))?;
            if matches!(sz, 1 | 2 | 4 | 8) {
                vec![Piece {
                    place: Place::Gp(0),
                    offset: 0,
                    bytes: sz,
                }]
            } else {
                slot = 1; // RCX holds hidden sret pointer
                vec![Piece {
                    place: Place::Sret,
                    offset: 0,
                    bytes: 8,
                }]
            }
        }
        t => {
            let (sz, _) = layout(ls, t)?;
            vec![Piece {
                place: Place::Gp(0),
                offset: 0,
                bytes: sz,
            }]
        }
    };

    let mut args = Vec::with_capacity(sig.params.len());
    for (i, &raw) in sig.params.iter().enumerate() {
        let is_vararg = sig.fixed_args.is_some_and(|n| i >= n as usize);
        let t = if is_vararg {
            match raw {
                F32 => F64,
                I8 | U8 | I16 | U16 => I32,
                _ => raw,
            }
        } else {
            raw
        };
        let (size, _) = layout(ls, t)?;
        let is_fp = matches!(t, F32 | F64);
        let indirect =
            matches!(t, V128) || (matches!(t, Struct(_)) && !matches!(size, 1 | 2 | 4 | 8));
        let pass_bytes = if indirect { 8 } else { size };

        let pieces = if slot < 4 {
            let s = slot;
            slot += 1;
            if is_fp && is_vararg {
                // Win64 variadic float/double must be mirrored in both XMMs and GPs.
                vec![
                    Piece {
                        place: Place::Fp(s),
                        offset: 0,
                        bytes: pass_bytes,
                    },
                    Piece {
                        place: Place::Gp(s),
                        offset: 0,
                        bytes: pass_bytes,
                    },
                ]
            } else if is_fp {
                vec![Piece {
                    place: Place::Fp(s),
                    offset: 0,
                    bytes: pass_bytes,
                }]
            } else {
                vec![Piece {
                    place: Place::Gp(s),
                    offset: 0,
                    bytes: pass_bytes,
                }]
            }
        } else {
            let off = stack;
            stack = stack.checked_add(8).ok_or(bad("frame overflow"))?;
            vec![Piece {
                place: Place::Stack(off),
                offset: 0,
                bytes: pass_bytes,
            }]
        };
        args.push(Argument {
            pieces,
            size,
            copy: indirect.then_some(0),
            is_aggregate: matches!(t, Struct(_)),
        });
    }
    let align = place_copies(ls, sig, &mut args, &mut stack)?;
    Ok(Plan {
        args,
        result,
        frame: round(stack, align),
        align,
        xmm: None,
    })
}

/// Classify a complete call-site signature, including its variadic tail.
pub fn classify(abi: TargetAbi, ls: &[AbiStructLayout], sig: &CallCSig) -> Result<Plan> {
    if abi == TargetAbi::Win64 {
        return classify_win64(ls, sig);
    }
    let darwin_arm = abi == TargetAbi::Aapcs64Darwin;
    let arm = match abi {
        TargetAbi::Aapcs64Linux | TargetAbi::Aapcs64Darwin | TargetAbi::Aapcs64Windows => true,
        TargetAbi::SysV => false,
        _ => return Err(bad("unsupported C ABI")),
    };
    if sig.params.len() > 65535
        || sig
            .fixed_args
            .is_some_and(|n| n as usize > sig.params.len())
    {
        return Err(bad("bad argument count"));
    }
    let mut gp = 0;
    let mut fp = 0;
    let mut stack = 0;
    let mut stack_align = STACK_ALIGN;
    let result = if sig.ret == Void {
        Vec::new()
    } else if let Some(p) = classes(ls, sig.ret, arm)? {
        p
    } else {
        gp = u8::from(!arm);
        vec![Piece {
            place: Place::Sret,
            offset: 0,
            bytes: 8,
        }]
    };
    let mut args = Vec::new();
    for (i, &raw) in sig.params.iter().enumerate() {
        // C default promotions affect both register width and stack slots.
        let t = if sig.fixed_args.is_some_and(|n| i >= n as usize) {
            match raw {
                F32 => F64,
                I8 | U8 | I16 | U16 => I32,
                _ => raw,
            }
        } else {
            raw
        };
        let (size, align) = layout(ls, t)?;
        let c = classes(ls, t, arm)?;
        let indirect = arm && c.is_none();
        let mut pieces = if indirect {
            vec![Piece {
                place: Place::Gp(0),
                offset: 0,
                bytes: 8,
            }]
        } else {
            c.unwrap_or_default()
        };
        let ng = pieces
            .iter()
            .filter(|p| matches!(p.place, Place::Gp(_)))
            .count() as u8;
        let nf = pieces.len() as u8 - ng;
        let force_stack = darwin_arm && sig.fixed_args.is_some_and(|n| i >= n as usize);
        if arm && !darwin_arm && ng > 0 && align >= 16 && !indirect && !force_stack {
            gp = (gp + 1) & !1
        }
        if !force_stack && !pieces.is_empty() && gp + ng <= if arm { 8 } else { 6 } && fp + nf <= 8
        {
            for p in &mut pieces {
                match &mut p.place {
                    Place::Gp(i) => *i += gp,
                    Place::Fp(i) => *i += fp,
                    _ => unreachable!(),
                }
            }
            gp += ng;
            fp += nf;
        } else {
            // SysV rolls back both banks; ARM exhausts the failing bank.
            if arm {
                if ng > 0 {
                    gp = 8
                } else {
                    fp = 8
                }
            }
            let bytes = if indirect { 8 } else { size };
            let in_fp_registers = nf > 0 && ng == 0;
            let packs_tightly = darwin_arm
                && !force_stack
                && !indirect
                && (in_fp_registers || !matches!(t, Struct(_)));
            let align = if indirect {
                8
            } else if darwin_arm && in_fp_registers {
                pieces[0].bytes
            } else if arm {
                align.min(STACK_ALIGN)
            } else {
                align
            };
            let slot = if packs_tightly { align } else { align.max(8) };
            stack_align = stack_align.max(slot);
            stack = round(stack, slot);
            pieces = vec![Piece {
                place: Place::Stack(stack),
                offset: 0,
                bytes,
            }];
            stack = stack
                .checked_add(if packs_tightly {
                    bytes
                } else {
                    round(bytes, 8)
                })
                .ok_or(bad("frame overflow"))?;
        }
        args.push(Argument {
            pieces,
            size,
            copy: indirect.then_some(0),
            is_aggregate: matches!(t, Struct(_)),
        });
    }
    let align = place_copies(ls, sig, &mut args, &mut stack)?.max(stack_align);
    Ok(Plan {
        args,
        result,
        frame: round(stack, align),
        align,
        xmm: (!arm && sig.fixed_args.is_some()).then_some(fp),
    })
}
