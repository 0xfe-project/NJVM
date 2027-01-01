mod support;

use codegen_core::{OptimizationLevel, TargetSpec};
use njvm_ir::*;
use std::fmt::Write;
use support::{Runner, LEVELS};
use tracked_alloc::vec;
use Type::{U32, U64};

#[derive(Clone, Copy)]
struct Stage {
    down: u32,
    kept_after: u64,
    kept_before: u64,
    up: u32,
}

const fn swapping(width: u32, mask: u64) -> Stage {
    Stage {
        down: width,
        kept_after: mask,
        kept_before: mask,
        up: width,
    }
}

struct Ladder {
    name: &'static str,
    ty: Type,
    stages: &'static [Stage],
    is_swap: bool,
}

const BYTES: Stage = swapping(8, 0x00ff_00ff_00ff_00ff);
const HALVES: Stage = swapping(16, 0x0000_ffff_0000_ffff);
const WORDS: Stage = swapping(32, 0xffff_ffff);

const LADDERS: [Ladder; 14] = [
    Ladder {
        name: "swap64",
        ty: U64,
        stages: &[BYTES, HALVES, WORDS],
        is_swap: true,
    },
    Ladder {
        name: "swap64_from_the_widest",
        ty: U64,
        stages: &[WORDS, HALVES, BYTES],
        is_swap: true,
    },
    Ladder {
        name: "swap32",
        ty: U32,
        stages: &[BYTES, HALVES],
        is_swap: true,
    },
    Ladder {
        name: "swap16",
        ty: U32,
        stages: &[swapping(8, 0xff)],
        is_swap: true,
    },
    Ladder {
        name: "swap16_in_a_wide_word",
        ty: U64,
        stages: &[swapping(8, 0xff)],
        is_swap: false,
    },
    Ladder {
        name: "bytes_in_halves_of_64",
        ty: U64,
        stages: &[BYTES],
        is_swap: false,
    },
    Ladder {
        name: "bytes_in_halves_of_32",
        ty: U32,
        stages: &[BYTES],
        is_swap: false,
    },
    Ladder {
        name: "bytes_in_words",
        ty: U64,
        stages: &[BYTES, HALVES],
        is_swap: false,
    },
    Ladder {
        name: "halves_in_words",
        ty: U64,
        stages: &[HALVES, WORDS],
        is_swap: false,
    },
    Ladder {
        name: "loses_a_bit",
        ty: U64,
        stages: &[swapping(8, 0x00ff_00ff_00ff_00fe), HALVES, WORDS],
        is_swap: false,
    },
    Ladder {
        name: "loses_a_byte",
        ty: U32,
        stages: &[swapping(8, 0x00ff_0000), HALVES],
        is_swap: false,
    },
    Ladder {
        name: "shifts_by_seven",
        ty: U32,
        stages: &[Stage { down: 7, ..BYTES }, HALVES],
        is_swap: false,
    },
    Ladder {
        name: "keeps_what_is_above_16",
        ty: U32,
        stages: &[Stage {
            kept_after: 0xffff_ffff,
            ..swapping(8, 0xff)
        }],
        is_swap: false,
    },
    Ladder {
        name: "swaps_twice",
        ty: U32,
        stages: &[BYTES, HALVES, BYTES, HALVES],
        is_swap: true,
    },
];

fn number(ty: Type, value: u64) -> Expr {
    let val = match ty {
        U32 => ConstVal::I32(value as u32 as i32),
        _ => ConstVal::I64(value as i64),
    };
    Expr::Const { ty, val }
}

fn swapped(ty: Type, stage: Stage, high: Expr, low: Expr) -> Expr {
    let binary = |op, lhs, rhs| Expr::binary(op, lhs, number(ty, rhs), ty);
    let down = binary(BinaryOp::Shr, high, stage.down.into());
    let kept = binary(BinaryOp::And, low, stage.kept_before);
    Expr::binary(
        BinaryOp::Or,
        binary(BinaryOp::And, down, stage.kept_after),
        binary(BinaryOp::Shl, kept, stage.up.into()),
        ty,
    )
}

fn export(module: &mut Module, name: &str, params: u32, ty: Type, body: tracked_alloc::Vec<Op>) {
    module.exports.push(Export {
        name: name.into(),
        index: module.functions.len() as u32,
        kind: ExportKind::Function,
    });
    module.functions.push(Function {
        params: (0..params).map(|_| ty).collect(),
        locals: vec![],
        results: vec![ty],
        body,
    });
}

fn climb(module: &mut Module, ladder: &Ladder) {
    let (ty, x) = (ladder.ty, 0);
    let mut body: tracked_alloc::Vec<Op> = ladder
        .stages
        .iter()
        .map(|stage| Op::LocalSet {
            idx: x,
            val: swapped(ty, *stage, Expr::LocalGet(x), Expr::LocalGet(x)),
        })
        .collect();
    body.push(Op::Return {
        vals: vec![Expr::LocalGet(x)],
    });
    export(module, ladder.name, 1, ty, body);
}

fn halves_of_two_words(module: &mut Module) {
    let low_byte = swapping(8, 0xff);
    let mixed = swapped(U32, low_byte, Expr::LocalGet(0), Expr::LocalGet(1));
    let body = vec![Op::Return { vals: vec![mixed] }];
    export(module, "halves_of_two_words", 2, U32, body);
}

fn swaps_emitted(target: TargetSpec, layout: TargetLayout, build: impl Fn(&mut Module)) -> usize {
    let mut module = Module::with_target_layout(layout);
    build(&mut module);
    let object = njvm::compile_with_optimization(target, &module, OptimizationLevel::O2).unwrap();
    let text = &object.sections[0].bytes;
    if target == TargetSpec::linux_x86_64_native() {
        let is_bswap = |pair: &&[u8]| pair[0] == 0x0f && (0xc8..=0xcf).contains(&pair[1]);
        return text.windows(2).filter(is_bswap).count();
    }
    let (words, _) = text.as_chunks();
    let is_rev = |word: &&[u8; 4]| {
        let word = u32::from_le_bytes(**word) & 0xffff_fc00;
        word == 0x5ac0_0800 || word == 0xdac0_0c00
    };
    words.iter().filter(is_rev).count()
}

#[test]
fn only_a_whole_byte_swap_becomes_the_swap_instruction() {
    for (target, layout) in [
        (
            TargetSpec::linux_arm64_native(),
            TargetLayout::linux_arm64(),
        ),
        (
            TargetSpec::linux_x86_64_native(),
            TargetLayout::linux_x86_64(),
        ),
    ] {
        for ladder in LADDERS {
            let emitted = swaps_emitted(target, layout, |module| climb(module, &ladder));
            let has_swap = emitted > 0;
            assert_eq!(has_swap, ladder.is_swap, "{} {target:?}", ladder.name);
        }
        let emitted = swaps_emitted(target, layout, halves_of_two_words);
        assert_eq!(emitted, 0, "halves_of_two_words {target:?}");
    }
}

#[test]
fn a_swap_by_shifts_gives_what_the_shifts_give() {
    let mut declarations = String::new();
    let mut checks = String::new();
    for ladder in LADDERS {
        let (name, c_type) = match ladder.ty {
            U32 => (ladder.name, "unsigned"),
            _ => (ladder.name, "unsigned long long"),
        };
        writeln!(declarations, "{c_type} {name}({c_type});").unwrap();
        writeln!(checks, "  {{ volatile {c_type} x = v;").unwrap();
        for stage in ladder.stages {
            writeln!(
                checks,
                "    x = ((x >> {}) & ({c_type}){}ull) | ((x & ({c_type}){}ull) << {});",
                stage.down, stage.kept_after, stage.kept_before, stage.up
            )
            .unwrap();
        }
        writeln!(checks, "    if ({name}(v) != x) return 1; }}").unwrap();
    }
    let driver = format!(
        "{declarations}unsigned halves_of_two_words(unsigned, unsigned);
static int check(unsigned long long v) {{
{checks}  unsigned a = v, b = v >> 32;
  return halves_of_two_words(a, b) != (((a >> 8) & 255) | ((b & 255) << 8));
}}
int main(void) {{
  unsigned long long mixed = 1;
  for (int bit = 0; bit < 64; bit++)
    if (check(1ull << bit) || check(~(1ull << bit))) return 1;
  for (int i = 0; i < 2000; i++) {{
    mixed = mixed * 6364136223846793005ull + 1442695040888963407ull;
    if (check(mixed)) return 2;
  }}
  return check(0x0123456789abcdefull) * 3;
}}
"
    );
    for runner in Runner::available() {
        let mut module = Module::with_target_layout(runner.layout());
        for ladder in LADDERS {
            climb(&mut module, &ladder);
        }
        halves_of_two_words(&mut module);
        for level in LEVELS {
            runner.run("byte-swaps", &module, level, &driver);
        }
    }
}
