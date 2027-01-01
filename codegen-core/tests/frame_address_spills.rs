use std::collections::BTreeMap;

use codegen_core::backend::BackendConfig;
use codegen_core::machine::machine_ir::*;
use codegen_core::machine::regalloc::allocate_machine_program;
use codegen_core::machine::{RegallocRunConfig, SpillArea};
use codegen_core::OptimizationLevel;

const FRAME: u64 = 0x1_0000;
const SPILLS: u32 = 1024;
const LOGGED_STORES: usize = 80;
const ADDRESSES: usize = 4;
const NUMBERS: usize = 5;

struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % bound
    }
}

struct Writer {
    random: Random,
    next: u16,
    ops: tracked_alloc::Vec<MachineInst>,
    addresses: Vec<MachineReg>,
    numbers: Vec<MachineReg>,
}

fn param(reg: MachineReg) -> MachineBlockParam {
    MachineBlockParam {
        reg,
        ty: MachineStorageType::GpI64,
        owner: MachineRegOwner::LinearValue,
    }
}

impl Writer {
    fn fresh(&mut self) -> MachineReg {
        self.next += 1;
        MachineReg(self.next - 1)
    }

    fn push(&mut self, kind: MachineInstKind) {
        self.ops.push(MachineInst { kind });
    }

    fn compute(&mut self, kind: impl Fn(MachineReg) -> MachineInstKind) -> MachineReg {
        let dst = self.fresh();
        self.push(kind(dst));
        dst
    }

    fn address(&mut self) -> MachineReg {
        let offset = 16 * self.random.below(8) as u32;
        let base = self.addresses[self.random.below(self.addresses.len())];
        match self.random.below(3) {
            0 => self.compute(|dst| MachineInstKind::NativeFrameAddr { dst, offset }),
            1 => self.compute(|dst| added(dst, base, MachineValue::Imm64(0))),
            _ => self.compute(|dst| MachineInstKind::NativeFrameAddr {
                dst,
                offset: offset + 8,
            }),
        }
    }

    fn number(&mut self) -> MachineReg {
        let offset = 8 * self.random.below(16) as i32;
        let of = self.numbers[self.random.below(self.numbers.len())];
        let with = self.numbers[self.random.below(self.numbers.len())];
        match self.random.below(3) {
            0 => self.compute(|dst| loaded(dst, MACHINE_FP_REG, offset)),
            1 => self.compute(|dst| added(dst, of, MachineValue::Reg(with))),
            _ => self.compute(|dst| added(dst, of, MachineValue::Imm64(1))),
        }
    }

    fn store(&mut self, base: MachineReg, src: MachineReg) {
        self.push(MachineInstKind::Store {
            ty: MachineStorageType::GpI64,
            addr: MachineAddr { base, offset: 0 },
            width: MachineMemWidth::U64,
            src: MachineValue::Reg(src),
        });
    }

    fn block(&mut self, index: usize, blocks: usize) -> MachineBlock {
        self.next = MACHINE_FIXED_REG_COUNT;
        self.ops = Default::default();
        self.addresses.clear();
        self.numbers.clear();
        let mut params = tracked_alloc::Vec::new();
        if index == 0 {
            self.addresses =
                vec![self.compute(|dst| MachineInstKind::NativeFrameAddr { dst, offset: 32 })];
            self.numbers = vec![self.compute(|dst| loaded(dst, MACHINE_FP_REG, 0))];
        } else {
            for held in 0..ADDRESSES + NUMBERS {
                let reg = self.fresh();
                params.push(param(reg));
                match held {
                    0..ADDRESSES => self.addresses.push(reg),
                    _ => self.numbers.push(reg),
                }
            }
        }
        for _ in 0..4 + self.random.below(8) {
            let computed = self.address();
            self.addresses.push(computed);
            let computed = self.number();
            self.numbers.push(computed);
        }
        let stored_at = self.addresses[self.random.below(self.addresses.len())];
        let number = self.numbers[self.random.below(self.numbers.len())];
        self.store(stored_at, number);
        let address = self.addresses[self.random.below(self.addresses.len())];
        let result = self.compute(|dst| MachineInstKind::NativeFrameAddr { dst, offset: 256 });
        self.store(result, address);

        let edge = |writer: &mut Self| MachineEdge {
            target: MachineBlockId(1 + writer.random.below(blocks - 1) as u32),
            args: (0..ADDRESSES + NUMBERS)
                .map(|held| {
                    let from = match held {
                        0..ADDRESSES => &writer.addresses,
                        _ => &writer.numbers,
                    };
                    MachineValue::Reg(from[writer.random.below(from.len())])
                })
                .collect(),
        };
        let terminator = match self.random.below(8) {
            0 if index > 0 => MachineTerminator::Return,
            1..4 => MachineTerminator::Jump(edge(self)),
            _ => MachineTerminator::Branch {
                cond: MachineBranchCond::TestBits {
                    width: MachineIntWidth::I64,
                    kind: MachineCompareKind::Ne,
                    src: MachineValue::Reg(number),
                    mask: MachineValue::Imm64(1),
                },
                then_edge: edge(self),
                else_edge: edge(self),
            },
        };
        MachineBlock {
            id: MachineBlockId(index as u32),
            params,
            ops: core::mem::take(&mut self.ops),
            terminator,
        }
    }
}

fn added(dst: MachineReg, lhs: MachineReg, rhs: MachineValue) -> MachineInstKind {
    MachineInstKind::IntBinary {
        width: MachineIntWidth::I64,
        op: MachineIntBinaryOp::Add,
        dst,
        lhs: MachineValue::Reg(lhs),
        rhs,
    }
}

fn loaded(dst: MachineReg, base: MachineReg, offset: i32) -> MachineInstKind {
    MachineInstKind::Load {
        owner: MachineRegOwner::LinearValue,
        ty: MachineStorageType::GpI64,
        dst,
        addr: MachineAddr { base, offset },
        width: MachineMemWidth::U64,
        extension: MachineLoadExtension::None,
    }
}

fn program(seed: u64) -> MachineProgram {
    let mut writer = Writer {
        random: Random(seed * 2 + 1),
        next: MACHINE_FIXED_REG_COUNT,
        ops: Default::default(),
        addresses: vec![],
        numbers: vec![],
    };
    let blocks = 3 + writer.random.below(6);
    MachineProgram {
        entry: MachineBlockId(0),
        fp_reg_init_widths: Default::default(),
        blocks: (0..blocks)
            .map(|index| writer.block(index, blocks))
            .collect(),
    }
}

#[derive(Default)]
struct Machine {
    registers: BTreeMap<u16, u64>,
    memory: BTreeMap<u64, u64>,
    stores: Vec<(u64, u64)>,
}

impl Machine {
    fn read(&self, value: MachineValue) -> u64 {
        match value {
            MachineValue::Reg(reg) => self.registers[&reg.0],
            MachineValue::Imm64(bits) => bits,
            MachineValue::ReservedReg(_) => unreachable!(),
        }
    }

    fn at(&self, addr: &MachineAddr) -> u64 {
        self.registers[&addr.base.0].wrapping_add_signed(addr.offset.into())
    }

    fn step(&mut self, kind: &MachineInstKind) {
        let (dst, value) = match kind {
            MachineInstKind::NativeFrameAddr { dst, offset } => (dst, FRAME + u64::from(*offset)),
            MachineInstKind::Move { dst, src, .. } => (dst, self.read(*src)),
            MachineInstKind::IntBinary { dst, lhs, rhs, .. } => {
                (dst, self.read(*lhs).wrapping_add(self.read(*rhs)))
            }
            MachineInstKind::Load { dst, addr, .. } => {
                let at = self.at(addr);
                let is_spill = at >= FRAME + u64::from(SPILLS);
                let held = self.memory.get(&at).copied();
                assert!(held.is_some() || !is_spill, "an unwritten slot is read");
                (dst, held.unwrap_or(at * 7))
            }
            MachineInstKind::Store { addr, src, .. } => {
                let (at, value) = (self.at(addr), self.read(*src));
                self.memory.insert(at, value);
                if at < FRAME + u64::from(SPILLS) {
                    self.stores.push((at, value));
                }
                return;
            }
            other => unreachable!("{other:?}"),
        };
        self.registers.insert(dst.0, value);
    }

    fn run(mut self, program: &MachineProgram) -> Vec<(u64, u64)> {
        self.registers.insert(MACHINE_FP_REG.0, FRAME);
        let mut at = program.entry;
        loop {
            let block = program.blocks.iter().find(|b| b.id == at).unwrap();
            for inst in &block.ops {
                self.step(&inst.kind);
            }
            if self.stores.len() >= LOGGED_STORES {
                self.stores.truncate(LOGGED_STORES);
                return self.stores;
            }
            let edge = match &block.terminator {
                MachineTerminator::Return => return self.stores,
                MachineTerminator::Jump(edge) => edge,
                MachineTerminator::Branch {
                    cond: MachineBranchCond::TestBits { src, mask, .. },
                    then_edge,
                    else_edge,
                } => match self.read(*src) & self.read(*mask) {
                    0 => else_edge,
                    _ => then_edge,
                },
                other => unreachable!("{other:?}"),
            };
            at = edge.target;
            let values: Vec<u64> = edge.args.iter().map(|arg| self.read(*arg)).collect();
            let target = program.blocks.iter().find(|b| b.id == at).unwrap();
            for (param, value) in target.params.iter().zip(values) {
                self.registers.insert(param.reg.0, value);
            }
        }
    }
}

fn allocate(program: &mut MachineProgram, registers: u8) -> usize {
    let mut config = BackendConfig::with_volatility(8, 10, 4, 2, 4, 4, 4, 4, true, 3);
    config.optimization_level = OptimizationLevel::O2;
    let mut input_config = BackendConfig::with_volatility(8, 200, 8, 2, 4, 4, 4, 4, true, 3);
    input_config.optimization_level = OptimizationLevel::O2;
    let outcome = allocate_machine_program(
        program,
        config,
        RegallocRunConfig {
            max_gp_regs: Some(registers),
            spill_area: SpillArea::NativeFrame {
                base_offset: SPILLS,
            },
            is_native: true,
            input_config: Some(input_config),
            ..Default::default()
        },
    );
    assert!(outcome.record.whole_function, "{:?}", outcome.record);
    outcome.record.num_reloads
}

fn frame_slot(addr: &MachineAddr) -> bool {
    addr.base == MACHINE_FP_REG && addr.offset >= SPILLS as i32
}

#[test]
fn programs_that_spill_frame_addresses_store_what_they_did_before() {
    let (mut reloads, mut reloaded) = (0, 0);
    for seed in 0..3000 {
        let before = program(seed);
        for registers in [4, 6] {
            let mut after = before.clone();
            reloads += allocate(&mut after, registers);
            reloaded += after
                .blocks
                .iter()
                .flat_map(|block| &block.ops)
                .filter(|inst| {
                    matches!(&inst.kind, MachineInstKind::Load { addr, .. } if frame_slot(addr))
                })
                .count();
            assert_eq!(
                Machine::default().run(&before),
                Machine::default().run(&after),
                "seed {seed}, {registers} registers\n{before:#?}\n{after:#?}"
            );
        }
    }
    assert!(reloaded < reloads, "{reloaded} of {reloads} reloads remain");
}

#[test]
fn a_frame_address_is_computed_again_and_not_held_in_a_slot() {
    let numbers = 8;
    let reg = |index: u16| MachineReg(MACHINE_FIXED_REG_COUNT + index);
    let (frame, field, sum) = (reg(0), reg(1), reg(2));
    let mut kinds = vec![
        MachineInstKind::NativeFrameAddr {
            dst: frame,
            offset: 32,
        },
        added(field, frame, MachineValue::Imm64(16)),
    ];
    kinds.extend((0..numbers).map(|i| loaded(reg(3 + i), MACHINE_FP_REG, 8 * i32::from(i))));
    kinds.push(added(sum, reg(3), MachineValue::Imm64(0)));
    for i in 1..numbers {
        kinds.push(added(sum, sum, MachineValue::Reg(reg(3 + i))));
    }
    for base in [frame, field] {
        kinds.push(MachineInstKind::Store {
            ty: MachineStorageType::GpI64,
            addr: MachineAddr { base, offset: 0 },
            width: MachineMemWidth::U64,
            src: MachineValue::Reg(sum),
        });
    }
    let before = MachineProgram {
        entry: MachineBlockId(0),
        fp_reg_init_widths: Default::default(),
        blocks: tracked_alloc::vec![MachineBlock {
            id: MachineBlockId(0),
            params: Default::default(),
            ops: kinds.into_iter().map(|kind| MachineInst { kind }).collect(),
            terminator: MachineTerminator::Return,
        }],
    };
    let mut after = before.clone();
    allocate(&mut after, 4);
    assert_eq!(
        Machine::default().run(&before),
        Machine::default().run(&after)
    );

    let mut addresses = Vec::new();
    for inst in &after.blocks[0].ops {
        match &inst.kind {
            MachineInstKind::NativeFrameAddr { dst, offset } => addresses.push((*dst, *offset)),
            MachineInstKind::Store { addr, src, .. } if frame_slot(addr) => assert!(
                !addresses
                    .iter()
                    .any(|(dst, _)| *src == MachineValue::Reg(*dst)),
                "{after:#?}"
            ),
            kind => kind.for_each_defined_reg(|dst| addresses.retain(|(held, _)| *held != dst)),
        }
    }
    let offsets: Vec<u32> = addresses.iter().map(|(_, offset)| *offset).collect();
    assert!(offsets.contains(&32) || offsets.contains(&48), "{after:#?}");
}
