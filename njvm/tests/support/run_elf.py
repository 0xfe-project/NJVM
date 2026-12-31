"""Run a static x86_64 Linux executable under Unicorn 2 with the few system calls libc needs."""
import struct
import sys

import unicorn as u
from unicorn import x86_const as x

image = open(sys.argv[1], 'rb').read()
cpu = u.Uc(u.UC_ARCH_X86, u.UC_MODE_64)
entry, phoff = struct.unpack_from('<QQ', image, 24)
phentsize, phnum = struct.unpack_from('<HH', image, 54)
PAGE = 0xfff
mapped = set()


def map_range(start, size):
    for page in range(start & ~PAGE, (start + size + PAGE) & ~PAGE, PAGE + 1):
        if page not in mapped:
            cpu.mem_map(page, PAGE + 1)
            mapped.add(page)


phdr_address = 0
for index in range(phnum):
    kind, _, offset, address, _, file_size, mem_size, _ = struct.unpack_from(
        '<IIQQQQQQ', image, phoff + index * phentsize)
    if kind == 1:
        map_range(address, mem_size)
        cpu.mem_write(address, image[offset:offset + file_size])
        if offset <= phoff < offset + file_size:
            phdr_address = address + phoff - offset

STACK_TOP, STACK_BYTES = 0x7fff00000000, 0x800000
map_range(STACK_TOP - STACK_BYTES, STACK_BYTES)
strings = STACK_TOP - 0x100
cpu.mem_write(strings, b'program\0' + bytes(range(16)))
auxv = [3, phdr_address, 4, phentsize, 5, phnum, 6, 4096, 9, entry, 25, strings + 8, 0, 0]
words = [1, strings, 0, 0] + auxv
stack = (STACK_TOP - 0x200 - len(words) * 8) & ~15
cpu.mem_write(stack, struct.pack('<%dQ' % len(words), *words))
cpu.reg_write(x.UC_X86_REG_RSP, stack)
cpu.reg_write(x.UC_X86_REG_MXCSR, 0x1f80)
heap = [0x10000000]
status = [None]


def system_call(cpu, _):
    number, first, second, third = (cpu.reg_read(r) for r in (
        x.UC_X86_REG_RAX, x.UC_X86_REG_RDI, x.UC_X86_REG_RSI, x.UC_X86_REG_RDX))
    result = 0
    if number == 1:
        sys.stdout.buffer.write(cpu.mem_read(second, third))
        result = third
    elif number == 20:
        for index in range(third):
            base, size = struct.unpack('<QQ', cpu.mem_read(second + index * 16, 16))
            sys.stdout.buffer.write(cpu.mem_read(base, size))
            result += size
    elif number == 9:
        result = heap[0]
        map_range(result, second)
        heap[0] += (second + PAGE) & ~PAGE
    elif number == 158:
        cpu.reg_write(x.UC_X86_REG_FS_BASE, second)
    elif number in (60, 231):
        status[0] = first & 0xff
        cpu.emu_stop()
    elif number not in (10, 11, 13, 14, 16, 218, 302, 334):
        result = -38 & 0xffffffffffffffff
    cpu.reg_write(x.UC_X86_REG_RAX, result)


cpu.hook_add(u.UC_HOOK_INSN, system_call, None, 1, 0, x.UC_X86_INS_SYSCALL)
try:
    cpu.emu_start(entry, 0)
except u.UcError as error:
    sys.exit('%s at %#x' % (error, cpu.reg_read(x.UC_X86_REG_RIP)))
sys.stdout.flush()
sys.exit(99 if status[0] is None else status[0])
