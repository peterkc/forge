//! Register allocation driver, frame layout and machine-code emission.
//!
//! Frame layout (frame-pointer based; addresses grow upward):
//!
//! ```text
//!   incoming stack args        <- rbp + 16 + off
//!   return address             <- rbp + 8
//!   saved rbp                  <- rbp
//!   callee-saved pushes        <- rbp - 8, rbp - 16, ... (rbx, r12-r15)
//!   scratch slots, IR slots
//!   spill slots                (8-byte units from a 16-byte aligned base)
//!   nonvolatile XMM saves      (Win64: 16-byte slots for used xmm6-xmm15)
//!   outgoing stack args        <- rsp
//! ```
//!
//! On ELF when the frame record is optional and optimizing for size, rbp
//! can point `fp_bias` bytes below the saved rbp. Add that bias to the rbp
//! offsets above.
//!
//! Leaf functions that need no stack and no callee-saved registers get no
//! frame at all. On ELF, a function that calls nothing (tail calls aside)
//! gets no frame record either: it pushes the callee-saved registers it
//! uses, moves rsp for its slots, and addresses everything from rsp (the
//! DWARF CFI describes the pushes; see `Frame::fp`).
//!
//! Scratch registers: r11 and the per-function SSE scratch register
//! (`Frame::xscratch`) are never allocated. Win64 functions use xmm5 unless a
//! SysV call or inline-asm operand conflicts, and fall back to xmm15 otherwise;
//! other functions use xmm15. r11 is the parallel-move cycle breaker
//! ([`Loc::Scratch`]) and the temp of instruction expansions; allocator edits
//! never use it as a temp (stack to stack moves go through the SSE scratch
//! register), so a cycle in progress is never disturbed.
//! Edits never change the condition flags.

use forge_codegen::{Constant, Literal, intern_literal, intern_literal256, intern_literal512};
use forge_codegen::regalloc::{
    INST_IS_MOVE as INST_IS_MOVE_FLAG, INST_REUSE_COMMUTES as INST_REUSE_COMMUTES_FLAG, INST_REUSE_FREE as INST_REUSE_FREE_FLAG, INST_REUSE_HINT as INST_REUSE_HINT_FLAG, INST_UNWINDS as INST_UNWINDS_FLAG, NO_CLOBBER as NO_CLOBBER_ID,
};
use forge_codegen::{
    CodegenError, CompiledFunction, Loc, Operand, OperandKind, PReg, RaFunc, RaOutput, Reg, RegAllocator, RegClass, RegEnv, Reloc,
    RelocKind, RelocTarget, UnwindInfo,
};
use forge_ir::Function;

use crate::encode::{self as enc, KWidth, Mask, Mem, VecLen, VexMap, VexPp};
use crate::evex::{self, EvexArgs, EvexOp, RegMem};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

mod call_sink;
mod edge_hoist;
mod edge_order;
mod shrink_wrap;
mod tail_merge;

const NONE: u32 = u32::MAX;
const R11H: u8 = 11;

const RSPH: u8 = 4;
const RBPH: u8 = 5;

/// `FORGE_DUMP_MIR=1` prints the machine code before register allocation.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_DUMP_MIR").is_some())
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    /// Offset of the rel32 field.
    at: u32,
    label: u32,
    /// Target offset when `label` is NONE (the shared epilogue).
    target: u32,
    /// Jump-table entry: `target - base`; branches use `target - (at + 4)`.
    jt_base: u32,
    /// Ordinal of the branch among those of the function that relaxation can
    /// make short (NONE: a jump-table entry, a jump inside one instruction's
    /// code).
    ord: u32,
    /// Owning IR block of the emitting machine block, or `NONE` for cold /
    /// `call_sink`-sunk blocks and non-branch fixups.
    src_block: u32,
    kind: FixKind,
    /// Byte length of an immediately preceding macro-fusable flag-setting
    /// instruction (for Jcc fixups; 0 otherwise).
    fuse_len: u8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FixKind {
    /// A rel32 that stays one.
    #[allow(dead_code)]
    Rel32,
    /// `E9 rel32`: becomes `EB rel8` when the target is near.
    Jmp32,
    /// `0F 8x rel32`: becomes `7x rel8` when the target is near.
    Jcc32,
    /// A rel8: `target - (at + 1)`.
    Rel8,
}

/// The way into a decoder's short loop (see [`decoder_entries`]).
#[derive(Copy, Clone, Debug)]
struct DecoderEntry {
    /// The first block of the loop, laid out right after the entry.
    header: u32,
    /// The block of the loop's first test, which the entry jumps to.
    test: u32,
    /// The instructions of that block and of the one with the second test,
    /// each with the block that follows it in the copy.
    tests: [((u32, u32), u32); 2],
    /// The first block after the short loop.
    end: u32,
    /// The blocks of the longer paths that only a branch gets to: the jump
    /// back of another path comes before them. `NONE` for none: the paths
    /// then share their end.
    paths: [u32; 4],
    /// The entry runs copies of the two tests and falls into the loop.
    copied: bool,
    /// The loop starts with a `nop` (see [`TURN`]).
    fill: bool,
}

/// A short loop that is laid out behind a longer path (see [`short_loops`]):
/// its first block, and the first one after it.
#[derive(Copy, Clone, Debug)]
struct ShortLoop {
    loop_id: u32,
    header: u32,
    end: u32,
}

/// Per-thread emission scratch.
#[derive(Default)]
pub struct EmitCtx {
    pub(crate) relocatable_jump_tables: bool,
    short_tables: bool,
    seh_record: Vec<u8>,
    /// End byte offset of the prologue described by `cfi_rows`.
    prologue_end: u32,
    /// The DWARF CFA rules of a frame, at code offsets: its prologue, and
    /// on ELF each of its epilogues (Mach-O describes the prologue of the
    /// frames compact unwind cannot represent). Relaxation and loop
    /// alignment move these offsets like the others; `finish` encodes them.
    cfi_rows: Vec<(u32, CfiRow)>,
    /// (offset of a call, packed source location): line-table rows.
    lines: Vec<(u32, u64)>,
    pub ra: RaFunc,
    pub ra_out: RaOutput,
    pub regalloc: RegAllocator,
    id_to_index: Vec<u32>,
    forward: Vec<u32>,
    label_off: Vec<u32>,
    /// Natural loop index for which each block label is an eligible emitted
    /// loop header (`NONE` otherwise).
    loop_header_of: Vec<u32>,
    label_falls_in: Vec<bool>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    code: Vec<u8>,
    slot_off: Vec<u64>,
    dce_uses: Vec<u32>,
    remat_def: Vec<u32>,
    /// Blocks with this id or a later one are the shared tails of
    /// [`tail_merge`]: the block before each falls into it, so they are
    /// never skipped.
    tails_from: u32,
    scratch_u32: Vec<u32>,
    scratch_bool: Vec<bool>,
    dead_inst: Vec<bool>,
    /// Per block label: the compare of a block that only compares and
    /// branches (see [`entry_tests`]), `NONE` for other blocks.
    entry_tests: Vec<u32>,
    /// Per block id: the instructions of the block, if the jumps to it from
    /// its loop are emitted as copies of it (see [`join_tests`]).
    join_tests: Vec<(u32, u32)>,
    /// With some of these, the blocks that a later one branches back to.
    loop_tops: Vec<bool>,
    decoder_entries: Vec<DecoderEntry>,
    short_loops: Vec<ShortLoop>,
    live_blocks: Vec<usize>,
    pool: Vec<Literal>,
    /// (offset of a rel32 in the code, its literal's index in `pool`).
    pool_fix: Vec<(u32, u32)>,
    /// The arrays of the function's `MInst::LoadTable`s, each distinct one
    /// once.
    value_tables: Vec<Constant>,
    /// Deferred jump tables `(lea_disp_off, jt_start, jt_len)` resolved
    /// after relaxation, either locally or by the ELF writer.
    jt_tables: Vec<(u32, u32, u32)>,
    /// Calls, TLS sequences and explicit traps, in emission order. Branch
    /// relaxation remaps these offsets along with the protected calls.
    unwind_barriers: Vec<u32>,
    /// The offsets of the calls, in emission order (remapped as
    /// `unwind_barriers`): `align_loops` leaves loops that call at 16 bytes.
    call_offs: Vec<u32>,
    /// Aligned inline `asm!` blocks: (offset of the `align - 1` NOP bytes
    /// reserved before the code, alignment, code length). Relaxation and
    /// loop alignment move these offsets like the others.
    asm_pads: Vec<(u32, u32, u32)>,
    /// Branch relaxation scratch: `(start, end, target, fixup)` of every
    /// rel32 branch, which of them become short, the ends of those and
    /// the bytes removed up to each.
    rx_cands: Vec<(u32, u32, u32, u32)>,
    rx_short: Vec<bool>,
    rx_ends: Vec<u32>,
    rx_cum: Vec<u32>,
    /// `FORGE_RELAX_VERIFY`: per branch ordinal, the branch is short (the
    /// function is emitted again that way and compared).
    short_br: Vec<bool>,
    /// MSVC C++ EH ([`forge_codegen::wineh`]): the function is the parent
    /// of funclets, or one of them.
    pub eh: Option<EhFrame>,
    /// What the funclet assembly needs back (with `eh`).
    pub eh_out: EhOut,
}

/// The frame of a function with MSVC funclets ([`EmitCtx::eh`]).
#[derive(Clone, Debug)]
pub enum EhFrame {
    /// The parent: its frame gets an UnwindHelp word, which the prologue
    /// sets to -2, and the funclets' slots. `slot_coloring` colors the
    /// pre-outlining IR slots across the whole function (parent and
    /// cleanup/catch pads); any slots appended by outlining, legalization,
    /// or stack protection keep their own groups.
    Parent { slot_coloring: forge_codegen::stack_slots::SlotColoring },
    /// A funclet. It keeps the parent's establisher frame (rdx at entry)
    /// in rbp and finds the parent's slots, which are its IR slots, at
    /// these offsets from it.
    Funclet { parent_slot_off: Vec<u32> },
}

/// Code positions of a function compiled with [`EmitCtx::eh`].
#[derive(Clone, Debug, Default)]
pub struct EhOut {
    /// `(offset, length, IR block of the pad)` of each invoking call.
    pub call_sites: Vec<(u32, u32, u32)>,
    /// Offset of each IR block's code (by block index; `NONE`: none).
    pub block_off: Vec<u32>,
    /// Offset of each stack slot (IR slots first) from the final rsp.
    pub slot_off: Vec<u32>,
    /// Bytes of the callee-saved pushes, rbp's included, and of the locals:
    /// the final rsp plus this is the return address's place.
    pub frame_size: u32,
    /// The parent's UnwindHelp slot (an extra slot) and its offset.
    pub unwind_help_slot: Option<u32>,
    pub unwind_help: u32,
}

/// `EhOut::block_off` of a block without code.
pub const NO_BLOCK: u32 = NONE;

/// Records the array that the `lea` displacement at `at` names: `values` at
/// `width` bytes each, shared with an equal array of the function.
fn push_value_table(tables: &mut Vec<Constant>, at: u32, values: &[u64], width: u32) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes().into_iter().take(width as usize)).collect();
    if let Some(t) = tables.iter_mut().find(|t| t.bytes == bytes) {
        t.align = t.align.max(width);
        t.refs.push(at);
    } else {
        tables.push(Constant { bytes, align: width, refs: vec![at] });
    }
}

struct Frame {
    /// Target uses Windows COFF/SEH framing and unwind records.
    win64: bool,
    /// Function uses the Win64 calling convention (including off Windows).
    win64_abi: bool,
    msvc: bool,
    /// Function target features enable AVX (`+avx` or higher): allowlisted
    /// legacy SSE ops are re-encoded as VEX.128 (`L=0`).
    avx: bool,
    /// Function target features enable AVX2 (`+avx2` or higher).
    avx2: bool,
    /// Function uses 256-bit `ymm` values (`RegEnv::vector_units == 4`).
    ymm: bool,
    /// Function uses 512-bit `zmm` values (`RegEnv::vector_units == 8`):
    /// vector moves and spills are `EVEX.512`. Set only with AVX512F.
    zmm: bool,
    /// The function's target features: no `EVEX` instruction is emitted
    /// that they do not enable.
    features: crate::X86Features,
    /// Function executes `L=1` (256-bit) VEX ops, any 512-bit `EVEX` op, or
    /// receives a `v256`/`v512` in `ymm`/`zmm`: emit `vzeroupper` before
    /// non-YMM calls, tail calls, and returns.
    needs_vzeroupper: bool,
    xscratch: u8,
    needs_frame: bool,
    /// The prologue saves rbp and uses it as a fixed frame base.
    /// Without it (`needs_frame` and not `fp`: an ELF leaf function), the
    /// prologue only pushes the callee-saved registers and moves rsp, which
    /// the DWARF CFI describes, and everything is addressed from rsp.
    fp: bool,
    /// Distance from rbp up to the saved rbp. Zero for a frame record.
    fp_bias: i32,
    /// Callee-saved registers in push order.
    saved: Vec<PReg>,
    /// Nonvolatile XMM registers and their offsets above the final rsp.
    saved_xmm: Vec<(u8, u32)>,
    /// Bytes below the callee-saved area.
    locals: u64,
    realign: u32,
    /// Offset of each 8-byte spill unit above the final rsp.
    spill_off: Vec<u64>,
    /// An MSVC funclet: rbp holds the parent's establisher frame, and the
    /// function's IR stack slots are the parent's, at these offsets from
    /// it. Everything else of the funclet is addressed from rsp.
    funclet: bool,
    parent_slots: Vec<u32>,
    /// The parent of MSVC funclets: offset of its UnwindHelp word, which
    /// the prologue sets to -2.
    unwind_help: Option<u32>,
}

/// A change of the DWARF CFA rules of a frame, at a code offset
/// ([`EmitCtx::cfi_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CfiRow {
    /// The CFA is rsp + this.
    CfaOffset(u32),
    /// The CFA is rbp + this (`mov` or `lea` after `push rbp`).
    CfaRbp(u32),
    /// The CFA is rsp + this again (`pop rbp`).
    CfaRsp(u32),
    /// The register (DWARF number) is saved at CFA - this.
    Saved(u8, u64),
    /// The register (DWARF number) is saved at rsp + this (a realigned
    /// frame: the CFA is no fixed distance from rsp).
    SavedAboveRsp(u8, u32),
    /// The register (DWARF number) holds the caller's value again.
    Restored(u8),
    /// An epilogue starts: keeps the rules of the body.
    Remember,
    /// An epilogue has ended (`ret` or tail call): the rules of the body
    /// hold again for the code after it.
    RestoreState,
}

/// Out-of-line slow path for `MInst::U64ToF` (`rn >= 2^63`), emitted after
/// the function's blocks so the hot `< 2^63` path has no taken branch or dead
/// bytes inline.
struct U64ToFStub {
    fsz: FSz,
    d: u8,
    n: u8,
    /// Index in `Emitter::fixups` of the hot `js <stub>` branch.
    js_fixup: usize,
    /// Code offset right after `cvtsi2sd`/`cvtsi2ss` where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::U64ToF` site (for `.debug_line`).
    loc: u64,
}

/// Out-of-line NaN slow path for `MInst::FMinMax`, emitted after the function's
/// blocks so the hot non-NaN path has no inline NaN handler or skip jump.
struct FMinMaxStub {
    sz: FSz,
    d: u8,
    a: u8,
    b: u8,
    /// Index in `Emitter::fixups` of the hot `jp <stub>` branch.
    jp_fixup: usize,
    /// Code offset right after the non-NaN sequence where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::FMinMax` site (for `.debug_line`).
    loc: u64,
}

/// Out-of-line NaN/overflow slow path for `MInst::FToInt`, emitted after the
/// function's blocks so the hot in-range conversion has no inline slow path.
struct FToIntStub {
    signed: bool,
    isz: Sz,
    fsz: FSz,
    d: u8,
    n: u8,
    /// Index in `Emitter::fixups` of the hot branch to this stub.
    br_fixup: usize,
    /// Code offset right after the hot branch where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::FToInt` site (for `.debug_line`).
    loc: u64,
}

struct Emitter<'a> {
    seh_record: &'a mut Vec<u8>,
    prologue_end: &'a mut u32,
    cfi_rows: &'a mut Vec<(u32, CfiRow)>,
    insts: &'a [MInst],
    infos: &'a [CallInfo],
    asm: &'a [crate::lower::AsmBlob],
    call_locs: &'a [u64],
    /// Source location of each instruction (empty without debug info),
    /// and the location of the line-table row in effect.
    inst_locs: &'a [u64],
    cur_row: u64,
    lines: &'a mut Vec<(u32, u64)>,
    remat_def: &'a [u32],
    table_values: &'a [u64],
    short_tables: bool,
    /// The words of each `MInst::VConst512`.
    consts512: &'a [[u64; 8]],
    /// The words of each `MInst::VexAluPool256` literal.
    consts256: &'a [[u64; 4]],
    value_tables: &'a mut Vec<Constant>,
    jt_tables: &'a mut Vec<(u32, u32, u32)>,
    code: &'a mut Vec<u8>,
    fixups: &'a mut Vec<Fixup>,
    relocs: &'a mut Vec<Reloc>,
    pool: &'a mut Vec<Literal>,
    pool_fix: &'a mut Vec<(u32, u32)>,
    unwind_barriers: &'a mut Vec<u32>,
    call_offs: &'a mut Vec<u32>,
    asm_pads: &'a mut Vec<(u32, u32, u32)>,
    frame: &'a Frame,
    slot_off: &'a [u64],
    /// Offsets of the labels bound so far (NONE otherwise).
    bound: Vec<u32>,
    scratch_busy: bool,
    /// The flags are dead at the gap whose edits are being emitted: a
    /// rematerialized zero may be an `xor` (2-3 bytes instead of 5-6).
    gap_flags_live: bool,
    /// The selected SSE scratch register holds the float value of a parallel
    /// move.
    xscratch_busy: bool,
    /// Cached sign mask currently in `xmm15` (`(sz, abs)`), valid within one
    /// block when `frame.xscratch == 15`.
    xscratch_mask: Option<(FSz, bool)>,
    /// k2 is reserved for the sole constant byte-permute mask of a leaf loop.
    vpermb_mask: Option<u64>,
    /// The adjacent sequence compare -> compress-store -> zero-extend can
    /// reuse k1 and the zero-extended KMOVW result. The byte offset catches
    /// intervening register-allocation edits and address materialization.
    compress_mask: Option<(u32, u8, bool)>,
    rsp_bias: i32,
    num_insts: u32,
    darwin: bool,
    /// Offset and length of the call instruction emitted last.
    last_call: (u32, u32),
    /// (offset of the call, its length, landing pad label, catch) per
    /// unwind edge.
    call_sites: Vec<(u32, u32, u32, bool)>,
    /// The branches to emit with a rel8, by ordinal (empty: the backward
    /// ones to a near target; else only for `FORGE_RELAX_VERIFY`).
    short_br: &'a [bool],
    /// Ordinal of the next branch to a label.
    br_ord: u32,
    /// Offset of the first block that only traps, or NONE.
    trap_at: u32,
    /// Offset and length of the first epilogue emitted (`ret` included),
    /// or NONE.
    epilogue_at: u32,
    epilogue_len: u32,
    cold: bool,
    /// Owning IR block for branch fixups emitted in the current block, or
    /// `NONE` when the block is cold or `call_sink`-sunk.
    cur_src_block: u32,
    /// Code offset that nothing falls through to: the end of a `jmp`,
    /// `ret`, `ud2`, jump table or call that does not return.
    dead_end: u32,
    /// The register of the `setcc` emitted next was zeroed before the
    /// comparison it reads (see [`setcc_zero_first`]).
    setcc_zeroed: bool,
    /// True while emitting shrink-wrapped pre-prologue blocks: `MInst::Ret`
    /// emits a bare `ret` without restoring a frame or setting `epilogue_at`.
    in_pre_prologue: bool,
    /// Natural loop index for each emitted loop header label (`NONE` otherwise).
    loop_header_of: &'a mut [u32],
    label_falls_in: &'a mut [bool],
    /// Innermost natural loop for each IR block (`NONE` outside loops).
    loop_of: &'a [u32],
    /// Enclosing parent loop for each natural loop (`NONE` for outermost).
    loop_parent: &'a [u32],
    /// Deferred `MInst::U64ToF` `>= 2^63` slow-path stubs emitted after blocks.
    u64tof_stubs: Vec<U64ToFStub>,
    /// Deferred `MInst::FMinMax` NaN slow-path stubs emitted after blocks.
    fminmax_stubs: Vec<FMinMaxStub>,
    /// Deferred `MInst::FToInt` NaN/overflow slow-path stubs emitted after blocks.
    ftoint_stubs: Vec<FToIntStub>,
    /// Whether `MInst::U64ToF` emits its `>= 2^63` slow path out-of-line.
    allow_cold_stubs: bool,
    /// See [`EmitCtx::entry_tests`].
    entry_tests: &'a [u32],
    /// See [`EmitCtx::join_tests`].
    join_tests: &'a [(u32, u32)],
    loop_tops: &'a [bool],
    decoder_entries: &'a mut [DecoderEntry],
    /// Code range `[start, end)` of the last macro-fusable flag-setting instruction.
    last_fuse_start: u32,
    last_fuse_end: u32,
}

/// Shortest epilogue (bytes, `ret` included) kept in one copy: the returns
/// after the first jump to it (2 or 5 bytes). Shorter ones are repeated at
/// every return (a jump saves little, and costs a taken branch).
const SHARED_EPILOGUE_MIN: u32 = 8;

/// Stack-probe interval: the smallest guard page (4 KiB) on every target.
const STACK_PROBE_PAGE: u32 = 4096;
/// Bytes a prologue may leave between rsp and the last touched address.
/// The next `call` (or `push`) touches the stack again within a page.
const STACK_PROBE_MAX_UNPROBED: u32 = 1024;
/// Largest frame: rsp/rbp displacements are i32.
const X86_FRAME_MAX: u64 = 0x7fff_0000;
/// Largest frameless-`rbp` stack frame (`Frame::locals`) allowed on ELF.
///
/// `leaf_prologue` probes pages below `rsp` via negative `r11` offsets without
/// moving `rsp` so the `rsp`-based DWARF CFA stays exact until the single
/// `sub rsp, locals`. On Linux kernels older than 4.20, `__do_page_fault`
/// refuses to expand the main-thread stack if a fault occurs more than
/// `65536 + 256` bytes below `rsp`. Capping the conservative upper bound at
/// 60 KiB guarantees `fr.locals < 65536` on every Linux kernel while keeping
/// larger frames on the normal framed prologue (which steps `rsp` page by page).
pub(crate) const FRAMELESS_RBP_STACK_MAX: u64 = 60 * 1024;
/// Upper bound for non-Win64 frames with multi-gigabyte stack slots whose
/// accessed base offsets still fit within `i32` displacements from `rsp`/`rbp`.
const X86_HUGE_FRAME_MAX: u64 = 1u64 << 40;

type R<T> = Result<T, CodegenError>;

fn err<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Invalid(s.into()))
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// Runs register allocation on the lowered function and emits machine code.
pub fn finish(lc: &mut LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &forge_ir::ModuleDecls, darwin: bool) -> R<CompiledFunction> {
    let fast = lc.fast;
    if dump_enabled() {
        eprintln!("== machine code of {} (before register allocation)", f.name);
        for mb in &lc.mblocks {
            eprintln!(
                "mblock {} params {:?} args {:?}",
                mb.id,
                &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize],
                &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize]
            );
            for i in mb.start..mb.end {
                eprintln!("  {i}: {:?}", lc.insts[i as usize]);
            }
        }
    }
    ec.eh_out = EhOut::default();
    if matches!(ec.eh, Some(EhFrame::Parent { .. })) {
        lc.extra_slots.push((8, 8));
        ec.eh_out.unwind_help_slot = Some((f.slots.len() + lc.extra_slots.len() - 1) as u32);
    }
    if !fast {
        hoist_pool_consts(lc);
        machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool, &mut ec.scratch_u32);
    }
    // `env` has `xmm16..xmm31` exactly when the function allocates them.
    build_ra_func(lc, ec, env.allocatable[1].contains(&crate::regs::simd(16)), fast)?;
    // The SSE scratch register (`Frame::xscratch`) is never allocated and
    // holds a whole vector: vector cycles go through it, as float ones do.
    ec.regalloc.set_vector_scratch(true);
    ec.regalloc.set_fast(fast);
    ec.regalloc.set_loop_spill_costs(true);
    ec.regalloc.run(&ec.ra, env, &mut ec.ra_out).map_err(CodegenError::RegAlloc)?;
    // A loop that does not fit in the other GPRs is worth the save and the
    // restore of rbp: allocate again with it, and keep the better result
    // (the first one too if the second allocation fails).
    // With more spills than the 128 bytes above rsp hold, the shorter
    // displacements from rbp are worth more than one more register.
    let rbp_env;
    let mut env = env;
    if lc.rbp_on_loop_spill && !fast {
        let spills = ec.regalloc.int_loop_spill_weight(&ec.ra_out);
        if spills > 0 {
            rbp_env = crate::regs::with_rbp(env);
            let without = std::mem::take(&mut ec.ra_out);
            if ec.regalloc.run(&ec.ra, &rbp_env, &mut ec.ra_out).is_ok()
                && ec.ra_out.num_spill_slots <= 128 / 8
                && ec.regalloc.int_loop_spill_weight(&ec.ra_out) < spills
            {
                lc.allow_rbp = true;
                env = &rbp_env;
            } else {
                ec.ra_out = without;
            }
        }
    }
    ec.ra_out.edits.retain(|e| e.from != e.to);
    apply_allocations(lc, &ec.ra_out);
    if !fast {
        elide_dead_remat_defs(lc, &mut ec.remat_def, &ec.ra_out.dead_remat_defs);
    }
    let frame = layout_frame(lc, ec, env, f, decls, darwin)?;
    if lc.win64 && frame.realign > 0 {
        return Err(CodegenError::Unsupported("over-aligned Win64 frame".into()));
    }
    ec.tails_from = NONE;
    compute_forwarding(lc, ec);
    if !fast {
        // Edge blocks whose moves can run before the branch into them become
        // lone jumps, which the forwarding then skips. (Without the loops of
        // the function, nothing says which moves would land on a back edge.)
        if edge_hoist::enabled()
            && lc.has_emit_order
            && !lc.loop_of.is_empty()
            && edge_hoist::hoist(lc, &ec.forward, &mut ec.ra_out.edits, edge_hoist::reloads(), env, &ec.remat_def) > 0
        {
            compute_forwarding(lc, ec);
        }
        // Blocks that end the same way before a jump to the same block share
        // one copy of that end.
        let ids = lc.num_mblock_ids;
        if tail_merge::enabled() && tail_merge::merge(lc, &mut ec.forward, &mut ec.ra_out.edits, &mut ec.remat_def) > 0 {
            ec.tails_from = ids;
            compute_forwarding(lc, ec);
        }
        // Calls on the rare side of a loop branch go to the end.
        if call_sink::enabled() && lc.has_emit_order {
            call_sink::sink(lc, &ec.forward);
        }
    }
    // One reverse walk per block, including through long runs of loads and
    // copies. The same liveness controls zero rematerialization at RA gaps.
    ec.scratch_bool.resize(lc.insts.len(), false);
    for mb in &lc.mblocks {
        let mut live = false;
        for i in (mb.start as usize..mb.end as usize).rev() {
            let mi = lc.insts[i];
            ec.scratch_bool[i] = live;
            live = mi.reads_flags() || (live && mi.keeps_flags());
        }
    }
    ec.live_blocks.clear();
    ec.live_blocks.extend(
        lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || ec.forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id),
    );
    if !fast {
        edge_order::reorder(lc, &ec.forward, &mut ec.live_blocks);
    }
    let shrink = if !fast {
        shrink_wrap::plan(lc, &frame, &ec.forward, &ec.ra_out.edits, &ec.remat_def, &ec.live_blocks)
    } else {
        None
    };
    if let Some(ref p) = shrink
        && ec.forward.len() < p.total_labels
    {
        let from = ec.forward.len() as u32;
        ec.forward.extend(from..p.total_labels as u32);
    }
    if fast {
        ec.dead_inst.clear();
        ec.dead_inst.resize(lc.insts.len(), false);
        ec.entry_tests.clear();
        ec.entry_tests.resize(lc.num_mblock_ids as usize, NONE);
    } else {
        compute_dead_insts(lc, ec);
        entry_tests(lc, ec);
    }
    ec.decoder_entries.clear();
    ec.short_loops.clear();
    ec.join_tests.clear();
    ec.loop_tops.clear();
    if !fast && !lc.skip_fetch_padding && !lc.loop_parent.is_empty() && lc.pgo_entry_count != Some(0) {
        decoder_entries(lc, ec, shrink.as_ref());
        short_loops(lc, ec, shrink.as_ref());
        join_tests(lc, ec, shrink.as_ref());
    }
    let slot_off = std::mem::take(&mut ec.slot_off);
    let mut short_br = std::mem::take(&mut ec.short_br);
    short_br.clear();
    let r = emit_relaxed(lc, ec, &frame, &slot_off, &mut short_br, darwin, shrink.as_ref());
    ec.slot_off = slot_off;
    ec.short_br = short_br;
    let (num_insts, call_sites, loop_align) = r?;
    let prologue_off = shrink.as_ref().map_or(0, |p| ec.label_off[p.prologue_label as usize]);
    let unwind = if lc.win64 {
        if frame.needs_frame {
            UnwindInfo::WindowsX64 { record: ec.seh_record.clone(), code_len: ec.code.len() as u32, ranges: Vec::new(), cxx: None }
        } else {
            UnwindInfo::None
        }
    } else if needs_dwarf_cfi(&frame) || (frame.needs_frame && !darwin) {
        UnwindInfo::DwarfCfi(encode_cfi_rows(&ec.cfi_rows, ec.code.len() as u32))
    } else {
        compact_unwind(&frame, prologue_off)
    };
    // Also at least the alignment of every `asm!` block (`place_aligned_asm`).
    // Size-optimized (-Os/-Oz) functions default to 1-byte alignment (matching
    // LLVM), keeping only the alignment required by inline jump tables, inline
    // assembly, or explicit function alignment. Link-isolated cold functions
    // without `opt_size` keep a 4-byte floor.
    let base_align = if lc.opt_size {
        1
    } else if lc.skip_fetch_padding {
        4
    } else {
        16
    };
    let mut align = loop_align.max(base_align);
    if !lc.skip_fetch_padding && ec.code.len() <= 64 && ec.jt_tables.is_empty() && loop_align <= 64 {
        // Align small functions to the next power of two of their size (4
        // to 64 bytes) so they never straddle a 16B/32B fetch block or a
        // 64B cache and op-cache line: a hot small function (a recursive
        // one, a callee in a loop) then fetches from one line.
        align = (ec.code.len() as u32).next_power_of_two().clamp(4, 64).max(loop_align);
    }
    let constants = take_constants(ec);
    let mut jump_tables = Vec::new();
    if !ec.jt_tables.is_empty() {
        for &(lea_at, start, len) in &ec.jt_tables {
            let targets = lc.jt_targets[start as usize..(start + len) as usize].iter()
                .map(|&b| ec.label_off[ec.forward[b as usize] as usize]);
            if ec.relocatable_jump_tables {
                jump_tables.push(forge_codegen::JumpTable { lea: lea_at, targets: targets.collect() });
                continue;
            }
            align = align.max(4);
            while !ec.code.len().is_multiple_of(4) {
                ec.code.push(0xCC);
            }
            let base = ec.code.len() as u32;
            let lea_disp = (base as i64 - (lea_at as i64 + 4)) as i32;
            ec.code[lea_at as usize..lea_at as usize + 4].copy_from_slice(&lea_disp.to_le_bytes());
            for target in targets {
                let rel = target as i64 - base as i64;
                if ec.short_tables {
                    let off = i16::try_from(rel)
                        .map_err(|_| CodegenError::Invalid("jump table entry out of reach".into()))?;
                    ec.code.extend_from_slice(&off.to_le_bytes());
                } else {
                    ec.code.extend_from_slice(&(rel as i32).to_le_bytes());
                }
            }
        }
    }
    if !frame.funclet
        && let Some(fid) = decls.func_by_name(&f.name)
    {
        align = align.max(decls.func(fid).align);
    }
    // Landing pads: the call-site table (a jump table after the code is
    // never a return address; the call-site table covers it all the same).
    let mut lsda = Vec::new();
    if ec.eh.is_some() {
        // The funclet assembly turns these into the C++ EH tables.
        let out = &mut ec.eh_out;
        for &(start, len, pad, _) in call_sites.iter() {
            if start == NONE {
                return err("landing pad without code");
            }
            let block = lc.order_block.get(pad as usize).copied().ok_or_else(|| CodegenError::Invalid("landing pad without a block".into()))?;
            out.call_sites.push((start, len, block));
        }
        out.block_off = lc.mblock_of.iter().map(|&m| if m == NONE { NONE } else { ec.label_off[ec.forward[m as usize] as usize] }).collect();
        out.slot_off = ec.slot_off.iter().map(|&o| o as u32).collect();
        out.frame_size = 8 + 8 * frame.saved.len() as u32 + frame.locals as u32;
        out.unwind_help = frame.unwind_help.unwrap_or(0);
    } else if !call_sites.is_empty() {
        let mut sites = Vec::with_capacity(call_sites.len());
        for &(start, len, pad, catch) in call_sites.iter() {
            let pad = ec.label_off[ec.forward[pad as usize] as usize];
            if pad == NONE || start == NONE {
                return err("landing pad without code");
            }
            sites.push(forge_codegen::CallSite { start, len, pad, catch });
        }
        forge_codegen::coalesce_call_sites(&mut sites, ec.code.len() as u32, |start, end| {
            let i = ec.unwind_barriers.partition_point(|&at| at < start);
            ec.unwind_barriers.get(i).is_none_or(|&at| at >= end)
        });
        lsda = forge_codegen::build_lsda(&mut sites, ec.code.len() as u32);
    }
    let has_debug_vars = !frame.funclet
        && decls
            .debug
            .as_ref()
            .zip(decls.func_by_name(&f.name))
            .is_some_and(|(d, fid)| d.has_vars_for(fid));
    let (debug_frame_base, debug_slots) = if has_debug_vars {
        let nir = f.slots.len().min(ec.slot_off.len());
        if frame.win64 {
            if !frame.needs_frame || frame.realign > 0 {
                let slots = ec.slot_off[..nir]
                    .iter()
                    .enumerate()
                    .filter(|&(slot, _)| f.slots[slot].align <= 16)
                    .map(|(slot, &off)| (slot as u32, off as i64))
                    .collect();
                (forge_codegen::DebugFrameBase::StackPointer, slots)
            } else {
                let rbp_above_locals = frame.locals as i64 + 8 * frame.saved.len() as i64;
                let slots = ec.slot_off[..nir]
                    .iter()
                    .enumerate()
                    .filter(|&(slot, _)| f.slots[slot].align <= 16)
                    .map(|(slot, &off)| (slot as u32, off as i64 - rbp_above_locals))
                    .collect();
                (forge_codegen::DebugFrameBase::FramePointer, slots)
            }
        } else if frame.realign > 0 {
            let slots = ec.slot_off[..nir]
                .iter()
                .enumerate()
                .map(|(slot, &off)| (slot as u32, off as i64))
                .collect();
            (forge_codegen::DebugFrameBase::StackPointer, slots)
        } else {
            let cfa_above_locals =
                frame.locals as i64 + 8 * frame.saved.len() as i64 + if frame.fp { 16 } else { 8 };
            let slots = ec.slot_off[..nir]
                .iter()
                .enumerate()
                .map(|(slot, &off)| (slot as u32, off as i64 - cfa_above_locals))
                .collect();
            (forge_codegen::DebugFrameBase::Cfa, slots)
        }
    } else {
        (forge_codegen::DebugFrameBase::Cfa, Vec::new())
    };
    Ok(CompiledFunction {
        lines: std::mem::take(&mut ec.lines),
        code: std::mem::take(&mut ec.code),
        relocs: ec.relocs.clone(),
        align,
        // Also the frame description the ELF writer turns into `.eh_frame`.
        unwind,
        num_insts,
        lsda,
        cold: false,
        debug_frame_base,
        debug_slots,
        jump_tables,
        constants,
    })
}

/// The constants the emitted code refers to, as the object writer takes them.
fn take_constants(ec: &mut EmitCtx) -> Vec<Constant> {
    let mut out: Vec<Constant> = ec
        .pool
        .iter()
        .map(|lit| Constant { bytes: lit.to_bytes()[..lit.size as usize].to_vec(), align: lit.size, refs: Vec::new() })
        .collect();
    for &(at, idx) in &ec.pool_fix {
        out[idx as usize].refs.push(at);
    }
    out.append(&mut ec.value_tables);
    out
}

type EmittedCallSites = Vec<(u32, u32, u32, bool)>;

/// Substitute physical registers and discard copies between GPRs known to
/// contain the same bits (notably two shifts loading the same count into CL).
fn apply_allocations(lc: &mut LowerCtx, ra: &RaOutput) {
    let distinct: [usize; 16] = std::array::from_fn(|i| i);
    let mut operand = 0;
    let mut edit = 0;
    for mb in &lc.mblocks {
        let mut contents = distinct;
        for i in mb.start..mb.end {
            let mi = &mut lc.insts[i as usize];
            if ra.edits.get(edit).is_some_and(|e| e.gap == i) {
                contents = distinct;
                while ra.edits.get(edit).is_some_and(|e| e.gap == i) { edit += 1; }
            }
            if mi.clobbers(&lc.call_infos).is_some() { contents = distinct; }
            let copy = matches!(mi, MInst::Mov { .. });
            mi.visit_operands(&lc.call_infos, &mut |r, kind| {
                if r.is_virtual() { *r = Reg::preg(ra.allocs[operand]); }
                if !copy && kind != OperandKind::Use && !is_xmm(r.to_preg()) {
                    contents[r.to_preg().index()] = distinct.len() + operand;
                }
                operand += 1;
            });
            if let MInst::Mov { rd, rm } = mi {
                let (d, s) = (rd.to_preg(), rm.to_preg());
                if !is_xmm(d) && !is_xmm(s) && is_ra_preg(d) && is_ra_preg(s) {
                    if contents[d.index()] == contents[s.index()] { *rm = *rd; }
                    contents[d.index()] = contents[s.index()];
                } else if !is_xmm(d) && is_ra_preg(d) {
                    contents[d.index()] = distinct.len() + operand - 1;
                }
            }
        }
    }
    debug_assert_eq!(operand, ra.allocs.len());
}

/// `FORGE_NO_SHL_REMAT=1`: no rematerialization of `x << 1..=3`.
fn shl_remat_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_SHL_REMAT").is_none())
}

/// Replaces dead rematerializable definitions (whose defining piece is never
/// read after register allocation) with elided self-copies, while preserving
/// their original `MInst` past the end of all `mblocks` for `remat_def`
/// lookups.
fn elide_dead_remat_defs(lc: &mut LowerCtx, remat_def: &mut [u32], dead: &[(u32, u32)]) {
    if dead.is_empty() {
        return;
    }
    let has_locs = lc.inst_locs.len() == lc.insts.len();
    let nop = MInst::Mov { rd: Reg::preg(PReg(0)), rm: Reg::preg(PReg(0)) };
    for &(v, def_inst) in dead {
        let di = def_inst as usize;
        if remat_def.get(v as usize).copied() != Some(def_inst) || di >= lc.insts.len() {
            continue;
        }
        // `machine_dce` drops a redundant `test rd, rd` after a flag-setting
        // `AluImm` (e.g. `add`/`sub`), leaving a later `setcc`/`cmov`/`jcc`
        // reading its flags without reading `rd`. Never elide a flag-writing
        // def whose flags still reach a reader in the same block.
        if !lc.insts[di].keeps_flags() {
            let Some(mb) = lc.mblocks.iter().find(|mb| (mb.start as usize..mb.end as usize).contains(&di)) else {
                continue;
            };
            let mut flags_read = false;
            for mi in &lc.insts[di + 1..mb.end as usize] {
                if mi.reads_flags() {
                    flags_read = true;
                    break;
                }
                if !mi.keeps_flags() {
                    break;
                }
            }
            if flags_read {
                continue;
            }
        }
        let saved = lc.insts.len() as u32;
        lc.insts.push(lc.insts[di]);
        if has_locs {
            lc.inst_locs.push(0);
        }
        remat_def[v as usize] = saved;
        lc.insts[di] = nop;
    }
}

/// Finds the blocks that only compare two integers (or one with an
/// immediate) and branch on the result, with no moves of the allocator in
/// them: the test of a loop laid out with its test at the bottom, entered by
/// a jump to that test. A jump to such a block that would fall through to
/// one of the branch's targets is emitted as a copy of the test instead
/// (`Emitter::entry_test`), as a rotated loop: the entry costs no taken
/// branch, and a loop that does not run at all skips it with one.
fn entry_tests(lc: &LowerCtx, ec: &mut EmitCtx) {
    ec.entry_tests.clear();
    ec.entry_tests.resize(lc.num_mblock_ids as usize, NONE);
    let edits = &ec.ra_out.edits;
    for mb in &lc.mblocks {
        let i = mb.start as usize;
        if mb.end as usize != i + 2 || mb.id as usize >= ec.entry_tests.len() {
            continue;
        }
        let test = matches!(lc.insts[i], MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. });
        if !test || !matches!(lc.insts[i + 1], MInst::CondBr { .. }) || ec.dead_inst[i] || ec.dead_inst[i + 1] {
            continue;
        }
        let k = edits.partition_point(|e| e.gap < mb.start);
        if edits.get(k).is_some_and(|e| e.gap < mb.end) {
            continue;
        }
        ec.entry_tests[mb.id as usize] = i as u32;
    }
}

/// Finds the decoders whose way in is worth a copy of the loop's tests: a
/// short loop that several longer paths come back into (a UTF-8 decoder,
/// whose loop is the one-byte case), laid out with two tests at its bottom,
/// the end of the input then the kind of the next character, and entered by
/// a jump to the first. Most texts are short: the entry falls into the loop
/// instead (see [`align_loops`] for where that starts), rather than take a
/// branch to the end of it and another back.
///
/// Both tests are blocks of their own, compares with a few instructions on
/// integers before the second, and no moves of the allocator in them: their
/// copies run instead of them. A loop with another way in stays as it is,
/// the copy would be on one of them only. So does one with a loop in it,
/// which is where its time goes.
#[inline(never)]
fn decoder_entries(lc: &LowerCtx, ec: &mut EmitCtx, shrink: Option<&shrink_wrap::ShrinkWrapPlan>) {
    /// The most loops of a function whose longer paths are looked for: that
    /// reads the blocks up to its end.
    const MOST: usize = 64;
    /// The most blocks of the short loop.
    const SHORT: usize = 8;
    /// The most instructions of the second test, without its branch.
    const TESTS: usize = 4;
    /// The most branches of a short loop whose longer paths share their end.
    const BRANCHES: usize = 3;
    let order = shrink.map_or(ec.live_blocks.as_slice(), |p| p.post_blocks.as_slice());
    let edits = &ec.ra_out.edits;
    let block = |k: usize| order.get(k).map(|&li| &lc.mblocks[li]);
    let id = |label: u32| ec.forward[label as usize];
    let mut looked_at = 0;
    for k in 1..order.len() {
        if looked_at == MOST {
            return;
        }
        let (from, header) = (block(k - 1).unwrap(), block(k).unwrap());
        let MInst::Jump { target } = lc.insts[from.end as usize - 1] else { continue };
        let test = id(target);
        let loop_id = lc.loop_of.get(header.ir_block as usize).copied().unwrap_or(NONE);
        let inside = |mb: &crate::lower::MBlock| block_in_loop(lc, mb.ir_block, loop_id);
        if loop_id == NONE || test == header.id || ec.entry_tests[test as usize] == NONE || inside(from) || header.cold
            || lc.loop_parent.contains(&loop_id)
        {
            continue;
        }
        let Some(last) = (k + 1..k + SHORT).find(|&q| block(q).is_some_and(|mb| mb.id == test)) else { continue };
        let (first, Some(second)) = (block(last).unwrap(), block(last + 1)) else { continue };
        let short = |label: u32| (k..=last + 1).any(|q| block(q).unwrap().id == label);
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[first.end as usize - 1] else { continue };
        let (a, b) = (id(taken), id(not_taken));
        if !(a == second.id && !short(b) || b == second.id && !short(a)) || !(k..=last + 1).all(|q| inside(block(q).unwrap())) {
            continue;
        }
        // The second test, which closes the loop.
        let (start, end) = (second.start as usize, second.end as usize);
        let [tests @ .., MInst::CondBr { taken, not_taken, .. }] = &lc.insts[start..end] else { continue };
        let (a, b) = (id(*taken), id(*not_taken));
        let gpr = |op: LoadOp| !matches!(op, LoadOp::F16 | LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256 | LoadOp::V512 | LoadOp::Z32x2);
        let copies = match tests {
            [first @ .., MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }] => {
                (1..TESTS).contains(&first.len()) && first.iter().all(|i| match i {
                    MInst::Load { op, .. } => gpr(*op),
                    MInst::Lea { .. } | MInst::Mov { .. } | MInst::Alu { .. } | MInst::AluImm { .. } => true,
                    _ => false,
                })
            }
            [MInst::CmpMem { .. } | MInst::CmpMemImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }] => true,
            _ => false,
        };
        let edit = edits.partition_point(|e| e.gap < second.start);
        if !copies || !(a == header.id && !short(b) || b == header.id && !short(a))
            || edits.get(edit).is_some_and(|e| e.gap < second.end)
            || ec.dead_inst[start..end].contains(&true)
        {
            continue;
        }
        let back = |mb: &crate::lower::MBlock| {
            inside(mb) && match lc.insts[mb.end as usize - 1] {
                MInst::Jump { target } => short(id(target)),
                MInst::CondBr { taken, not_taken, .. } => short(id(taken)) || short(id(not_taken)),
                _ => false,
            }
        };
        // Several paths: more than one jump back, or a branch before it.
        looked_at += 1;
        let long = (last + 2..order.len()).map(|q| block(q).unwrap()).filter(|mb| inside(mb) && !mb.cold);
        let (mut backs, mut branches) = (0, 0);
        for mb in long {
            backs += back(mb) as u32;
            branches += matches!(lc.insts[mb.end as usize - 1], MInst::CondBr { .. }) as u32;
        }
        if backs == 0 || backs + branches < 2 {
            continue;
        }
        // The copy is on the only way in.
        let mut succs = smallvec::SmallVec::new();
        if order.iter().map(|&li| &lc.mblocks[li]).any(|mb| {
            mb.id != from.id && !inside(mb) && {
                term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
                succs.iter().any(|&l| short(id(l)))
            }
        }) {
            continue;
        }
        let falls_in = |q: usize| match lc.insts[block(q - 1).unwrap().end as usize - 1] {
            MInst::Jump { target } => id(target) == block(q).unwrap().id,
            MInst::CondBr { taken, not_taken, .. } => [taken, not_taken].map(id).contains(&block(q).unwrap().id),
            _ => true,
        };
        let mut paths = [NONE; 4];
        let starts = (last + 2..order.len()).filter(|&q| inside(block(q).unwrap()) && !block(q).unwrap().cold && !falls_in(q));
        for (p, q) in paths.iter_mut().zip(starts) {
            *p = block(q).unwrap().id;
        }
        // Such a loop does not start a line (`align_loops`). With more
        // branches than the predictor follows, a way in that falls into it
        // makes each turn wait.
        let branches = (k..=last + 1).filter(|&q| matches!(lc.insts[block(q).unwrap().end as usize - 1], MInst::CondBr { .. })).count();
        if paths[0] == NONE && branches > BRANCHES {
            continue;
        }
        ec.decoder_entries.push(DecoderEntry {
            header: header.id,
            test,
            tests: [((first.start, first.end), second.id), ((second.start, second.end), header.id)],
            end: block(last + 2).unwrap().id,
            paths,
            copied: false,
            fill: turn_ops(lc, ec, &order[k..=last + 1]) + 1 == TURN,
        });
    }
}

/// Finds the blocks where paths of a loop meet to do a short test, such as
/// the characters of all lengths that a UTF-8 decoder compares with one. If
/// the branch they take there is one of the loop, the jumps to such a block
/// are emitted as copies of it: a path that takes the branch then has one
/// taken branch less, any other path as many as before. A loop that divides
/// waits for that and gets no copies.
#[inline(never)]
fn join_tests(lc: &LowerCtx, ec: &mut EmitCtx, shrink: Option<&shrink_wrap::ShrinkWrapPlan>) {
    /// The most instructions before the compare.
    const BEFORE: usize = 4;
    /// The most copies of one block.
    const COPIES: u32 = 8;
    let order = shrink.map_or(ec.live_blocks.as_slice(), |p| p.post_blocks.as_slice());
    let edits = &ec.ra_out.edits;
    let id = |label: u32| ec.forward[label as usize];
    let mut jumps: Vec<u32> = Vec::new();
    let mut divides: Vec<bool> = Vec::new();
    for (k, &li) in order.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let loop_id = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
        if loop_id == NONE || mb.cold || mb.sunk {
            continue;
        }
        let (start, end) = (mb.start as usize, mb.end as usize);
        let [tests @ .., MInst::CondBr { taken, not_taken, .. }] = &lc.insts[start..end] else { continue };
        let Some(&next) = order.get(k + 1) else { continue };
        let next = lc.mblocks[next].id;
        let to = match (id(*taken), id(*not_taken)) {
            (t, e) if t == next && e != next => e,
            (t, e) if e == next && t != next => t,
            _ => continue,
        };
        if !short_tests(tests, BEFORE)
            || edits.get(edits.partition_point(|e| e.gap < mb.start)).is_some_and(|e| e.gap < mb.end)
            || ec.dead_inst[start..end].contains(&true)
        {
            continue;
        }
        if jumps.is_empty() {
            jumps.resize(ec.forward.len(), 0);
            divides.resize(lc.loop_parent.len(), false);
            for &li in order {
                let b = &lc.mblocks[li];
                if let MInst::Jump { target } = lc.insts[b.end as usize - 1] {
                    jumps[id(target) as usize] += 1;
                }
                let mut l = lc.loop_of.get(b.ir_block as usize).copied().unwrap_or(NONE);
                if l != NONE && !b.cold && !b.sunk && !divides[l as usize] && lc.insts[b.start as usize..b.end as usize].iter().any(is_division) {
                    while l != NONE {
                        divides[l as usize] = true;
                        l = lc.loop_parent[l as usize];
                    }
                }
            }
        }
        if !(1..=COPIES).contains(&jumps[mb.id as usize]) || divides[loop_id as usize] {
            continue;
        }
        let stays = order.iter().map(|&li| &lc.mblocks[li]).any(|b| b.id == to && !b.cold && !b.sunk && block_in_loop(lc, b.ir_block, loop_id));
        if !stays {
            continue;
        }
        if ec.join_tests.is_empty() {
            ec.join_tests.resize(ec.forward.len(), (NONE, NONE));
        }
        ec.join_tests[mb.id as usize] = (mb.start, mb.end);
    }
    if ec.join_tests.is_empty() {
        return;
    }
    ec.loop_tops.resize(ec.forward.len(), false);
    let mut seen = vec![false; ec.forward.len()];
    for &li in order {
        let mb = &lc.mblocks[li];
        seen[mb.id as usize] = true;
        let targets = match lc.insts[mb.end as usize - 1] {
            MInst::Jump { target } => [target; 2],
            MInst::CondBr { taken, not_taken, .. } => [taken, not_taken],
            _ => continue,
        };
        for t in targets.map(id) {
            ec.loop_tops[t as usize] |= seen[t as usize];
        }
    }
}

/// Whether `i` is a division or a square root.
fn is_division(i: &MInst) -> bool {
    match i {
        MInst::Div { .. } => true,
        MInst::VAlu { op, .. }
        | MInst::VAluMem { op, .. }
        | MInst::VAluPool { op, .. }
        | MInst::VAluPoolV { op, .. }
        | MInst::VUn { op, .. }
        | MInst::VUnMem { op, .. }
        | MInst::VexAlu256 { op, .. } => {
            use crate::inst::sse::*;
            matches!(*op, DIVSS | DIVSD | DIVPS | DIVPD | SQRTSS | SQRTSD | SQRTPS | SQRTPD)
        }
        _ => false,
    }
}

/// Whether `tests` is a compare of integers after at most `most` simple
/// instructions on integers, or a compare with memory.
fn short_tests(tests: &[MInst], most: usize) -> bool {
    let gpr = |op: LoadOp| !matches!(op, LoadOp::F16 | LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256 | LoadOp::V512 | LoadOp::Z32x2);
    match tests {
        [first @ .., MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }] => {
            first.len() <= most && first.iter().all(|i| match i {
                MInst::Load { op, .. } => gpr(*op),
                MInst::Lea { .. } | MInst::Mov { .. } | MInst::Alu { .. } | MInst::AluImm { .. } => true,
                _ => false,
            })
        }
        [MInst::CmpMem { .. } | MInst::CmpMemImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }] => true,
        _ => false,
    }
}

/// The operations that Zen 4 and the wide Intel cores dispatch per cycle. A turn
/// of one less makes groups that start at another operation each time, and
/// some of these orders keep two operations waiting for the same unit: measured,
/// 1.2 cycles for a turn of five and 1.0 with a `nop` as the sixth.
const TURN: usize = 6;

/// The operations of a turn through `blocks`, laid out in this order: a
/// compare and its branch are one, and a register copy to itself none.
fn turn_ops(lc: &LowerCtx, ec: &EmitCtx, blocks: &[usize]) -> usize {
    let edits = &ec.ra_out.edits;
    let mut ops = 0;
    for &li in blocks {
        let mb = &lc.mblocks[li];
        ops += edits[edits.partition_point(|e| e.gap < mb.start)..].iter().take_while(|e| e.gap < mb.end).count();
        for i in mb.start as usize..mb.end as usize {
            let mi = &lc.insts[i];
            ops += usize::from(!ec.dead_inst[i] && !elided_copy(mi) && !matches!(mi, MInst::Jump { .. } | MInst::CondBr { .. }));
        }
    }
    ops
}

/// Finds the short loops that longer paths come back into, as in
/// [`decoder_entries`], but that are laid out behind one of these paths. So
/// is a decoder with two branches back. No copy is of use there, the loop
/// only gets its place ([`align_loops`]), if it has more branches than the
/// predictor follows in a line. The padding is behind a jump, it never runs.
#[inline(never)]
fn short_loops(lc: &LowerCtx, ec: &mut EmitCtx, shrink: Option<&shrink_wrap::ShrinkWrapPlan>) {
    /// The most loops of a function whose longer paths are looked for.
    const MOST: usize = 64;
    /// The most blocks of a short loop, and the fewest branches.
    const BLOCKS: usize = 8;
    const BRANCHES: usize = 3;
    let order = shrink.map_or(ec.live_blocks.as_slice(), |p| p.post_blocks.as_slice());
    let block = |k: usize| &lc.mblocks[order[k]];
    let of = |end: u32| match lc.insts[end as usize - 1] {
        MInst::Jump { target } => [ec.forward[target as usize], NONE],
        MInst::CondBr { taken, not_taken, .. } => [ec.forward[taken as usize], ec.forward[not_taken as usize]],
        _ => [NONE; 2],
    };
    let targets = |mb: &crate::lower::MBlock| of(mb.end);
    // Whether the code of `mb` may run on into block `next`, maybe behind a
    // copy of the test it jumps to (`Emitter::entry_test`).
    let falls_into = |mb: &crate::lower::MBlock, next: u32| match targets(mb) {
        [NONE, _] => true,
        [to, NONE] if to != next => ec.entry_tests.get(to as usize).is_some_and(|&i| i != NONE && of(i + 2).contains(&next)),
        to => to.contains(&next),
    };
    let mut looked_at = 0;
    for k in 1..order.len() {
        let (from, header) = (block(k - 1), block(k));
        let loop_id = lc.loop_of.get(header.ir_block as usize).copied().unwrap_or(NONE);
        let inside = |mb: &crate::lower::MBlock| !mb.cold && lc.loop_of.get(mb.ir_block as usize) == Some(&loop_id);
        if loop_id == NONE || !inside(from) || !inside(header)
            || falls_into(from, header.id)
            || lc.loop_parent.contains(&loop_id)
            || ec.short_loops.last().is_some_and(|s| s.loop_id == loop_id)
        {
            continue;
        }
        // Up to the first branch back to its start.
        let Some(last) = (k..order.len().min(k + BLOCKS)).take_while(|&q| inside(block(q)))
            .find(|&q| targets(block(q)).contains(&header.id)) else { continue };
        let short = |label: &u32| (k..=last).any(|q| block(q).id == *label);
        let blocks = || (k..=last).map(block);
        if blocks().filter(|mb| targets(mb)[1] != NONE).count() < BRANCHES
            || targets(block(last)).iter().filter(|t| short(t)).count() != 1
            || last + 1 == order.len()
        {
            continue;
        }
        if looked_at == MOST {
            return;
        }
        looked_at += 1;
        let paths = (0..k).chain(last + 1..order.len()).map(block).filter(|mb| inside(mb) && targets(mb).iter().any(short));
        if paths.take(2).count() == 2 {
            ec.short_loops.push(ShortLoop { loop_id, header: header.id, end: block(last + 1).id });
        }
    }
}

/// Emits the function, relaxes its branches, aligns loop headers and aligned
/// `asm!` blocks, and resolves them.
fn emit_relaxed(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u64],
    short_br: &mut Vec<bool>,
    darwin: bool,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) -> R<(u32, EmittedCallSites, u32)> {
    let fast = lc.fast;
    // Try half-width jump tables. Before relaxation the entire function is
    // an upper bound on every table displacement, except for up to 31 bytes
    // of padding per loop header. Inline asm already reserved its padding.
    // Re-emit only oversized dispatchers, before any fixups are applied.
    // A table in another section has no function-local distance bound.
    ec.short_tables = !ec.relocatable_jump_tables && !fast && !lc.jt_targets.is_empty();
    let mut emitted = emit_once(lc, ec, frame, slot_off, &[], darwin, shrink)?;
    if ec.short_tables {
        let headers = ec.loop_header_of.iter().filter(|&&l| l != NONE).count();
        // Bound the last table's base, not its end: entries point back
        // into the code. Include inter-table padding in the same order as
        // final emission.
        let mut bound = ec.code.len() + 31 * headers;
        let too_far = ec.jt_tables.iter().any(|&(_, _, len)| {
            let base = bound.next_multiple_of(4);
            bound = base + 2 * len as usize;
            base > 1 << 15
        });
        if too_far {
            ec.short_tables = false;
            emitted = emit_once(lc, ec, frame, slot_off, &[], darwin, shrink)?;
        }
    }
    let (num_insts, mut call_sites, num_branches) = emitted;
    let loop_align = if !fast {
        thread_jumps(ec);
        if !relax_env().0 {
            relax(ec, &mut call_sites);
        }
        if relax_env().1 {
            resolve(ec)?;
            // The same function emitted with the same branches short must be
            // the same bytes.
            let code = ec.code.clone();
            let labels = ec.label_off.clone();
            let relocs: Vec<u32> = ec.relocs.iter().map(|r| r.offset).collect();
            short_br.clear();
            short_br.resize(num_branches as usize, false);
            for fx in ec.fixups.iter() {
                if fx.ord != NONE && fx.kind == FixKind::Rel8 {
                    short_br[fx.ord as usize] = true;
                }
            }
            let again = emit_once(lc, ec, frame, slot_off, short_br, darwin, shrink)?;
            thread_jumps(ec);
            resolve(ec)?;
            let same = code == ec.code
                && labels == ec.label_off
                && relocs.iter().copied().eq(ec.relocs.iter().map(|r| r.offset))
                && call_sites == again.1
                && again.2 == num_branches;
            if !same {
                return err(format!(
                    "branch relaxation: compacted code ({} bytes) differs from the code emitted short ({} bytes)",
                    code.len(),
                    ec.code.len()
                ));
            }
        }
        let min_off = if lc.win64 && frame.needs_frame && ec.seh_record.len() >= 2 {
            u32::from(ec.seh_record[1])
        } else if needs_dwarf_cfi(frame) {
            ec.prologue_end
        } else if let Some(p) = shrink {
            ec.label_off[lc.mblocks[p.post_blocks[0]].id as usize]
        } else {
            0
        };
        fold_trivial_jumps(ec, &mut call_sites, min_off);
        align_loops(lc, ec, &mut call_sites, min_off)
    } else {
        0
    };
    let asm_align = place_aligned_asm(ec);
    resolve(ec)?;
    Ok((num_insts, call_sites, loop_align.max(asm_align)))
}

/// (`FORGE_NO_RELAX`, `FORGE_RELAX_VERIFY`).
fn relax_env() -> (bool, bool) {
    static ENV: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| (std::env::var_os("FORGE_NO_RELAX").is_some(), std::env::var_os("FORGE_RELAX_VERIFY").is_some()))
}

/// One emission of the body: `(instructions, call sites, branches to labels)`.
fn emit_once(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u64],
    short_br: &[bool],
    darwin: bool,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) -> R<(u32, EmittedCallSites, u32)> {
    let total_labels = shrink.map_or(lc.num_mblock_ids as usize, |p| p.total_labels);
    ec.prologue_end = 0;
    ec.cfi_rows.clear();
    ec.code.clear();
    ec.fixups.clear();
    ec.relocs.clear();
    ec.pool.clear();
    ec.pool_fix.clear();
    ec.value_tables.clear();
    ec.jt_tables.clear();
    ec.unwind_barriers.clear();
    ec.call_offs.clear();
    ec.asm_pads.clear();
    ec.lines.clear();
    ec.label_off.clear();
    ec.label_off.resize(total_labels, NONE);
    ec.loop_header_of.clear();
    ec.loop_header_of.resize(total_labels, NONE);
    ec.label_falls_in.clear();
    ec.label_falls_in.resize(total_labels, false);
    for e in &mut ec.decoder_entries {
        e.copied = false;
    }
    let mut em = Emitter {
        seh_record: &mut ec.seh_record,
        prologue_end: &mut ec.prologue_end,
        cfi_rows: &mut ec.cfi_rows,
        insts: &lc.insts,
        infos: &lc.call_infos,
        asm: &lc.asm,
        call_locs: &lc.call_locs,
        inst_locs: if lc.inst_locs.len() == lc.insts.len() { &lc.inst_locs } else { &[] },
        cur_row: 0,
        lines: &mut ec.lines,
        remat_def: &ec.remat_def,
        table_values: &lc.table_values,
        short_tables: ec.short_tables,
        consts512: &lc.consts512,
        consts256: &lc.consts256,
        value_tables: &mut ec.value_tables,
        jt_tables: &mut ec.jt_tables,
        code: &mut ec.code,
        fixups: &mut ec.fixups,
        relocs: &mut ec.relocs,
        pool: &mut ec.pool,
        pool_fix: &mut ec.pool_fix,
        unwind_barriers: &mut ec.unwind_barriers,
        call_offs: &mut ec.call_offs,
        asm_pads: &mut ec.asm_pads,
        frame,
        slot_off,
        bound: vec![NONE; total_labels],
        scratch_busy: false,
        gap_flags_live: true,
        xscratch_busy: false,
        xscratch_mask: None,
        vpermb_mask: None,
        compress_mask: None,
        rsp_bias: 0,
        num_insts: 0,
        darwin,
        last_call: (NONE, 0),
        call_sites: Vec::new(),
        short_br,
        br_ord: 0,
        trap_at: NONE,
        epilogue_at: NONE,
        epilogue_len: 0,
        cold: false,
        cur_src_block: NONE,
        dead_end: NONE,
        setcc_zeroed: false,
        in_pre_prologue: false,
        loop_header_of: &mut ec.loop_header_of,
        label_falls_in: &mut ec.label_falls_in,
        loop_of: &lc.loop_of,
        loop_parent: &lc.loop_parent,
        u64tof_stubs: Vec::new(),
        fminmax_stubs: Vec::new(),
        ftoint_stubs: Vec::new(),
        allow_cold_stubs: true,
        entry_tests: &ec.entry_tests,
        join_tests: &ec.join_tests,
        loop_tops: &ec.loop_tops,
        decoder_entries: &mut ec.decoder_entries,
        last_fuse_start: NONE,
        last_fuse_end: NONE,
    };
    emit_body(
        &mut em,
        lc,
        &ec.ra_out,
        &ec.forward,
        &mut ec.label_off,
        &mut ec.live_blocks,
        &ec.scratch_bool,
        shrink,
        &ec.dead_inst,
    )?;
    Ok((em.num_insts, std::mem::take(&mut em.call_sites), em.br_ord))
}

/// Threads branches and jump-table entries past unconditional `jmp`
/// trampolines (`jmp L1` -> `L1: jmp L2` becomes `jmp L2`).
///
/// Preserves `FORGE_RELAX_VERIFY=1`: any backward branch to an already-emitted
/// `jmp` is emitted with an ordinal (not pre-shortened to `Rel8` in
/// `emit_body`), so both unrelaxed and `short_br` emissions thread the exact
/// same fixups.
fn thread_jumps(ec: &mut EmitCtx) -> bool {
    let target_of = |ec: &EmitCtx, fx: &Fixup| {
        if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        }
    };
    let mut jumps: Vec<(u32, u32)> = Vec::new();
    for (k, fx) in ec.fixups.iter().enumerate() {
        if fx.jt_base != NONE {
            continue;
        }
        let is_jmp = match fx.kind {
            FixKind::Jmp32 => fx.at >= 1 && ec.code[fx.at as usize - 1] == 0xE9,
            FixKind::Rel8 => fx.at >= 1 && ec.code[fx.at as usize - 1] == 0xEB,
            _ => false,
        };
        if is_jmp {
            jumps.push((fx.at - 1, k as u32));
        }
    }
    if jumps.is_empty() {
        return false;
    }
    jumps.sort_unstable_by_key(|&(start, _)| start);
    let mut changed = false;
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if fx.label == NONE {
            continue;
        }
        let fx_start = match fx.kind {
            FixKind::Jmp32 | FixKind::Rel8 => fx.at - 1,
            FixKind::Jcc32 => fx.at - 2,
            FixKind::Rel32 => NONE,
        };
        let mut t = target_of(ec, &fx);
        if t == NONE {
            continue;
        }
        let mut via = NONE;
        for _ in 0..16 {
            let Ok(pos) = jumps.binary_search_by_key(&t, |&(start, _)| start) else { break };
            let g_idx = jumps[pos].1;
            if g_idx as usize == i {
                break;
            }
            let g = ec.fixups[g_idx as usize];
            let d = target_of(ec, &g);
            if d == NONE || d == t || d == fx_start {
                break;
            }
            t = d;
            via = g_idx;
        }
        if via == NONE {
            continue;
        }
        if fx.kind == FixKind::Rel8 && !(-128..=127).contains(&(t as i64 - (fx.at as i64 + 1))) {
            continue;
        }
        let g = ec.fixups[via as usize];
        ec.fixups[i].label = g.label;
        ec.fixups[i].target = g.target;
        changed = true;
    }
    changed
}

/// Removes fallthrough jumps (`jmp +0` to the immediately following
/// instruction) and folds `jcc 1f; jmp L; 1:` into `j!cc L` after branch
/// relaxation. Only deletes bytes (strictly shortening all `Rel8` spans) and
/// runs before `align_loops` and `resolve`.
fn fold_trivial_jumps(ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)], min_off: u32) -> u32 {
    let target_of = |ec: &EmitCtx, fx: &Fixup| {
        if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        }
    };
    let jmp_span = |code: &[u8], fx: &Fixup| -> Option<(u32, u32)> {
        if fx.jt_base != NONE || fx.at == 0 {
            return None;
        }
        match fx.kind {
            FixKind::Jmp32 if code[fx.at as usize - 1] == 0xE9 => Some((fx.at - 1, fx.at + 4)),
            FixKind::Rel8 if code[fx.at as usize - 1] == 0xEB => Some((fx.at - 1, fx.at + 1)),
            _ => None,
        }
    };
    let jcc_span = |code: &[u8], fx: &Fixup| -> Option<(u32, u32, bool)> {
        if fx.jt_base != NONE || fx.label == NONE {
            return None;
        }
        match fx.kind {
            FixKind::Jcc32 if fx.at >= 2 && code[fx.at as usize - 2] == 0x0F && (code[fx.at as usize - 1] & 0xF0) == 0x80 => {
                Some((fx.at - 2, fx.at + 4, false))
            }
            FixKind::Rel8 if fx.at >= 1 && (code[fx.at as usize - 1] & 0xF0) == 0x70 => {
                Some((fx.at - 1, fx.at + 1, true))
            }
            _ => None,
        }
    };

    let code_len = ec.code.len() as u32;
    let mut removed_fix = vec![false; ec.fixups.len()];
    // Sorted non-overlapping byte ranges `(start, end)` to delete from `ec.code`.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut targets_sorted: Option<Vec<u32>> = None;

    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        let Some((j_start, j_end)) = jmp_span(&ec.code, &j) else { continue };
        if j_start < min_off || j_end >= code_len {
            continue;
        }
        let j_tgt = target_of(ec, &j);
        if j_tgt == NONE {
            continue;
        }
        // Case 1: fallthrough jump (`jmp` directly to the next instruction).
        if j_tgt == j_end {
            removed_fix[i] = true;
            spans.push((j_start, j_end));
            continue;
        }
        // Case 2: `jcc j_end; jmp L; j_end:` -> `j!cc L` when nothing else
        // enters `j_start`.
        if i == 0 || removed_fix[i - 1] || j_tgt == j_start {
            continue;
        }
        let c = ec.fixups[i - 1];
        let Some((c_start, c_end, c_short)) = jcc_span(&ec.code, &c) else { continue };
        if c_end != j_start || target_of(ec, &c) != j_end {
            continue;
        }
        if c_short {
            let new_disp = if j_tgt >= j_end {
                j_tgt as i64 - j_end as i64
            } else {
                j_tgt as i64 - c_end as i64
            };
            if !(-128..=127).contains(&new_disp) {
                continue;
            }
        }
        let referenced = targets_sorted.get_or_insert_with(|| {
            let mut v: Vec<u32> = ec.label_off.iter().copied().filter(|&x| x != NONE).collect();
            for fx in &ec.fixups {
                let t = target_of(ec, fx);
                if t != NONE {
                    v.push(t);
                }
            }
            v.sort_unstable();
            v.dedup();
            v
        });
        if referenced.binary_search(&j_start).is_ok() {
            continue;
        }
        // Invert the condition bit (bit 0 of `0x7x` or `0x0F 0x8x`).
        if c_short {
            ec.code[c_start as usize] ^= 1;
        } else {
            ec.code[c_start as usize + 1] ^= 1;
        }
        ec.fixups[i - 1].label = j.label;
        ec.fixups[i - 1].target = j.target;
        removed_fix[i] = true;
        spans.push((j_start, j_end));
    }

    if spans.is_empty() {
        return 0;
    }
    spans.sort_unstable_by_key(|&(s, _)| s);
    let mut ends: Vec<u32> = Vec::with_capacity(spans.len());
    let mut cum: Vec<u32> = Vec::with_capacity(spans.len());
    let mut total = 0u32;
    for &(s, e) in &spans {
        total += e - s;
        ends.push(e);
        cum.push(total);
    }
    let removed = |x: u32| -> u32 {
        let k = ends.partition_point(|&e| e <= x);
        if k == 0 { 0 } else { cum[k - 1] }
    };
    let map = |x: &mut u32| {
        if *x != NONE {
            *x -= removed(*x);
        }
    };
    let mut keep_idx = 0usize;
    ec.fixups.retain_mut(|fx| {
        let drop = removed_fix[keep_idx];
        keep_idx += 1;
        if drop {
            return false;
        }
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
        true
    });
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    for r in ec.cfi_rows.iter_mut() {
        map(&mut r.0);
    }
    let code = &mut ec.code;
    let (mut w, mut prev) = (0usize, 0usize);
    for &(s, e) in &spans {
        let (s, e) = (s as usize, e as usize);
        code.copy_within(prev..s, w);
        w += s - prev;
        prev = e;
    }
    code.copy_within(prev.., w);
    w += code.len() - prev;
    code.truncate(w);
    total
}

/// Where the loops that start a line (see [`align_loops`]) are, before any
/// branch of `cands` is short. One of the short loops that fits in no line,
/// even with short branches, gets no padding.
#[cold]
#[inline(never)]
fn padded_loops(
    entries: &[DecoderEntry],
    short_loops: &mut Vec<ShortLoop>,
    cands: &[(u32, u32, u32, u32)],
    at: impl Fn(u32) -> u32,
    short_tables: bool,
) -> smallvec::SmallVec<[u32; 2]> {
    short_loops.retain(|s| {
        let (start, end) = (at(s.header), at(s.end));
        let branches = cands.iter().filter(|c| (start..end).contains(&c.0)).count() as u32;
        end.wrapping_sub(start) <= 64 + 5 * branches
    });
    if short_tables {
        return smallvec::SmallVec::new();
    }
    entries.iter().filter(|e| e.copied).map(|e| e.header).chain(short_loops.iter().map(|s| s.header)).map(at).collect()
}

/// Branch relaxation. Every jump to a label or to the epilogue was emitted
/// with a rel32 unless it was a backward one within rel8 reach. Those whose
/// target is within rel8 reach once the others are short become short (to a
/// fixed point: shortening only brings targets closer), and the code is
/// compacted: every recorded offset moves down by the bytes removed before
/// it. (Jumps inside one instruction's code never span a branch.)
fn relax(ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)]) {
    let cands = &mut ec.rx_cands;
    cands.clear();
    for (k, fx) in ec.fixups.iter().enumerate() {
        let start = match fx.kind {
            FixKind::Jmp32 => fx.at - 1,
            FixKind::Jcc32 => fx.at - 2,
            _ => continue,
        };
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target != NONE {
            cands.push((start, fx.at + 4, target, k as u32));
        }
    }
    if cands.is_empty() {
        return;
    }
    // The branches over the start of a loop that gets a line of its own
    // (`align_loops`) keep room for the padding.
    let padded = if ec.decoder_entries.is_empty() && ec.short_loops.is_empty() {
        smallvec::SmallVec::new()
    } else {
        let at = |label: u32| ec.label_off[ec.forward[label as usize] as usize];
        padded_loops(&ec.decoder_entries, &mut ec.short_loops, cands, at, ec.short_tables)
    };
    let padded = &padded[..];
    let room = |start: u32, target: u32| {
        63 * padded.iter().filter(|&&h| (start < h) != (target < h)).count() as i64
    };
    let (short, ends, cum) = (&mut ec.rx_short, &mut ec.rx_ends, &mut ec.rx_cum);
    short.clear();
    short.resize(cands.len(), false);
    ends.clear();
    cum.clear();
    // Bytes removed before offset `x`: those of the short branches that
    // end at or before it.
    fn removed(ends: &[u32], cum: &[u32], x: u32) -> u32 {
        let k = ends.partition_point(|&e| e <= x);
        if k == 0 { 0 } else { cum[k - 1] }
    }
    loop {
        let mut changed = false;
        for (i, &(start, end, target, _)) in cands.iter().enumerate() {
            if short[i] {
                continue;
            }
            let t = (target - removed(ends, cum, target)) as i64;
            let before = removed(ends, cum, start);
            // Forward: from the end of the long form (the target moves
            // down with it). Backward: from the end of the short form.
            let from = if target >= end { end - before } else { start - before + 2 };
            let room = room(start, target);
            if (-128 + room..=127 - room).contains(&(t - from as i64)) {
                short[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        ends.clear();
        cum.clear();
        let mut total = 0;
        for (i, &(start, end, ..)) in cands.iter().enumerate() {
            if short[i] {
                total += end - start - 2;
                ends.push(end);
                cum.push(total);
            }
        }
    }
    if ends.is_empty() {
        return;
    }
    let (ends, cum) = (&ends[..], &cum[..]);
    let map = |x: &mut u32| {
        if *x != NONE {
            *x -= removed(ends, cum, *x);
        }
    };
    for fx in ec.fixups.iter_mut() {
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
    }
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    for r in ec.cfi_rows.iter_mut() {
        map(&mut r.0);
    }
    // In place: the bytes only move down.
    let code = &mut ec.code;
    let (mut w, mut prev) = (0usize, 0usize);
    for (i, &(start, end, _, k)) in cands.iter().enumerate() {
        if !short[i] {
            continue;
        }
        let start = start as usize;
        let fx = &mut ec.fixups[k as usize];
        // `E9` -> `EB`; `0F 8x` -> `7x`.
        let opcode = if fx.kind == FixKind::Jmp32 { 0xEB } else { code[start + 1] - 0x10 };
        code.copy_within(prev..start, w);
        w += start - prev;
        code[w] = opcode;
        code[w + 1] = 0;
        fx.at = w as u32 + 1;
        fx.kind = FixKind::Rel8;
        w += 2;
        prev = end as usize;
    }
    code.copy_within(prev.., w);
    w += code.len() - prev;
    code.truncate(w);
}

/// Intel/AMD recommended multi-byte NOP encodings (1..=9 bytes, at most one
/// 0x66 prefix so decoders never stall on long prefix runs).
const X86_NOPS: [&[u8]; 9] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

fn write_nops(dst: &mut Vec<u8>, mut count: usize) {
    while count > 0 {
        let n = count.min(X86_NOPS.len());
        dst.extend_from_slice(X86_NOPS[n - 1]);
        count -= n;
    }
}

/// True when IR block `ir_block` lies inside natural loop `target_loop`
/// (including nested inner loops).
fn block_in_loop(lc: &LowerCtx, ir_block: u32, target_loop: u32) -> bool {
    if ir_block == NONE || target_loop == NONE {
        return false;
    }
    let mut l = lc.loop_of.get(ir_block as usize).copied().unwrap_or(NONE);
    while l != NONE {
        if l == target_loop {
            return true;
        }
        l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
    }
    false
}

/// Where in a 64-byte line to start a short loop that several longer paths
/// jump back to, such as a decoder whose one-byte case is the loop itself: bit
/// `p` is set when `p` bytes into the line will do, no bit without such paths
/// or such a place. `t..je` is the short loop, closed by the conditional jump
/// at `js..je` (with its test). The other paths of `loop_id` come before
/// `until`.
///
/// The short loop fits in the line. Among those starts, the best ones have the
/// longer paths touch the fewest lines: each path runs from the place they all
/// jump back to until the last branch into its end, then from there to its jump
/// back, and every line of both is one more fetch in the turn. A branch back
/// of the short loop that crosses 32 bytes counts as a line, see
/// [`jcc_hazard`]. The first start wins a tie: with a mix of characters, the
/// branch predictor of Zen 4 does best where the loop starts the line.
fn return_paths_phases(lc: &LowerCtx, ec: &EmitCtx, loop_id: u32, (t, js, je): (u32, u32, u32), until: u32) -> u64 {
    let from = ec.fixups.partition_point(|fx| fx.at < t);
    let to = ec.fixups.partition_point(|fx| fx.at < until);
    // First bytes of the ends with the last branch to each, last bytes of the
    // jumps back.
    let mut ends: smallvec::SmallVec<[(u32, u32); 4]> = smallvec::SmallVec::new();
    let mut backs: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
    let mut join = NONE;
    for fx in ec.fixups.get(from..to).unwrap_or_default() {
        if fx.jt_base != NONE || fx.label == NONE || !block_in_loop(lc, fx.src_block, loop_id) {
            continue;
        }
        let target = ec.label_off[ec.forward[fx.label as usize] as usize];
        let last = if fx.kind == FixKind::Rel8 { fx.at } else { fx.at + 3 };
        if last >= je && (t..je).contains(&target) {
            join = join.min(target);
            backs.push(last);
        } else if target > last && (je..until).contains(&target) {
            match ends.iter_mut().find(|e| e.0 == target) {
                Some(e) => e.1 = last,
                None => ends.push((target, last)),
            }
        }
    }
    let Some(&last) = backs.last() else { return 0 };
    ends.retain(|e| e.0 < last);
    let calls = |x: u32| ec.call_offs.partition_point(|&at| at < x);
    if ends.len() < 2 || calls(t) != calls(last) {
        return 0;
    }
    let lines = |from: u32, last: u32, phase: u32| ((last - t + phase) >> 6) - ((from - t + phase) >> 6) + 1;
    let mut best = (u32::MAX, 0u64);
    for phase in 0..64 {
        if lines(t, je - 1, phase) != 1 {
            continue;
        }
        let turns = ends.iter().map(|&(end, branch)| {
            let back = backs[backs.partition_point(|&b| b < end)];
            lines(join, branch, phase) + lines(end, back, phase)
        });
        let cost = turns.sum::<u32>() + u32::from(jcc_hazard(js - t + phase, je - t + phase));
        if cost < best.0 {
            best = (cost, 1 << phase);
        }
    }
    best.1
}

/// Adds the function ends that the loops of `merged` leave to: `(start, start
/// of the loop, length)`. Such an end takes few bytes and runs once per call,
/// often behind the mispredicted last branch of the loop: in two lines, it is
/// one more fetch before the caller goes on. Only an end that no code falls
/// into counts, the padding before it never runs.
fn returns_behind_loops(lc: &LowerCtx, ec: &EmitCtx, merged: &[(u32, u32)], loop_ids: &[u32], out: &mut smallvec::SmallVec<[(u32, u32, u32); 4]>) {
    const LONGEST: usize = 16;
    const MOST: usize = 8;
    let most = out.len() + MOST;
    let mut labels: Vec<u32> = Vec::new();
    for (i, fx) in ec.fixups.iter().enumerate() {
        if fx.jt_base != NONE || fx.label == NONE || fx.src_block == NONE {
            continue;
        }
        let loop_id = lc.loop_of.get(fx.src_block as usize).copied().unwrap_or(NONE);
        let start = ec.label_off[ec.forward[fx.label as usize] as usize];
        if loop_id == NONE || start == NONE || start <= fx.at || out.iter().any(|e| e.0 == start) {
            continue;
        }
        let code = &ec.code[start as usize..];
        if !code[..code.len().min(LONGEST)].contains(&0xc3) {
            continue;
        }
        let before = ec.fixups[i + ec.fixups[i..].partition_point(|fx| fx.at < start) - 1];
        let behind_jump = match before.kind {
            FixKind::Rel8 => before.at + 1 == start && ec.code[before.at as usize - 1] == 0xeb,
            FixKind::Jmp32 => before.at + 4 == start,
            _ => false,
        };
        if !behind_jump && ec.code[start as usize - 1] != 0xc3 {
            continue;
        }
        if labels.is_empty() {
            labels = ec.label_off.iter().copied().filter(|&at| at != NONE).collect();
            labels.sort_unstable();
        }
        let end = labels.get(labels.partition_point(|&at| at <= start)).copied().unwrap_or(ec.code.len() as u32);
        let len = end - start;
        if len as usize > LONGEST || ec.code[end as usize - 1] != 0xc3 {
            continue;
        }
        if let Some(k) = loop_ids.iter().position(|&l| l == loop_id) && merged[k].0 < start {
            out.push((start, merged[k].0, len));
            if out.len() == most {
                return;
            }
        }
    }
}

/// Whether a conditional jump (with its test) at `start..end` crosses or ends
/// on a 32-byte boundary (Intel JCC erratum / Zen 2-3 macro-fusion and Op
/// Cache split).
fn jcc_hazard(start: u32, end: u32) -> bool {
    end & 31 == 0 || start >> 5 != (end - 1) >> 5
}

/// Aligns genuine non-cold loop headers after branch relaxation: tight loops
/// (<= 32B) without calls to 32 bytes so the entire loop fits in a single
/// fetch/op-cache window, and other loops to 16 bytes. A short loop with
/// another path jumping back into its body can use a full 64-byte line, and
/// with several paths start further into it (see [`return_paths_phases`]).
/// Returns the largest alignment actually applied so the function alignment
/// preserves those offsets at runtime. Skipped for `skip_fetch_padding`
/// builds (size-optimized or link-isolated cold) and PGO-unexecuted
/// functions.
fn align_loops(lc: &LowerCtx, ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)], min_off: u32) -> u32 {
    if lc.skip_fetch_padding || lc.loop_parent.is_empty() || lc.pgo_entry_count == Some(0) {
        return 0;
    }
    let pgo_hot_loop = |loop_id: u32| -> bool {
        let Some(entry_cnt) = lc.pgo_entry_count else {
            return true;
        };
        if lc.loop_pgo.is_empty() {
            return entry_cnt > 0;
        }
        let hdr_cnt = lc.loop_pgo.get(loop_id as usize).copied().unwrap_or(0);
        hdr_cnt >= 16 || (hdr_cnt >= 4 && hdr_cnt >= entry_cnt.saturating_mul(2))
    };
    struct LoopHeader {
        target: u32,
        end: u32,
        /// `[fuse_start, jcc_end)` range of a conditional backedge targeting `target`.
        jcc_span: Option<(u32, u32)>,
        nested_fallthrough: bool,
        loop_id: u32,
    }
    let mut headers: Vec<LoopHeader> = Vec::new();
    for fx in &ec.fixups {
        if fx.jt_base != NONE || fx.label == NONE || fx.src_block == NONE {
            continue;
        }
        let lbl = ec.forward[fx.label as usize];
        let short_loop = ec.short_loops.iter().find(|s| s.header == lbl);
        let loop_id = short_loop.map_or(ec.loop_header_of[lbl as usize], |s| s.loop_id);
        if loop_id == NONE || !block_in_loop(lc, fx.src_block, loop_id) || !pgo_hot_loop(loop_id) {
            continue;
        }
        let target = ec.label_off[lbl as usize];
        if target == NONE || target < min_off || fx.at < target {
            continue;
        }
        let end = fx.at + if fx.kind == FixKind::Rel8 { 1 } else { 4 };
        let jcc_start = match fx.kind {
            FixKind::Rel8 if fx.at >= 1 && (0x70..=0x7F).contains(&ec.code[fx.at as usize - 1]) => Some(fx.at - 1),
            FixKind::Jcc32 if fx.at >= 2 => Some(fx.at - 2),
            _ => None,
        };
        let jcc_span = jcc_start.map(|js| (js.saturating_sub(u32::from(fx.fuse_len)).max(target), end));
        let nested_fallthrough =
            lc.loop_parent.get(loop_id as usize).copied().unwrap_or(NONE) != NONE
                && ec.label_falls_in.get(lbl as usize).copied().unwrap_or(false);
        headers.push(LoopHeader { target, end, jcc_span, nested_fallthrough, loop_id });
    }
    if headers.is_empty() {
        return 0;
    }
    headers.sort_unstable_by_key(|h| h.target);
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(headers.len());
    let mut jcc_backedges: Vec<Option<(u32, u32)>> = Vec::with_capacity(headers.len());
    let mut header_falls_in: Vec<bool> = Vec::with_capacity(headers.len());
    let mut loop_ids: Vec<u32> = Vec::with_capacity(headers.len());
    for h in headers {
        if let Some(last) = merged.last_mut() && last.0 == h.target {
            last.1 = last.1.max(h.end);
            let slot = jcc_backedges.last_mut().unwrap();
            if slot.is_none() {
                *slot = h.jcc_span;
            }
            let fslot = header_falls_in.last_mut().unwrap();
            *fslot |= h.nested_fallthrough;
        } else {
            merged.push((h.target, h.end));
            jcc_backedges.push(h.jcc_span);
            header_falls_in.push(h.nested_fallthrough);
            loop_ids.push(h.loop_id);
        }
    }

    // A longer path of a decoder does not start at the end of a line: the
    // fetch behind a branch, often a mispredicted one, would only get a few
    // bytes. The padding is behind a jump and never runs; it is left out
    // where a short branch would no longer reach over it. Such a path is in
    // `merged` with the start of its loop, and in `loop_ids` as `NONE`.
    const PATH_ROOM: u32 = 32;
    let at = |label: u32| ec.label_off[ec.forward[label as usize] as usize];
    let mut starts: smallvec::SmallVec<[(u32, u32, u32); 4]> = ec.decoder_entries.iter().filter(|e| e.copied && !ec.short_tables)
        .flat_map(|e| e.paths.into_iter().filter(|&path| path != NONE).map(|path| (at(path), at(e.header), PATH_ROOM)))
        .filter(|&(path, header, _)| path != NONE && path > header && header >= min_off)
        .collect();
    if !ec.short_tables {
        returns_behind_loops(lc, ec, &merged, &loop_ids, &mut starts);
    }
    let mut rooms = vec![0u32; merged.len()];
    for (at, header, room) in starts {
        let k = merged.partition_point(|m| m.0 < at);
        if k == 0 || merged.get(k).is_some_and(|m| m.0 == at) {
            continue;
        }
        merged.insert(k, (at, header));
        jcc_backedges.insert(k, None);
        header_falls_in.insert(k, false);
        loop_ids.insert(k, NONE);
        rooms.insert(k, room);
    }

    // Only `Rel8` branches that actually span at least one candidate header
    // can have their displacement changed by padding.
    struct Rel8Span {
        c0: u32,
        c1: u32,
        slack: u16,
    }
    let mut rel8s: Vec<Rel8Span> = Vec::new();
    #[derive(Clone, Copy, Default)]
    struct Entries {
        skips_padding: bool,
        side_entry: bool,
    }
    let mut entries = vec![Entries::default(); merged.len()];
    for fx in &ec.fixups {
        if fx.kind != FixKind::Rel8 {
            continue;
        }
        let tgt = if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        };
        if tgt == NONE {
            continue;
        }
        let lo = fx.at.min(tgt);
        let hi = fx.at.max(tgt);
        let c0 = merged.partition_point(|&(p, _)| p <= lo);
        let c1 = merged.partition_point(|&(p, _)| p <= hi);
        // Check the final code after fold_trivial_jumps. A surviving
        // short jump immediately before the header skips all added NOPs.
        if fx.at < tgt && c0 < c1 && merged[c0].0 == fx.at + 1 && tgt < merged[c0].1
            && fx.at != 0 && ec.code[fx.at as usize - 1] == 0xeb
        {
            entries[c0].skips_padding = true;
        }
        // A later hot path rejoins inside the short loop. Its return
        // jump does not span the header and so consumes no padding slack.
        if c0 == c1 {
            if c0 != 0 && fx.src_block != NONE && fx.at > tgt && ec.code[fx.at as usize - 1] == 0xeb {
                let (t, end) = merged[c0 - 1];
                if t < tgt && tgt < end && end <= fx.at {
                    entries[c0 - 1].side_entry = true;
                }
            }
            continue;
        }
        let orig = tgt as i64 - (fx.at as i64 + 1);
        let slack = if tgt >= fx.at { 127 - orig } else { 128 + orig };
        rel8s.push(Rel8Span { c0: c0 as u32, c1: c1 as u32, slack: slack.max(0) as u16 });
    }

    let n = merged.len();
    // A loop that makes a call leaves its fetch window on every iteration,
    // so fitting the body in one window gains nothing, while the padding
    // runs on each entry (once per call when the function recurses). Such
    // a loop gets the 16-byte header alignment of larger loops.
    let calls = &ec.call_offs;
    let calls_in = |t: u32, end: u32| {
        let i = calls.partition_point(|&at| at < t);
        calls.get(i).is_some_and(|&at| at < end)
    };
    let mut want: Vec<u32> = Vec::with_capacity(n);
    let mut phase: Vec<u32> = vec![0u32; n];
    // Where a header aligned to 64 bytes may start in its line, one bit each.
    let mut lines: Vec<u64> = vec![1u64; n];
    for (i, &(t, end)) in merged.iter().enumerate() {
        if loop_ids[i] == NONE {
            // Of use only behind a loop that has its place in a line.
            let header = merged.binary_search_by_key(&end, |m| m.0);
            want.push(header.is_ok_and(|h| want.get(h) == Some(&64)) as u32);
            continue;
        }
        // A decoder that its entry falls into starts a line: the fetch, the
        // decoded operations and the branches of the loop are then the same
        // ones on the way in and on each turn. The padding runs once. Paths
        // that share their end keep it in one line instead, just below.
        let entered = ec.decoder_entries.iter().find(|e| e.copied && at(e.header) == t);
        // So does a short loop behind a longer path.
        let behind = ec.short_loops.iter().find(|s| at(s.header) == t);
        if !ec.short_tables && let Some(end) = entered.filter(|e| e.paths[0] != NONE).map(|e| e.end).or(behind.map(|s| s.end)) {
            // The first bytes of the line that keep the branch back whole and
            // the loop in as few lines as it fits in, one or two.
            let len = at(end).wrapping_sub(t);
            let whole = |p: u32| jcc_backedges[i].is_none_or(|(js, je)| js < t || !jcc_hazard(js - t + p, je - t + p));
            let start = (0..64).take_while(|&p| len <= 128 && len + p <= len.next_multiple_of(64)).find(|&p| whole(p));
            if let Some(start) = start && !calls_in(t, t + len) {
                lines[i] = 1 << start;
                want.push(64);
                continue;
            }
        }
        if behind.is_some() {
            want.push(0);
            continue;
        }
        // (Half-width jump tables count on at most 31 bytes, see below.)
        if (entries[i].skips_padding || entered.is_some()) && !ec.short_tables && let Some((js, je)) = jcc_backedges[i] {
            let next = (i + 1..n).find(|&k| loop_ids[k] != NONE);
            let until = next.map_or(ec.code.len() as u32, |k| merged[k].0);
            let starts = return_paths_phases(lc, ec, loop_ids[i], (t, js, je), until);
            if starts != 0 {
                lines[i] = starts;
                phase[i] = starts.trailing_zeros();
                want.push(64);
                continue;
            }
        }
        // Keep the conditional path and its alternate entry in one line.
        // Half-width jump tables reserve at most 31 bytes per header in
        // emit_relaxed. Keep that bound, the fallthrough cap and JCC phase.
        if entries[i].skips_padding && entries[i].side_entry && !ec.short_tables && !header_falls_in[i] && end - t <= 64 && !calls_in(t, end)
            && let Some((js, je)) = jcc_backedges[i]
            && je == end && (je - t) & 31 != 0 && (js - t) >> 5 == (je - t - 1) >> 5
        {
            want.push(64);
        } else if end - t <= 32 && !calls_in(t, end) {
            want.push(32);
        } else {
            let mut w = 16;
            // Avoid landing a 16-byte-aligned loop's conditional backedge (and
            // its fused compare/test) across or ending on a 32-byte boundary
            // (Intel JCC erratum / Zen 2-3 macro-fusion and Op Cache split).
            // When one mod-32 parity is hazardous and the other is clean, pin
            // the header to the clean mod-32 parity and bump function align to 32.
            if t > 0
                && let Some((js, je)) = jcc_backedges[i]
                && js >= t
                && je > js
            {
                let haz0 = jcc_hazard(js - t, je - t);
                let haz16 = jcc_hazard(js - t + 16, je - t + 16);
                if haz0 != haz16 {
                    w = 32;
                    phase[i] = if haz0 { 16 } else { 0 };
                }
            }
            want.push(w);
        }
    }
    let mut pads = vec![0u32; n];
    let mut eff_want = vec![0u32; n];
    let mut prefix = vec![0u32; n + 1];
    let mut downgraded = vec![false; n];
    let mut iter = 0u32;
    loop {
        let mut total = 0u32;
        prefix[0] = 0;
        for i in 0..n {
            let mut w = want[i];
            let t = merged[i].0 + total;
            let mut pad = if w == 0 || t == 0 {
                0
            } else if w == 1 {
                let rest = t.wrapping_neg() & 63;
                if rest < rooms[i] { rest } else { 0 }
            } else if w == 64 {
                lines[i].rotate_right(t).trailing_zeros()
            } else {
                let rem = t & (w - 1);
                let target_rem = phase[i] & (w - 1);
                (target_rem + w - rem) & (w - 1)
            };
            // Match `.p2align 5, , 15` on fallthrough loop entries: emitting
            // 16..31 bytes (2-3 NOPs) on a hot fallthrough entry path (such as
            // an inner loop inside an outer loop) costs more retired NOPs than
            // aligning to 16 bytes.
            if w == 32 && phase[i] == 0 && header_falls_in[i] && pad > 15 {
                w = 16;
                pad = (16 - (t & 15)) & 15;
            }
            eff_want[i] = w;
            pads[i] = pad;
            total += pad;
            prefix[i + 1] = total;
        }
        let mut changed = false;
        downgraded.fill(false);
        for span in &rel8s {
            let (c0, c1) = (span.c0 as usize, span.c1 as usize);
            let extra = prefix[c1] - prefix[c0];
            if extra <= u32::from(span.slack) {
                continue;
            }
            if iter >= 32 {
                // Guaranteed O(N) termination fallback for adversarial cascades.
                for s in &rel8s {
                    for w in &mut want[s.c0 as usize..s.c1 as usize] {
                        if *w != 0 {
                            *w = 0;
                            changed = true;
                        }
                    }
                }
                break;
            }
            if iter >= 16 {
                for c in c0..c1 {
                    if pads[c] > 0 && want[c] != 0 {
                        want[c] = 0;
                        changed = true;
                    }
                }
                continue;
            }
            if (c0..c1).any(|c| downgraded[c]) {
                continue;
            }
            // The path of a decoder gives way first.
            if let Some(best) = (c0..c1).filter(|&c| pads[c] > 0 && want[c] > 0).max_by_key(|&c| (want[c] == 1, pads[c], want[c])) {
                want[best] = match want[best] { 64 => 32, 32 => 16, _ => 0 };
                downgraded[best] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        iter += 1;
    }

    let total = prefix[n];
    let final_len = ec.code.len() + total as usize;
    let mut max_align = 0u32;
    let mut positions: Vec<u32> = Vec::new();
    let mut cum: Vec<u32> = Vec::new();
    for i in 0..n {
        let w = eff_want[i];
        if w != 0 && !(merged[i].0 == 0 && final_len < 16) {
            let mut fn_align = w;
            // A call-free multi-cache-line loop (> 64 B) whose conditional
            // backedge was phase-pinned (phase != 0, w == 32) spans several
            // 64-byte op-cache windows; step function alignment to 64 bytes so
            // unrelated 32-byte link shifts cannot flip its op-cache packing.
            if w == 32 && phase[i] != 0 && merged[i].1 - merged[i].0 > 64 && !calls_in(merged[i].0, merged[i].1) {
                fn_align = 64;
            }
            max_align = max_align.max(fn_align);
        }
        if pads[i] > 0 {
            positions.push(merged[i].0);
            cum.push(prefix[i + 1]);
        }
    }
    if total == 0 {
        return max_align;
    }

    let map = |x: &mut u32| {
        if *x != NONE {
            let k = positions.partition_point(|&p| p <= *x);
            if k > 0 {
                *x += cum[k - 1];
            }
        }
    };
    for fx in ec.fixups.iter_mut() {
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
    }
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    // A CFI row starts after the instruction before it: padding put at its
    // offset runs under it (the rules that hold at a loop's padding are
    // those of the code that falls into it).
    for r in ec.cfi_rows.iter_mut() {
        let k = positions.partition_point(|&p| p < r.0);
        if k > 0 {
            r.0 += cum[k - 1];
        }
    }

    // Rebuild `ec.code` once in place from back to front (bytes only move up).
    let old_len = ec.code.len();
    ec.code.resize(old_len + total as usize, 0);
    let mut read_end = old_len;
    let mut write_end = old_len + total as usize;
    let mut nops = Vec::with_capacity(32);
    for k in (0..positions.len()).rev() {
        let pos = positions[k] as usize;
        let pad = (cum[k] - if k == 0 { 0 } else { cum[k - 1] }) as usize;
        let chunk = read_end - pos;
        write_end -= chunk;
        ec.code.copy_within(pos..read_end, write_end);
        write_end -= pad;
        nops.clear();
        write_nops(&mut nops, pad);
        ec.code[write_end..write_end + pad].copy_from_slice(&nops);
        read_end = pos;
    }
    debug_assert_eq!(write_end, read_end);
    max_align
}

/// Starts every aligned inline `asm!` block at a multiple of its alignment
/// (the function is aligned at least as much): the assembler padded the
/// block's own alignment directives for such a start. Emission reserved
/// `align - 1` NOP bytes before each block; once no offset moves any more,
/// as many as the alignment needs stay before the code and the rest follow
/// it, so nothing outside the block moves, and only the block's relocations
/// (all inside its code) move down with it. Returns the largest alignment.
fn place_aligned_asm(ec: &mut EmitCtx) -> u32 {
    let mut max_align = 0;
    let mut nops = Vec::new();
    for &(at, align, len) in &ec.asm_pads {
        let reserved = align - 1;
        let before = at.wrapping_neg() & reserved;
        let after = reserved - before;
        let (at, code_at, len) = (at as usize, (at + reserved) as usize, len as usize);
        ec.code.copy_within(code_at..code_at + len, at + before as usize);
        nops.clear();
        write_nops(&mut nops, before as usize);
        ec.code[at..at + before as usize].copy_from_slice(&nops);
        nops.clear();
        write_nops(&mut nops, after as usize);
        ec.code[code_at + len - after as usize..code_at + len].copy_from_slice(&nops);
        for r in ec.relocs.iter_mut() {
            if (code_at..code_at + len).contains(&(r.offset as usize)) {
                r.offset -= after;
            }
        }
        max_align = max_align.max(align);
    }
    max_align
}

/// Writes the displacement of every branch and jump-table entry.
fn resolve(ec: &mut EmitCtx) -> R<()> {
    for fx in ec.fixups.iter() {
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target == NONE {
            return err(format!("unbound label {}", fx.label));
        }
        let at = fx.at as usize;
        if fx.kind == FixKind::Rel8 {
            let v = target as i64 - (at as i64 + 1);
            if !(-128..=127).contains(&v) {
                return err("internal: short branch out of reach");
            }
            ec.code[at] = v as u8;
            continue;
        }
        let v = if fx.jt_base != NONE { target as i64 - fx.jt_base as i64 } else { target as i64 - (at as i64 + 4) };
        ec.code[at..at + 4].copy_from_slice(&(v as i32).to_le_bytes());
    }
    Ok(())
}

/// Side-effect-free instructions whose only effect is their register def.
fn is_pure_def(mi: &MInst) -> bool {
    match *mi {
        MInst::Alu { flags, .. } | MInst::AluImm { flags, .. } => !flags,
        MInst::Mov { .. }
        | MInst::MovImm { .. }
        | MInst::Bmi { .. }
        | MInst::Crc32 { .. }
        | MInst::Un { .. }
        | MInst::ShiftImm { .. }
        | MInst::DoubleShift { .. }
        | MInst::Lea { .. }
        | MInst::Ext { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FConst { .. }
        | MInst::VConst { .. }
        | MInst::VConst256 { .. }
        | MInst::VConst512 { .. }
        | MInst::Evex { .. }
        | MInst::EvexTern { .. }
        | MInst::EvexCmpVec { .. }
        | MInst::EvexToGpr { .. }
        | MInst::EvexK { .. }
        | MInst::VConcat { .. }
        | MInst::VHalfHi { .. }
        | MInst::VexAlu256 { .. }
        | MInst::VexAluImm256 { .. }
        | MInst::VexUn256 { .. }
        | MInst::VexUnImm256 { .. }
        | MInst::Vcvtps2ph { .. }
        | MInst::VexShiftImm256 { .. }
        | MInst::VexBlendv256 { .. }
        | MInst::VexBlendv { .. }
        | MInst::VexMovmsk256 { .. }
        | MInst::Fma { .. }
        | MInst::Vpdpbusd { .. }
        | MInst::VAlu { .. }
        | MInst::VAluImm { .. }
        | MInst::VAluPool { .. }
        | MInst::VAluPoolV { .. }
        | MInst::VexAluPool256 { .. }
        | MInst::VUn { .. }
        | MInst::VUnImm { .. }
        | MInst::VShiftImm { .. }
        | MInst::VInsr { .. }
        | MInst::VExtr { .. }
        | MInst::VExtrHiF64 { .. }
        | MInst::GprToXmm { .. }
        | MInst::XmmToGpr { .. }
        | MInst::CvtFToSi { .. }
        | MInst::StackAddr { .. }
        | MInst::LoadTable { .. }
        | MInst::TlsExec { initial: false, .. }
        | MInst::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Upper bound on the number of significant bits, for instructions that
/// actually define the whole GPR. A narrow SSA type alone proves nothing.
fn unsigned_result(mi: MInst, widths: &[u32]) -> Option<(Reg, u32)> {
    let result = match mi {
        MInst::Mov { rd, rm } => (rd, widths[rm.as_vreg()?.index()]),
        MInst::MovImm { sz, rd, value } => (rd, sz.bits().min(64 - value.leading_zeros())),
        MInst::Ext { signed: false, from, rd, .. } => (rd, from.bits()),
        MInst::Setcc { rd, .. } | MInst::VexPtest256 { rd, .. } => (rd, 1),
        MInst::Bit { op: BitOp::Blsi | BitOp::Blsr, sz: Sz::L, rd, .. } => (rd, 32),
        MInst::Bit { op: BitOp::Blsi | BitOp::Blsr, .. } => return None,
        MInst::Bit { rd, .. } => (rd, 7),
        MInst::VExtr { rd, size, .. } => (rd, 8 << size),
        MInst::Load { op, rd, .. } | MInst::LoadSymbol { op, rd, .. } | MInst::LoadTable { op, rd, .. } => (rd, match op {
            LoadOp::U8 => 8,
            LoadOp::U16 => 16,
            LoadOp::U32 | LoadOp::S8L | LoadOp::S16L => 32,
            _ => return None,
        }),
        MInst::AluImm { op: AluOp::And, sz: Sz::L | Sz::Q, rd, imm, .. } if imm >= 0 => (rd, 32 - imm.leading_zeros()),
        MInst::XmmToGpr { sz: Sz::W, rd, .. } => (rd, 16),
        MInst::Alu { sz: Sz::L, rd, .. } | MInst::AluImm { sz: Sz::L, rd, .. } | MInst::AluMem { sz: Sz::L, rd, .. }
        | MInst::Bts { sz: Sz::L, rd, .. }
        | MInst::Bmi { sz: Sz::L, rd, .. }
        | MInst::Crc32 { rd, .. }
        | MInst::ImulMemImm { sz: Sz::L, rd, .. } | MInst::Un { sz: Sz::L, rd, .. } | MInst::Lea { sz: Sz::L, rd, .. } | MInst::Ext { to: Sz::L, rd, .. }
        | MInst::XmmToGpr { sz: Sz::L, rd, .. } | MInst::CvtFToSi { isz: Sz::L, rd, .. } | MInst::VMovmsk { rd, .. } | MInst::VexMovmsk256 { rd, .. } => (rd, 32),
        MInst::ShiftImm { sz: Sz::L, rd, amt, .. } if amt & 31 != 0 => (rd, 32),
        _ => return None,
    };
    Some(result)
}

#[derive(Clone, Copy)]
enum FlagMask {
    /// All TEST flags agree (ZF, PF, SF, CF=0, OF=0).
    All,
    /// ZF, SF and PF agree; CF and OF may differ (ADD/SUB vs same-width TEST).
    Result,
    /// ZF, PF, CF=0 and OF=0 agree; SF may differ (32-bit logical op vs 64-bit TEST).
    NoSign,
    /// Only ZF and PF agree (32-bit ADD/SUB vs 64-bit TEST).
    ZeroParity,
}

fn reads_within_flags(insts: &[MInst], dead: &[bool], start: usize, end: usize, mask: FlagMask) -> bool {
    if matches!(mask, FlagMask::All) {
        return true;
    }
    for i in start..end {
        if dead[i] { continue; }
        let mi = insts[i];
        if mi.reads_flags() {
            let ok = match mi {
                MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::FCmov { cc, .. } | MInst::CondBr { cc, .. } => match mask {
                    FlagMask::All => true,
                    FlagMask::Result => matches!(cc, Cc::E | Cc::Ne | Cc::S | Cc::Ns | Cc::P | Cc::Np),
                    FlagMask::NoSign => matches!(cc, Cc::O | Cc::No | Cc::B | Cc::Ae | Cc::E | Cc::Ne | Cc::Be | Cc::A | Cc::P | Cc::Np),
                    FlagMask::ZeroParity => matches!(cc, Cc::E | Cc::Ne | Cc::P | Cc::Np),
                },
                MInst::CmpBr3 { .. } => matches!(mask, FlagMask::All | FlagMask::NoSign),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if !mi.keeps_flags() { break; }
    }
    true
}

/// Hoists repeated `VAluPoolV` vector constants (`>= 2` identical constants
/// inside a call-free loop) into the loop's single outside predecessor as a
/// rematerializable `VConst` / `VConst256`, turning repeated RIP-relative
/// memory-operand vector ops (e.g. `vandps xmm, xmm, [rip+...]` for `vfabs`
/// or `vpshufb ymm, ymm, [rip+...]`) into shorter reg-reg instructions.
fn hoist_pool_consts(lc: &mut LowerCtx) {
    if lc.has_landings || lc.loop_parent.is_empty() || lc.mblocks.len() < 2 {
        return;
    }
    let nb = lc.mblocks.len();
    let nl = lc.loop_parent.len();
    let mut id_to_idx = vec![NONE; lc.num_mblock_ids as usize];
    for (b, mb) in lc.mblocks.iter().enumerate() {
        if (mb.id as usize) < id_to_idx.len() {
            id_to_idx[mb.id as usize] = b as u32;
        }
    }
    let mut preds: Vec<smallvec::SmallVec<[u32; 2]>> = vec![smallvec::SmallVec::new(); nb];
    let mut succs_idx: Vec<smallvec::SmallVec<[u32; 4]>> = vec![smallvec::SmallVec::new(); nb];
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    for b in 0..nb {
        let mb = &lc.mblocks[b];
        if mb.start < mb.end {
            term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
            for &su_id in &succs {
                let Some(&su) = id_to_idx.get(su_id as usize) else { continue };
                if su != NONE && (su as usize) < nb {
                    preds[su as usize].push(b as u32);
                    succs_idx[b].push(su);
                }
            }
        }
    }
    // BFS reachability from entry block 0 so unreachable dead blocks never
    // confuse dominance or preheader detection.
    let mut reach = vec![false; nb];
    let mut q: Vec<usize> = Vec::with_capacity(nb);
    reach[0] = true;
    q.push(0);
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &succs_idx[u] {
            let vi = v as usize;
            if !reach[vi] {
                reach[vi] = true;
                q.push(vi);
            }
        }
    }
    let mb_in_loop = |lc: &LowerCtx, b: u32, target_loop: u32| -> bool {
        let irb = lc.mblocks[b as usize].ir_block;
        block_in_loop(lc, irb, target_loop)
    };
    let mut loop_blocks: Vec<smallvec::SmallVec<[u32; 4]>> = vec![smallvec::SmallVec::new(); nl];
    let mut loop_has_call = vec![false; nl];
    let mut loop_header = vec![NONE; nl];
    for b in 0..nb {
        if !reach[b] {
            continue;
        }
        let irb = lc.mblocks[b].ir_block;
        if irb == NONE {
            continue;
        }
        let mut l = lc.loop_of.get(irb as usize).copied().unwrap_or(NONE);
        while l != NONE {
            let li = l as usize;
            loop_blocks[li].push(b as u32);
            if !loop_has_call[li] {
                let mb = &lc.mblocks[b];
                for i in mb.start..mb.end {
                    if matches!(
                        lc.insts[i as usize],
                        MInst::Call { .. } | MInst::RawCall { .. } | MInst::CallInd { .. } | MInst::Invoke { .. } | MInst::Asm { .. } | MInst::TlsAddr { .. }
                    ) {
                        loop_has_call[li] = true;
                        break;
                    }
                }
            }
            if loop_header[li] == NONE && preds[b].iter().any(|&pr| reach[pr as usize] && !mb_in_loop(lc, pr, l)) {
                loop_header[li] = b as u32;
            }
            l = lc.loop_parent[li];
        }
    }
    let mut pre_inserts: Vec<(usize, MInst)> = Vec::new();
    let mut rewrites: Vec<(usize, MInst)> = Vec::new();
    let mut claimed = vec![false; lc.insts.len()];
    let mut order: Vec<usize> = (0..nl).collect();
    order.sort_by_key(|&li| loop_blocks[li].len());
    for li in order {
        let l = li as u32;
        if loop_has_call[li] || loop_blocks[li].is_empty() || mb_in_loop(lc, 0, l) {
            continue;
        }
        let hdr = loop_header[li];
        if hdr == NONE || hdr == 0 {
            continue;
        }
        let mut outside_preds: smallvec::SmallVec<[u32; 2]> = smallvec::SmallVec::new();
        for &pr in &preds[hdr as usize] {
            if reach[pr as usize] && !mb_in_loop(lc, pr, l) {
                outside_preds.push(pr);
            }
        }
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0] as usize;
        let pre_mb = &lc.mblocks[pre];
        if pre_mb.start == pre_mb.end {
            continue;
        }
        // Reject Invoke terminators (cannot insert after/before an invoking edge safely).
        if matches!(lc.insts[pre_mb.end as usize - 1], MInst::Invoke { .. }) {
            continue;
        }
        // Reject irreducible loops with outside entries into non-header blocks.
        if loop_blocks[li]
            .iter()
            .any(|&b| b != hdr && preds[b as usize].iter().any(|&pr| reach[pr as usize] && !mb_in_loop(lc, pr, l)))
        {
            continue;
        }
        let mut counts: Vec<([u64; 2], bool, smallvec::SmallVec<[usize; 6]>)> = Vec::new();
        for &b in &loop_blocks[li] {
            let mb = &lc.mblocks[b as usize];
            for i in mb.start as usize..mb.end as usize {
                if claimed[i] {
                    continue;
                }
                if let MInst::VAluPoolV { bits, wide, .. } = lc.insts[i] {
                    if let Some(e) = counts.iter_mut().find(|e| e.0 == bits && e.1 == wide) {
                        e.2.push(i);
                    } else {
                        counts.push((bits, wide, smallvec::smallvec![i]));
                    }
                }
            }
        }
        if !counts.iter().any(|e| e.2.len() >= 2) {
            continue;
        }
        // Only hoist `VAluPoolV` constants when the loop has spare vector
        // registers to hold them without spilling or rematerializing: a
        // folded `[rip + ...]` operand is cheaper than evicting live loop
        // state (e.g. multi-way hash kernels) or emitting `vmovdqa [rip]`
        // before every use.
        let avail_vregs: usize = if crate::upper::enabled(&lc.features) { 30 } else { 15 };
        let peak_vecs = loop_vec_pressure(lc, &loop_blocks[li], hdr);
        let max_hoist = avail_vregs.saturating_sub(peak_vecs).min(2);
        if max_hoist == 0 {
            continue;
        }
        counts.sort_by_key(|a| std::cmp::Reverse(a.2.len()));
        let mut hoisted_here = 0usize;
        for (bits, wide, idxs) in counts {
            if idxs.len() < 2 || hoisted_here >= max_hoist {
                continue;
            }
            let c = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
            lc.vreg_class.push(RegClass::Vector);
            let def = if wide {
                MInst::VConst256 { rd: c, bits: [bits[0], bits[1], bits[0], bits[1]] }
            } else {
                MInst::VConst { rd: c, bits }
            };
            pre_inserts.push((pre, def));
            for i in idxs {
                claimed[i] = true;
                let MInst::VAluPoolV { op, rd, rn, .. } = lc.insts[i] else { unreachable!() };
                let repl = if wide {
                    MInst::VexAlu256 { op, rd, rn, rm: c }
                } else {
                    let comm = matches!(
                        op,
                        sse::ANDPS | sse::XORPS | sse::ORPS | sse::PAND | sse::POR | sse::PXOR
                    );
                    MInst::VAlu { op, comm, rd, rn, rm: c }
                };
                rewrites.push((i, repl));
            }
            hoisted_here += 1;
        }
    }
    if pre_inserts.is_empty() {
        return;
    }
    for (i, repl) in rewrites {
        lc.insts[i] = repl;
    }
    let mut drop_inst = vec![false; lc.insts.len()];
    if lc.avx {
        let mut vuses = vec![0u32; lc.vreg_class.len()];
        let infos = std::mem::take(&mut lc.call_infos);
        for mi in &mut lc.insts {
            mi.visit_operands(&infos, &mut |r, k| {
                if k == OperandKind::Use
                    && let Some(v) = r.as_vreg()
                {
                    vuses[v.index()] = vuses[v.index()].saturating_add(1);
                }
            });
        }
        for b in 0..nb {
            let start = lc.mblocks[b].start as usize;
            let end = lc.mblocks[b].end as usize;
            for i in start..end {
                if !claimed[i] {
                    continue;
                }
                let MInst::VAlu { op, comm: true, rd, rn, rm: c } = lc.insts[i] else { continue };
                let Some(rv) = rn.as_vreg() else { continue };
                if vuses[rv.index()] != 1 {
                    continue;
                }
                let scan_lo = i.saturating_sub(4).max(start);
                for j in (scan_lo..i).rev() {
                    match lc.insts[j] {
                        MInst::Load { op: LoadOp::V128, rd: lrd, mem } if lrd == rn => {
                            let (mem_ok, r0, r1) = match mem {
                                AMode::Base { base, .. } => (base.as_vreg().is_some(), Some(base), None),
                                AMode::Index { base, index, .. } => {
                                    (base.as_vreg().is_some() && index.as_vreg().is_some(), Some(base), Some(index))
                                }
                                AMode::Slot { .. } | AMode::InArg { .. } | AMode::OutArg { .. } => (true, None, None),
                                AMode::SlotIndex { index, .. } => (index.as_vreg().is_some(), Some(index), None),
                            };
                            let mut clobbered = false;
                            if mem_ok {
                                for k in (j + 1)..i {
                                    if drop_inst[k] {
                                        continue;
                                    }
                                    lc.insts[k].visit_operands(&infos, &mut |r, kind| {
                                        if kind != OperandKind::Use
                                            && (*r == rn || r0 == Some(*r) || r1 == Some(*r))
                                        {
                                            clobbered = true;
                                        }
                                    });
                                    if clobbered {
                                        break;
                                    }
                                }
                            }
                            if mem_ok && !clobbered {
                                lc.insts[i] = MInst::VAluMem { op, rd, rn: c, mem };
                                drop_inst[j] = true;
                            }
                            break;
                        }
                        MInst::Load { .. }
                        | MInst::VAlu { .. }
                        | MInst::VAluImm { .. }
                        | MInst::VAluMem { .. }
                        | MInst::VAluPoolV { .. }
                        | MInst::VUn { .. }
                        | MInst::VUnMem { .. }
                        | MInst::VexAlu256 { .. }
                        | MInst::VexBroadcastMem { .. }
                        | MInst::VConst { .. }
                        | MInst::VConst256 { .. }
                        | MInst::Lea { .. }
                        | MInst::Mov { .. }
                        | MInst::MovImm { .. } => {}
                        _ => break,
                    }
                }
            }
        }
        lc.call_infos = infos;
    }
    let mut by_block: Vec<smallvec::SmallVec<[MInst; 2]>> = vec![smallvec::SmallVec::new(); nb];
    for (b, mi) in pre_inserts {
        by_block[b].push(mi);
    }
    let extra: usize = by_block.iter().map(|v| v.len()).sum();
    let has_locs = lc.inst_locs.len() == lc.insts.len();
    let mut new_insts = Vec::with_capacity(lc.insts.len() + extra);
    let mut new_locs = if has_locs { Vec::with_capacity(lc.inst_locs.len() + extra) } else { Vec::new() };
    for b in 0..nb {
        let old_start = lc.mblocks[b].start as usize;
        let old_end = lc.mblocks[b].end as usize;
        let new_start = new_insts.len() as u32;
        let has_drop = (old_start..old_end).any(|k| drop_inst[k]);
        if !has_drop && (by_block[b].is_empty() || old_start == old_end) {
            new_insts.extend_from_slice(&lc.insts[old_start..old_end]);
            if has_locs {
                new_locs.extend_from_slice(&lc.inst_locs[old_start..old_end]);
            }
        } else if by_block[b].is_empty() {
            for k in old_start..old_end {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
        } else {
            // Insert before the terminator (and before an adjacent flag-setting
            // instruction if the terminator reads flags).
            let mut split = old_end - 1;
            // VConst / VConst256 never clobbers EFLAGS, so placing right before
            // the terminator is safe even when a preceding cmp/test feeds Jcc;
            // keeping it before an immediately-preceding cmp/test preserves
            // macro-fusion of cmp+jcc.
            if split > old_start
                && matches!(lc.insts[split], MInst::CondBr { .. })
                && !lc.insts[split - 1].keeps_flags()
            {
                split -= 1;
            }
            for k in old_start..split {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
            new_insts.extend_from_slice(&by_block[b]);
            if has_locs {
                let loc = lc.inst_locs[split];
                new_locs.resize(new_locs.len() + by_block[b].len(), loc);
            }
            for k in split..old_end {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
        }
        lc.mblocks[b].start = new_start;
        lc.mblocks[b].end = new_insts.len() as u32;
    }
    lc.insts = new_insts;
    if has_locs {
        lc.inst_locs = new_locs;
    }
}

/// Estimates peak simultaneous live vector virtual registers inside a loop.
/// Counts vector vregs carried into/across the loop (header block params and
/// vector vregs used in the loop but defined outside) plus the peak local
/// vector vregs live simultaneously within any block of the loop.
fn loop_vec_pressure(lc: &mut LowerCtx, blocks: &[u32], hdr: u32) -> usize {
    use rustc_hash::{FxHashMap, FxHashSet};
    let is_vec = |r: Reg, classes: &[RegClass]| -> Option<u32> {
        let v = r.as_vreg()?;
        matches!(classes.get(v.index()).copied(), Some(RegClass::Float | RegClass::Vector)).then_some(v.0)
    };
    let mut def_in_loop: FxHashSet<u32> = FxHashSet::default();
    let mut def_block: FxHashMap<u32, u32> = FxHashMap::default();
    let mut live_in: FxHashSet<u32> = FxHashSet::default();
    let mut cross_block: FxHashSet<u32> = FxHashSet::default();
    let infos = std::mem::take(&mut lc.call_infos);
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            if matches!(lc.vreg_class.get(p.index()).copied(), Some(RegClass::Float | RegClass::Vector)) {
                let v = p.0;
                def_in_loop.insert(v);
                def_block.insert(v, b);
                if b == hdr {
                    live_in.insert(v);
                }
                cross_block.insert(v);
            }
        }
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Use
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                {
                    def_in_loop.insert(v);
                    def_block.entry(v).or_insert(b);
                }
            });
        }
    }
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Def
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                {
                    if !def_in_loop.contains(&v) {
                        live_in.insert(v);
                        cross_block.insert(v);
                    } else if def_block.get(&v).copied() != Some(b) {
                        cross_block.insert(v);
                    }
                }
            });
        }
    }
    let mut peak = live_in.len();
    let mut last_use: FxHashMap<u32, usize> = FxHashMap::default();
    let mut active: FxHashSet<u32> = FxHashSet::default();
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        last_use.clear();
        active.clear();
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Def
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                    && !live_in.contains(&v)
                {
                    last_use.insert(v, i);
                }
            });
        }
        for &v in last_use.keys() {
            if def_block.get(&v).copied() != Some(b) {
                active.insert(v);
            }
        }
        peak = peak.max(live_in.len() + active.len());
        for i in mb.start as usize..mb.end as usize {
            let mut defs: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
            let mut uses: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if let Some(v) = is_vec(*r, &lc.vreg_class)
                    && !live_in.contains(&v)
                {
                    if k != OperandKind::Def {
                        uses.push(v);
                    }
                    if k != OperandKind::Use {
                        defs.push(v);
                    }
                }
            });
            for v in uses {
                if !cross_block.contains(&v) && last_use.get(&v).copied() == Some(i) {
                    active.remove(&v);
                }
            }
            for v in defs {
                active.insert(v);
            }
            peak = peak.max(live_in.len() + active.len());
        }
    }
    lc.call_infos = infos;
    peak
}

/// Removes pure instructions whose virtual-register result is never used
/// (e.g. a constant materialized at its definition whose uses in later
/// blocks were all folded into immediates).
fn machine_dce(lc: &mut LowerCtx, uses: &mut Vec<u32>, dead: &mut Vec<bool>, widths: &mut Vec<u32>) {
    let nv = lc.vreg_class.len();
    uses.clear();
    uses.resize(nv, 0);
    widths.clear();
    widths.resize(nv, 64);
    let infos = std::mem::take(&mut lc.call_infos);
    for mi in lc.insts.iter_mut() {
        if let MInst::Ext { signed, from, rd, rn, .. } = *mi
            && let Some(v) = rn.as_vreg()
            && widths[v.index()] + u32::from(signed) <= from.bits()
        {
            *mi = MInst::Mov { rd, rm: rn };
        }
        if let Some((rd, bits)) = unsigned_result(*mi, widths) && let Some(v) = rd.as_vreg() {
            widths[v.index()] = bits;
        }
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] += 1;
            }
        });
    }
    for &a in &lc.args_pool {
        uses[a.index()] += 1;
    }
    dead.clear();
    dead.resize(lc.insts.len(), false);
    let mut any = false;
    for i in (0..lc.insts.len()).rev() {
        let mut mi = lc.insts[i];
        if !is_pure_def(&mi) {
            continue;
        }
        let mut def = None;
        mi.visit_operands(&infos, &mut |r, k| {
            if k != OperandKind::Use {
                def = Some(*r);
            }
        });
        let Some(d) = def.and_then(|d| d.as_vreg()) else { continue };
        if uses[d.index()] != 0 {
            continue;
        }
        dead[i] = true;
        any = true;
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] -= 1;
            }
        });
    }
    // Write a single-use result directly to its copy destination. Work on
    // SSA values so edge arguments and uses in other blocks also count.
    for mb in &lc.mblocks {
        for i in mb.start as usize..mb.end as usize {
            if dead[i] { continue; }
            let Some((dst, src)) = lc.insts[i].copy_regs() else { continue };
            let Some(v) = src.as_vreg() else { continue };
            if uses[v.index()] != 1 || dst.as_vreg().is_some_and(|d| lc.vreg_class[v.index()] != lc.vreg_class[d.index()]) {
                continue;
            }
            for j in (i.saturating_sub(4).max(mb.start as usize)..i).rev() {
                if dead[j] { continue; }
                let mut producer = lc.insts[j];
                if producer.clobbers(&infos).is_some() { break; }
                if producer.copy_regs() == Some((src, dst)) {
                    dead[j] = true;
                    dead[i] = true;
                    any = true;
                    break;
                }
                let mut found = false;
                let mut conflict = false;
                producer.visit_operands(&infos, &mut |r, kind| {
                    conflict |= *r == dst;
                    if *r == src && kind == OperandKind::Def {
                        *r = dst;
                        found = true;
                    }
                });
                if conflict { break; }
                if found {
                    lc.insts[j] = producer;
                    dead[i] = true;
                    any = true;
                    break;
                }
            }
        }
    }
    // A comparison equal to the previous one of its block, with only
    // flag-preserving instructions between that leave its operands alone
    // (two selects on one condition: `cmp; cmov; cmp; cmov`).
    for mb in lc.mblocks.iter() {
        let mut cur: Option<MInst> = None;
        let mut result_flags_only = false;
        let mut zext32 = false;
        let mut zext32_sign_clear = false;
        for i in mb.start as usize..mb.end as usize {
            if dead[i] {
                continue;
            }
            let mut mi = lc.insts[i];
            match mi {
                MInst::Cmp { .. }
                | MInst::CmpImm { .. }
                | MInst::Test { .. }
                | MInst::TestImm { .. }
                | MInst::BtImm { .. }
                | MInst::FCmp { .. } => {
                    if let MInst::CmpImm { sz, rn, imm: 0 } = mi {
                        mi = MInst::Test { sz, rn, rm: rn };
                    }
                    let mask = if cur == Some(mi) {
                        Some(if result_flags_only { FlagMask::Result } else { FlagMask::All })
                    } else if zext32
                        && let (
                            Some(MInst::Test { sz: Sz::L, rn, rm }),
                            MInst::Test { sz: Sz::Q, rn: qn, rm: qm },
                        ) = (cur, mi)
                        && rn == rm
                        && qn == rn
                        && qm == rn
                    {
                        // A 32-bit ALU write zero-extends `rn` to 64 bits: ZF and PF always match
                        // `testq rn, rn`, logical ops also clear CF/OF, and SF (=0 in 64 bits)
                        // matches whenever bit 31 of the result is known to be clear.
                        Some(match (result_flags_only, zext32_sign_clear) {
                            (false, true) => FlagMask::All,
                            (false, false) => FlagMask::NoSign,
                            (true, _) => FlagMask::ZeroParity,
                        })
                    } else {
                        None
                    };
                    if let Some(mask) = mask && reads_within_flags(&lc.insts, dead, i + 1, mb.end as usize, mask) {
                        dead[i] = true;
                        any = true;
                    } else {
                        cur = Some(mi);
                        result_flags_only = false;
                        zext32 = false;
                        zext32_sign_clear = false;
                    }
                }
                MInst::Alu { op, sz, rd, .. } | MInst::AluImm { op, sz, rd, .. } | MInst::AluMem { op, sz, rd, .. }
                    if matches!(op, AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Add | AluOp::Sub) => {
                    // Arithmetic agrees with TEST on ZF, SF and PF only.
                    // Keep the ALU form when those flags are live at emission.
                    result_flags_only = matches!(op, AluOp::Add | AluOp::Sub);
                    zext32 = sz == Sz::L;
                    zext32_sign_clear = matches!(mi, MInst::AluImm { op: AluOp::And, sz: Sz::L, imm, .. } if imm >= 0);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                }
                MInst::ShiftImm { op: ShOp::Shl | ShOp::Shr | ShOp::Sar, sz, rd, amt, .. }
                    if matches!(sz, Sz::L | Sz::Q) && amt != 0 && u32::from(amt) < sz.bits() => {
                    // A nonzero constant shift sets ZF, SF and PF from its result.
                    // CF/OF do not generally agree with TEST, and no shift by a
                    // masked-to-zero count can supply these flags.
                    result_flags_only = true;
                    zext32 = sz == Sz::L;
                    zext32_sign_clear = false;
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                }
                _ if !mi.keeps_flags() => {
                    cur = None;
                    zext32 = false;
                    zext32_sign_clear = false;
                }
                _ => {
                    if let Some(c) = cur {
                        let (a, b) = match c {
                            MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } | MInst::FCmp { rn, rm, .. } => (rn, rm),
                            MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } | MInst::BtImm { rn, .. } => (rn, rn),
                            _ => unreachable!(),
                        };
                        let mut hit = false;
                        mi.visit_operands(&infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == a || *r == b));
                        if hit {
                            cur = None;
                            zext32 = false;
                            zext32_sign_clear = false;
                        }
                    }
                }
            }
        }
    }
    if peepholes() {
        any |= three_way_sbb(lc, &infos, uses, dead);
        any |= narrow_ext_tests(lc, &infos, uses, dead);
        any |= merge_zero_stores(lc, &infos, dead);
    }
    lc.call_infos = infos;
    if !any {
        return;
    }
    let mut w = 0;
    for mb in lc.mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !dead[i] {
                lc.insts[w] = lc.insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    lc.insts.truncate(w);
    forge_codegen::lines::compact_locs(&mut lc.inst_locs, dead, w);
}

/// `movzx r32, x8; test r32, r32` (or `cmp r32, imm` with an unsigned
/// immediate of the narrow width) when nothing else reads `r32`: `test
/// x8, x8` (`cmp x8, imm`). CF, ZF and PF agree between the widths; only
/// readers of those are allowed (not SF or OF).
fn narrow_ext_tests(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Ext { signed: false, from: from @ (Sz::B | Sz::W), to: Sz::L | Sz::Q, rd, rn } = lc.insts[i] else { continue };
            let (Some(d), Some(_)) = (rd.as_vreg(), rn.as_vreg()) else { continue };
            if !matches!(uses[d.index()], 1 | 2) {
                continue;
            }
            // The user, in this block, before anything redefines `rn`.
            let mut user = None;
            for j in i + 1..end.min(i + 8) {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                let mut reads = false;
                let mut redef = false;
                mi.visit_operands(infos, &mut |r, k| {
                    reads |= *r == rd && k == OperandKind::Use;
                    redef |= (*r == rn || *r == rd) && k != OperandKind::Use;
                });
                if reads {
                    user = Some(j);
                    break;
                }
                if redef {
                    break;
                }
            }
            let Some(j) = user else { continue };
            let narrow = match lc.insts[j] {
                MInst::Test { sz: Sz::L | Sz::Q, rn: a, rm: b } if a == rd && b == rd && uses[d.index()] == 2 => {
                    MInst::Test { sz: from, rn, rm: rn }
                }
                MInst::CmpImm { sz: Sz::L | Sz::Q, rn: a, imm } if a == rd && uses[d.index()] == 1 && imm >= 0 && u64::from(imm as u32) < 1u64 << from.bits() => {
                    MInst::CmpImm { sz: from, rn, imm }
                }
                _ => continue,
            };
            // Every reader of these flags, up to the next writer.
            let mut ok = true;
            for k in j + 1..end {
                if dead[k] {
                    continue;
                }
                let mi = lc.insts[k];
                if mi.reads_flags() {
                    ok &= match mi {
                        MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::CondBr { cc, .. } => {
                            matches!(cc, Cc::B | Cc::Ae | Cc::E | Cc::Ne | Cc::Be | Cc::A | Cc::P | Cc::Np)
                        }
                        MInst::CmpBr3 { .. } => true,
                        _ => false,
                    };
                }
                if !ok || !mi.keeps_flags() {
                    break;
                }
            }
            if !ok {
                continue;
            }
            lc.insts[j] = narrow;
            dead[i] = true;
            uses[d.index()] = 0;
            any = true;
        }
    }
    any
}

/// An unsigned three-way comparison, `(a > b) - (a < b)`: `seta r1;
/// setb r2; sub r1, r2` is `seta r1; sbb r1, 0`, the carry of the
/// comparison being `a < b` (`Ord::cmp` on unsigned integers).
fn three_way_sbb(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm } = lc.insts[i] else { continue };
            if rn == rm || rm.as_vreg().is_none_or(|v| uses[v.index()] != 1) {
                continue;
            }
            // Back to `setb rm` and then `seta rn`, over instructions that
            // keep the flags and leave both alone.
            let mut below = None;
            let mut ok = false;
            for j in (start..i).rev() {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                match (mi, below) {
                    (MInst::Setcc { cc: Cc::B, rd: r }, None) if r == rm => below = Some(j),
                    (MInst::Setcc { cc: Cc::A, rd: r }, Some(_)) if r == rn => {
                        ok = true;
                        break;
                    }
                    _ => {
                        if !mi.keeps_flags() || (mi.reads_flags() && !matches!(mi, MInst::Setcc { .. })) {
                            break;
                        }
                        let mut hit = false;
                        mi.visit_operands(infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == rn || *r == rm));
                        if hit {
                            break;
                        }
                    }
                }
            }
            if let (true, Some(j)) = (ok, below) {
                dead[j] = true;
                uses[rm.as_vreg().unwrap().index()] = 0;
                lc.insts[i] = MInst::AluImm { op: AluOp::Sbb, sz, flags: false, rd, rn, imm: 0 };
                any = true;
            }
        }
    }
    any
}

/// `FORGE_X86_NO_PEEPHOLE=1` turns off [`merge_zero_stores`], the zeroed
/// `setcc` destination (see [`setcc_zero_first`]), [`three_way_sbb`] and
/// [`narrow_ext_tests`].
fn peepholes() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_PEEPHOLE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// An addressing mode without its displacement, and the displacement.
/// Register bases must be virtual: a physical one may be rewritten by an
/// instruction that does not name it as an operand.
fn split_amode(m: AMode) -> Option<(AMode, i64)> {
    match m {
        AMode::Base { base, disp } => base.is_virtual().then_some((AMode::Base { base, disp: 0 }, disp.into())),
        AMode::Index { base, index, shift, disp } => {
            (base.is_virtual() && index.is_virtual()).then_some((AMode::Index { base, index, shift, disp: 0 }, disp.into()))
        }
        AMode::Slot { slot, off } => Some((AMode::Slot { slot, off: 0 }, off.into())),
        AMode::SlotIndex { .. } => None,
        AMode::OutArg { off } => Some((AMode::OutArg { off: 0 }, off.into())),
        AMode::InArg { off } => Some((AMode::InArg { off: 0 }, off.into())),
    }
}

/// A store writes eight zero bytes at `base + disp`. Returns the store of
/// eight zero bytes right below or above it that it can join: the next one
/// in `after` (the instructions that follow it) reached through
/// instructions that neither read nor write memory nor redefine the
/// address registers, and through stores to bytes surely apart from its
/// own. Only immediate stores and the stores of `zeros` (the vector
/// registers this pass made) are such stores: a `Store` of another
/// register may be atomic or volatile, and must stay after every plain store
/// that precedes it.
fn zero_partner(insts: &[MInst], dead: &[bool], infos: &[CallInfo], zeros: u32, after: std::ops::Range<usize>, base: AMode, disp: i64) -> Option<usize> {
    let apart = |m: AMode, size: i64| match split_amode(m) {
        Some((b, d)) if b == base => d + size <= disp || disp + 8 <= d,
        Some((AMode::Slot { .. }, _)) => matches!(base, AMode::Slot { .. }),
        _ => false,
    };
    for j in after {
        if dead[j] {
            continue;
        }
        let mut mi = insts[j];
        match mi {
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem }
                if split_amode(mem).is_some_and(|(b, d)| b == base && (d == disp + 8 || d + 8 == disp)) =>
            {
                return Some(j);
            }
            MInst::StoreImm { sz, mem, .. } if apart(mem, sz.bytes().into()) => {}
            MInst::Store { op: StoreOp::V128, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 16) => {}
            MInst::Store { op: StoreOp::F64, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 8) => {}
            MInst::Store { op: StoreOp::F32, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 4) => {}
            _ if is_pure_def(&mi) => {
                let mut redefines = false;
                mi.visit_operands(infos, &mut |r, k| {
                    redefines |= k != OperandKind::Use
                        && match base {
                            AMode::Base { base, .. } => *r == base,
                            AMode::Index { base, index, .. } => *r == base || *r == index,
                            _ => false,
                        };
                });
                if redefines {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Two stores of eight zero bytes to adjacent addresses become one store
/// of a zeroed vector register (`mov qword [rsp + 32], 0` twice is 18
/// bytes; `xorps xmm0, xmm0; movups [rsp + 32], xmm0` is 8). The first
/// store moves down to the second (see [`zero_partner`] for what it may
/// pass). The register serves the following pairs of the block up to the
/// next call, and its low half the lone zero stores of four or eight bytes
/// (`movsd` / `movss`, two or three bytes shorter than the immediate).
fn merge_zero_stores(lc: &mut LowerCtx, infos: &[CallInfo], dead: &mut [bool]) -> bool {
    const WINDOW: usize = 16;
    let zeros = lc.vreg_class.len() as u32;
    let mut any = false;
    for bi in 0..lc.mblocks.len() {
        let (start, end) = (lc.mblocks[bi].start as usize, lc.mblocks[bi].end as usize);
        let mut zero: Option<Reg> = None;
        for i in start..end {
            if dead[i] {
                continue;
            }
            let mi = lc.insts[i];
            if mi.clobbers(infos).is_some() {
                zero = None;
                continue;
            }
            let MInst::StoreImm { sz, imm: 0, mem } = mi else { continue };
            let partner = (sz == Sz::Q)
                .then(|| split_amode(mem))
                .flatten()
                .and_then(|(base, disp)| Some((zero_partner(&lc.insts, dead, infos, zeros, i + 1..end.min(i + 1 + WINDOW), base, disp)?, disp)));
            if let Some((j, disp)) = partner {
                let MInst::StoreImm { mem: other, .. } = lc.insts[j] else { unreachable!() };
                let low = if split_amode(other).is_some_and(|(_, d)| d < disp) { other } else { mem };
                let rs = match zero {
                    Some(z) => {
                        dead[i] = true;
                        any = true;
                        z
                    }
                    None => {
                        let z = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
                        lc.vreg_class.push(RegClass::Vector);
                        lc.insts[i] = MInst::VConst { rd: z, bits: [0, 0] };
                        zero = Some(z);
                        z
                    }
                };
                lc.insts[j] = MInst::Store { op: StoreOp::V128, rs, mem: low };
            } else if let Some(rs) = zero
                && matches!(sz, Sz::Q | Sz::L)
            {
                lc.insts[i] = MInst::Store { op: if sz == Sz::Q { StoreOp::F64 } else { StoreOp::F32 }, rs, mem };
            }
        }
    }
    any
}

fn term_succs(mi: &MInst, jt: &[u32], out: &mut smallvec::SmallVec<[u32; 4]>) {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => {
            out.push(normal);
            out.push(pad);
        }
        MInst::CondBr { taken, not_taken, .. } => {
            out.push(taken);
            if not_taken != taken {
                out.push(not_taken);
            }
        }
        MInst::CmpBr3 { eq, lt, gt } => {
            out.push(eq);
            if lt != eq {
                out.push(lt);
            }
            if gt != eq && gt != lt {
                out.push(gt);
            }
        }
        MInst::JumpTable { start, len, .. } => {
            for &t in &jt[start as usize..(start + len) as usize] {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
}

/// The allocator's view of the function. `upper`: vector values may take
/// `xmm16..xmm31` where every instruction that touches them can name one
/// ([`crate::upper::takes_upper`]), and take them first where none costs
/// more there ([`crate::upper::dearer_upper`]).
fn build_ra_func(lc: &mut LowerCtx, ec: &mut EmitCtx, upper: bool, fast: bool) -> R<()> {
    let ra = &mut ec.ra;
    ra.clear();
    ra.vreg_class.extend_from_slice(&lc.vreg_class);
    let nv = lc.vreg_class.len();
    if upper {
        ra.upper = crate::upper::regs();
        ra.upper_ok.extend(lc.vreg_class.iter().map(|&c| c == RegClass::Vector));
        ra.upper_first.extend_from_slice(&ra.upper_ok);
    }
    ra.remat.resize(nv, false);
    ra.cheap_remat = true;
    if !lc.remat_keep_across_call.is_empty() {
        ra.remat_keep_across_call.resize(nv, false);
        for &v in &lc.remat_keep_across_call {
            if (v as usize) < nv {
                ra.remat_keep_across_call[v as usize] = true;
            }
        }
    }
    ec.remat_def.clear();
    ec.remat_def.resize(nv, NONE);
    let ext_remat = !fast && forge_codegen::regalloc::ext_remat_enabled();
    for (i, mi) in lc.insts.iter().enumerate() {
        match *mi {
            MInst::MovImm { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::VConst256 { rd, .. }
            | MInst::VConst512 { rd, .. }
            | MInst::StackAddr { rd, .. }
            | MInst::SymbolAddr { rd, got: false, .. } => {
                if let Some(v) = rd.as_vreg() {
                    ra.remat[v.index()] = true;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::Lea { sz: Sz::Q | Sz::L, rd, mem: AMode::Base { base, .. } } if ext_remat => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), base.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q | Sz::L, flags: false, rd, rn, .. } if ext_remat => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            // `idx << 1..=3` (an index scaled for an address): recomputing it
            // from its base again with one `lea` beats a spill store and a reload.
            MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q | Sz::L, rd, rn, amt: 1..=3 } if ext_remat && shl_remat_enabled() => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::AluImm { op: AluOp::Sub, sz: Sz::Q | Sz::L, flags: false, rd, rn, imm }
                if ext_remat && imm.checked_neg().is_some() =>
            {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            _ => {}
        }
    }
    ec.id_to_index.clear();
    ec.id_to_index.resize(lc.num_mblock_ids as usize, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        ec.id_to_index[mb.id as usize] = li as u32;
    }
    let infos = std::mem::take(&mut lc.call_infos);
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    ra.block_cold.reserve(lc.mblocks.len());
    let has_pgo = !lc.pgo_block_counts.is_empty();
    if has_pgo {
        ra.block_pgo.reserve(lc.mblocks.len());
    }
    let mut last_main_pgo = 0u64;
    for mb in lc.mblocks.iter() {
        ra.begin_block();
        ra.block_cold.push(mb.cold);
        if has_pgo {
            let pgo = if mb.cold {
                0
            } else if mb.ir_block != NONE {
                let cnt = lc.pgo_block_counts.get(mb.ir_block as usize).copied().unwrap_or(0);
                last_main_pgo = cnt;
                cnt
            } else {
                last_main_pgo
            };
            ra.block_pgo.push(pgo);
        }
        for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            ra.add_param(p);
        }
        for i in mb.start..mb.end {
            let op_start = ra.operands.len() as u32;
            let mi = &mut lc.insts[i as usize];
            let keeps_low = upper && !crate::upper::takes_upper(mi, &lc.features);
            let prefers_low = keeps_low || (upper && crate::upper::dearer_upper(mi));
            mi.visit_operands(&infos, &mut |r, k| {
                if prefers_low && let Some(v) = r.as_vreg() {
                    ra.upper_first[v.index()] = false;
                    ra.upper_ok[v.index()] &= !keeps_low;
                }
                ra.operands.push(Operand::new(*r, k))
            });
            let flags = if mi.is_move() {
                INST_IS_MOVE_FLAG
            } else if mi.wants_reuse() {
                let commutes = if mi.reuse_commutes() { INST_REUSE_COMMUTES_FLAG } else { 0 };
                // The emitter makes these a `lea`.
                let free = if matches!(mi, MInst::AluImm { op: AluOp::Add, sz: Sz::L | Sz::Q, flags: false, .. }) { INST_REUSE_FREE_FLAG } else { 0 };
                INST_REUSE_HINT_FLAG | commutes | free
            } else if matches!(mi, MInst::Invoke { .. }) {
                INST_UNWINDS_FLAG
            } else {
                0
            };
            let clobber = match mi.clobbers(&infos) {
                Some(s) => ra.add_clobber_set(s),
                None => NO_CLOBBER_ID,
            };
            ra.add_inst(op_start, flags, clobber);
        }
        if mb.start == mb.end {
            lc.call_infos = infos;
            return err("empty machine block");
        }
        term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
        for &s in &succs {
            let li = ec.id_to_index[s as usize];
            if li == NONE {
                lc.call_infos = infos;
                return err(format!("branch to unknown block id {s}"));
            }
            ra.add_succ(li);
        }
        for &a in &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
            ra.add_arg(a);
        }
    }
    lc.call_infos = infos;
    Ok(())
}

/// The stack slot and static byte offset an instruction addresses, if any.
fn slot_access_of(mi: &MInst) -> Option<(u32, i32)> {
    match *mi {
        MInst::AluMem { mem, .. }
        | MInst::TestMemImm { mem, .. }
        | MInst::CmpMemImm { mem, .. }
        | MInst::CmpMem { mem, .. }
        | MInst::TestMem { mem, .. }
        | MInst::FCmpMem { mem, .. }
        | MInst::ImulMemImm { mem, .. }
        | MInst::Lea { mem, .. }
        | MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::StoreImm { mem, .. }
        | MInst::Prefetch { mem, .. }
        | MInst::VAluMem { mem, .. }
        | MInst::VConcatMem { mem, .. }
        | MInst::VHalfHiStore { mem, .. }
        | MInst::VexAluMem256 { mem, .. }
        | MInst::VexUnMem256 { mem, .. }
        | MInst::VUnMem { mem, .. }
        | MInst::VexBroadcastMem { mem, .. }
        | MInst::VexMaskLoad { mem, .. }
        | MInst::VexMaskStore { mem, .. }
        | MInst::EvexBinMem { mem, .. }
        | MInst::EvexTernMem { mem, .. }
        | MInst::VpermbZeroConst { source: PermuteSrc::Mem(mem), .. }
        | MInst::EvexUnMem { mem, .. }
        | MInst::EvexMaskLoad { mem, .. }
        | MInst::EvexMaskStore { mem, .. }
        | MInst::LockCmpxchg { mem, .. }
        | MInst::AluMemImm { mem, .. }
        | MInst::BitMemImm { mem, .. }
        | MInst::AluMemReg { mem, .. }
        | MInst::LockXadd { mem, .. }
        | MInst::Xchg { mem, .. }
        | MInst::AtomicRmwLoop { mem, .. } => match mem {
            AMode::Slot { slot, off } | AMode::SlotIndex { slot, off, .. } => Some((slot, off)),
            _ => None,
        },
        MInst::StackAddr { slot, off, .. } => Some((slot, off)),
        _ => None,
    }
}

/// The stack slot an instruction addresses, if any.
pub(crate) fn slot_of(mi: &MInst) -> Option<u32> {
    slot_access_of(mi).map(|(slot, _)| slot)
}

/// Frame layout, from the final rsp up: outgoing arguments, the spill
/// units and the stack slots, the callee-saved registers. An access is a
/// 4-byte `[rbp + disp8]` within 128 bytes below rbp, a 5-byte
/// `[rsp + disp8]` within 128 bytes above rsp, and 7 or 8 bytes elsewhere:
/// the spill groups and slots accessed most go into those two windows (the
/// one below rbp first), the others between them in their order. A frame
/// without a record (see [`Frame::fp`]) is addressed from rsp alone: its
/// only short window is the one above rsp.
fn layout_frame(lc: &LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &forge_ir::ModuleDecls, darwin: bool) -> R<Frame> {
    let fast = lc.fast;
    let win64 = crate::abi::uses_win64(&f.sig, lc.win64);
    // A SysV call may overwrite registers that a Win64 caller expects back,
    // even when this function allocated no value to them.
    let calls_sysv = win64 && lc.call_infos.iter().any(|call| call.clobbers.contains(xmm(15)));
    let used = if win64 && calls_sysv { ec.ra_out.used.union(call_clobbers(false)) } else { ec.ra_out.used };
    let used = used.union(lc.asm_regs);
    // XMM5 is an incoming/outgoing SysV argument and may also be an inline-asm
    // operand on Win64. XMM15 is reserved in both register environments and
    // saved when the Windows ABI requires it.
    let xscratch = if win64 && !calls_sysv && !lc.asm_regs.contains(xmm(5)) { 5 } else { 15 };
    let used = if win64 && xscratch == 15 { used.with(xmm(15)) } else { used };
    let mut saved: Vec<PReg> = saved_gprs(win64).iter().copied().filter(|&p| used.contains(p)).collect();
    let rbp_allocated = lc.allow_rbp && used.contains(crate::regs::RBP);
    if rbp_allocated {
        saved.push(crate::regs::RBP);
    }
    let mut outgoing = align_up(lc.outgoing_size, 16);
    let mut saved_xmm = Vec::new();
    if win64 {
        for r in 6..16 {
            if used.contains(xmm(r)) {
                saved_xmm.push((r, outgoing));
                outgoing += 16;
            }
        }
    }
    let nunits = ec.ra_out.num_spill_slots as usize;
    // Spill units: accesses, and whether unit s+k+1 goes with unit s+k
    // (contiguous 16-byte or 32-byte vector spill slot).
    let mut ucount = vec![0u32; nunits];
    let mut tied = vec![false; nunits];
    let vec_units = env.vector_units as usize;
    for e in &ec.ra_out.edits {
        for l in [e.from, e.to] {
            if let Loc::Stack(s) = l {
                let s = s as usize;
                if s < nunits {
                    ucount[s] += 1;
                    if e.class == RegClass::Vector {
                        for k in 0..vec_units.saturating_sub(1) {
                            if s + k + 1 < nunits {
                                tied[s + k] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    // A funclet's IR slots are the parent's: none of them is in its frame.
    let funclet = matches!(ec.eh, Some(EhFrame::Funclet { .. }));
    let mut slots: Vec<(u32, u32)> = f
        .slots
        .iter()
        .map(|s| if funclet { (0, 1) } else { (s.size, s.align) })
        .chain(lc.extra_slots.iter().copied())
        .collect();
    if lc.win64 {
        for (size, align) in &mut slots {
            if *align > 16 {
                *size = size.checked_add(*align - 16).ok_or_else(|| CodegenError::Abi("stack slot too large".into()))?;
                *align = 16;
            }
        }
    }
    let mut scount = vec![0u32; slots.len()];
    if !fast {
        for mi in &lc.insts {
            if let Some(sl) = slot_of(mi)
                && let Some(c) = scount.get_mut(sl as usize)
            {
                *c += 1;
            }
        }
    }
    // An over-aligned slot or outgoing argument realigns rsp (never on Win64:
    // its slots were capped to 16 bytes above, and `finish` rejects the rest).
    let max_align = slots.iter().map(|s| s.1.max(1)).fold(lc.outgoing_align, u32::max);
    let realign = if max_align > 16 { max_align } else { 0 };
    // Items: (accesses, size, align, spill group start or slot / slot group).
    enum It {
        Spill(usize, usize),
        SlotGroup(usize),
        Slot(usize),
    }
    let mut items: Vec<(u32, u32, u32, It)> = Vec::new();
    let mut u = 0;
    while u < nunits {
        let start = u;
        let mut c = ucount[u];
        while tied[u] && u + 1 < nunits {
            u += 1;
            c += ucount[u];
        }
        u += 1;
        // Vector spill slots (16B, 32B or 64B) sit on 16-byte stack alignment,
        // or on their own size in a frame whose rsp is aligned for something
        // else: most would cross a 32-byte boundary, and half of those a cache
        // line, when an odd number of 16-byte pieces comes before them. They
        // never ask for the alignment themselves (Win64 frames are not
        // realigned), so spills use unaligned vmovups.
        // A 64-byte slot also starts at a multiple of 64 from rsp: its
        // `EVEX` displacement then fits one byte (`disp8*64`) up to 8 KiB.
        // That is an offset, not an alignment of rsp, which stays 16 bytes.
        let units = u - start;
        debug_assert!(units == 1 || units == vec_units, "a spill group is one scalar or one vector");
        let align = if lc.zmm && units >= 8 {
            64
        } else if units >= 2 {
            (8 * vec_units as u32).min(realign.max(16))
        } else {
            8
        };
        items.push((c, 8 * (u - start) as u32, align, It::Spill(start, u)));
    }
    // The stack-protector canary is placed above everything else (below).
    let canary = lc.canary_slot.map(|c| c as usize);
    let nir = f.slots.len();
    let ir_size: Vec<u32> = slots[..nir].iter().map(|s| s.0).collect();
    let ir_align: Vec<u32> = slots[..nir].iter().map(|s| s.1.max(1)).collect();
    // For functions with MSVC funclets, the parent uses the coloring computed
    // on the pre-outlining IR (covering parent and all cleanup/catch pads),
    // with any post-outlining slots (demoted values, catch/selector slots,
    // i128 helpers, canary) kept in their own groups.
    let coloring = match &ec.eh {
        Some(EhFrame::Parent { slot_coloring }) => {
            let mut coloring = slot_coloring.clone();
            debug_assert!(coloring.group_of.len() <= nir);
            for i in coloring.group_of.len()..nir {
                coloring.group_of.push(coloring.groups.len() as u32);
                coloring.groups.push((ir_size[i], ir_align[i]));
            }
            coloring
        }
        Some(EhFrame::Funclet { .. }) => forge_codegen::stack_slots::SlotColoring::identity(&ir_size, &ir_align),
        None => {
            // Skip CFG stack-slot lifetime coloring at -O0 when all local slots fit
            // comfortably in 4 KiB; keep coloring for larger frames (and for MSVC EH
            // funclets above) to avoid blowing stack limits.
            const FAST_SLOT_COLOR_BYTES: u64 = 4096;
            let total_slot_bytes: u64 = if fast { ir_size.iter().map(|&s| u64::from(s)).sum() } else { u64::MAX };
            if fast && total_slot_bytes <= FAST_SLOT_COLOR_BYTES {
                forge_codegen::stack_slots::SlotColoring::identity(&ir_size, &ir_align)
            } else {
                forge_codegen::stack_slots::color_stack_slots(f, decls, lc.canary_slot, &ir_size, &ir_align)
            }
        }
    };
    let canary_group = canary.filter(|&c| c < nir).map(|c| coloring.group_of[c] as usize);
    let mut gcount = vec![0u32; coloring.groups.len()];
    for i in 0..nir {
        if Some(i) != canary {
            gcount[coloring.group_of[i] as usize] = gcount[coloring.group_of[i] as usize].saturating_add(scount[i]);
        }
    }
    for (g, &(size, align)) in coloring.groups.iter().enumerate() {
        if Some(g) != canary_group {
            items.push((gcount[g], size, align.max(1), It::SlotGroup(g)));
        }
    }
    for (i, &(size, align)) in slots.iter().enumerate().skip(nir) {
        if Some(i) != canary {
            items.push((scount[i], size, align.max(1), It::Slot(i)));
        }
    }
    let canary_bytes = if canary.is_some() { 8 } else { 0 };
    // A function the frame-pointer policy lets go without its frame record
    // (a leaf by default, any function under rustc's `may-omit`) needs none
    // on ELF, where the CFI describes rsp-based frames: it pushes what it
    // saves and addresses its slots from rsp, like LLVM's functions without
    // a frame pointer. The rsp of its body is the one of every call it
    // makes, which the CFI also describes for unwinding through them.
    // Mach-O keeps the record (compact unwind, Apple's frame pointer
    // convention), Win64 its SEH frames; over-aligned slots, the stack
    // protector and inline asm that uses the stack keep theirs too, and so
    // does a frame of a page or more (see `fp` below) or one whose slots
    // are reached in fewer bytes from rbp (see `rsp_only`).
    if lc.allow_rbp {
        debug_assert!(realign == 0 && !lc.asm_stack && lc.canary_slot.is_none() && ec.eh.is_none());
    }
    let leaf = rbp_allocated
        || (lc.frame_pointers.may_omit(lc.has_calls)
            && !(lc.asm_stack
                || win64
                || lc.win64
                || darwin
                || funclet
                || realign > 0
                || lc.canary_slot.is_some()
                || ec.eh.is_some()));
    // The frame size from which a leaf keeps its record: the prologue
    // probes it page by page.
    let leaf_max = u64::from(STACK_PROBE_PAGE) - 8;
    let frame_max = if lc.win64 || funclet { X86_FRAME_MAX } else { X86_HUGE_FRAME_MAX };
    let too_big = || CodegenError::Abi(format!("stack frame of `{}` exceeds 2 GiB", f.name));
    let raw_sum = items.iter().try_fold(outgoing as u64, |o, &(_, size, align, _)| {
        if u64::from(align) > X86_FRAME_MAX {
            return None;
        }
        let next = o.checked_add(u64::from(size))?;
        (next <= frame_max).then_some(next)
    });
    if raw_sum.is_none_or(|t| t + canary_bytes as u64 + 8 * saved.len() as u64 + u64::from(realign) > frame_max) {
        return Err(too_big());
    }
    // 0: bottom window, 1: middle, 2: top window.
    let align_up_u64 = |v: u64, a: u64| v.div_ceil(a) * a;
    // A pushed word can supply half of the final 16-byte alignment.
    // Account for it before rounding in optional-record ELF frames.
    let aligned_locals = |size: u64, skew: u64| {
        if leaf { align_up_u64(size + skew, 16) - skew } else { align_up_u64(size, 16) + skew }
    };
    let mut place = vec![1u8; items.len()];
    // The frame size as estimated from the sizes (alignment gaps may make
    // it larger).
    let est = align_up_u64(items.iter().fold(outgoing as u64, |o, it| align_up_u64(o, it.2 as u64) + it.1 as u64), 8) + canary_bytes as u64;
    // Whether a leaf goes without its record (see `fp` below).
    let mut rsp_only = rbp_allocated || (leaf && align_up_u64(est, 16) < leaf_max);
    let mut fp_bias = 0;
    let mut bias_candidate = (0, 0);
    if !fast && !env_flag_frame_order() {
        let mut order: Vec<usize> = (0..items.len()).filter(|&i| items[i].0 > 0).collect();
        // Accesses per byte of window taken (8-byte units).
        order.sort_by_key(|&i| std::cmp::Reverse((items[i].0 as u64 * 64 / align_up_u64(u64::from(items[i].1).max(8), 8), items[i].0)));
        // The top window loses the callee-saved pushes and the padding
        // that aligns the frame (alignment gaps may push the last items
        // out).
        let pad = aligned_locals(est, 8 * (saved.len() as u64 % 2)) - est;
        let fill = |mut top_cap: i64, place: &mut [u8]| {
            let mut bot_cap: i64 = 128 - outgoing as i64;
            for &i in &order {
                let sz = align_up_u64(items[i].1 as u64, items[i].2 as u64) as i64;
                if sz <= top_cap {
                    top_cap -= sz;
                    place[i] = 2;
                } else if sz <= bot_cap {
                    bot_cap -= sz;
                    place[i] = 0;
                }
            }
        };
        let top = if realign == 0 { 128 - 8 * saved.len() as i64 - pad as i64 - canary_bytes as i64 } else { 0 };
        fill(top, &mut place);
        // Bytes beyond [rbp + disp8]: one for an rsp SIB, three for
        // disp32 from rbp, four for disp32 from rsp.
        let cost = |place: &[u8], far: u64| -> u64 {
            order.iter().map(|&i| u64::from(items[i].0) * match place[i] { 2 => 0, 0 => 1, _ => far }).sum()
        };
        if rsp_only {
            // Without a frame record there is no window below rbp: what it
            // holds takes a 4-byte displacement from rsp. The leaf keeps
            // its record when that costs more bytes than the record itself
            // (`push rbp; mov rbp, rsp`, and a `pop rbp` in each epilogue).
            let mut leaf_place = vec![1u8; items.len()];
            fill(0, &mut leaf_place);
            let exits = lc.insts.iter().filter(|mi| matches!(mi, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. })).count();
            rsp_only = rbp_allocated || cost(&leaf_place, 4) <= cost(&place, 3) + 4 + exits.max(1) as u64;
            if rsp_only {
                place = leaf_place;
            }
        }
        // Only frames already using rbp in size-optimized builds. EVEX
        // compressed displacements have a different cost model and benefit
        // from aligned offsets.
        if lc.opt_size && leaf && !rsp_only && est > top as u64 && est < X86_FRAME_MAX && !lc.zmm {
            let (bias, overhead) = frame_bias(&lc.insts, saved.is_empty());
            if bias > 0 {
                let mut wider = vec![1u8; items.len()];
                fill(top + i64::from(bias), &mut wider);
                if cost(&wider, 3) + overhead < cost(&place, 3) {
                    place = wider;
                    fp_bias = bias;
                } else {
                    bias_candidate = (bias, overhead);
                }
            }
        }
    }
    let mut seq: Vec<usize> = Vec::with_capacity(items.len());
    let mut bottom: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 0).collect();
    bottom.sort_by_key(|&i| std::cmp::Reverse(items[i].0));
    seq.extend(bottom);
    let mut middle: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 1).collect();
    if raw_sum.is_some_and(|t| t > X86_FRAME_MAX) {
        // Place small slots and spills before multi-gigabyte slots so every
        // slot's base offset stays within the 2 GiB rsp-relative window.
        middle.sort_by_key(|&i| items[i].1);
    }
    seq.extend(middle);
    let mut top: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 2).collect();
    top.sort_by_key(|&i| items[i].0);
    seq.extend(top);
    let mut spill_off = vec![0u64; nunits];
    ec.slot_off.clear();
    ec.slot_off.resize(slots.len(), 0);
    // Every rsp/rbp-relative access takes an i32 displacement: reject frames
    // past `frame_max` and (for multi-gigabyte non-Win64 frames) verify every
    // accessed offset stays within an i32 displacement from rsp or rbp.
    let total = seq.iter().try_fold(outgoing as u64, |o, &i| {
        let (_, size, align, _) = items[i];
        let end = align_up_u64(o, align as u64) + size as u64;
        (end <= frame_max).then_some(end)
    });
    if total.is_none_or(|t| t + 8 + 16 + 8 * saved.len() as u64 + u64::from(realign) > frame_max) {
        return Err(too_big());
    }
    let mut off = outgoing as u64;
    let mut group_off = vec![0u64; coloring.groups.len()];
    for i in seq {
        let (_, size, align, ref it) = items[i];
        off = align_up_u64(off, align as u64);
        match *it {
            It::Spill(a, b) => {
                for (k, s) in (a..b).enumerate() {
                    spill_off[s] = off + 8 * k as u64;
                }
            }
            It::SlotGroup(g) => group_off[g] = off,
            It::Slot(sl) => ec.slot_off[sl] = off,
        }
        off += size as u64;
    }
    for i in 0..nir {
        if Some(i) != canary {
            ec.slot_off[i] = group_off[coloring.group_of[i] as usize];
        }
    }
    if let Some(c) = canary {
        // Highest slot, right below the callee-saved pushes, the saved rbp
        // and the return address: a buffer overflowing upward reaches it
        // first.
        off = align_up_u64(off, 8);
        ec.slot_off[c] = off;
        off = off.checked_add(8).ok_or_else(|| CodegenError::Abi("stack frame too large".into()))?;
    }
    // An over-aligned slot realigns rsp: that prologue is needed even when
    // nothing else is kept on the stack (a zero-sized slot alone).
    let needs_frame = lc.has_calls || off > 0 || !saved.is_empty() || funclet || realign > 0;
    // Only force a frameless prologue past `leaf_max` when regalloc actually
    // allocated `rbp`; large frames that never used `rbp` keep the normal
    // framed prologue.
    let fp = needs_frame && !rbp_allocated && (!rsp_only || align_up_u64(off, 16) >= leaf_max);
    // After `push rbp` the stack is 16-byte aligned; keep it so below the
    // callee-saved pushes. Without the record, the return address and the
    // pushes take `8 + 8 * saved` bytes: stack slots and calls still get a
    // 16-byte aligned rsp, a leaf without slots moves no rsp at all.
    let odd = if fp { saved.len() % 2 == 1 } else { (off > 0 || lc.has_calls) && saved.len() % 2 == 0 };
    let locals = aligned_locals(off, if needs_frame && odd { 8 } else { 0 });
    if rbp_allocated {
        debug_assert!(locals <= FRAMELESS_RBP_STACK_MAX);
    }
    if locals > X86_FRAME_MAX {
        let can_address = |o: i64| -> bool {
            let from_rsp = o >= 0 && o <= X86_FRAME_MAX as i64;
            let from_rbp = fp && realign == 0 && !funclet && {
                let d = o - (locals as i64 + 8 * saved.len() as i64);
                (-(X86_FRAME_MAX as i64)..=0).contains(&d)
            };
            from_rsp || from_rbp
        };
        let unit_bytes = 8 * vec_units as i64;
        for &o in &spill_off {
            if !can_address(o as i64) || !can_address(o as i64 + unit_bytes) {
                return Err(too_big());
            }
        }
        for &(_, o) in &saved_xmm {
            if !can_address(i64::from(o)) {
                return Err(too_big());
            }
        }
        for &o in &ec.slot_off {
            if !can_address(o as i64) {
                return Err(too_big());
            }
        }
        for mi in &lc.insts {
            if let Some((slot, disp)) = slot_access_of(mi) {
                let target = ec.slot_off[slot as usize] as i64 + i64::from(disp);
                if !can_address(target) {
                    return Err(too_big());
                }
            }
        }
    }
    let (funclet, parent_slots) = match &ec.eh {
        Some(EhFrame::Funclet { parent_slot_off }) => (true, parent_slot_off.clone()),
        _ => (false, Vec::new()),
    };
    let unwind_help = ec.eh_out.unwind_help_slot.map(|k| ec.slot_off[k as usize] as u32);
    let (ymm, zmm) = (lc.ymm, lc.zmm);
    let sysv_wide_param = !win64 && f.sig.params.iter().any(|p| matches!(p.ty, forge_ir::Type::V256 | forge_ir::Type::V512));
    let edit_uses_ymm = (ymm || zmm)
        && ec.ra_out.edits.iter().any(|e| {
            e.class == RegClass::Vector
                && match (e.from, e.to) {
                    (Loc::Reg(a), Loc::Reg(b)) => a != b,
                    (Loc::Remat(v), Loc::Reg(_)) => {
                        let di = ec.remat_def.get(v as usize).copied().unwrap_or(NONE);
                        di != NONE
                            && match lc.insts.get(di as usize) {
                                Some(MInst::VConst256 { bits, .. }) => *bits != [0, 0, 0, 0],
                                Some(MInst::VConst512 { .. }) => true,
                                _ => false,
                            }
                    }
                    _ => true,
                }
        });
    let needs_vzeroupper = lc.avx
        && (sysv_wide_param
            || lc.has_v256_call_ret
            || lc.has_v512_call_ret
            || edit_uses_ymm
            || lc.insts.iter().any(|mi| inst_uses_ymm(mi, ymm || zmm)));
    let depth = locals + 8 * saved.len() as u64;
    if depth > X86_FRAME_MAX {
        fp_bias = 0;
    } else if bias_candidate.0 != 0 && depth > 128 {
        // A large slot may fit in neither window as a whole, but many
        // of its individual fields can still use short displacements.
        let (bias, overhead) = bias_candidate;
        let saving = |off: i64| {
            if off <= 0 || !(129..=128 + i64::from(bias)).contains(&(depth as i64 - off)) {
                0
            } else if off < 128 {
                1
            } else {
                3
            }
        };
        let mut gain: u64 = spill_off.iter().zip(&ucount).map(|(&off, &n)| saving(off as i64) * u64::from(n)).sum();
        for mi in &lc.insts {
            if let Some((slot, off)) = slot_access_of(mi) {
                gain += saving(ec.slot_off[slot as usize] as i64 + i64::from(off));
            }
        }
        if gain > overhead {
            fp_bias = bias;
        }
    }
    Ok(Frame {
        win64: lc.win64,
        win64_abi: win64,
        msvc: lc.msvc,
        avx: lc.avx,
        avx2: lc.avx2,
        ymm,
        zmm,
        features: lc.features,
        needs_vzeroupper,
        xscratch,
        needs_frame,
        fp,
        fp_bias,
        saved,
        saved_xmm,
        locals,
        realign,
        spill_off,
        funclet,
        parent_slots,
        unwind_help,
    })
}

/// When ELF permits omitting the frame record in size-optimized builds,
/// point rbp into the locals so both signs of disp8 reach slots. Keep the
/// setup/teardown LEAs and incoming stack arguments within disp8 too.
fn frame_bias(insts: &[MInst], no_saves: bool) -> (i32, u64) {
    // The prologue can encode -128; for the epilogue to encode the
    // reverse displacement there must be at least one saved GPR.
    let mut bias = if no_saves { 120 } else { 128 };
    // Two more bytes for LEA instead of MOV, up to two for the CFA offset.
    let mut cost = 4;
    for mi in insts {
        match mi {
            MInst::Load { mem: AMode::InArg { off }, .. } | MInst::Lea { mem: AMode::InArg { off }, .. } => {
                if !(0..=104).contains(off) {
                    return (0, 0);
                }
                bias = bias.min(104 - off);
            }
            MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
                if no_saves => cost += 1,
            _ => {}
        }
    }
    (bias, cost)
}

/// True when a non-COFF frame cannot be encoded in Apple's x86-64 RBP compact
/// unwind format (which only supports up to 5 GPRs from `{rbx, r12..r15}` and
/// no XMM saves).
fn needs_dwarf_cfi(fr: &Frame) -> bool {
    fr.needs_frame
        && (!fr.fp
            || !fr.saved_xmm.is_empty()
            || fr.saved.len() > 5
            || fr.saved.iter().any(|&p| !matches!(p.0, 3 | 12 | 13 | 14 | 15)))
}

fn cfi_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn cfi_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn cfi_advance(out: &mut Vec<u8>, last_pc: &mut u32, cur_pc: u32) {
    let delta = cur_pc - *last_pc;
    if delta == 0 {
        return;
    }
    if delta < 64 {
        out.push(0x40 | delta as u8); // DW_CFA_advance_loc
    } else if delta <= u8::MAX as u32 {
        out.push(0x02); // DW_CFA_advance_loc1
        out.push(delta as u8);
    } else if delta <= u16::MAX as u32 {
        out.push(0x03); // DW_CFA_advance_loc2
        out.extend_from_slice(&(delta as u16).to_le_bytes());
    } else {
        out.push(0x04); // DW_CFA_advance_loc4
        out.extend_from_slice(&delta.to_le_bytes());
    }
    *last_pc = cur_pc;
}

/// The DWARF CFA instructions of `rows` (see [`EmitCtx::cfi_rows`]) from
/// the function's start. An epilogue that ends the code needs neither its
/// [`CfiRow::RestoreState`] nor its [`CfiRow::Remember`]: both are left
/// out, and every `remember_state` has its `restore_state`.
fn encode_cfi_rows(rows: &[(u32, CfiRow)], code_len: u32) -> Vec<u8> {
    let last_remember = match rows.last() {
        Some(&(at, CfiRow::RestoreState)) if at >= code_len => rows.iter().rposition(|r| r.1 == CfiRow::Remember),
        _ => None,
    };
    let mut out = Vec::with_capacity(4 * rows.len());
    let mut last_pc = 0;
    for (k, &(at, row)) in rows.iter().enumerate() {
        match row {
            CfiRow::CfaOffset(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0e); // DW_CFA_def_cfa_offset
                cfi_uleb(&mut out, u64::from(n));
            }
            CfiRow::CfaRbp(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(if n == 16 { 0x0d } else { 0x0c }); // def_cfa_register or def_cfa
                cfi_uleb(&mut out, 6); // rbp
                if n != 16 {
                    cfi_uleb(&mut out, u64::from(n));
                }
            }
            CfiRow::CfaRsp(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0c); // DW_CFA_def_cfa
                cfi_uleb(&mut out, 7); // rsp
                cfi_uleb(&mut out, u64::from(n));
            }
            CfiRow::Saved(reg, off) => {
                cfi_advance(&mut out, &mut last_pc, at);
                cfi_offset(&mut out, reg, off);
            }
            CfiRow::SavedAboveRsp(reg, off) => {
                cfi_advance(&mut out, &mut last_pc, at);
                let mut expr = Vec::with_capacity(8);
                expr.push(0x77); // DW_OP_breg7 (rsp)
                cfi_sleb(&mut expr, i64::from(off));
                out.push(0x10); // DW_CFA_expression
                cfi_uleb(&mut out, u64::from(reg));
                cfi_uleb(&mut out, expr.len() as u64);
                out.extend_from_slice(&expr);
            }
            CfiRow::Restored(reg) => {
                cfi_advance(&mut out, &mut last_pc, at);
                debug_assert!(reg < 64);
                out.push(0xc0 | reg); // DW_CFA_restore
            }
            CfiRow::Remember if Some(k) == last_remember => {}
            // The rules of the row before: no new row is needed.
            CfiRow::Remember => out.push(0x0a), // DW_CFA_remember_state
            CfiRow::RestoreState if at < code_len => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0b); // DW_CFA_restore_state
            }
            CfiRow::RestoreState => {}
        }
    }
    out
}

/// DWARF register number of a callee-saved GPR.
fn dwarf_gpr(p: PReg) -> u8 {
    match p.0 {
        3 => 3,   // rbx
        5 => 6,   // rbp (saved as a GPR in frameless functions)
        6 => 4,   // rsi
        7 => 5,   // rdi
        12 => 12, // r12
        13 => 13, // r13
        14 => 14, // r14
        15 => 15, // r15
        _ => unreachable!("unexpected saved GPR {p:?}"),
    }
}

fn cfi_offset(out: &mut Vec<u8>, dwarf_reg: u8, cfa_off: u64) {
    debug_assert!(dwarf_reg < 64 && cfa_off % 8 == 0);
    out.push(0x80 | dwarf_reg); // DW_CFA_offset
    cfi_uleb(out, cfa_off / 8);
}

/// `FORGE_X86_FRAME_ORDER=1` keeps spill units and slots in their order (for A/B checks).
fn env_flag_frame_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_X86_FRAME_ORDER").is_some_and(|v| v == "1"))
}

/// Mach-O compact unwind encoding (x86-64).
fn compact_unwind(fr: &Frame, prologue_offset: u32) -> UnwindInfo {
    if !fr.needs_frame {
        // UNWIND_X86_64_MODE_STACK_IMMD, stack size 8 (the return address).
        return UnwindInfo::CompactUnwind(0x0201_0000);
    }
    // UNWIND_X86_64_MODE_RBP_FRAME: up to 5 saved registers from {rbx, r12..r15},
    // starting at rbp - 8 * offset, lowest address (last pushed) first.
    debug_assert!(fr.saved.len() <= 5 && fr.saved_xmm.is_empty());
    let n = fr.saved.len() as u32;
    let mut enc = 0x0100_0000 | n << 16;
    for (k, p) in fr.saved.iter().rev().enumerate() {
        let code = match p.0 {
            3 => 1,
            12 => 2,
            13 => 3,
            14 => 4,
            15 => 5,
            _ => unreachable!("non-compact-unwind register {p:?} must use DwarfCfi"),
        };
        enc |= code << (3 * k as u32);
    }
    if prologue_offset > 0 {
        UnwindInfo::CompactUnwindAt { encoding: enc, prologue_offset }
    } else {
        UnwindInfo::CompactUnwind(enc)
    }
}

/// Resolve jump chains in linear time. For a cycle, keep one block whose
/// unconditional jump will target itself. The entry is always an anchor.
fn resolve_jump_chains(direct: &[u32], forward: &mut [u32]) {
    const VISITING: u32 = NONE - 1;
    forward.fill(NONE);
    for id in 0..direct.len() {
        if forward[id] != NONE { continue; }
        let mut t = id;
        while forward[t] == NONE && direct[t] != NONE {
            forward[t] = VISITING;
            t = direct[t] as usize;
        }
        let target = match forward[t] {
            NONE => { forward[t] = t as u32; t as u32 }
            VISITING => t as u32,
            known => known,
        };
        let mut t = id;
        while forward[t] == VISITING {
            forward[t] = target;
            t = direct[t] as usize;
        }
    }
}

/// These instructions emit zero bytes after allocation.
fn elided_copy(mi: &MInst) -> bool {
    mi.copy_regs().is_some_and(|(d, s)| d == s)
        || matches!(mi, MInst::Cmov { rd, rn, rm, .. } if rd == rn && rd == rm)
}

/// Blocks consisting of a lone jump with no allocator moves are skipped;
/// branches to them go straight to their final target.
fn compute_forwarding(lc: &LowerCtx, ec: &mut EmitCtx) {
    let n = lc.num_mblock_ids as usize;
    ec.forward.resize(n, NONE);
    let edits = &ec.ra_out.edits;
    let tails_from = ec.tails_from;
    let direct = &mut ec.scratch_u32;
    direct.clear();
    direct.resize(n, NONE);
    // Blocks with edge moves are candidates for merging after jump threading.
    // (target, first edit, number of edits, id).
    let mut cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = smallvec::SmallVec::new();
    for mb in lc.mblocks.iter().skip(1) {
        let Some((last, body)) = lc.insts[mb.start as usize..mb.end as usize].split_last() else { continue };
        let target = match *last {
            MInst::Jump { target } => target,
            MInst::CondBr { taken, not_taken, .. } if taken == not_taken => taken,
            MInst::CmpBr3 { eq, lt, gt } if eq == lt && lt == gt => eq,
            _ => continue,
        };
        if !body.iter().all(elided_copy) { continue; }
        let k = edits.partition_point(|e| e.gap < mb.start);
        let count = edits[k..].partition_point(|e| e.gap < mb.end);
        if count == 0 {
            // (A shared tail is fallen into: it stays where it is.)
            if mb.id < tails_from {
                direct[mb.id as usize] = target;
            }
        } else if matches!(*last, MInst::Jump { .. }) {
            cands.push((target, k as u32, count as u32, mb.id));
        }
    }
    resolve_jump_chains(direct, &mut ec.forward);
    for cand in &mut cands {
        cand.0 = ec.forward[cand.0 as usize];
    }
    if cands.len() < 2 {
        return;
    }
    // The old first-equivalent choice followed machine-block allocation
    // order, not the chosen layout. In a profiled function a hot edge could
    // be redirected to a distant cold duplicate, losing a fallthrough and
    // requiring a long jump back to the hot text. Prefer a warm copy and
    // one that already falls into the resolved target. The owning IR
    // block's count is an upper bound on edge traffic, not an exact edge
    // count; use it only to break remaining ties.
    let placement = (lc.has_emit_order && lc.pgo_entry_count.is_some_and(|c| c > 0)
        && !lc.pgo_block_counts.is_empty()).then(|| {
        let mut info = vec![(false, NONE, 0u64); n];
        let mut next = NONE;
        for &li in lc.emit_seq.iter().rev() {
            let mb = &lc.mblocks[li as usize];
            if li != 0 && ec.forward[mb.id as usize] != mb.id {
                continue;
            }
            let count = lc.pgo_block_counts.get(mb.ir_block as usize).copied()
                .filter(|&c| c != u64::MAX).unwrap_or(0);
            info[mb.id as usize] = (mb.cold, next, count);
            next = mb.id;
        }
        info
    });
    // Shared tails first in their run: they are kept, because a preceding
    // block falls into the tail. On a profile, avoid merging warm edges
    // into a cold shared tail (below), and prefer warm adjacent copies.
    cands.sort_unstable_by_key(|c| {
        let (cold, next, count) = placement.as_ref().map_or((false, c.0, 0), |p| p[c.3 as usize]);
        (c.0, c.2, c.3 < tails_from, cold, next != c.0, std::cmp::Reverse(count))
    });
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
    };
    let mut merged = false;
    for i in 1..cands.len() {
        // The first block of the run with the same target and length
        // that has the same moves (it is kept: nothing is forwarded to a
        // forwarded block).
        let mut j = i;
        while j > 0 && cands[j - 1].0 == cands[i].0 && cands[j - 1].2 == cands[i].2 {
            j -= 1;
        }
        if cands[i].3 >= tails_from {
            continue;
        }
        if let Some(keep) = (j..i).find(|&k| {
            let from = cands[i].3 as usize;
            let to = cands[k].3 as usize;
            direct[to] == NONE
                && placement.as_ref().is_none_or(|p| p[from].0 || !p[to].0)
                && same(&cands[k], &cands[i])
        }) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for forward in &mut ec.forward[..n] {
            let t = *forward as usize;
            // (Set by the merge: its target is a kept block, which
            // forwards nowhere.)
            if direct[t] != NONE && direct[direct[t] as usize] == NONE {
                *forward = direct[t];
            }
        }
    }
}

/// `cmp; setcc r8; movzx r32, r8` as `xor r32, r32; cmp; setcc r8`, one or
/// two bytes shorter, and the result no longer waits for the register's
/// previous value. `first` is the comparison and `next` the instruction
/// right after it, with no allocator edit between them. Returns the
/// hardware number of the register to zero before `first`.
///
/// * `first` only writes the flags, and all of them: nothing after it
///   reads a flag from before it, so the `xor` may change them.
/// * `first` does not read the register. Its previous value is then dead:
///   `setcc` overwrites it, and without an edit nothing else reads it in
///   between.
fn setcc_zero_first(mut first: MInst, next: MInst, infos: &[CallInfo]) -> Option<u8> {
    if !peepholes() {
        return None;
    }
    let MInst::Setcc { rd, .. } = next else { return None };
    if !matches!(
        first,
        MInst::Cmp { .. }
            | MInst::CmpImm { .. }
            | MInst::CmpMem { .. }
            | MInst::CmpMemImm { .. }
            | MInst::Test { .. }
            | MInst::TestImm { .. }
            | MInst::TestMem { .. }
            | MInst::TestMemImm { .. }
            | MInst::FCmp { .. }
            | MInst::FCmpMem { .. }
    ) {
        return None;
    }
    let mut read = false;
    first.visit_operands(infos, &mut |r, _| read |= *r == rd);
    (!read).then(|| hw(rd.to_preg()))
}

fn dead_def_reg(mi: MInst) -> Option<PReg> {
    let rd = match mi {
        MInst::MovImm { rd, .. }
        | MInst::FConst { rd, .. }
        | MInst::VConst { rd, .. }
        | MInst::VConst256 { rd, .. }
        | MInst::VConst512 { rd, .. }
        | MInst::Evex { rd, .. }
        | MInst::EvexTern { rd, .. }
        | MInst::EvexCmpVec { rd, .. }
        | MInst::EvexToGpr { rd, .. }
        | MInst::EvexK { rd, .. }
        | MInst::VConcat { rd, .. }
        | MInst::VHalfHi { rd, .. }
        | MInst::VexAlu256 { rd, .. }
        | MInst::VexAluImm256 { rd, .. }
        | MInst::VexUn256 { rd, .. }
        | MInst::VexUnImm256 { rd, .. }
        | MInst::Vcvtps2ph { rd, .. }
        | MInst::VexShiftImm256 { rd, .. }
        | MInst::VexBlendv256 { rd, .. }
        | MInst::VexBlendv { rd, .. }
        | MInst::VexMovmsk256 { rd, .. }
        | MInst::Fma { rd, .. }
        | MInst::Vpdpbusd { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, got: false, .. }
        | MInst::Mov { rd, .. }
        | MInst::FMov { rd, .. }
        | MInst::VMov { rd, .. }
        | MInst::Lea { rd, .. } => rd,
        _ => return None,
    };
    let p = rd.to_preg();
    is_ra_preg(p).then_some(p)
}

fn is_terminator_inst(mi: MInst) -> bool {
    matches!(
        mi,
        MInst::Jump { .. }
            | MInst::Invoke { .. }
            | MInst::CondBr { .. }
            | MInst::CmpBr3 { .. }
            | MInst::JumpTable { .. }
            | MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. }
    )
}

/// Mark side-effect-free register comparisons whose flags reach no reader.
/// Compare/branch pairs can become dead after allocation when both branch
/// destinations forward to the same block. Flags are block-local, just as in
/// the emitter's flag liveness walk; the conditional edges read them only
/// when the emitted control flow actually depends on their condition.
/// Memory comparisons are not pure: even a dead result may have to fault.
fn dead_integer_compares(lc: &LowerCtx, forward: &[u32], dead: &mut [bool], live_blocks: &[usize]) {
    for &li in live_blocks {
        let mb = &lc.mblocks[li];
        let mut live = false;
        for i in (mb.start as usize..mb.end as usize).rev() {
            if dead[i] { continue; }
            let mi = lc.insts[i];
            if !live && matches!(mi, MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }) {
                dead[i] = true;
                continue;
            }
            let reads = match mi {
                MInst::CondBr { taken, not_taken, .. } => forward[taken as usize] != forward[not_taken as usize],
                MInst::CmpBr3 { eq, lt, gt } => forward[eq as usize] != forward[lt as usize] || forward[lt as usize] != forward[gt as usize],
                _ => mi.reads_flags(),
            };
            // Only clear the dependency on a guaranteed full integer-flag
            // writer; other writers can leave some flags alone (INC/DEC, BT,
            // or a shift by zero). This is deliberately more conservative
            // than the emitter's ordinary local liveness walk.
            if reads {
                live = true;
            } else if matches!(mi, MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }
                | MInst::CmpMem { .. } | MInst::CmpMemImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }) {
                live = false;
            }
        }
    }
}

/// Post-regalloc backward physical-register liveness over the emitted CFG to
/// identify dead pure definitions (notably evicted rematerializable constants
/// whose uses all became `Loc::Remat`). `lc.insts` is left untouched so
/// `ec.remat_def` lookups stay valid; `emit_body` simply skips `dead_inst[i]`.
fn compute_dead_insts(lc: &LowerCtx, ec: &mut EmitCtx) {
    ec.dead_inst.clear();
    ec.dead_inst.resize(lc.insts.len(), false);
    if !lc.asm.is_empty() || lc.insts.is_empty() {
        return;
    }
    let forward = &ec.forward;
    if ec.live_blocks.is_empty() && !lc.emit_seq.is_empty() {
        ec.live_blocks.extend(
            lc.emit_seq
                .iter()
                .map(|&li| li as usize)
                .filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id),
        );
    }
    let live_blocks = &ec.live_blocks;
    dead_integer_compares(lc, forward, &mut ec.dead_inst, live_blocks);
    let mut id_to_li = vec![NONE; lc.num_mblock_ids as usize];
    for &li in live_blocks {
        id_to_li[lc.mblocks[li].id as usize] = li as u32;
    }
    let mut live_in = vec![0u32; lc.mblocks.len()];
    let edits = &ec.ra_out.edits;
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    // Whether every branch goes to a block later in `live_blocks`, each
    // block listed once. The backward walk then reads the final live-in of
    // every successor, and its first pass is the fixed point: a second one
    // would only confirm it.
    let forward_only = {
        let mut pos_of = vec![u32::MAX; lc.mblocks.len()];
        let mut ok = true;
        for (pos, &li) in live_blocks.iter().enumerate() {
            ok &= std::mem::replace(&mut pos_of[li], pos as u32) == u32::MAX;
        }
        for (pos, &li) in live_blocks.iter().enumerate() {
            let mb = &lc.mblocks[li];
            if !ok {
                break;
            }
            if mb.start == mb.end {
                continue;
            }
            let last = lc.insts[mb.end as usize - 1];
            if is_terminator_inst(last) {
                term_succs(&last, &lc.jt_targets, &mut succs);
                for &s in &succs {
                    let tli = id_to_li[forward[s as usize] as usize];
                    ok &= tli == NONE || pos_of[tli as usize] > pos as u32;
                }
            }
        }
        ok
    };

    // What the last walk over each block started from (the registers live
    // out of it) and found: those live into it, and whether a definition is
    // dead. It holds until an instruction of the block goes.
    let mut walked: Vec<Option<(u32, u32, bool)>> = vec![None; lc.mblocks.len()];
    for _round in 0..4 {
        live_in.fill(0);
        // Converge physical-register live-in bitmasks across all emitted blocks.
        loop {
            let mut changed = false;
            for (pos, &li) in live_blocks.iter().enumerate().rev() {
                let mb = &lc.mblocks[li];
                if mb.start == mb.end {
                    continue;
                }
                let mut live = 0u32;
                let last = lc.insts[mb.end as usize - 1];
                if is_terminator_inst(last) {
                    term_succs(&last, &lc.jt_targets, &mut succs);
                    for &s in &succs {
                        let tli = id_to_li[forward[s as usize] as usize];
                        if tli != NONE {
                            live |= live_in[tli as usize];
                        }
                    }
                } else if let Some(&next_li) = live_blocks.get(pos + 1) {
                    live |= live_in[next_li];
                }
                let live_out = live;
                if let Some((out, entry, _)) = walked[li]
                    && out == live_out
                {
                    changed |= entry != live_in[li];
                    live_in[li] = entry;
                    continue;
                }
                let mut any_dead = false;
                let mut ek = edits.partition_point(|e| e.gap < mb.end);
                for i in (mb.start..mb.end).rev() {
                    if !ec.dead_inst[i as usize] {
                        let mut mi = lc.insts[i as usize];
                        any_dead |= dead_def_reg(mi).is_some_and(|p| live & (1u32 << p.0) == 0);
                        if let Some(clob) = mi.clobbers(&lc.call_infos) {
                            live &= !ra_pregs(clob);
                        }
                        let mut uses_mask = 0u32;
                        let mut defs_mask = 0u32;
                        mi.visit_operands(&lc.call_infos, &mut |r, k| {
                            let p = r.to_preg();
                            if is_ra_preg(p) {
                                if k == OperandKind::Use {
                                    uses_mask |= 1u32 << p.0;
                                } else {
                                    defs_mask |= 1u32 << p.0;
                                }
                            }
                        });
                        live = (live & !defs_mask) | uses_mask;
                    }
                    while ek > 0 && edits[ek - 1].gap == i {
                        ek -= 1;
                        let e = edits[ek];
                        if let Loc::Reg(p) = e.to
                            && is_ra_preg(p)
                        {
                            live &= !(1u32 << p.0);
                        }
                        if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                            && is_ra_preg(p)
                        {
                            live |= 1u32 << p.0;
                        }
                    }
                }
                walked[li] = Some((live_out, live, any_dead));
                changed |= live != live_in[li];
                live_in[li] = live;
            }
            if !changed || forward_only {
                break;
            }
        }
        // Mark dead pure definitions using the converged liveness.
        let mut newly_dead = false;
        for &li in live_blocks {
            let Some((mut live, _, true)) = walked[li] else { continue };
            walked[li] = None;
            let mb = &lc.mblocks[li];
            let mut ek = edits.partition_point(|e| e.gap < mb.end);
            for i in (mb.start..mb.end).rev() {
                if !ec.dead_inst[i as usize] {
                    let mut mi = lc.insts[i as usize];
                    if let Some(p) = dead_def_reg(mi)
                        && (live & (1u32 << p.0)) == 0
                    {
                        ec.dead_inst[i as usize] = true;
                        newly_dead = true;
                    } else {
                        if let Some(clob) = mi.clobbers(&lc.call_infos) {
                            live &= !ra_pregs(clob);
                        }
                        let mut uses_mask = 0u32;
                        let mut defs_mask = 0u32;
                        mi.visit_operands(&lc.call_infos, &mut |r, k| {
                            let p = r.to_preg();
                            if is_ra_preg(p) {
                                if k == OperandKind::Use {
                                    uses_mask |= 1u32 << p.0;
                                } else {
                                    defs_mask |= 1u32 << p.0;
                                }
                            }
                        });
                        live = (live & !defs_mask) | uses_mask;
                    }
                }
                while ek > 0 && edits[ek - 1].gap == i {
                    ek -= 1;
                    let e = edits[ek];
                    if let Loc::Reg(p) = e.to
                        && is_ra_preg(p)
                    {
                        live &= !(1u32 << p.0);
                    }
                    if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                        && is_ra_preg(p)
                    {
                        live |= 1u32 << p.0;
                    }
                }
            }
        }
        if !newly_dead {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_body(
    em: &mut Emitter<'_>,
    lc: &LowerCtx,
    ra: &RaOutput,
    forward: &[u32],
    label_off: &mut [u32],
    live: &mut Vec<usize>,
    flags_after: &[bool],
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
    dead_inst: &[bool],
) -> R<()> {
    let edits = &ra.edits;
    if live.is_empty() && !lc.emit_seq.is_empty() {
        live.extend(lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id));
    }
    let inst_locs = em.inst_locs;
    let dbg = !inst_locs.is_empty();

    if let Some(plan) = shrink {
        em.in_pre_prologue = true;
        for (ppos, pb) in plan.pre_blocks.iter().enumerate() {
            let mb = &lc.mblocks[pb.orig_li];
            em.bind_block(pb.emit_label, label_off);
            em.cold = mb.cold;
            em.cur_src_block = if mb.cold || mb.sunk { NONE } else { mb.ir_block };
            if dbg {
                em.cur_row = 0;
                let loc = inst_locs[mb.start as usize..mb.end as usize].iter().copied().find(|&l| l != 0).unwrap_or(0);
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
            let next = plan.pre_blocks.get(ppos + 1).map_or(plan.prologue_label, |n| n.emit_label);
            let mut pek = 0usize;
            em.xscratch_mask = None;
            em.compress_mask = None;
            for &(orig_i, mi) in &pb.insts {
                em.scratch_busy = false;
                em.xscratch_busy = false;
                if dbg {
                    em.row(inst_locs[orig_i as usize]);
                }
                let flags_live = flags_after[orig_i as usize];
                em.gap_flags_live = mi.reads_flags() || (flags_live && mi.keeps_flags());
                while pek < pb.edits.len() && pb.edits[pek].gap <= orig_i {
                    let e = pb.edits[pek];
                    em.emit_edit(e.from, e.to, e.class)?;
                    pek += 1;
                }
                em.gap_flags_live = true;
                em.emit_inst(&mi, next, &plan.pre_forward, &lc.jt_targets, flags_live)?;
            }
            while pek < pb.edits.len() {
                let e = pb.edits[pek];
                em.gap_flags_live = false;
                em.emit_edit(e.from, e.to, e.class)?;
                pek += 1;
            }
        }
        em.in_pre_prologue = false;
        em.bind_block(plan.prologue_label, label_off);
        em.prologue();
        em.xscratch_mask = None;
        em.compress_mask = None;
        for op in &plan.deferred {
            em.scratch_busy = false;
            em.xscratch_busy = false;
            em.gap_flags_live = false;
            match *op {
                shrink_wrap::DeferredOp::Inst(mi) => {
                    em.emit_inst(&mi, NONE, forward, &lc.jt_targets, false)?;
                }
                shrink_wrap::DeferredOp::Edit(e) => {
                    em.emit_edit(e.from, e.to, e.class)?;
                }
            }
        }
    } else {
        em.prologue();
        // k2 is not otherwise used by generated code. Set it once before the
        // loop only when no call, opaque assembly or alternate entry can
        // clobber it. Ordinary non-loop kernels and functions with calls
        // keep the scratch-k1 implementation.
        if !lc.loop_parent.is_empty() && !lc.has_calls && !lc.has_landings
            && !lc.insts.iter().any(|i| matches!(i, MInst::Call { .. } | MInst::RawCall { .. } | MInst::CallInd { .. }
                | MInst::Invoke { .. } | MInst::Asm { .. } | MInst::TlsAddr { .. }))
            && let Some(mask) = lc.insts.iter().find_map(|i| match *i {
                MInst::VpermbZeroConst { mask, .. } => Some(mask),
                _ => None,
            })
        {
            em.vpermb_mask = Some(mask);
            em.load_permute_mask(2, mask);
        }
    }

    let post_live: &[usize] = shrink.map_or(live.as_slice(), |p| p.post_blocks.as_slice());
    let mut seen_loop = vec![false; lc.loop_parent.len()];
    let mut prev_fallthrough_ir_block = NONE;
    let mut prev_shared_tail = false;
    for (pos, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        em.cold = mb.cold;
        em.cur_src_block = if mb.cold || mb.sunk { NONE } else { mb.ir_block };
        let (last, body) = lc.insts[mb.start as usize..mb.end as usize].split_last().unwrap();
        let bare_exit = matches!(last, MInst::Trap { .. } | MInst::Ret { .. })
            && edits.get(ek).is_none_or(|e| e.gap >= mb.end) && body.iter().all(elided_copy);
        // A block that only traps: one per function. Later ones are the
        // first one, when nothing falls through to them.
        if bare_exit && matches!(last, MInst::Trap { code, .. } if *code < forge_ir::TRAP_BRK_IMM)
        {
            if em.trap_at == NONE {
                em.trap_at = em.code.len() as u32;
            } else if em.no_fallthrough() {
                label_off[mb.id as usize] = em.trap_at;
                em.bound[mb.id as usize] = em.trap_at;
                continue;
            }
        }
        // A block that only returns, when nothing falls through to it, is
        // the epilogue emitted before: branches to it go there, instead
        // of to a jump to it (or to another copy of a short epilogue).
        if bare_exit && matches!(last, MInst::Ret { .. })
            && em.epilogue_at != NONE
            && em.no_fallthrough()
            // Keep a one-byte final return after a loop. Sharing an early
            // return turns the exit into a backward branch over the header,
            // limiting the padding available to the loop.
            && !(em.epilogue_len == 1 && pos + 1 == post_live.len() && !lc.skip_fetch_padding && !lc.loop_parent.is_empty())
        {
            label_off[mb.id as usize] = em.epilogue_at;
            em.bound[mb.id as usize] = em.epilogue_at;
            continue;
        }
        let falls_in = !em.no_fallthrough();
        em.label_falls_in[mb.id as usize] = falls_in;
        let block_start = em.bind_block(mb.id, label_off);
        if em.decoder_entries.iter().any(|e| e.header == mb.id && e.fill) {
            em.b(0x90);
        }
        if !mb.cold && !mb.sunk && mb.ir_block != NONE && !seen_loop.is_empty() {
            let mut l = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
            while l != NONE {
                if !seen_loop[l as usize] && (!falls_in || (!prev_shared_tail && !block_in_loop(lc, prev_fallthrough_ir_block, l))) {
                    em.loop_header_of[mb.id as usize] = l;
                }
                l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
            }
        }
        // A line-table row where the block starts, whatever the row before
        // it is: the first location of its instructions. (The prologue
        // keeps the function's line.)
        if dbg {
            em.cur_row = 0;
            // The entry block starts with `lower_params` and debug-variable prelude
            // stores at loc == 0; keep them on the function's own line so
            // `prologue_end` lands on the first body statement after argument spills.
            if li != 0 {
                let loc = inst_locs[mb.start as usize..mb.end as usize].iter().copied().find(|&l| l != 0).unwrap_or(0);
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
        }
        let next = post_live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        em.xscratch_mask = None;
        em.compress_mask = None;
        for i in mb.start..mb.end {
            em.scratch_busy = false;
            em.xscratch_busy = false;
            // A line-table row where the source location changes.
            if dbg {
                em.row(inst_locs[i as usize]);
            }
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let mi = lc.insts[i as usize];
            let flags_live = flags_after[i as usize];
            em.gap_flags_live = mi.reads_flags() || (flags_live && mi.keeps_flags());
            while ek < edits.len() && edits[ek].gap == i {
                let e = edits[ek];
                if matches!(e.from, Loc::Remat(_)) && matches!(e.to, Loc::Stack(_))
                    && !lc.asm_regs.contains(xmm(em.frame.xscratch))
                    && let Some(n) = em.zero_spills(&edits[ek..])
                {
                    ek += n;
                    continue;
                }
                em.emit_edit(e.from, e.to, e.class)?;
                ek += 1;
            }
            em.gap_flags_live = true;
            if dead_inst.get(i as usize).copied().unwrap_or(false) {
                continue;
            }
            if i + 1 < mb.end
                && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                && let Some(d) = setcc_zero_first(mi, lc.insts[i as usize + 1], &lc.call_infos)
            {
                em.grp1_rr(6, Sz::L, d, d);
                em.setcc_zeroed = true;
            }
            em.emit_inst(&mi, next, forward, &lc.jt_targets, flags_live)?;
            if em.frame.win64 && matches!(mi, MInst::Call { .. } | MInst::CallInd { .. }) {
                // The Windows unwinder classifies a caller by its return PC.
                // Keep a byte before an epilogue or a block boundary. These
                // instructions always emit body code, even without RA edits.
                let body_follows = i + 1 < mb.end && matches!(lc.insts[i as usize + 1],
                    MInst::Load { .. } | MInst::Store { .. } | MInst::StoreImm { .. }
                    | MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::CmpMem { .. } | MInst::CmpMemImm { .. }
                    | MInst::Test { .. } | MInst::TestImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }
                    | MInst::Call { .. } | MInst::CallInd { .. });
                if !body_follows { em.b(0x90); }
            }
        }
        if em.code.len() as u32 > block_start {
            prev_fallthrough_ir_block = mb.ir_block;
            prev_shared_tail = mb.shared_tail;
            if !mb.cold && !mb.sunk && mb.ir_block != NONE && !seen_loop.is_empty() {
                let mut l = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
                while l != NONE {
                    seen_loop[l as usize] = true;
                    l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
                }
            }
        }
    }
    em.in_pre_prologue = false;
    em.emit_u64tof_stubs(dbg);
    em.emit_fminmax_stubs(dbg);
    em.emit_ftoint_stubs(dbg);
    Ok(())
}

/// True when `mi` emits at least one `L=1` (256-bit) VEX instruction or
/// a 512-bit `EVEX` one: either leaves the upper state dirty. `wide`: the
/// function's vector moves are 256 or 512 bits.
fn inst_uses_ymm(mi: &MInst, wide: bool) -> bool {
    match *mi {
        MInst::Load { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::LoadSymbol { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::LoadTable { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::Store { op: StoreOp::V256 | StoreOp::V512, .. }
        | MInst::VConst512 { .. }
        | MInst::EvexTern { .. }
        | MInst::EvexTernMem { .. }
        | MInst::VpermbZeroConst { .. }
        | MInst::EvexCmpVec { .. }
        | MInst::VConcat { .. }
        | MInst::VConcatMem { .. }
        | MInst::VHalfHi { .. }
        | MInst::VHalfHiStore { .. }
        | MInst::VexAlu256 { .. }
        | MInst::VexAluMem256 { .. }
        | MInst::VexAluImm256 { .. }
        | MInst::VexUn256 { .. }
        | MInst::VexUnMem256 { .. }
        | MInst::VexUnImm256 { .. }
        | MInst::VexShiftImm256 { .. }
        | MInst::VexBlendv256 { .. }
        | MInst::VexMovmsk256 { .. }
        | MInst::VexPtest256 { .. }
        | MInst::Vcvtps2ph { wide: true, .. }
        | MInst::VexBlendv { wide: true, .. }
        | MInst::VAluPoolV { wide: true, .. }
        | MInst::VexAluPool256 { .. }
        | MInst::VTest { wide: true, .. }
        | MInst::VexBroadcastMem { wide: true, .. }
        | MInst::VexBroadcastSym { wide: true, .. }
        | MInst::VexMaskLoad { wide: true, .. }
        | MInst::VexGatherD256 { .. }
        | MInst::VexMaskStore { wide: true, .. }
        | MInst::Vpdpbusd { wide: true, .. }
        | MInst::Fma { kind: FmaKind::Ps256 | FmaKind::Pd256, .. } => true,
        // VConst256 [0; 4] emits L=0 `vxorps xmm, xmm, xmm`; non-zero emits L=1.
        MInst::VConst256 { bits, .. } => bits != [0, 0, 0, 0],
        MInst::Evex { ll, .. }
        | MInst::EvexBinMem { ll, .. }
        | MInst::EvexToGpr { ll, .. }
        | MInst::EvexK { ll, .. }
        | MInst::EvexUnMem { ll, .. }
        | MInst::EvexMaskLoad { ll, .. }
        | MInst::EvexMaskStore { ll, .. } => ll != VecLen::L128,
        MInst::VMov { rd, rn } => wide && rd != rn,
        // `mem_inline` copies through `ymm` / `zmm` in such a function.
        MInst::MemInline { kind: MemKind::Copy, len, .. } => wide && len >= 32,
        _ => false,
    }
}

/// The bytes one move of an inline copy takes: the widest vector the
/// function already holds in registers (`ymm`, `zmm`: it uses `v256` or
/// `v512` values), so the copy brings in no wider register state.
/// `FORGE_NO_V512` keeps `zmm` to what the IR asked for.
pub(crate) fn copy_chunk(ymm: bool, zmm: bool) -> u32 {
    if zmm && !crate::no_v512() {
        64
    } else if ymm || zmm {
        32
    } else {
        16
    }
}

/// How an allowlisted legacy SSE opcode maps to VEX.128 (`L=0`) in AVX functions.
///
/// Opcodes not in this allowlist (SHA-NI, implicit-`xmm0` `pblendvb` /
/// `blendvps` / `blendvpd`) stay legacy SSE.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Vex128Kind {
    /// 2-operand VEX.128 (`VEX.vvvv = 0`).
    V2,
    /// 3-operand VEX.128 (`VEX.vvvv = first source`, or `dst` for in-place SSE forms).
    V3,
    /// Memory loads/stores use `VEX.vvvv = 0`; reg-reg uses `VEX.vvvv = first source`
    /// (`movss`/`movsd`).
    V2MemOnly,
}

fn vex128_kind(op: SseOp) -> Option<Vex128Kind> {
    use Vex128Kind::*;
    match op {
        sse::SQRTPS
        | sse::SQRTPD
        | sse::RCPPS
        | sse::RSQRTPS
        | sse::UCOMISS
        | sse::UCOMISD
        | sse::MOVAPS
        | sse::MOVUPS
        | sse::MOVUPS_ST
        | sse::MOVDDUP
        | sse::MOVSLDUP
        | sse::MOVSHDUP
        | sse::ROUNDPS
        | sse::ROUNDPD
        | sse::PERMILPS_IMM
        | sse::PERMILPD_IMM
        | sse::VTESTPS
        | sse::VTESTPD
        | sse::PTEST
        | sse::CVTDQ2PS
        | sse::CVTTPS2DQ
        | sse::CVTPS2DQ
        | sse::CVTPD2DQ
        | sse::CVTTPD2DQ
        | sse::CVTDQ2PD
        | sse::CVTPS2PD
        | sse::CVTPD2PS
        | sse::VCVTPH2PS
        | sse::PMOVZXBW
        | sse::PMOVZXBD
        | sse::PMOVZXBQ
        | sse::PMOVZXWD
        | sse::PMOVZXWQ
        | sse::PMOVZXDQ
        | sse::PHMINPOSUW
        | sse::PSHUFD
        | sse::PSHUFLW
        | sse::PSHUFHW
        | sse::PEXTRB
        | sse::PEXTRW
        | sse::PEXTRD
        | sse::MOVMSKPS
        | sse::MOVMSKPD
        | sse::PMOVMSKB
        | sse::VPBROADCASTB
        | sse::VPBROADCASTW
        | sse::VPBROADCASTD
        | sse::VPBROADCASTQ
        | sse::AESIMC
        | sse::AESKEYGENASSIST => Some(V2),

        sse::MOVSS | sse::MOVSS_ST | sse::MOVSD | sse::MOVSD_ST => Some(V2MemOnly),

        sse::ADDSS
        | sse::ADDSD
        | sse::ADDPS
        | sse::ADDPD
        | sse::HADDPS
        | sse::HADDPD
        | sse::HSUBPS
        | sse::HSUBPD
        | sse::ADDSUBPS
        | sse::ADDSUBPD
        | sse::BLENDPS
        | sse::BLENDPD
        | sse::PERMILPS_VAR
        | sse::PERMILPD_VAR
        | sse::MULSS
        | sse::MULSD
        | sse::MULPS
        | sse::MULPD
        | sse::SUBSS
        | sse::SUBSD
        | sse::SUBPS
        | sse::SUBPD
        | sse::MINSS
        | sse::MINSD
        | sse::MINPS
        | sse::MINPD
        | sse::DIVSS
        | sse::DIVSD
        | sse::DIVPS
        | sse::DIVPD
        | sse::MAXSS
        | sse::MAXSD
        | sse::MAXPS
        | sse::MAXPD
        | sse::SQRTSS
        | sse::SQRTSD
        | sse::RCPSS
        | sse::RSQRTSS
        | sse::CVTSS2SD
        | sse::CVTSD2SS
        | sse::ROUNDSS
        | sse::ROUNDSD
        | sse::ANDPS
        | sse::ANDNPS
        | sse::ORPS
        | sse::XORPS
        | sse::MOVLHPS
        | sse::MOVHLPS
        | sse::UNPCKLPS
        | sse::UNPCKHPS
        | sse::UNPCKLPD
        | sse::UNPCKHPD
        | sse::DPPS
        | sse::DPPD
        | sse::MPSADBW
        | sse::PCLMULQDQ
        | sse::CMPPS
        | sse::CMPPD
        | sse::CMPSS
        | sse::CMPSD
        | sse::SHUFPS
        | sse::SHUFPD
        | sse::PXOR
        | sse::PAND
        | sse::PANDN
        | sse::POR
        | sse::PADDB
        | sse::PADDW
        | sse::PADDD
        | sse::PADDQ
        | sse::PSUBB
        | sse::PSUBW
        | sse::PSUBD
        | sse::PSUBQ
        | sse::PSUBUSB
        | sse::PSUBUSW
        | sse::PMULLW
        | sse::PMULLD
        | sse::PMULUDQ
        | sse::PMULDQ
        | sse::PCMPEQB
        | sse::PCMPEQW
        | sse::PCMPEQD
        | sse::PCMPEQQ
        | sse::PCMPGTB
        | sse::PCMPGTW
        | sse::PCMPGTD
        | sse::PCMPGTQ
        | sse::PMINUB
        | sse::PMAXUB
        | sse::PMINSW
        | sse::PMAXSW
        | sse::PMINSB
        | sse::PMINSD
        | sse::PMINUW
        | sse::PMINUD
        | sse::PMAXSB
        | sse::PMAXSD
        | sse::PMAXUW
        | sse::PMAXUD
        | sse::PMULHW
        | sse::PMULHUW
        | sse::PMADDUBSW
        | sse::PSIGNB
        | sse::PSIGNW
        | sse::PSIGND
        | sse::PMULHRSW
        | sse::PACKUSDW
        | sse::PSHUFB
        | sse::PUNPCKLBW
        | sse::PUNPCKLWD
        | sse::PUNPCKLDQ
        | sse::PUNPCKLQDQ
        | sse::PUNPCKHBW
        | sse::PUNPCKHWD
        | sse::PUNPCKHDQ
        | sse::PUNPCKHQDQ
        | sse::PSADBW
        | sse::PAVGB
        | sse::PAVGW
        | sse::PMADDWD
        | sse::PACKSSWB
        | sse::PACKSSDW
        | sse::PACKUSWB
        | sse::PALIGNR
        | sse::PBLENDW
        | sse::PSLLW
        | sse::PSLLD
        | sse::PSLLQ
        | sse::PSRLW
        | sse::PSRLD
        | sse::PSRLQ
        | sse::PSRAW
        | sse::PSRAD
        | sse::VPSLLVD
        | sse::VPSLLVQ
        | sse::VPSRLVD
        | sse::VPSRLVQ
        | sse::VPSRAVD
        | sse::PINSRB
        | sse::PINSRW
        | sse::PINSRD
        | sse::INSERTPS
        | sse::AESENC
        | sse::AESENCLAST
        | sse::AESDEC
        | sse::AESDECLAST => Some(V3),

        // Explicitly kept legacy (SHA-NI has no VEX form; implicit-xmm0 blends are not listed).
        _ => None,
    }
}

impl Emitter<'_> {
    // ------------------------------------------------------- primitives

    /// Binding a label here opens a new path, even if the block emits no
    /// bytes. Its successor must then accept fallthrough from that label.
    fn bind_block(&mut self, label: u32, label_off: &mut [u32]) -> u32 {
        let at = self.pos();
        label_off[label as usize] = at;
        self.bound[label as usize] = at;
        self.dead_end = NONE;
        at
    }

    /// The last instruction stops control flow and no block starts after it.
    #[inline]
    fn no_fallthrough(&self) -> bool {
        self.dead_end == self.pos()
    }

    /// A line-table row at the call being emitted.
    fn line_row(&mut self, info: u32) {
        if let Some(&loc) = self.call_locs.get(info as usize) {
            self.row(loc);
        }
    }

    /// A line-table row for the code that follows, unless `loc` (none: 0)
    /// is already in effect.
    #[inline]
    fn row(&mut self, loc: u64) {
        let at = self.code.len() as u32;
        forge_codegen::lines::line_row(self.lines, &mut self.cur_row, at, loc);
    }

    fn pos(&self) -> u32 {
        self.code.len() as u32
    }
    #[inline]
    fn b(&mut self, v: u8) {
        self.code.push(v);
    }

    /// 64-bit (`Q`) or 32-bit register copy.
    fn mov_rr(&mut self, sz: Sz, d: u8, s: u8) {
        enc::rr(self.code, 0, sz == Sz::Q, 0x89, s, d, 0);
    }
    fn mov_ri(&mut self, d: u8, v: u64) {
        if v <= u32::MAX as u64 {
            enc::op_plus_reg(self.code, false, 0xB8, d);
            enc::imm32(self.code, v as u32 as i32);
        } else if v as i64 == (v as i64 as i32) as i64 {
            enc::rr(self.code, 0, true, 0xC7, 0, d, 0);
            enc::imm32(self.code, v as i64 as i32);
        } else {
            enc::op_plus_reg(self.code, true, 0xB8, d);
            enc::imm64(self.code, v);
        }
    }
    fn movaps(&mut self, d: u8, s: u8) {
        if d != s {
            if self.frame.avx {
                enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x28, d, 0, s);
            } else {
                enc::rr(self.code, 0, false, 0x0F28, d, s, 0);
            }
        }
    }
    fn vmovaps256(&mut self, d: u8, s: u8) {
        if d != s {
            enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, true, 0x28, d, 0, s);
        }
    }
    fn vex_mov256_rr(&mut self, d: u8, s: u8) {
        enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, true, 0x10, d, 0, s);
    }
    fn vmovups256_ld(&mut self, d: u8, m: Mem) -> usize {
        enc::vex_rm(self.code, VexMap::Of, VexPp::None, false, true, 0x10, d, 0, m)
    }
    fn vmovups256_st(&mut self, s: u8, m: Mem) {
        enc::vex_rm(self.code, VexMap::Of, VexPp::None, false, true, 0x11, s, 0, m);
    }

    // ------------------------------------------------- AVX-512 (EVEX)
    //
    // Every `EVEX` instruction goes through `evex_enc`, which refuses one
    // the function's features do not enable. The lowering selects only
    // enabled forms and returns `Unsupported` otherwise; this is the
    // backstop, so a slip can never put an instruction the CPU may lack
    // into the output.

    fn evex_enc(&mut self, op: &EvexOp, a: EvexArgs) -> usize {
        assert!(
            op.enabled(a.ll, &self.frame.features),
            "`{}` at {:?} selected in a function whose target features do not enable it",
            op.name,
            a.ll
        );
        op.encode(self.code, a)
    }
    /// `op` on registers, operands by role as in `MInst::Evex`.
    #[allow(clippy::too_many_arguments)]
    fn evex_rr(&mut self, op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8, mask: Mask) {
        let f = &op.form;
        let (reg, vvvv, src) = match f.dst {
            evex::Dst::Reg => (rd, if f.vvvv.is_some() { rn } else { 0 }, rm),
            evex::Dst::Rm => (rm, 0, rd),
            evex::Dst::Vvvv => (0, rd, rm),
        };
        self.evex_enc(op, EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(src), mask, bcst: false, imm });
    }
    /// `op reg, [m]` (a load) or `op [m], reg` (a store): no `vvvv`.
    fn evex_mem(&mut self, op: &EvexOp, ll: VecLen, reg: u8, m: Mem) -> usize {
        self.evex_enc(op, EvexArgs { ll, reg, vvvv: 0, rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm: 0 })
    }
    /// Vector length of a whole vector value of the function: what its
    /// moves, spills and reloads copy.
    fn vec_len(&self) -> VecLen {
        if self.frame.zmm {
            VecLen::L512
        } else if self.frame.ymm {
            VecLen::L256
        } else {
            VecLen::L128
        }
    }
    /// `vmovdqa64 d, s` of a whole vector, one of them in xmm16-xmm31.
    fn vmov_upper(&mut self, d: PReg, s: PReg) {
        let (d, s) = (hw5(d), hw5(s));
        self.evex_rr(&evex::VMOVDQA64, self.vec_len(), d, s, s, 0, Mask::NONE);
    }
    /// `vpxord xd, xd, xd`: zeroes all of `p`, xmm16-xmm31 included.
    fn zero_upper(&mut self, p: PReg) {
        let d = hw5(p);
        self.evex_rr(&evex::VPXORD, VecLen::L128, d, d, d, 0, Mask::NONE);
    }
    /// `vpblendd d, a, b, imm` (dword `i` of `b` where bit `i` of `imm` is
    /// set, of `a` elsewhere) with a register in xmm16-xmm31, which `VEX`
    /// cannot name: `vpternlogq` selects the bits of `b` under a mask of
    /// those dwords, loaded from the literal pool into the scratch
    /// register, in `d` holding `a` (or `b`, with the inputs' roles
    /// exchanged).
    fn blend_upper(&mut self, d: PReg, a: PReg, b: PReg, imm: u8) {
        let ll = VecLen::L256;
        if a == b {
            if d != a {
                self.vmov_upper(d, a);
            }
            return;
        }
        let dword = |i: u32| if imm >> i & 1 != 0 { u128::from(u32::MAX) } else { 0 };
        let half = |h: u32| (0..4).fold(0u128, |m, i| m | dword(4 * h + i) << (32 * i));
        let idx = intern_literal256(self.pool, half(0), half(1), 32);
        const SELECT: u8 = crate::upper::BLEND_SELECT;
        let (other, imm) = if d == b { (a, crate::inst::tern_permute(SELECT, [1, 0, 2])) } else { (b, SELECT) };
        if d != a && d != b {
            self.vmov_upper(d, a);
        }
        self.xscratch_mask = None;
        let x = self.frame.xscratch;
        let at = self.vmovups256_ld(x, Mem::rip());
        self.pool_fix.push((at as u32, idx));
        self.evex_rr(&evex::VPTERNLOGQ, ll, hw5(d), hw5(other), x, imm, Mask::NONE);
    }
    /// A 128- or 256-bit constant (two or four words) into xmm16-xmm31:
    /// a zeroing idiom, all ones from `vpternlogd`, else a load from the
    /// literal pool.
    fn vconst_upper(&mut self, p: PReg, bits: &[u64]) {
        let d = hw5(p);
        let ll = if bits.len() == 4 { VecLen::L256 } else { VecLen::L128 };
        if bits.iter().all(|&w| w == 0) {
            self.zero_upper(p);
        } else if bits.iter().all(|&w| w == u64::MAX) {
            self.evex_rr(&evex::VPTERNLOGD, ll, d, d, d, 0xFF, Mask::NONE);
        } else {
            let w = |k: usize| bits[2 * k] as u128 | (bits[2 * k + 1] as u128) << 64;
            let idx = if bits.len() == 4 { intern_literal256(self.pool, w(0), w(1), 32) } else { intern_literal(self.pool, w(0), 16) };
            let at = self.evex_mem(&evex::VMOVDQU64, ll, d, Mem::rip());
            self.pool_fix.push((at as u32, idx));
        }
    }
    fn vmovaps512(&mut self, d: u8, s: u8) {
        if d != s {
            self.evex_rr(&evex::VMOVAPS, VecLen::L512, d, s, s, 0, Mask::NONE);
        }
    }
    /// Unaligned 64-byte spill and reload (`vmovups zmm`).
    fn vmovups512_ld(&mut self, d: u8, m: Mem) -> usize {
        self.evex_mem(&evex::VMOVUPS, VecLen::L512, d, m)
    }
    fn vmovups512_st(&mut self, s: u8, m: Mem) {
        self.evex_mem(&evex::VMOVUPS_ST, VecLen::L512, s, m);
    }
    /// Unaligned 64-byte load and store of a `v512` (`vmovdqu64 zmm`).
    fn vmovdqu512_ld(&mut self, d: u8, m: Mem) -> usize {
        self.evex_mem(&evex::VMOVDQU64, VecLen::L512, d, m)
    }
    fn vmovdqu512_st(&mut self, s: u8, m: Mem) {
        self.evex_mem(&evex::VMOVDQU64_ST, VecLen::L512, s, m);
    }
    /// A 512-bit constant: `vpxord` zeroes, `vpternlogd $0xff` sets every
    /// bit, a 16-byte pattern repeated four times is broadcast from a
    /// 16-byte literal (`vbroadcasti32x4`), anything else is loaded from a
    /// 64-byte one.
    fn vconst512(&mut self, rd: u8, bits: [u64; 8]) {
        let ll = VecLen::L512;
        if bits == [0; 8] {
            self.evex_rr(&evex::VPXORD, ll, rd, rd, rd, 0, Mask::NONE);
        } else if bits == [u64::MAX; 8] {
            self.evex_rr(&evex::VPTERNLOGD, ll, rd, rd, rd, 0xFF, Mask::NONE);
        } else if bits.chunks(2).all(|c| c == &bits[..2]) {
            let idx = intern_literal(self.pool, bits[0] as u128 | (bits[1] as u128) << 64, 16);
            let at = self.evex_mem(&evex::VBROADCASTI32X4, ll, rd, Mem::rip());
            self.pool_fix.push((at as u32, idx));
        } else {
            let w = |k: usize| bits[2 * k] as u128 | (bits[2 * k + 1] as u128) << 64;
            let idx = intern_literal512(self.pool, [w(0), w(1), w(2), w(3)], 64);
            let at = self.vmovdqu512_ld(rd, Mem::rip());
            self.pool_fix.push((at as u32, idx));
        }
    }
    /// Whether the function's features enable `kmov` at width `kw`.
    fn kmov_ok(&self, kw: KWidth) -> bool {
        let f = &self.frame.features;
        match kw {
            KWidth::W => f.avx512f,
            KWidth::B => f.avx512dq,
            KWidth::D | KWidth::Q => f.avx512bw,
        }
    }
    /// Load the 64 result-lane enables for a byte permute.
    fn load_permute_mask(&mut self, k: u8, bits: u64) {
        let idx = intern_literal(self.pool, u128::from(bits), 8);
        let at = enc::kmov_km(self.code, KWidth::Q, k, Mem::rip());
        self.pool_fix.push((at as u32, idx));
    }

    /// `kmov{kw} gpr, k1` after a compare or sign-bit move into `k1`.
    fn kmov_from_k1(&mut self, kw: KWidth, gpr: u8) {
        assert!(self.kmov_ok(kw), "kmov{kw:?} selected in a function whose target features do not enable it");
        enc::kmov_gk(self.code, kw, gpr, 1);
    }
    /// `kmov{kw} k1, gpr`: the lane mask of the masked instruction that
    /// follows. `k1` is written here and read by that one instruction only.
    fn kmov_to_k1(&mut self, kw: KWidth, gpr: u8) {
        assert!(self.kmov_ok(kw), "kmov{kw:?} selected in a function whose target features do not enable it");
        enc::kmov_kg(self.code, kw, 1, gpr);
    }
    /// SSE reg-reg: `op reg, rm` (re-encoded as VEX.128 when `frame.avx` and allowlisted).
    fn sse(&mut self, op: SseOp, reg: u8, rm: u8) {
        if self.frame.avx
            && let Some(kind) = vex128_kind(op)
            && let Some((map, pp, w, opc)) = op.to_vex()
        {
            let vvvv = match kind {
                Vex128Kind::V2 => 0,
                Vex128Kind::V3 | Vex128Kind::V2MemOnly => reg,
            };
            enc::vex_rr(self.code, map, pp, w, false, opc, reg, vvvv, rm);
            return;
        }
        enc::rr(self.code, op.pfx(), false, op.opc(), reg, rm, 0);
    }
    /// Non-destructive 3-operand VEX.128 reg-reg (`op reg, vvvv, rm`).
    fn sse3(&mut self, op: SseOp, reg: u8, vvvv: u8, rm: u8) {
        let (map, pp, w, opc) = op.to_vex().expect("allowlisted SSE op has VEX map");
        enc::vex_rr(self.code, map, pp, w, false, opc, reg, vvvv, rm);
    }
    fn sse_m(&mut self, op: SseOp, reg: u8, m: Mem) -> usize {
        if self.frame.avx
            && let Some(kind) = vex128_kind(op)
            && let Some((map, pp, w, opc)) = op.to_vex()
        {
            let vvvv = match kind {
                Vex128Kind::V2 | Vex128Kind::V2MemOnly => 0,
                Vex128Kind::V3 => reg,
            };
            return enc::vex_rm(self.code, map, pp, w, false, opc, reg, vvvv, m);
        }
        enc::rm(self.code, op.pfx(), false, op.opc(), reg, m, false)
    }
    /// Non-destructive 3-operand VEX.128 reg-mem (`op reg, vvvv, [m]`).
    fn sse_m3(&mut self, op: SseOp, reg: u8, vvvv: u8, m: Mem) -> usize {
        let (map, pp, w, opc) = op.to_vex().expect("allowlisted SSE op has VEX map");
        enc::vex_rm(self.code, map, pp, w, false, opc, reg, vvvv, m)
    }
    fn movdq_to_xmm(&mut self, w: bool, d: u8, s: u8) {
        if self.frame.avx {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, w, false, 0x6E, d, 0, s);
        } else {
            enc::rr(self.code, 0x66, w, 0x0F6E, d, s, 0);
        }
    }
    fn movdq_from_xmm(&mut self, w: bool, s: u8, d: u8) {
        if self.frame.avx {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, w, false, 0x7E, s, 0, d);
        } else {
            enc::rr(self.code, 0x66, w, 0x0F7E, s, d, 0);
        }
    }
    fn movq_load(&mut self, d: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::PF3, false, false, 0x7E, d, 0, m);
        } else {
            enc::rm(self.code, 0xF3, false, 0x0F7E, d, m, false);
        }
    }
    fn movq_store(&mut self, s: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0xD6, s, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0FD6, s, m, false);
        }
    }
    fn movd_load(&mut self, d: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0x6E, d, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0F6E, d, m, false);
        }
    }
    fn movd_store(&mut self, s: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0x7E, s, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0F7E, s, m, false);
        }
    }
    fn vshift_imm(&mut self, op: SseOp, ext: u8, d: u8, n: u8, amt: u8) {
        if self.frame.avx {
            let (map, pp, w, opc) = op.to_vex().expect("PSHIFT op has VEX map");
            enc::vex_rr(self.code, map, pp, w, false, opc, ext, d, n);
            self.b(amt);
        } else {
            self.two_addr_x(d, n, false, |me, dst| {
                enc::rr(me.code, op.pfx(), false, op.opc(), ext, dst, 0);
                me.b(amt);
            });
        }
    }
    /// Integer ALU `dst = dst op src`.
    fn alu_rr(&mut self, op: AluOp, sz: Sz, dst: u8, src: u8) {
        if op == AluOp::Imul {
            enc::rr(self.code, 0, sz == Sz::Q, 0x0FAF, dst, src, 0);
        } else {
            self.grp1_rr(op as u8, sz, dst, src);
        }
    }
    /// `op r/m, r` of the classic ALU group (`n` = 0 add ... 7 cmp).
    fn grp1_rr(&mut self, n: u8, sz: Sz, rm: u8, reg: u8) {
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, n << 3, 3),
            Sz::W => (0x66, n << 3 | 1, 0),
            _ => (0, n << 3 | 1, 0),
        };
        enc::rr(self.code, pfx, sz == Sz::Q, opc as u32, reg, rm, byte);
    }
    fn grp1_ri(&mut self, n: u8, sz: Sz, rm: u8, imm: i32) {
        let short = sz != Sz::B && (-128..=127).contains(&imm);
        if rm == hw(RAX) && !short {
            self.accumulator_opcode(sz, n << 3 | 4);
        } else {
            let opcode = if short { 0x83 } else if sz == Sz::B { 0x80 } else { 0x81 };
            enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, n, rm, if sz == Sz::B { 2 } else { 0 });
        }
        self.sized_imm(if short { Sz::B } else { sz }, imm);
    }
    /// AL/AX/EAX/RAX immediate forms omit the ModRM byte.
    fn accumulator_opcode(&mut self, sz: Sz, byte_opcode: u8) {
        match sz {
            Sz::W => self.b(0x66),
            Sz::Q => self.b(0x48),
            _ => {}
        }
        self.b(byte_opcode + u8::from(sz != Sz::B));
    }
    fn sized_imm(&mut self, sz: Sz, imm: i32) {
        match sz {
            Sz::B => enc::imm8(self.code, imm),
            Sz::W => enc::imm16(self.code, imm),
            Sz::L | Sz::Q => enc::imm32(self.code, imm),
        }
    }
    /// `op r, [m]` of the classic ALU group.
    fn grp1_rm(&mut self, n: u8, sz: Sz, reg: u8, m: Mem) {
        let (pfx, opc) = match sz {
            Sz::B => (0, n << 3 | 2),
            Sz::W => (0x66, n << 3 | 3),
            _ => (0, n << 3 | 3),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc as u32, reg, m, sz == Sz::B);
    }
    /// `op [m], r` of the classic ALU group.
    fn grp1_mr(&mut self, n: u8, sz: Sz, m: Mem, reg: u8) {
        let (pfx, opc) = match sz {
            Sz::B => (0, n << 3),
            Sz::W => (0x66, n << 3 | 1),
            _ => (0, n << 3 | 1),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc as u32, reg, m, sz == Sz::B);
    }
    fn grp1_mi(&mut self, n: u8, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::rm(self.code, 0, false, 0x80, n, m, false);
                enc::imm8(self.code, imm);
            }
            _ => {
                let pfx = if sz == Sz::W { 0x66 } else { 0 };
                if (-128..=127).contains(&imm) {
                    enc::rm(self.code, pfx, sz == Sz::Q, 0x83, n, m, false);
                    enc::imm8(self.code, imm);
                } else {
                    enc::rm(self.code, pfx, sz == Sz::Q, 0x81, n, m, false);
                    if sz == Sz::W { enc::imm16(self.code, imm) } else { enc::imm32(self.code, imm) }
                }
            }
        }
    }
    fn alu_ri(&mut self, op: AluOp, sz: Sz, dst: u8, imm: i32) {
        if op == AluOp::Imul {
            self.imul_rri(sz, dst, dst, imm);
        } else {
            self.grp1_ri(op as u8, sz, dst, imm);
        }
    }
    fn imul_rri(&mut self, sz: Sz, dst: u8, src: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            enc::rr(self.code, 0, sz == Sz::Q, 0x6B, dst, src, 0);
            enc::imm8(self.code, imm);
        } else {
            enc::rr(self.code, 0, sz == Sz::Q, 0x69, dst, src, 0);
            enc::imm32(self.code, imm);
        }
    }
    fn lea(&mut self, sz: Sz, d: u8, m: Mem) {
        // `lea d, [b]` (4 bytes with rsp, r12 or r13 as base) is `mov d, b`.
        if m.base != enc::NONE && m.base & 7 >= 4 && m.index == enc::NONE && m.disp == 0 && m.base != d {
            self.mov_rr(if sz == Sz::Q { Sz::Q } else { Sz::L }, d, m.base);
            return;
        }
        enc::rm(self.code, 0, sz == Sz::Q, 0x8D, d, m, false);
    }
    /// 64-bit load / store of a GPR.
    fn load64(&mut self, d: u8, m: Mem) {
        enc::rm(self.code, 0, true, 0x8B, d, m, false);
    }
    fn store64(&mut self, s: u8, m: Mem) {
        enc::rm(self.code, 0, true, 0x89, s, m, false);
    }
    /// Returns the displacement offset for a RIP-relative operand.
    fn load_reg(&mut self, op: LoadOp, d: u8, m: Mem) -> usize {
        match op {
            LoadOp::U8 => enc::rm(self.code, 0, false, 0x0FB6, d, m, false),
            LoadOp::U16 => enc::rm(self.code, 0, false, 0x0FB7, d, m, false),
            LoadOp::U32 => enc::rm(self.code, 0, false, 0x8B, d, m, false),
            LoadOp::S8L => enc::rm(self.code, 0, false, 0x0FBE, d, m, false),
            LoadOp::S8Q => enc::rm(self.code, 0, true, 0x0FBE, d, m, false),
            LoadOp::S16L => enc::rm(self.code, 0, false, 0x0FBF, d, m, false),
            LoadOp::S16Q => enc::rm(self.code, 0, true, 0x0FBF, d, m, false),
            LoadOp::S32Q => enc::rm(self.code, 0, true, 0x63, d, m, false),
            LoadOp::Q64 => enc::rm(self.code, 0, true, 0x8B, d, m, false),
            LoadOp::F16 => {
                let at = enc::rm(self.code, 0, false, 0x0FB7, R11H, m, false);
                self.movdq_to_xmm(false, d, R11H);
                at
            }
            LoadOp::F32 => self.sse_m(sse::MOVSS, d, m),
            LoadOp::F64 => self.sse_m(sse::MOVSD, d, m),
            LoadOp::V128 => self.sse_m(sse::MOVUPS, d, m),
            LoadOp::V256 => self.vmovups256_ld(d, m),
            LoadOp::V512 => self.vmovdqu512_ld(d, m),
            LoadOp::Z32x2 => self.sse_m(sse::PMOVZXDQ, d, m),
        }
    }

    /// Store of the low `sz` bytes of a GPR.
    fn store(&mut self, sz: Sz, s: u8, m: Mem) {
        match sz {
            Sz::B => enc::rm(self.code, 0, false, 0x88, s, m, true),
            Sz::W => enc::rm(self.code, 0x66, false, 0x89, s, m, false),
            Sz::L => enc::rm(self.code, 0, false, 0x89, s, m, false),
            Sz::Q => enc::rm(self.code, 0, true, 0x89, s, m, false),
        };
    }
    /// Zero-extending load of `sz` bytes.
    fn loadz(&mut self, sz: Sz, d: u8, m: Mem) {
        match sz {
            Sz::B => enc::rm(self.code, 0, false, 0x0FB6, d, m, false),
            Sz::W => enc::rm(self.code, 0, false, 0x0FB7, d, m, false),
            Sz::L => enc::rm(self.code, 0, false, 0x8B, d, m, false),
            Sz::Q => enc::rm(self.code, 0, true, 0x8B, d, m, false),
        };
    }
    fn store_imm(&mut self, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::rm(self.code, 0, false, 0xC6, 0, m, false);
                enc::imm8(self.code, imm);
            }
            Sz::W => {
                enc::rm(self.code, 0x66, false, 0xC7, 0, m, false);
                enc::imm16(self.code, imm);
            }
            _ => {
                enc::rm(self.code, 0, sz == Sz::Q, 0xC7, 0, m, false);
                enc::imm32(self.code, imm);
            }
        }
    }
    fn push(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x50, r);
    }
    fn pop(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x58, r);
    }
    /// `setcc r8` (simple conditions only).
    fn setcc(&mut self, cc: Cc, r: u8) {
        enc::rr(self.code, 0, false, 0x0F90 + cc.enc() as u32, 0, r, 2);
    }
    fn cmov(&mut self, sz: Sz, cc: Cc, d: u8, s: u8) {
        enc::rr(self.code, 0, sz == Sz::Q, 0x0F40 + cc.enc() as u32, d, s, 0);
    }
    /// Short conditional jump to a local label bound later with [`Self::bind8`].
    fn jcc8(&mut self, cc: Cc) -> usize {
        self.b(0x70 + cc.enc());
        self.b(0);
        self.code.len()
    }
    fn jmp8(&mut self) -> usize {
        self.b(0xEB);
        self.b(0);
        self.code.len()
    }
    fn bind8(&mut self, j: usize) {
        let d = self.code.len() - j;
        debug_assert!(d < 128);
        self.code[j - 1] = d as u8;
    }
    fn jcc32(&mut self, cc: Cc) -> usize {
        self.b(0x0F);
        self.b(0x80 + cc.enc());
        enc::imm32(self.code, 0);
        self.code.len()
    }
    fn jmp32(&mut self) -> usize {
        self.b(0xE9);
        enc::imm32(self.code, 0);
        self.code.len()
    }
    fn bind32(&mut self, j: usize) {
        let d = (self.code.len() - j) as i32;
        self.code[j - 4..j].copy_from_slice(&d.to_le_bytes());
    }
    /// Short backward jump to `target`.
    fn jcc8_back(&mut self, cc: Cc, target: usize) {
        let d = target as i64 - (self.code.len() as i64 + 2);
        debug_assert!(d >= -128);
        self.b(0x70 + cc.enc());
        self.b(d as u8);
    }
    /// Jumps to local labels when the (possibly compound) condition holds;
    /// returns the jumps to bind.
    fn jump_if8(&mut self, cc: Cc) -> [usize; 2] {
        match cc {
            Cc::FNe => {
                let a = self.jcc8(Cc::Ne);
                let b = self.jcc8(Cc::P);
                [a, b]
            }
            Cc::FEq => {
                let over = self.jcc8(Cc::Ne);
                let a = self.jcc8(Cc::Np);
                self.bind8(over);
                [a, a]
            }
            c => {
                let a = self.jcc8(c);
                [a, a]
            }
        }
    }
    fn bind8s(&mut self, js: [usize; 2]) {
        self.bind8(js[0]);
        if js[1] != js[0] {
            self.bind8(js[1]);
        }
    }

    fn reloc(&mut self, at: usize, kind: RelocKind, target: RelocTarget, addend: i64) {
        self.relocs.push(Reloc { offset: at as u32, kind, target, addend });
    }

    fn sse_pool(&mut self, op: SseOp, reg: u8, bits: u128, size: u32) {
        let idx = intern_literal(self.pool, bits, size);
        let at = self.sse_m(op, reg, Mem::rip());
        self.pool_fix.push((at as u32, idx));
    }

    fn sse_pool3(&mut self, op: SseOp, reg: u8, vvvv: u8, bits: u128, size: u32) {
        let idx = intern_literal(self.pool, bits, size);
        let at = self.sse_m3(op, reg, vvvv, Mem::rip());
        self.pool_fix.push((at as u32, idx));
    }

    fn finish_call(&mut self, start: u32, nounwind: bool) {
        if !nounwind {
            self.unwind_barriers.push(start);
        }
        self.call_offs.push(start);
        self.last_call = (start, self.pos() - start);
    }

    // ------------------------------------------------------------ frame

    /// Memory operand for the frame location `off` bytes above the final rsp.
    fn sp_mem(&self, off: i64) -> Mem {
        let f = self.frame;
        if f.fp && f.realign == 0 && !f.funclet {
            let d = off - (f.locals as i64 + 8 * f.saved.len() as i64) + i64::from(f.fp_bias);
            if (-128..=127).contains(&d) || (off > 127 && i32::try_from(d).is_ok()) {
                return Mem::base(RBPH, d as i32);
            }
        }
        Mem::base(RSPH, off as i32 + self.rsp_bias)
    }
    /// A stack slot: the parent's, from rbp, for an IR slot of a funclet.
    fn slot_mem(&self, slot: u32, off: i32) -> Mem {
        match self.frame.parent_slots.get(slot as usize) {
            Some(&p) => Mem::base(RBPH, (p as i64 + off as i64) as i32),
            None => self.sp_mem(self.slot_off[slot as usize] as i64 + off as i64),
        }
    }
    fn spill(&self, s: u32) -> Mem {
        self.sp_mem(self.frame.spill_off[s as usize] as i64)
    }
    fn amode(&self, m: AMode) -> Mem {
        match m {
            AMode::Base { base, disp } => Mem::base(hw(base.to_preg()), disp),
            AMode::Index { base, index, shift, disp } => {
                Mem { base: hw(base.to_preg()), index: hw(index.to_preg()), shift, disp }
            }
            AMode::Slot { slot, off } => self.slot_mem(slot, off),
            AMode::SlotIndex { slot, off, index, shift } => {
                let base = self.slot_mem(slot, off);
                Mem { index: hw(index.to_preg()), shift, ..base }
            }
            AMode::OutArg { off } => Mem::base(RSPH, off + self.rsp_bias),
            AMode::InArg { off } => {
                let f = self.frame;
                if f.fp {
                    Mem::base(RBPH, 16 + f.fp_bias + off)
                } else {
                    // Above the locals, the pushes and the return address
                    // (no locals nor pushes without a frame).
                    let below = f.locals as i32 + 8 * f.saved.len() as i32;
                    Mem::base(RSPH, below + 8 + off + self.rsp_bias)
                }
            }
        }
    }

    fn prologue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.win64 {
            self.win64_prologue();
            return;
        }
        if !fr.fp {
            self.leaf_prologue();
            return;
        }
        // The DWARF CFI describes the frame on ELF, and on Mach-O the
        // frames compact unwind cannot represent.
        let record_cfi = !self.darwin || needs_dwarf_cfi(fr);
        self.push(RBPH);
        if record_cfi {
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaOffset(16)));
            self.cfi_rows.push((at, CfiRow::Saved(6, 16))); // rbp = DWARF 6
        }
        self.lea(Sz::Q, RBPH, Mem::base(RSPH, -fr.fp_bias));
        if record_cfi {
            self.cfi_rows.push((self.pos(), CfiRow::CfaRbp(16 + fr.fp_bias as u32)));
        }
        for (j, &p) in fr.saved.iter().enumerate() {
            self.push(hw(p));
            if record_cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Saved(dwarf_gpr(p), 16 + 8 * (j as u64 + 1))));
            }
        }
        let mut n = fr.locals;
        // Stack-clash protection: rsp never moves more than a page below
        // the last address touched, so a large frame cannot jump over the
        // guard page into another mapping. The `push`es above and every
        // `call` touch the stack; the probes keep at most
        // `STACK_PROBE_MAX_UNPROBED` bytes untouched when the prologue ends.
        let page = u64::from(STACK_PROBE_PAGE);
        if n >= page {
            let pages = n / page;
            if pages <= 4 {
                for _ in 0..pages {
                    self.grp1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                    self.probe_rsp();
                }
            } else {
                self.mov_ri(R11H, pages);
                let top = self.code.len();
                self.grp1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                self.probe_rsp();
                let cnt_sz = if pages > u64::from(u32::MAX) { Sz::Q } else { Sz::L };
                self.grp1_ri(5, cnt_sz, R11H, 1);
                self.jcc8_back(Cc::Ne, top);
            }
            n -= pages * page;
        }
        if n > 0 {
            self.grp1_ri(5, Sz::Q, RSPH, n as i32);
        }
        // Realigning drops rsp by up to `realign - 16` more bytes.
        let slack = u64::from(fr.realign.saturating_sub(16));
        if n > 0 && n + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
            self.probe_rsp();
            n = 0;
        }
        if fr.realign > 0 {
            if fr.realign > STACK_PROBE_PAGE {
                // mov r11, rsp ; and rsp, -align ; then touch every page
                // from the old rsp down to the new one:
                // top: sub r11, 4096 ; cmp r11, rsp ; cmovbe r11, rsp
                //      test [r11], r11 ; cmp r11, rsp ; jne top
                self.mov_rr(Sz::Q, R11H, RSPH);
                self.grp1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                let top = self.code.len();
                self.grp1_ri(5, Sz::Q, R11H, STACK_PROBE_PAGE as i32);
                self.grp1_rr(7, Sz::Q, R11H, RSPH);
                self.cmov(Sz::Q, Cc::Be, R11H, RSPH);
                enc::rm(self.code, 0, true, 0x85, R11H, Mem::base(R11H, 0), false);
                self.grp1_rr(7, Sz::Q, R11H, RSPH);
                self.jcc8_back(Cc::Ne, top);
            } else {
                self.grp1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                if n + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            }
        }
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS_ST, reg, self.sp_mem(i64::from(off)));
            // Apple's x86-64 libunwind rejects DWARF CFI register numbers > 16
            // (kMaxRegisterNumber == UNW_X86_64_RIP), so emit XMM CFI on ELF only.
            if record_cfi && !self.darwin {
                let dw = 17 + reg; // xmm0..15 = DWARF 17..32
                let row = if fr.realign == 0 {
                    CfiRow::Saved(dw, 16 + fr.locals + 8 * fr.saved.len() as u64 - u64::from(off))
                } else {
                    CfiRow::SavedAboveRsp(dw, off)
                };
                self.cfi_rows.push((self.pos(), row));
            }
        }
        if record_cfi {
            *self.prologue_end = self.pos();
        }
    }

    /// The prologue of a frame without a record (see [`Frame::fp`]): the
    /// pushes, then the locals, probed page by page as [`Self::prologue`]
    /// probes a framed allocation.
    fn leaf_prologue(&mut self) {
        let fr = self.frame;
        let mut cfa = 8u32;
        for &p in &fr.saved {
            self.push(hw(p));
            cfa += 8;
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaOffset(cfa)));
            self.cfi_rows.push((at, CfiRow::Saved(dwarf_gpr(p), u64::from(cfa))));
        }
        if fr.locals > 0 {
            let page = u64::from(STACK_PROBE_PAGE);
            let cfa_off = cfa + fr.locals as u32;
            if fr.locals == 8 {
                // One slot (often only the call alignment) is a `push`:
                // `sub rsp` after pushes costs a stack-engine sync and puts
                // an ALU result on the path of every later rsp access (the
                // call's return address, the pops), which deep recursion
                // pays on each level. The pushed value is never read.
                self.push(hw(RAX));
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
            } else if fr.locals < page {
                self.grp1_ri(5, Sz::Q, RSPH, fr.locals as i32);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
                // Stack-clash protection: at most `STACK_PROBE_MAX_UNPROBED`
                // bytes below the last push stay untouched.
                if fr.locals > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            } else {
                // Probe the pages below rsp strictly top-down without moving
                // rsp, then make the single rsp transition (and its CFI row)
                // atomically. Moving rsp page by page in a loop would leave
                // the rsp-based CFA wrong inside the loop, and starting at
                // rsp - locals would jump over a guard page. Addressing via a
                // negative offset in r11 touches only the emitter scratch
                // register (leaving r10 and all allocatable registers intact):
                //   mov r11, -4096
                // top:
                //   test [rsp + r11], r11
                //   sub r11, 4096
                //   cmp r11, -locals
                //   jge top
                //   sub rsp, locals
                debug_assert!(fr.locals < 65536);
                let step = STACK_PROBE_PAGE as i32;
                let neg_locals = -(fr.locals as i32);
                self.mov_ri(R11H, (-i64::from(step)) as u64);
                let top = self.code.len();
                let mem = Mem { base: RSPH, index: R11H, shift: 0, disp: 0 };
                enc::rm(self.code, 0, true, 0x85, R11H, mem, false);
                self.grp1_ri(5, Sz::Q, R11H, step);
                self.grp1_ri(7, Sz::Q, R11H, neg_locals);
                self.jcc8_back(Cc::Ge, top);
                self.grp1_ri(5, Sz::Q, RSPH, fr.locals as i32);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
                let rem = fr.locals % page;
                if rem > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            }
        }
        *self.prologue_end = self.pos();
    }

    /// `test [rsp], esp`: touches the page at rsp (a guard page faults).
    fn probe_rsp(&mut self) {
        enc::rm(self.code, 0, false, 0x85, RSPH, Mem::base(RSPH, 0), false);
    }

    /// Encode unwind operations at the end of the instructions they describe.
    /// With a fixed rsp, unwind needs only the pushes and the stack allocation.
    fn win64_prologue(&mut self) {
        let fr = self.frame;
        let mut pushes = Vec::new();
        if fr.funclet {
            // mov [rsp+16], rdx: the parent's establisher frame, where
            // `__CxxFrameHandler3` looks for it from a catch funclet's
            // frame (`HandlerType::dispFrame`).
            enc::rm(self.code, 0, true, 0x89, hw(RDX), Mem::base(RSPH, 16), false);
        }
        self.push(RBPH);
        pushes.push([self.pos() as u8, RBPH << 4]); // UWOP_PUSH_NONVOL
        if !fr.funclet {
            self.mov_rr(Sz::Q, RBPH, RSPH);
        }
        for &reg in &fr.saved {
            self.push(hw(reg));
            pushes.push([self.pos() as u8, hw(reg) << 4]);
        }
        let size = fr.locals as u32;
        if size >= 4096 {
            self.mov_ri(hw(RAX), u64::from(size));
            self.unwind_barriers.push(self.pos());
            self.b(0xe8);
            let at = self.code.len();
            enc::imm32(self.code, 0);
            let probe = if fr.msvc { forge_codegen::LibCall::WinChkstkMsvc } else { forge_codegen::LibCall::WinChkstk };
            self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(probe), 0);
        }
        if size != 0 {
            self.grp1_ri(5, Sz::Q, RSPH, size as i32);
        }
        let allocation_end = self.pos() as u8;
        let mut saves = Vec::new();
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS_ST, reg, self.sp_mem(i64::from(off)));
            saves.push((self.pos() as u8, reg, off));
        }
        let end = self.pos() as u8;
        let rec = &mut self.seh_record;
        rec.clear();
        rec.extend_from_slice(&[1, end, 0, 0]); // version, prologue length, count, frame register
        for (pc, reg, offset) in saves.into_iter().rev() {
            if let Ok(scaled) = u16::try_from(offset / 16) {
                rec.extend_from_slice(&[pc, reg << 4 | 8]); // UWOP_SAVE_XMM128
                rec.extend_from_slice(&scaled.to_le_bytes());
            } else {
                rec.extend_from_slice(&[pc, reg << 4 | 9]); // UWOP_SAVE_XMM128_FAR
                rec.extend_from_slice(&offset.to_le_bytes());
            }
        }
        match size {
            0 => {}
            8..=128 => rec.extend_from_slice(&[allocation_end, (((size / 8 - 1) as u8) << 4) | 2]), // ALLOC_SMALL
            129..=524280 => {
                rec.extend_from_slice(&[allocation_end, 1]); // ALLOC_LARGE, scaled u16
                rec.extend_from_slice(&((size / 8) as u16).to_le_bytes());
            }
            _ => {
                rec.extend_from_slice(&[allocation_end, 0x11]); // ALLOC_LARGE, unscaled u32
                rec.extend_from_slice(&size.to_le_bytes());
            }
        }
        for op in pushes.into_iter().rev() {
            rec.extend_from_slice(&op);
        }
        rec[2] = ((rec.len() - 4) / 2) as u8;
        rec.resize(rec.len().next_multiple_of(4), 0);
        if fr.funclet {
            // The parent's frame, for its slots.
            self.mov_rr(Sz::Q, RBPH, hw(RDX));
        }
        if let Some(off) = fr.unwind_help {
            // mov qword [UnwindHelp], -2
            let m = self.sp_mem(i64::from(off));
            enc::rm(self.code, 0, true, 0xC7, 0, m, false);
            enc::imm32(self.code, -2);
        }
    }

    /// Undoes the prologue. On ELF the CFI describes each step (and
    /// `end_epilogue` the code after the `ret` or the jump): each register
    /// holds the caller's value again once restored, and the CFA moves
    /// from rbp to rsp at `pop rbp`.
    fn epilogue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        let cfi = self.epilogue_cfi();
        if cfi {
            self.cfi_rows.push((self.pos(), CfiRow::Remember));
        }
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS, reg, self.sp_mem(i64::from(off)));
            if cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Restored(17 + reg)));
            }
        }
        if !fr.fp {
            let mut cfa = 8 + 8 * fr.saved.len() as u32;
            if fr.locals > 0 {
                self.grp1_ri(0, Sz::Q, RSPH, fr.locals as i32);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa)));
            }
            for &p in fr.saved.iter().rev() {
                self.pop(hw(p));
                cfa -= 8;
                let at = self.pos();
                self.cfi_rows.push((at, CfiRow::CfaOffset(cfa)));
                self.cfi_rows.push((at, CfiRow::Restored(dwarf_gpr(p))));
            }
            return;
        }
        if fr.win64 {
            // The x64 unwinder recognizes add rsp, imm; pop...; ret.
            if fr.locals > 0 { self.grp1_ri(0, Sz::Q, RSPH, fr.locals as i32); }
        } else if fr.locals > 0 || fr.realign > 0 {
            self.lea(Sz::Q, RSPH, Mem::base(RBPH, fr.fp_bias - 8 * fr.saved.len() as i32));
        }
        for &p in fr.saved.iter().rev() {
            self.pop(hw(p));
            if cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Restored(dwarf_gpr(p))));
            }
        }
        self.pop(RBPH);
        if cfi {
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaRsp(8)));
            self.cfi_rows.push((at, CfiRow::Restored(6)));
        }
    }

    /// The CFI describes the epilogues: a frame on ELF (Win64 has SEH,
    /// Mach-O compact unwind).
    fn epilogue_cfi(&self) -> bool {
        self.frame.needs_frame && !self.frame.win64 && !self.darwin
    }

    /// After the `ret` or the jump that ends an epilogue: the code after it
    /// runs in the frame again.
    fn end_epilogue(&mut self) {
        if self.epilogue_cfi() {
            self.cfi_rows.push((self.pos(), CfiRow::RestoreState));
        }
    }

    // ------------------------------------------------------------ edits

    /// Consecutive zero spills in one parallel move can share an XMM
    /// zero, and adjacent spill slots can take both words in one store.
    fn zero_spills(&mut self, edits: &[forge_codegen::Edit]) -> Option<usize> {
        if self.xscratch_busy || edits.get(1)?.gap != edits[0].gap {
            return None;
        }
        let offset = |e: &forge_codegen::Edit| {
            let (Loc::Remat(v), Loc::Stack(s)) = (e.from, e.to) else { return None };
            if e.gap != edits[0].gap || e.class != RegClass::Int {
                return None;
            }
            let def = self.remat_def[v as usize];
            matches!(self.insts.get(def as usize), Some(MInst::MovImm { value: 0, .. })).then(|| self.frame.spill_off[s as usize])
        };
        // Keep singletons as immediate stores. The XORPS leaves live
        // flags intact but overwrites any sign mask cached in the scratch.
        offset(&edits[0])?;
        offset(&edits[1])?;
        let x = self.frame.xscratch;
        self.xscratch_mask = None;
        self.vconst(x, [0, 0]);
        let mut slots = edits.iter().map_while(offset).fuse().peekable();
        let mut n = 0;
        while let Some(a) = slots.next() {
            if let Some(b) = slots.next_if(|&b| a.abs_diff(b) == 8) {
                self.sse_m(sse::MOVUPS_ST, x, self.sp_mem(a.min(b) as i64));
                n += 2;
            } else {
                self.sse_m(sse::MOVSD_ST, x, self.sp_mem(a as i64));
                n += 1;
            }
        }
        Some(n)
    }

    fn emit_edit(&mut self, from: Loc, to: Loc, class: RegClass) -> R<()> {
        if class != RegClass::Int || (matches!(from, Loc::Stack(_)) && matches!(to, Loc::Stack(_))) {
            self.xscratch_mask = None;
        }
        // The scratch location of a parallel move: r11, or the selected SSE
        // scratch register for floats and vectors (a cycle of loop-carried
        // floats or vectors then costs a register move on the back edge,
        // not a trip through a general register or a spill slot and back).
        let fscratch = class != RegClass::Int;
        let scratch = if fscratch { xmm(self.frame.xscratch) } else { R11 };
        let reg_of = |l: Loc| match l {
            Loc::Reg(p) => Some(p),
            Loc::Scratch => Some(scratch),
            _ => None,
        };
        if from == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = false;
            } else {
                self.scratch_busy = false;
            }
        }
        if let Loc::Remat(v) = from {
            return self.remat(v, to, scratch);
        }
        if let Loc::RematBase(v, base) = from {
            return self.remat_base(v, base, to, scratch);
        }
        match (reg_of(from), reg_of(to)) {
            (Some(a), Some(b)) if is_upper(a) || is_upper(b) => {
                debug_assert!(is_xmm(a) && is_xmm(b), "a vector in xmm16-xmm31 moves between vector registers");
                if a != b {
                    self.vmov_upper(b, a);
                }
            }
            (Some(a), None) if is_upper(a) => {
                let Loc::Stack(s) = to else { return err("bad edit") };
                let m = self.spill(s);
                self.evex_mem(&evex::VMOVDQU64_ST, self.vec_len(), hw5(a), m);
            }
            (None, Some(b)) if is_upper(b) => {
                let Loc::Stack(s) = from else { return err("bad edit") };
                let m = self.spill(s);
                self.evex_mem(&evex::VMOVDQU64, self.vec_len(), hw5(b), m);
            }
            (Some(a), Some(b)) => {
                match (is_xmm(a), is_xmm(b)) {
                    (false, false) => if a != b { self.mov_rr(Sz::Q, hw(b), hw(a)); },
                    (true, true) if class == RegClass::Vector && self.frame.zmm => self.vmovaps512(hw(b), hw(a)),
                    (true, true) if class == RegClass::Vector && self.frame.ymm => self.vmovaps256(hw(b), hw(a)),
                    (true, true) => self.movaps(hw(b), hw(a)),
                    // movq gpr <- xmm / xmm <- gpr (cycle through r11).
                    (true, false) => self.movdq_from_xmm(true, hw(a), hw(b)),
                    (false, true) => self.movdq_to_xmm(true, hw(b), hw(a)),
                }
            }
            (Some(a), None) => {
                let Loc::Stack(s) = to else { return err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(a) {
                    self.store64(hw(a), m);
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        // Unaligned 64-byte spill, like the 32-byte one.
                        self.vmovups512_st(hw(a), m);
                    } else if self.frame.ymm {
                        // Unaligned 32-byte spill (Win64 frames keep 16-byte stack alignment).
                        self.vmovups256_st(hw(a), m);
                    } else {
                        self.sse_m(sse::MOVUPS_ST, hw(a), m);
                    }
                } else {
                    self.sse_m(sse::MOVSD_ST, hw(a), m);
                }
            }
            (None, Some(b)) => {
                let Loc::Stack(s) = from else { return err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(b) {
                    self.load64(hw(b), m);
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        self.vmovups512_ld(hw(b), m);
                    } else if self.frame.ymm {
                        self.vmovups256_ld(hw(b), m);
                    } else {
                        self.sse_m(sse::MOVUPS, hw(b), m);
                    }
                } else {
                    self.sse_m(sse::MOVSD, hw(b), m);
                }
            }
            (None, None) => {
                let (Loc::Stack(s), Loc::Stack(d)) = (from, to) else { return err("bad edit") };
                let (ms, md) = (self.spill(s), self.spill(d));
                if self.xscratch_busy {
                    // The SSE scratch register is taken, so r11 is free (one scratch value at a time).
                    let units = match class {
                        RegClass::Vector if self.frame.zmm => 8,
                        RegClass::Vector if self.frame.ymm => 4,
                        RegClass::Vector => 2,
                        _ => 1,
                    };
                    for half in 0..units {
                        let (mut a, mut b) = (ms, md);
                        a.disp += 8 * half;
                        b.disp += 8 * half;
                        self.load64(R11H, a);
                        self.store64(R11H, b);
                    }
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        self.vmovups512_ld(self.frame.xscratch, ms);
                        self.vmovups512_st(self.frame.xscratch, md);
                    } else if self.frame.ymm {
                        self.vmovups256_ld(self.frame.xscratch, ms);
                        self.vmovups256_st(self.frame.xscratch, md);
                    } else {
                        self.sse_m(sse::MOVUPS, self.frame.xscratch, ms);
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, md);
                    }
                } else {
                    self.movq_load(self.frame.xscratch, ms);
                    self.movq_store(self.frame.xscratch, md);
                }
            }
        }
        if to == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
        }
        Ok(())
    }

    /// Stores a 64-bit immediate without flag changes.
    ///
    /// When `v` does not fit in a sign-extended 32-bit immediate and the
    /// integer scratch register (`r11`) is free, materializes `v` into `r11`
    /// and emits one 64-bit store instead of two 32-bit stores, avoiding a
    /// store-forwarding stall on a subsequent 64-bit reload.
    fn store_imm64(&mut self, m: Mem, v: u64) {
        if v as i64 == (v as i64 as i32) as i64 {
            self.store_imm(Sz::Q, m, v as i64 as i32);
        } else if !self.scratch_busy {
            self.mov_ri(R11H, v);
            self.store64(R11H, m);
        } else {
            self.store_imm(Sz::L, m, v as u32 as i32);
            let mut hi = m;
            hi.disp += 4;
            self.store_imm(Sz::L, hi, (v >> 32) as u32 as i32);
        }
    }

    /// Recomputes the rematerializable vreg `v` into `to` (flags untouched
    /// unless [`Self::gap_flags_live`] is false).
    fn remat(&mut self, v: u32, to: Loc, scratch: PReg) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("rematerialization of a non-constant");
        }
        let to = if to == Loc::Scratch {
            if is_xmm(scratch) {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
            Loc::Reg(scratch)
        } else {
            to
        };
        match (self.insts[di as usize], to) {
            (MInst::MovImm { sz, value, .. }, Loc::Reg(p)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                if value == 0 && !self.gap_flags_live {
                    self.grp1_rr(6, Sz::L, hw(p), hw(p));
                } else {
                    self.mov_ri(hw(p), value);
                }
            }
            (MInst::MovImm { sz, value, .. }, Loc::Stack(s)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                let m = self.spill(s);
                self.store_imm64(m, value);
            }
            (MInst::FConst { sz, bits, .. }, Loc::Reg(p)) => {
                if is_xmm(p) {
                    self.fconst(sz, hw(p), bits);
                } else {
                    self.mov_ri(hw(p), if sz == FSz::H { bits & 0xffff } else { bits });
                }
            }
            (MInst::FConst { sz, bits, .. }, Loc::Stack(s)) => {
                let m = self.spill(s);
                self.store_imm64(m, if sz == FSz::H { bits & 0xffff } else { bits });
            }
            (MInst::VConst { bits, .. }, Loc::Reg(p)) if is_upper(p) => self.vconst_upper(p, &bits),
            (MInst::VConst256 { bits, .. }, Loc::Reg(p)) if is_upper(p) => self.vconst_upper(p, &bits),
            (MInst::VConst { bits, .. }, Loc::Reg(p)) => self.vconst(hw(p), bits),
            (MInst::VConst { bits, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                let mut hi = m;
                hi.disp += 8;
                self.store_imm64(m, bits[0]);
                self.store_imm64(hi, bits[1]);
            }
            (MInst::VConst { bits, .. }, Loc::Stack(s)) => {
                self.vconst(self.frame.xscratch, bits);
                let m = self.spill(s);
                self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, m);
            }
            (MInst::VConst256 { bits, .. }, Loc::Reg(p)) => self.vconst256(hw(p), bits),
            (MInst::VConst256 { bits, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                for (k, &word) in bits.iter().enumerate() {
                    let mut dst = m;
                    dst.disp += 8 * k as i32;
                    self.store_imm64(dst, word);
                }
            }
            (MInst::VConst256 { bits, .. }, Loc::Stack(s)) => {
                self.vconst256(self.frame.xscratch, bits);
                let m = self.spill(s);
                self.vmovups256_st(self.frame.xscratch, m);
            }
            (MInst::VConst512 { idx, .. }, Loc::Reg(p)) => self.vconst512(hw5(p), self.consts512[idx as usize]),
            (MInst::VConst512 { idx, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                for (k, &word) in self.consts512[idx as usize].iter().enumerate() {
                    let mut dst = m;
                    dst.disp += 8 * k as i32;
                    self.store_imm64(dst, word);
                }
            }
            (MInst::VConst512 { idx, .. }, Loc::Stack(s)) => {
                self.vconst512(self.frame.xscratch, self.consts512[idx as usize]);
                let m = self.spill(s);
                self.vmovups512_st(self.frame.xscratch, m);
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Reg(p)) => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, hw(p), m);
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Stack(s)) => {
                if self.scratch_busy {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, R11H, m);
                let d = self.spill(s);
                self.store64(R11H, d);
                if self.scratch_busy {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                }
            }
            (MInst::SymbolAddr { target, offset, got: false, .. }, Loc::Reg(p)) => {
                let at = enc::rm(self.code, 0, true, 0x8D, hw(p), Mem::rip(), false);
                self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
            }
            (MInst::SymbolAddr { target, offset, got: false, .. }, Loc::Stack(s)) => {
                if self.scratch_busy {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                let at = enc::rm(self.code, 0, true, 0x8D, R11H, Mem::rip(), false);
                self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                let d = self.spill(s);
                self.store64(R11H, d);
                if self.scratch_busy {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                }
            }
            _ => return err("bad rematerialization"),
        }
        Ok(())
    }

    /// Recomputes a 1-input rematerializable vreg (`Lea` / `AddImm` / `SubImm` / `Shl`)
    /// from its live base register (`Some(r)` or `None` = scratch `r11`) into
    /// `to`, always via `LEA` so condition flags (`RFLAGS`) are never clobbered.
    fn remat_base(&mut self, v: u32, base: Option<PReg>, to: Loc, scratch: PReg) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("remat_base of an unknown definition");
        }
        // `disp` is the displacement, or with `shift` the scaled `src << shift`.
        let (sz, disp, shift) = match self.insts[di as usize] {
            MInst::Lea { sz: sz @ (Sz::Q | Sz::L), mem: AMode::Base { disp, .. }, .. } => (sz, disp, 0),
            MInst::AluImm { op: AluOp::Add, sz: sz @ (Sz::Q | Sz::L), flags: false, imm, .. } => (sz, imm, 0),
            MInst::AluImm { op: AluOp::Sub, sz: sz @ (Sz::Q | Sz::L), flags: false, imm, .. } => {
                let Some(neg) = imm.checked_neg() else {
                    return err("bad remat_base sub immediate");
                };
                (sz, neg, 0)
            }
            MInst::ShiftImm { op: ShOp::Shl, sz: sz @ (Sz::Q | Sz::L), amt: amt @ 1..=3, .. } => (sz, 0, amt),
            _ => return err("bad remat_base definition"),
        };
        let src_hw = base.map_or(R11H, hw);
        let lea = |me: &mut Self, d: u8| match shift {
            0 => me.lea(sz, d, Mem::base(src_hw, disp)),
            1 => me.lea(sz, d, Mem { base: src_hw, index: src_hw, shift: 0, disp: 0 }),
            _ => enc::rm_index_only(me.code, sz == Sz::Q, 0x8D, d, src_hw, shift, 0),
        };
        let to = if to == Loc::Scratch {
            self.scratch_busy = true;
            Loc::Reg(scratch)
        } else {
            to
        };
        match to {
            Loc::Reg(p) if !is_xmm(p) => lea(self, hw(p)),
            Loc::Stack(s) => {
                let save = self.scratch_busy || base.is_none();
                if save {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                lea(self, R11H);
                let d = self.spill(s);
                self.store64(R11H, d);
                if save {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                }
            }
            _ => return err("bad remat_base destination"),
        }
        Ok(())
    }

    fn fconst(&mut self, sz: FSz, rd: u8, bits: u64) {
        let bits = match sz {
            FSz::H => bits & 0xffff,
            FSz::S => bits & 0xffff_ffff,
            FSz::D => bits,
        };
        if bits == 0 {
            self.sse(sse::XORPS, rd, rd);
        } else {
            let (op, size) = match sz {
                FSz::H | FSz::S => (sse::MOVSS, 4),
                FSz::D => (sse::MOVSD, 8),
            };
            self.sse_pool(op, rd, bits as u128, size);
        }
    }
    fn vconst(&mut self, rd: u8, bits: [u64; 2]) {
        if bits == [0, 0] {
            // One byte shorter than `pxor`, and a zeroing idiom like it.
            self.sse(sse::XORPS, rd, rd);
        } else if bits == [u64::MAX, u64::MAX] {
            self.sse(sse::PCMPEQD, rd, rd);
        } else {
            self.sse_pool(sse::MOVUPS, rd, bits[0] as u128 | (bits[1] as u128) << 64, 16);
        }
    }
    fn vconst256(&mut self, rd: u8, bits: [u64; 4]) {
        if bits == [0, 0, 0, 0] {
            // VEX.128 vxorps zeroes the full 256-bit YMM register.
            enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x57, rd, rd, rd);
        } else if bits == [u64::MAX; 4] && self.frame.avx2 {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x76, rd, rd, rd);
        } else {
            let lo = bits[0] as u128 | ((bits[1] as u128) << 64);
            let hi = bits[2] as u128 | ((bits[3] as u128) << 64);
            let idx = intern_literal256(self.pool, lo, hi, 32);
            let at = self.vmovups256_ld(rd, Mem::rip());
            self.pool_fix.push((at as u32, idx));
        }
    }

    // ----------------------------------------------------- instructions

    /// `rd = rn; op(rd)` for a destructive integer op; `conflict`: another
    /// input of the op lives in `rd`'s register.
    fn two_addr(&mut self, sz: Sz, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        let msz = if sz == Sz::Q { Sz::Q } else { Sz::L };
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.mov_rr(msz, rd, rn);
            op(self, rd);
        } else {
            self.mov_rr(msz, R11H, rn);
            op(self, R11H);
            self.mov_rr(Sz::Q, rd, R11H);
        }
    }
    /// Same for xmm registers (using the selected SSE scratch register).
    fn two_addr_x(&mut self, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.movaps(rd, rn);
            op(self, rd);
        } else {
            self.xscratch_mask = None;
            self.movaps(self.frame.xscratch, rn);
            op(self, self.frame.xscratch);
            self.movaps(rd, self.frame.xscratch);
        }
    }

    /// Set the SSE scratch register to the sign mask (`abs`: its complement) of every lane.
    fn sign_mask(&mut self, sz: FSz, abs: bool) {
        if self.frame.xscratch == 15 && self.xscratch_mask == Some((sz, abs)) {
            return;
        }
        self.sse(sse::PCMPEQD, self.frame.xscratch, self.frame.xscratch);
        let (op, n) = match sz {
            FSz::H => (sse::PSHIFTW, 15),
            FSz::S => (sse::PSHIFTD, 31),
            FSz::D => (sse::PSHIFTQ, 63),
        };
        let (ext, amt) = if abs { (2, 1) } else { (6, n) };
        self.vshift_imm(op, ext, self.frame.xscratch, self.frame.xscratch, amt);
        if self.frame.xscratch == 15 {
            self.xscratch_mask = Some((sz, abs));
        }
    }

    /// The displacement field of a branch to `label` (or to the offset
    /// `target`), resolved once the code is laid out.
    fn branch_field(&mut self, label: u32, target: u32, ord: u32, kind: FixKind) {
        self.branch_field_fused(label, target, ord, kind, 0);
    }
    fn branch_field_fused(&mut self, label: u32, target: u32, ord: u32, kind: FixKind, fuse_len: u8) {
        let at = self.pos();
        if kind == FixKind::Rel8 {
            self.b(0);
        } else {
            enc::imm32(self.code, 0);
        }
        self.fixups.push(Fixup { at, label, target, jt_base: NONE, ord, src_block: self.cur_src_block, kind, fuse_len });
    }
    /// The ordinal of the branch being emitted, and whether it is short: when
    /// its target is bound, at offset `t`, and near (relaxation makes the
    /// others short when they can be).
    fn branch_ord(&mut self, t: u32) -> (u32, bool) {
        let ord = self.br_ord;
        self.br_ord += 1;
        let near = t != NONE && t as i64 - (self.pos() as i64 + 2) >= -128;
        (ord, self.short_br.get(ord as usize).copied().unwrap_or(near))
    }
    /// `jmp` to a label, or to the offset `target` when `label` is NONE. `t`
    /// is where that is, if it is bound.
    fn jmp_to(&mut self, label: u32, target: u32, t: u32) {
        let (ord, short) = self.branch_ord(t);
        if short {
            self.b(0xEB);
            self.branch_field(label, target, ord, FixKind::Rel8);
        } else {
            self.b(0xE9);
            self.branch_field(label, target, ord, FixKind::Jmp32);
        }
        self.dead_end = self.pos();
    }
    /// True when `t` is already bound and starts with an unconditional `jmp`
    /// (`0xEB` / `0xE9`), so `thread_jumps` may retarget branches to it.
    fn is_bound_jmp(&self, t: u32) -> bool {
        t != NONE && self.code.get(t as usize).is_some_and(|&b| b == 0xEB || b == 0xE9)
    }
    /// Jump to a block label.
    fn jmp_label(&mut self, label: u32, forward: &[u32]) {
        let dst = forward[label as usize];
        let t = self.bound[dst as usize];
        let eff = if self.is_bound_jmp(t) { NONE } else { t };
        self.jmp_to(dst, NONE, eff);
    }
    fn jcc_label(&mut self, cc: Cc, label: u32, forward: &[u32]) {
        match cc {
            Cc::FNe => {
                self.jcc_label(Cc::Ne, label, forward);
                self.jcc_label(Cc::P, label, forward);
                return;
            }
            Cc::FEq => {
                // `jne over; jnp label; over:`. The jump over spans a
                // branch that relaxation may shorten: its target is an
                // offset, resolved with the others.
                self.b(0x70 + Cc::Ne.enc());
                let over = self.fixups.len();
                self.branch_field(NONE, NONE, NONE, FixKind::Rel8);
                self.jcc_label(Cc::Np, label, forward);
                self.fixups[over].target = self.pos();
                return;
            }
            _ => {}
        }
        let dst = forward[label as usize];
        let t = self.bound[dst as usize];
        let eff = if self.is_bound_jmp(t) { NONE } else { t };
        let (ord, short) = self.branch_ord(eff);
        let jcc_pos = self.pos();
        let fuse_len = if self.last_fuse_end == jcc_pos {
            (jcc_pos - self.last_fuse_start).min(15) as u8
        } else {
            0
        };
        if short {
            self.b(0x70 + cc.enc());
            self.branch_field_fused(dst, NONE, ord, FixKind::Rel8, fuse_len);
        } else {
            self.b(0x0F);
            self.b(0x80 + cc.enc());
            self.branch_field_fused(dst, NONE, ord, FixKind::Jcc32, fuse_len);
        }
    }

    /// Nesting depth (1-based) of the enclosing loop whose emitted header is
    /// `lbl`, or `0` if `lbl` is not an already-emitted header of a loop
    /// containing `cur_src_block`.
    fn backedge_loop_depth(&self, lbl: u32) -> u32 {
        if self.cur_src_block == NONE {
            return 0;
        }
        let hdr_loop = self.loop_header_of.get(lbl as usize).copied().unwrap_or(NONE);
        if hdr_loop == NONE {
            return 0;
        }
        let mut l = self.loop_of.get(self.cur_src_block as usize).copied().unwrap_or(NONE);
        let mut in_loop = false;
        while l != NONE {
            if l == hdr_loop {
                in_loop = true;
                break;
            }
            l = self.loop_parent.get(l as usize).copied().unwrap_or(NONE);
        }
        if !in_loop {
            return 0;
        }
        let mut depth = 1u32;
        let mut p = self.loop_parent.get(hdr_loop as usize).copied().unwrap_or(NONE);
        while p != NONE {
            depth += 1;
            p = self.loop_parent.get(p as usize).copied().unwrap_or(NONE);
        }
        depth
    }

    /// The test of block `label` (see [`entry_tests`]) to emit in place of
    /// a jump to it: when one of its branch targets is `next`, the copy
    /// falls through there instead of jumping to the test.
    fn entry_test(&self, label: u32, next: u32, forward: &[u32]) -> Option<(MInst, Cc, u32, u32)> {
        if self.in_pre_prologue || next == NONE {
            return None;
        }
        let i = *self.entry_tests.get(label as usize)?;
        if i == NONE {
            return None;
        }
        let MInst::CondBr { cc, taken, not_taken } = self.insts[i as usize + 1] else { return None };
        let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
        (t != e && (t == next || e == next)).then_some((self.insts[i as usize], cc, taken, not_taken))
    }

    /// The decoder (see [`decoder_entries`]) that the code before block
    /// `next` enters with a jump to block `label`.
    fn decoder_entry(&self, label: u32, next: u32) -> Option<usize> {
        if self.in_pre_prologue {
            return None;
        }
        self.decoder_entries.iter().position(|e| e.test == label && e.header == next)
    }

    /// The block `label` (see [`join_tests`]) to emit in place of a jump to it
    /// from its loop. Not where the copy falls into a loop: the jump goes over
    /// its padding.
    fn join_test(&self, label: u32, next: u32, forward: &[u32]) -> Option<(u32, u32)> {
        if self.in_pre_prologue || self.cold || self.cur_src_block == NONE {
            return None;
        }
        let (start, end) = self.join_tests.get(label as usize).copied().filter(|t| t.0 != NONE)?;
        let MInst::CondBr { taken, not_taken, .. } = self.insts[end as usize - 1] else { return None };
        let falls = [taken, not_taken].iter().any(|&t| forward[t as usize] == next);
        (!falls || !self.loop_tops[next as usize]).then_some((start, end))
    }

    fn emit_cond_br(&mut self, cc: Cc, taken: u32, not_taken: u32, next: u32, forward: &[u32]) {
        let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
        if t == e {
            if t != next {
                self.jmp_label(taken, forward);
            }
        } else if e == next {
            self.jcc_label(cc, taken, forward);
        } else if t == next {
            self.jcc_label(cc.invert(), not_taken, forward);
        } else if self.backedge_loop_depth(e) > self.backedge_loop_depth(t) {
            self.jcc_label(cc.invert(), not_taken, forward);
            self.jmp_label(taken, forward);
        } else {
            self.jcc_label(cc, taken, forward);
            self.jmp_label(not_taken, forward);
        }
    }

    fn emit_u64tof_slow_path(&mut self, fsz: FSz, d: u8, n: u8) {
        self.mov_rr(Sz::Q, R11H, n);
        self.shift_imm(ShOp::Shr, Sz::Q, R11H, 1);
        let even = self.jcc8(Cc::Ae);
        self.grp1_ri(1, Sz::Q, R11H, 1);
        self.bind8(even);
        self.cvtsi2f(Sz::Q, fsz, d, R11H);
        let add = match fsz {
            FSz::S => sse::ADDSS,
            FSz::D => sse::ADDSD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        self.sse(add, d, d);
    }

    fn emit_u64tof_stubs(&mut self, dbg: bool) {
        if self.u64tof_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.u64tof_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.js_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            self.emit_u64tof_slow_path(stub.fsz, stub.d, stub.n);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off);
        }
    }

    /// `d` = the min or max of `a` and `b`, neither a NaN. Of two equal
    /// operands the instruction gives the second, so -0 < +0 takes it both
    /// ways round.
    fn fminmax_ordered(&mut self, max: bool, any_zero: bool, sz: FSz, d: u8, a: u8, b: u8) {
        let op = match (sz, max) {
            (FSz::H, _) => unreachable!("f16 minmax is promoted to f32"),
            (FSz::S, false) => sse::MINSS,
            (FSz::S, true) => sse::MAXSS,
            (FSz::D, false) => sse::MINSD,
            (FSz::D, true) => sse::MAXSD,
        };
        if any_zero && self.frame.avx {
            self.sse3(op, d, a, b);
            return;
        }
        if !any_zero {
            self.movaps(self.frame.xscratch, b);
            self.sse(op, self.frame.xscratch, a);
        }
        self.movaps(d, a);
        self.sse(op, d, b);
        if !any_zero {
            self.sse(if max { sse::ANDPS } else { sse::ORPS }, d, self.frame.xscratch);
        }
    }

    fn emit_fminmax_stubs(&mut self, dbg: bool) {
        if self.fminmax_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.fminmax_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.jp_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            let (cmp, sub) = match stub.sz {
                FSz::H => unreachable!("f16 minmax is promoted to f32"),
                FSz::S => (sse::UCOMISS, sse::SUBSS),
                FSz::D => (sse::UCOMISD, sse::SUBSD),
            };
            self.xscratch_mask = None;
            self.sse(cmp, stub.b, stub.b);
            self.movaps(stub.d, stub.b);
            let done = self.jcc8(Cc::Np);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.movaps(stub.d, stub.a);
            self.sse(sub, stub.d, self.frame.xscratch);
            self.bind8(done);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off);
        }
    }

    fn emit_ftoint_stubs(&mut self, dbg: bool) {
        if self.ftoint_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.ftoint_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.br_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            self.xscratch_mask = None;
            self.f_to_int_slow(stub.signed, stub.isz, stub.fsz, stub.d, stub.n);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off);
        }
    }

    fn f_to_int_slow(&mut self, signed: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        let ucomis = match fsz {
            FSz::S => sse::UCOMISS,
            FSz::D => sse::UCOMISD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        if signed {
            self.sse(ucomis, n, n);
            let nan = self.jcc8(Cc::P);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, if isz == Sz::Q { i64::MAX as u64 } else { i32::MAX as u64 });
            let done3 = self.jmp8();
            self.bind8(nan);
            self.mov_ri(d, 0);
            self.bind8(done2);
            self.bind8(done3);
        } else if isz == Sz::L {
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            self.mov_ri(d, 0);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, u32::MAX as u64);
            self.bind8(done2);
        } else {
            self.sse(ucomis, n, n);
            let zero = self.jcc8(Cc::P);
            match fsz {
                FSz::S => {
                    self.mov_ri(R11H, 0xDF00_0000);
                    self.movdq_to_xmm(false, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSS, self.frame.xscratch, n);
                    self.movdq_from_xmm(false, self.frame.xscratch, R11H);
                    self.test_rr(Sz::L, R11H, R11H);
                }
                FSz::D => {
                    self.mov_ri(R11H, 0xC3E0_0000_0000_0000);
                    self.movdq_to_xmm(true, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSD, self.frame.xscratch, n);
                    self.movdq_from_xmm(true, self.frame.xscratch, R11H);
                    self.test_rr(Sz::Q, R11H, R11H);
                }
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            }
            let zero2 = self.jcc8(Cc::S);
            self.cvttf2si(Sz::Q, fsz, d, self.frame.xscratch);
            self.test_rr(Sz::Q, d, d);
            let max = self.jcc8(Cc::S);
            enc::rr(self.code, 0, true, 0x0FBA, 7, d, 0);
            self.b(63);
            let done2 = self.jmp8();
            self.bind8(max);
            self.mov_ri(d, u64::MAX);
            let done3 = self.jmp8();
            self.bind8(zero);
            self.bind8(zero2);
            self.mov_ri(d, 0);
            self.bind8(done2);
            self.bind8(done3);
        }
    }

    /// `call target` (`modrm` 0x15) or `jmp target` (0x25): `[rip + target@GOTPCREL]`
    /// for a hot call through the GOT ([`CallInfo::got`]), else 5-byte `rel32`.
    fn direct_call(&mut self, target: RelocTarget, info: u32, modrm: u8) {
        let kind = if self.infos[info as usize].got && !self.cold {
            self.code.extend_from_slice(&[0xFF, modrm]);
            RelocKind::X86GotPcRel32
        } else {
            self.b(if modrm == 0x15 { 0xE8 } else { 0xE9 });
            RelocKind::X86CallPc32
        };
        let at = self.code.len();
        enc::imm32(self.code, 0);
        self.reloc(at, kind, target, 0);
    }

    #[allow(clippy::only_used_in_recursion)]
    fn emit_inst(&mut self, mi: &MInst, next: u32, forward: &[u32], jt: &[u32], flags_live: bool) -> R<()> {
        let inst_start = self.pos();
        let compress_mask = self.compress_mask.take();
        self.num_insts += 1;
        let h = |r: Reg| hw(r.to_preg());
        // The full register number, for `EVEX`: xmm16-xmm31 too.
        let h5 = |r: Reg| hw5(r.to_preg());
        let up = |r: Reg| is_upper(r.to_preg());
        // A `VEX` instruction the allocator gave an upper register: its
        // `EVEX` twin (see `crate::upper`). Check the original instruction's
        // registers, not only the twin's, so a twin that drops an unread
        // operand never falls back to VEX on an upper register.
        let twin;
        let mi = match crate::upper::as_evex_for_upper(mi) {
            Some(e) => {
                twin = e;
                &twin
            }
            None => mi,
        };
        match *mi {
            MInst::Mov { rd, rm } => {
                if rd != rm {
                    self.mov_rr(Sz::Q, h(rd), h(rm));
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::MovImm { sz, rd, value } => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                if value == 0 && !flags_live {
                    self.grp1_rr(6, Sz::L, h(rd), h(rd));
                } else {
                    self.mov_ri(h(rd), value);
                }
            }
            MInst::Alu { op, sz, flags, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if d == n {
                    self.alu_rr(op, sz, d, m);
                } else if d == m {
                    if op.commutes() {
                        self.alu_rr(op, sz, d, n);
                    } else if op == AluOp::Sub && !flags {
                        // rd = rn - rd
                        enc::rr(self.code, 0, sz == Sz::Q, 0xF7, 3, d, 0);
                        self.alu_rr(AluOp::Add, sz, d, n);
                    } else {
                        self.mov_rr(sz, R11H, n);
                        self.alu_rr(op, sz, R11H, m);
                        self.mov_rr(Sz::Q, d, R11H);
                    }
                } else if op == AluOp::Add && !flags && !flags_live {
                    self.lea(sz, d, Mem { base: n, index: m, shift: 0, disp: 0 });
                } else {
                    self.mov_rr(sz, d, n);
                    self.alu_rr(op, sz, d, m);
                }
            }
            MInst::AluImm { op, sz, flags, rd, rn, imm } => {
                let (d, n) = (h(rd), h(rn));
                if op == AluOp::Imul {
                    self.imul_rri(sz, d, n, imm);
                } else if d != n && op == AluOp::Add && !flags && !flags_live {
                    self.lea(sz, d, Mem::base(n, imm));
                } else {
                    if d != n {
                        self.mov_rr(sz, d, n);
                    }
                    let step = match (op, imm) {
                        (AluOp::Add, 1) | (AluOp::Sub, -1) => Some(0),
                        (AluOp::Add, -1) | (AluOp::Sub, 1) => Some(1),
                        _ => None,
                    };
                    match step {
                        // `inc` / `dec` (one byte shorter): they leave the
                        // carry flag alone, and no one reads it.
                        Some(ext) if !flags && matches!(sz, Sz::L | Sz::Q) => {
                            enc::rr(self.code, 0, sz == Sz::Q, 0xFF, ext, d, 0)
                        }
                        _ => self.alu_ri(op, sz, d, imm),
                    }
                }
            }
            MInst::AluMem { op, sz, rd, rn, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                self.two_addr(sz, d, h(rn), m.uses(d), |me, d| {
                    if op == AluOp::Imul {
                        enc::rm(me.code, 0, sz == Sz::Q, 0x0FAF, d, m, false);
                    } else {
                        me.grp1_rm(op as u8, sz, d, m);
                    }
                });
            }
            MInst::AluMemImm { sz, op, mem, imm, locked } => {
                let m = self.amode(mem);
                if locked {
                    self.b(0xf0);
                }
                // No reader of this form needs CF, including fused atomic comparisons.
                if imm == 1 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let opcode = if sz == Sz::B { 0xfe } else { 0xff };
                    enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q,
                        opcode, u8::from(op == AluOp::Sub), m, false);
                } else {
                    self.grp1_mi(op as u8, sz, m, imm);
                }
            }
            MInst::BitMemImm { op, mem, bit } => {
                debug_assert!(bit < 64);
                let m = self.amode(mem);
                enc::rm(self.code, 0, true, 0x0fba, op as u8, m, false);
                self.b(bit);
            }
            MInst::AluMemReg { sz, op, mem, rs } => {
                let m = self.amode(mem);
                self.grp1_mr(op as u8, sz, m, h(rs));
            }
            MInst::Cmp { sz, rn, rm } => self.grp1_rr(7, sz, h(rn), h(rm)),
            MInst::CmpImm { sz, rn, imm } => {
                if imm == 0 {
                    self.test_rr(sz, h(rn), h(rn));
                } else {
                    self.grp1_ri(7, sz, h(rn), imm);
                }
            }
            MInst::CmpMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                self.grp1_mi(7, sz, m, imm);
            }
            MInst::CmpMem { sz, rn, mem } => {
                let m = self.amode(mem);
                self.grp1_rm(7, sz, h(rn), m);
            }
            MInst::TestMem { sz, rn, mem } => {
                let m = self.amode(mem);
                let byte = sz == Sz::B;
                enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, if byte { 0x84 } else { 0x85 }, h(rn), m, byte);
            }
            MInst::ImulMemImm { sz, rd, mem, imm } => {
                let m = self.amode(mem);
                if (-128..=127).contains(&imm) {
                    enc::rm(self.code, 0, sz == Sz::Q, 0x6b, h(rd), m, false);
                    enc::imm8(self.code, imm);
                } else {
                    enc::rm(self.code, 0, sz == Sz::Q, 0x69, h(rd), m, false);
                    enc::imm32(self.code, imm);
                }
            }
            MInst::TestMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                let opcode = if sz == Sz::B { 0xf6 } else { 0xf7 };
                enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, 0, m, false);
                match sz {
                    Sz::B => enc::imm8(self.code, imm),
                    Sz::W => enc::imm16(self.code, imm),
                    _ => enc::imm32(self.code, imm),
                }
            }
            MInst::Test { sz, rn, rm } => self.test_rr(sz, h(rn), h(rm)),
            MInst::BtImm { rn, bit } => {
                debug_assert!(bit < 64);
                enc::rr(self.code, 0, bit >= 32, 0x0fba, 4, h(rn), 0);
                self.b(bit);
            }
            MInst::Bt { sz, rn, rm } => {
                debug_assert!(matches!(sz, Sz::L | Sz::Q));
                enc::rr(self.code, 0, sz == Sz::Q, 0x0fa3, h(rm), h(rn), 0);
            }
            MInst::Bts { sz, rd, rn, rm } => {
                debug_assert!(matches!(sz, Sz::L | Sz::Q));
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr(sz, d, n, d == m, |this, dst| {
                    enc::rr(this.code, 0, sz == Sz::Q, 0x0fab, m, dst, 0);
                });
            }
            MInst::TestImm { sz, rn, imm } => {
                let r = h(rn);
                if r == hw(RAX) {
                    self.accumulator_opcode(sz, 0xa8);
                } else {
                    let byte = sz == Sz::B;
                    enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q,
                        if byte { 0xf6 } else { 0xf7 }, 0, r, if byte { 2 } else { 0 });
                }
                self.sized_imm(sz, imm);
            }
            MInst::Un { op, sz, rd, rn } => {
                self.two_addr(sz, h(rd), h(rn), false, |me, d| match op {
                    UnOp::Neg | UnOp::Not => {
                        // F6 /n is the 8-bit form; a word needs the 0x66 prefix.
                        let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                        let ext = if op == UnOp::Neg { 3 } else { 2 };
                        enc::rr(me.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, ext, d, byte);
                    }
                    UnOp::Bswap => enc::op_plus_reg(me.code, sz == Sz::Q, 0x0FC8, d),
                });
            }
            MInst::Shift { op, sz, rd, rn } => {
                let d = h(rd);
                // (`two_addr` goes through r11 when rd is rcx.)
                self.two_addr(sz, d, h(rn), d == 1, |me, d| me.shift_cl(op, sz, d));
            }
            MInst::DoubleShift { left, sz, rd, rn, rm, amt } => {
                let d = h(rd);
                let opcode = if left { 0x0fa4 } else { 0x0fac } + u32::from(amt.is_none());
                let conflict = d == h(rm) || (amt.is_none() && d == hw(RCX));
                self.two_addr(sz, d, h(rn), conflict, |me, dest| {
                    // A word operand needs its operand-size prefix: without it
                    // `shld ax, dx, n` would be the 32-bit shift, which reads
                    // bits of the source above 15 and writes the upper half.
                    enc::rr(me.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, h(rm), dest, 0);
                    if let Some(count) = amt { me.b(count); }
                });
            }
            MInst::ShiftImm { op, sz, rd, rn, amt } => {
                let (d, n) = (h(rd), h(rn));
                if op == ShOp::Shl && d != n && !flags_live && (1..=3).contains(&amt) && matches!(sz, Sz::L | Sz::Q) {
                    if amt == 1 {
                        self.lea(sz, d, Mem { base: n, index: n, shift: 0, disp: 0 });
                    } else {
                        enc::rm_index_only(self.code, sz == Sz::Q, 0x8D, d, n, amt, 0);
                    }
                } else if self.frame.features.bmi2 && d != n && !flags_live
                    && matches!(op, ShOp::Rol | ShOp::Ror) && matches!(sz, Sz::L | Sz::Q)
                {
                    // RORX saves the source copy when the allocator could not
                    // coalesce the rotate. Keep the shorter legacy form in-place.
                    let count = if op == ShOp::Rol { (sz.bits() as u8).wrapping_sub(amt) } else { amt };
                    enc::vex_gpr_rr(self.code, 0x03F0, 3, sz == Sz::Q, d, 0, n);
                    self.b(count & (sz.bits() as u8 - 1));
                } else {
                    self.two_addr(sz, d, n, false, |me, d| me.shift_imm(op, sz, d, amt));
                }
            }
            MInst::Lea { sz, rd, mem } => {
                let m = self.amode(mem);
                self.lea(sz, h(rd), m);
            }
            MInst::Ext { signed, from, to, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let w = to == Sz::Q;
                match (signed, from) {
                    (false, Sz::B) => enc::rr(self.code, 0, false, 0x0FB6, d, n, 2),
                    (false, Sz::W) if d == n && compress_mask == Some((self.pos(), n, true)) => {
                        self.num_insts -= 1;
                    }
                    (false, Sz::W) => enc::rr(self.code, 0, false, 0x0FB7, d, n, 0),
                    (false, _) => enc::rr(self.code, 0, false, 0x8B, d, n, 0),
                    (true, Sz::B) => enc::rr(self.code, 0, w, 0x0FBE, d, n, 2),
                    (true, Sz::W) => enc::rr(self.code, 0, w, 0x0FBF, d, n, 0),
                    (true, _) => enc::rr(self.code, 0, true, 0x63, d, n, 0),
                }
            }
            MInst::Prefetch { hint, mem } => {
                let m = self.amode(mem);
                enc::rm(self.code, 0, false, 0x0F18, hint, m, false);
            }
            MInst::Load { op: op @ (LoadOp::V128 | LoadOp::V256 | LoadOp::V512), rd, mem } if up(rd) => {
                let m = self.amode(mem);
                let ll = match op {
                    LoadOp::V128 => VecLen::L128,
                    LoadOp::V256 => VecLen::L256,
                    _ => VecLen::L512,
                };
                self.evex_mem(&evex::VMOVDQU64, ll, h5(rd), m);
            }
            MInst::Load { op, rd, mem } => {
                self.load_reg(op, h(rd), self.amode(mem));
            }
            MInst::LoadFs { rd, disp } => {
                // fs: REX.W 8B /r with a SIB of no base and no index: an
                // absolute disp32 in the fs segment.
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25]);
                self.code.extend_from_slice(&disp.to_le_bytes());
            }
            MInst::TlsLoad { rd, target, offset } => {
                // fs: REX.W 8B /r with a SIB of no base and no index: an
                // absolute disp32 in the fs segment, relocated.
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25]);
                let at = self.code.len();
                self.code.extend_from_slice(&[0; 4]);
                self.reloc(at, RelocKind::X86TpOff32, target, i64::from(offset));
            }
            MInst::TlsStore { rs, target, offset } => {
                let s = h(rs);
                self.code.extend_from_slice(&[0x64, 0x48 | (s >> 3) << 2, 0x89, (s & 7) << 3 | 4, 0x25]);
                let at = self.code.len();
                self.code.extend_from_slice(&[0; 4]);
                self.reloc(at, RelocKind::X86TpOff32, target, i64::from(offset));
            }
            MInst::LoadSymbol { op, rd, target, offset } => {
                let at = self.load_reg(op, h(rd), Mem::rip());
                self.reloc(at, RelocKind::X86PcRel32, target, i64::from(offset));
            }
            MInst::Store { op: op @ (StoreOp::V128 | StoreOp::V256 | StoreOp::V512), rs, mem } if up(rs) => {
                let m = self.amode(mem);
                let ll = match op {
                    StoreOp::V128 => VecLen::L128,
                    StoreOp::V256 => VecLen::L256,
                    _ => VecLen::L512,
                };
                self.evex_mem(&evex::VMOVDQU64_ST, ll, h5(rs), m);
            }
            MInst::Store { op, rs, mem } => {
                let m = self.amode(mem);
                let s = h(rs);
                match op {
                    StoreOp::B8 => self.store(Sz::B, s, m),
                    StoreOp::W16 => self.store(Sz::W, s, m),
                    StoreOp::L32 => self.store(Sz::L, s, m),
                    StoreOp::Q64 => self.store(Sz::Q, s, m),
                    StoreOp::F16 => {
                        self.movdq_from_xmm(false, s, R11H);
                        self.store(Sz::W, R11H, m);
                    }
                    StoreOp::F32 => { self.sse_m(sse::MOVSS_ST, s, m); }
                    StoreOp::F64 => { self.sse_m(sse::MOVSD_ST, s, m); }
                    StoreOp::V128 => { self.sse_m(sse::MOVUPS_ST, s, m); }
                    StoreOp::V256 => self.vmovups256_st(s, m),
                    StoreOp::V512 => self.vmovdqu512_st(s, m),
                }
            }
            MInst::StoreImm { sz, imm, mem } => {
                let m = self.amode(mem);
                self.store_imm(sz, m, imm);
            }
            MInst::Setcc { cc, rd } => {
                let d = h(rd);
                match cc {
                    Cc::FEq | Cc::FNe => {
                        let (c1, c2, opc) = if cc == Cc::FEq { (Cc::Np, Cc::E, 0x20) } else { (Cc::P, Cc::Ne, 0x08) };
                        self.setcc(c1, R11H);
                        self.setcc(c2, d);
                        enc::rr(self.code, 0, false, opc, R11H, d, 3);
                    }
                    _ => self.setcc(cc, d),
                }
                if !std::mem::take(&mut self.setcc_zeroed) {
                    enc::rr(self.code, 0, false, 0x0FB6, d, d, 2);
                }
            }
            MInst::Cmov { sz, cc, rd, rn, rm } => {
                let sz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                let (d, mut x, mut y, mut cc) = (h(rd), h(rn), h(rm), cc);
                if x == y {
                    if d != x {
                        self.mov_rr(Sz::Q, d, x);
                    }
                    return Ok(());
                }
                if cc == Cc::FEq {
                    (x, y, cc) = (y, x, Cc::FNe);
                }
                if cc == Cc::FNe {
                    // d = (ne || p) ? x : y
                    let t = if d == y {
                        d
                    } else if d != x {
                        self.mov_rr(Sz::Q, d, y);
                        d
                    } else {
                        self.mov_rr(Sz::Q, R11H, y);
                        R11H
                    };
                    self.cmov(sz, Cc::Ne, t, x);
                    self.cmov(sz, Cc::P, t, x);
                    if t != d {
                        self.mov_rr(Sz::Q, d, t);
                    }
                } else if d == x {
                    self.cmov(sz, cc.invert(), d, y);
                } else {
                    if d != y {
                        self.mov_rr(Sz::Q, d, y);
                    }
                    self.cmov(sz, cc, d, x);
                }
            }
            MInst::FCmov { cc, rd, rn, rm } => {
                let (d, x, y) = (h(rd), h(rn), h(rm));
                if d == x {
                    let js = self.jump_if8(cc);
                    self.movaps(d, y);
                    self.bind8s(js);
                } else {
                    self.movaps(d, y);
                    let js = self.jump_if8(cc.invert());
                    self.movaps(d, x);
                    self.bind8s(js);
                }
            }
            MInst::Cqo { sz } => {
                if sz == Sz::Q {
                    self.b(0x48);
                }
                self.b(0x99);
            }
            MInst::Div { signed, sz, rm } => {
                // F6 /n is the 8-bit form (a byte operand may need a REX prefix);
                // a word operand needs the 0x66 operand-size prefix.
                let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, if signed { 7 } else { 6 }, h(rm), byte);
            }
            MInst::Mul1 { signed, sz, rm } => {
                let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, if signed { 5 } else { 4 }, h(rm), byte);
            }
            MInst::Bit { op, sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let w = sz == Sz::Q;
                let bits = sz.bits();
                match op {
                    BitOp::Lzcnt => enc::rr(self.code, 0xF3, w, 0x0FBD, d, n, 0),
                    BitOp::Tzcnt => enc::rr(self.code, 0xF3, w, 0x0FBC, d, n, 0),
                    // BMI1 group 17: destination in VEX.vvvv, source in ModRM.r/m.
                    BitOp::Blsi => enc::vex_gpr_rr(self.code, 0x02F3, 0, w, 3, d, n),
                    BitOp::Blsr => enc::vex_gpr_rr(self.code, 0x02F3, 0, w, 1, d, n),
                    BitOp::Popcnt => enc::rr(self.code, 0xF3, w, 0x0FB8, d, n, 0),
                    BitOp::CtzNonZero => enc::rr(self.code, 0, w, 0x0FBC, d, n, 0),
                    BitOp::Bsr => enc::rr(self.code, 0, w, 0x0FBD, d, n, 0),
                    BitOp::ClzNonZero => {
                        enc::rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.grp1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Clz => {
                        enc::rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.mov_ri(R11H, 2 * bits as u64 - 1);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                        self.grp1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Ctz => {
                        enc::rr(self.code, 0, w, 0x0FBC, d, n, 0);
                        self.mov_ri(R11H, bits as u64);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                    }
                }
            }
            MInst::Bmi { op, sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                let w = sz == Sz::Q;
                match op {
                    BmiOp::Shlx => enc::vex_gpr_rr(self.code, 0x02F7, 1, w, d, m, n),
                    BmiOp::Shrx => enc::vex_gpr_rr(self.code, 0x02F7, 3, w, d, m, n),
                    BmiOp::Sarx => enc::vex_gpr_rr(self.code, 0x02F7, 2, w, d, m, n),
                    BmiOp::Andn => enc::vex_gpr_rr(self.code, 0x02F2, 0, w, d, n, m),
                    BmiOp::Bextr => enc::vex_gpr_rr(self.code, 0x02F7, 0, w, d, m, n),
                    BmiOp::Bzhi => enc::vex_gpr_rr(self.code, 0x02F5, 0, w, d, m, n),
                    BmiOp::Pdep => enc::vex_gpr_rr(self.code, 0x02F5, 3, w, d, n, m),
                    BmiOp::Pext => enc::vex_gpr_rr(self.code, 0x02F5, 2, w, d, n, m),
                }
            }
            MInst::Crc32 { sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr(sz, d, n, d == m, |me, dst| match sz {
                    Sz::B => enc::rr(me.code, 0xF2, false, 0x0F38F0, dst, m, 2),
                    Sz::W => {
                        me.b(0x66);
                        enc::rr(me.code, 0xF2, false, 0x0F38F1, dst, m, 0);
                    }
                    Sz::L => enc::rr(me.code, 0xF2, false, 0x0F38F1, dst, m, 0),
                    Sz::Q => enc::rr(me.code, 0xF2, true, 0x0F38F1, dst, m, 0),
                });
            }
            MInst::FMov { rd, rn } => {
                if rd != rn {
                    self.movaps(h(rd), h(rn));
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::VMov { rd, rn } if rd != rn && (up(rd) || up(rn)) => {
                self.vmov_upper(rd.to_preg(), rn.to_preg());
            }
            MInst::VMov { rd, rn } => {
                if rd != rn {
                    if self.frame.zmm {
                        self.vmovaps512(h(rd), h(rn));
                    } else if self.frame.ymm {
                        self.vmovaps256(h(rd), h(rn));
                    } else {
                        self.movaps(h(rd), h(rn));
                    }
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::FConst { sz, rd, bits } => self.fconst(sz, h(rd), bits),
            MInst::VConst { rd, bits } if up(rd) => self.vconst_upper(rd.to_preg(), &bits),
            MInst::VConst256 { rd, bits } if up(rd) => self.vconst_upper(rd.to_preg(), &bits),
            MInst::VConst { rd, bits } => self.vconst(h(rd), bits),
            MInst::VConst256 { rd, bits } => self.vconst256(h(rd), bits),
            MInst::VConst512 { rd, idx } => self.vconst512(h5(rd), self.consts512[idx as usize]),
            MInst::Evex { op, ll, rd, rn, rm, imm } => self.evex_rr(op, ll, h5(rd), h5(rn), h5(rm), imm, Mask::NONE),
            MInst::EvexTern { op, ll, rd, ra, rb, rc, imm } => {
                let (d, a, b, c) = (h5(rd), h5(ra), h5(rb), h5(rc));
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if d != s {
                        me.evex_rr(&evex::VMOVDQA64, ll, d, s, s, 0, Mask::NONE);
                    }
                };
                if d == b && let Some(alt) = crate::inst::permt2(op) {
                    // `rd` holds the first table: `vpermt2* rd, idx, b`.
                    self.evex_rr(alt, ll, d, a, c, imm, Mask::NONE);
                } else if d == a || (d != b && d != c) {
                    copy(self, d, a);
                    self.evex_rr(op, ll, d, b, c, imm, Mask::NONE);
                } else if let Some(op213) = crate::inst::fma213(op) {
                    // `rd` holds a factor: `vfmadd213 rd, other factor, addend`.
                    let other = if d == b { c } else { b };
                    self.evex_rr(op213, ll, d, other, a, imm, Mask::NONE);
                } else if crate::inst::is_ternlog(op) {
                    // `rd` holds `rb` or `rc`: `vpternlog` reads that input
                    // from its destination instead, with the truth table
                    // permuted to match.
                    if d == b {
                        self.evex_rr(op, ll, d, a, c, crate::inst::tern_permute(imm, [1, 0, 2]), Mask::NONE);
                    } else {
                        self.evex_rr(op, ll, d, b, a, crate::inst::tern_permute(imm, [2, 1, 0]), Mask::NONE);
                    }
                } else {
                    // `rd` holds another input: work in the scratch register.
                    self.xscratch_mask = None;
                    let x = self.frame.xscratch;
                    copy(self, x, a);
                    self.evex_rr(op, ll, x, b, c, imm, Mask::NONE);
                    copy(self, d, x);
                }
            }
            MInst::VpermbZeroConst { rd, index, source, mask } => {
                let k = if self.vpermb_mask == Some(mask) {
                    2
                } else {
                    self.load_permute_mask(1, mask);
                    1
                };
                let rm = match source {
                    PermuteSrc::Reg(r) => RegMem::Reg(h5(r)),
                    PermuteSrc::Mem(m) => RegMem::Mem(self.amode(m)),
                };
                let a = EvexArgs { ll: VecLen::L512, reg: h5(rd), vvvv: h5(index), rm, mask: Mask::zero(k), bcst: false, imm: 0 };
                self.evex_enc(&evex::VPERMB, a);
            }
            MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm } => {
                let ll = VecLen::L512;
                self.evex_enc(cmp, EvexArgs { ll, reg: 1, vvvv: h(rn), rm: RegMem::Reg(h(rm)), mask: Mask::NONE, bcst: false, imm });
                let d = h(rd);
                if to_vec.form.rm == evex::Opd::K {
                    self.evex_enc(to_vec, EvexArgs { ll, reg: d, vvvv: 0, rm: RegMem::Reg(1), mask: Mask::NONE, bcst: false, imm: 0 });
                } else {
                    // `vpternlog rd{k1}{z}, rd, rd, $0xff`: ones where k1 is set.
                    self.evex_enc(to_vec, EvexArgs { ll, reg: d, vvvv: d, rm: RegMem::Reg(d), mask: Mask::zero(1), bcst: false, imm: 0xFF });
                }
            }
            MInst::EvexToGpr { op, ll, kw, rd, rn, rm, imm } => {
                let a = if op.form.vvvv.is_some() {
                    EvexArgs { ll, reg: 1, vvvv: h(rn), rm: RegMem::Reg(h(rm)), mask: Mask::NONE, bcst: false, imm }
                } else {
                    EvexArgs { ll, reg: 1, vvvv: 0, rm: RegMem::Reg(h(rn)), mask: Mask::NONE, bcst: false, imm: 0 }
                };
                self.evex_enc(op, a);
                self.kmov_from_k1(kw, h(rd));
                if kw == KWidth::W {
                    self.compress_mask = Some((self.pos(), h(rd), false));
                }
            }
            MInst::EvexK { op, ll, kw, mode, k, rd, src, rn, rm, imm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                // `src` is an operand of the merge form only: the register
                // allocator leaves it alone otherwise.
                let s = if mode == KMode::Merge { h(src) } else { d };
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if d != s {
                        me.evex_rr(&evex::VMOVDQA64, ll, d, s, s, 0, Mask::NONE);
                    }
                };
                self.kmov_to_k1(kw, h(k));
                match mode {
                    KMode::Zero => self.evex_rr(op, ll, d, n, m, imm, Mask::zero(1)),
                    KMode::Blend => self.evex_rr(op, ll, d, n, m, imm, Mask::merge(1)),
                    // The lanes `k1` clears keep `src`: start from it.
                    KMode::Merge if d == s || (d != n && d != m) => {
                        copy(self, d, s);
                        self.evex_rr(op, ll, d, n, m, imm, Mask::merge(1));
                    }
                    KMode::Merge => {
                        // `rd` holds another input: work in the scratch register.
                        self.xscratch_mask = None;
                        let x = self.frame.xscratch;
                        copy(self, x, s);
                        self.evex_rr(op, ll, x, n, m, imm, Mask::merge(1));
                        copy(self, d, x);
                    }
                }
            }
            MInst::EvexMaskLoad { op, ll, kw, merge, k, rd, src, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                // The address and the mask are general registers, so `rd`
                // can only share its register with `src`.
                if merge && d != h(src) {
                    self.evex_rr(&evex::VMOVDQA64, ll, d, h(src), h(src), 0, Mask::NONE);
                }
                self.kmov_to_k1(kw, h(k));
                let mask = if merge { Mask::merge(1) } else { Mask::zero(1) };
                self.evex_enc(op, EvexArgs { ll, reg: d, vvvv: 0, rm: RegMem::Mem(m), mask, bcst: false, imm: 0 });
            }
            MInst::EvexMaskStore { op, ll, kw, k, rs, mem } => {
                let m = self.amode(mem);
                let reuse = op.name == evex::VPCOMPRESSD.name
                    && kw == KWidth::W && compress_mask == Some((self.pos(), h(k), false));
                if !reuse {
                    self.kmov_to_k1(kw, h(k));
                }
                self.evex_enc(op, EvexArgs { ll, reg: h(rs), vvvv: 0, rm: RegMem::Mem(m), mask: Mask::merge(1), bcst: false, imm: 0 });
                if reuse {
                    self.compress_mask = Some((self.pos(), h(k), true));
                }
            }
            MInst::VConcat { rd, lo, hi } => {
                let opc = if self.frame.avx2 { 0x38 } else { 0x18 };
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rd), h(lo), h(hi));
                self.b(1);
            }
            MInst::VConcatMem { rd, lo, mem } => {
                let m = self.amode(mem);
                let opc = if self.frame.avx2 { 0x38 } else { 0x18 };
                enc::vex_rm(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rd), h(lo), m);
                self.b(1);
            }
            MInst::VHalfHi { rd, rn } => {
                let opc = if self.frame.avx2 { 0x39 } else { 0x19 };
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rn), 0, h(rd));
                self.b(1);
            }
            MInst::VHalfHiStore { rn, mem } => {
                let m = self.amode(mem);
                let opc = if self.frame.avx2 { 0x39 } else { 0x19 };
                enc::vex_rm(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rn), 0, m);
                self.b(1);
            }
            MInst::VexAlu256 { op, rd, rn, rm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexAlu256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), h(rn), h(rm));
            }
            MInst::VexAluMem256 { op, rd, rn, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexAluMem256 op has VEX map");
                enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), m);
            }
            MInst::VexUnMem256 { op, rd, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexUnMem256 op has VEX map");
                enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), 0, m);
            }
            MInst::VexAluImm256 { op: sse::VPBLENDD, rd, rn, rm, imm } if up(rd) || up(rn) || up(rm) => {
                self.blend_upper(rd.to_preg(), rn.to_preg(), rm.to_preg(), imm);
            }
            MInst::VexAluImm256 { op, rd, rn, rm, imm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexAluImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), h(rn), h(rm));
                self.b(imm);
            }
            MInst::VexUn256 { op, rd, rn } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexUn256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
            }
            MInst::VexUnImm256 { op, rd, rn, imm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexUnImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
                self.b(imm);
            }
            MInst::Vcvtps2ph { wide, rd, rn, imm } => {
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, wide, 0x1D, h(rn), 0, h(rd));
                self.b(imm);
            }
            MInst::VexShiftImm256 { op, ext, rd, rn, amt } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexShiftImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, ext, h(rd), h(rn));
                self.b(amt);
            }
            MInst::VexBlendv256 { op, rd, rn, rm, mask } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBlendv256 op has VEX map");
                enc::vex_rr_is4(self.code, map, pp, w, true, opc, h(rd), h(rn), h(rm), h(mask));
            }
            MInst::VexMovmsk256 { op, rd, rn } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexMovmsk256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
            }
            MInst::VexPtest256 { cc, rd, rn, rm } => {
                enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, false, true, 0x17, h(rn), 0, h(rm));
                let d = h(rd);
                self.setcc(cc, d);
                enc::rr(self.code, 0, false, 0x0FB6, d, d, 2);
            }
            MInst::VexBlendv { op, wide, rd, rn, rm, mask } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBlendv op has VEX map");
                enc::vex_rr_is4(self.code, map, pp, w, wide, opc, h(rd), h(rn), h(rm), h(mask));
            }
            MInst::VTest { op, wide, rn, rm } => {
                if op == sse::PTEST && !wide {
                    self.sse(op, h(rn), h(rm));
                } else {
                    let (map, pp, w, opc) = op.to_vex().expect("VTest op has VEX map");
                    enc::vex_rr(self.code, map, pp, w, wide, opc, h(rn), 0, h(rm));
                }
            }
            MInst::VexBroadcastMem { op, wide, rd, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexBroadcastMem op has VEX map");
                enc::vex_rm(self.code, map, pp, w, wide, opc, h(rd), 0, m);
            }
            MInst::VexBroadcastSym { op, wide, rd, target, offset } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBroadcastSym op has VEX map");
                let at = enc::vex_rm(self.code, map, pp, w, wide, opc, h(rd), 0, Mem::rip());
                self.reloc(at, RelocKind::X86PcRel32, target, i64::from(offset));
            }
            MInst::VexGatherD256 { rd, src, idx, mask, base, shift } => {
                self.xscratch_mask = None;
                let (dst, scratch) = (h(rd), self.frame.xscratch);
                // The ISA requires dst, index, and mask to name distinct YMM
                // registers. The early def reserves dst while idx is live;
                // the emitter scratch is not allocatable.
                debug_assert!(dst != h(src) && dst != h(mask));
                self.vex_mov256_rr(dst, h(src));
                self.vex_mov256_rr(scratch, h(mask));
                enc::vpgatherdd256(self.code, dst, h(base), h(idx), scratch, shift);
            }
            MInst::VexMaskLoad { pd, wide, rd, mask, mem } => {
                let m = self.amode(mem);
                let opc = if pd { 0x2D } else { 0x2C };
                enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, wide, opc, h(rd), h(mask), m);
            }
            MInst::VexMaskStore { pd, wide, rs, mask, mem } => {
                let m = self.amode(mem);
                let opc = if pd { 0x2F } else { 0x2E };
                enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, wide, opc, h(rs), h(mask), m);
            }
            MInst::Vpdpbusd { wide, rd, acc, rn, rm } => {
                let (d, a, n, m) = (h(rd), h(acc), h(rn), h(rm));
                let copy = if wide { Self::vmovaps256 } else { Self::movaps };
                // Sources are not interchangeable: n's bytes are unsigned,
                // m's are signed. An aliased output may not clobber either.
                let dst = if d != a && (d == n || d == m) {
                    self.xscratch_mask = None;
                    self.frame.xscratch
                } else {
                    d
                };
                copy(self, dst, a);
                enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, false, wide, 0x50, dst, n, m);
                copy(self, d, dst);
            }
            MInst::Fma { op, kind, rd, ra, rb, rc } => {
                let (d, a, b, c) = (h(rd), h(ra), h(rb), h(rc));
                let (w, l, scalar) = match kind {
                    FmaKind::Ss => (false, false, true),
                    FmaKind::Sd => (true, false, true),
                    FmaKind::Ps128 => (false, false, false),
                    FmaKind::Pd128 => (true, false, false),
                    FmaKind::Ps256 => (false, true, false),
                    FmaKind::Pd256 => (true, true, false),
                };
                let low = match (op, scalar) {
                    (FmaOp::Fmadd, false) => 0x08,
                    (FmaOp::Fmadd, true) => 0x09,
                    (FmaOp::Fmsub, false) => 0x0A,
                    (FmaOp::Fmsub, true) => 0x0B,
                    (FmaOp::Fnmadd, false) => 0x0C,
                    (FmaOp::Fnmadd, true) => 0x0D,
                    (FmaOp::Fnmsub, false) => 0x0E,
                    (FmaOp::Fnmsub, true) => 0x0F,
                    (FmaOp::Fmaddsub, false) => 0x06,
                    (FmaOp::Fmsubadd, false) => 0x07,
                    _ => unreachable!("fmaddsub/fmsubadd are packed-only"),
                };
                let (form, vvvv, rm) = if d == c {
                    (0xB0, a, b)
                } else if d == b {
                    (0xA0, a, c)
                } else if d == a {
                    (0x90, c, b)
                } else {
                    if l {
                        self.vmovaps256(d, c);
                    } else {
                        self.movaps(d, c);
                    }
                    (0xB0, a, b)
                };
                enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, w, l, form | low, d, vvvv, rm);
            }
            MInst::VAlu { op, comm, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if self.frame.avx && matches!(vex128_kind(op), Some(Vex128Kind::V3 | Vex128Kind::V2MemOnly)) {
                    self.sse3(op, d, n, m);
                } else if d == m && d != n && comm {
                    self.sse(op, d, n);
                } else {
                    self.two_addr_x(d, n, d == m, |me, d| me.sse(op, d, m));
                }
            }
            MInst::VAluImm { op, rd, rn, rm, imm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, d, n, m);
                    self.b(imm);
                } else {
                    self.two_addr_x(d, n, d == m, |me, d| {
                        me.sse(op, d, m);
                        me.b(imm);
                    });
                }
            }
            MInst::Sha256Rnds2 { rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr_x(d, n, d == m || d == hw(xmm(0)), |me, dst| {
                    me.sse(sse::SHA256RNDS2, dst, m);
                });
            }
            MInst::EvexUnMem { op, ll, rd, mem } => {
                let m = self.amode(mem);
                self.evex_mem(op, ll, h5(rd), m);
            }
            MInst::EvexBinMem { op, ll, rd, rn, mem } => {
                let m = self.amode(mem);
                self.evex_enc(op, EvexArgs { ll, reg: h5(rd), vvvv: h5(rn), rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm: 0 });
            }
            MInst::EvexTernMem { op, ll, rd, ra, rb, mem, bcst, imm } => {
                let m = self.amode(mem);
                let (d, mut a, mut b) = (h5(rd), h5(ra), h5(rb));
                let (mut out, mut imm) = (d, imm);
                if d != a && d == b {
                    if crate::inst::is_ternlog(op) {
                        std::mem::swap(&mut a, &mut b);
                        imm = crate::inst::tern_permute(imm, [1, 0, 2]);
                    } else {
                        // A dot product cannot overwrite a factor with the
                        // accumulator. Preserve source order and use scratch.
                        self.xscratch_mask = None;
                        out = self.frame.xscratch;
                    }
                }
                if out != a {
                    self.evex_rr(&evex::VMOVDQA64, ll, out, a, a, 0, Mask::NONE);
                }
                self.evex_enc(op, EvexArgs { ll, reg: out, vvvv: b, rm: RegMem::Mem(m), mask: Mask::NONE, bcst, imm });
                if out != d {
                    self.evex_rr(&evex::VMOVDQA64, ll, d, out, out, 0, Mask::NONE);
                }
            }
            MInst::VAluMem { op, rd, rn, mem } => {
                let m = self.amode(mem);
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_m3(op, h(rd), h(rn), m);
                } else {
                    self.two_addr_x(h(rd), h(rn), false, |me, d| { me.sse_m(op, d, m); });
                }
            }
            MInst::VAluPool { op, rd, rn, bits, size } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_pool3(op, h(rd), h(rn), u128::from(bits), u32::from(size));
                } else {
                    self.two_addr_x(h(rd), h(rn), false, |me, d| me.sse_pool(op, d, u128::from(bits), u32::from(size)));
                }
            }
            MInst::VAluPoolV { op, rd, rn, bits, wide } => {
                let lo = u128::from(bits[0]) | u128::from(bits[1]) << 64;
                if wide {
                    let (map, pp, w, opc) = op.to_vex().expect("VAluPoolV op has VEX map");
                    let idx = intern_literal256(self.pool, lo, lo, 32);
                    let at = enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), Mem::rip());
                    self.pool_fix.push((at as u32, idx));
                } else if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_pool3(op, h(rd), h(rn), lo, 16);
                } else {
                    // The legacy encoding faults on an unaligned operand: a
                    // 16-byte literal is 16-byte aligned (`Constant::align`).
                    self.two_addr_x(h(rd), h(rn), false, |me, d| me.sse_pool(op, d, lo, 16));
                }
            }
            MInst::VexAluPool256 { op, rd, rn, idx } => {
                let bits = self.consts256[idx as usize];
                let half = |k: usize| u128::from(bits[2 * k]) | u128::from(bits[2 * k + 1]) << 64;
                let idx = intern_literal256(self.pool, half(0), half(1), 32);
                let at = if up(rd) || up(rn) {
                    let e = crate::upper::alu(op).expect("an upper register only where the op has an `EVEX` twin");
                    let rm = RegMem::Mem(Mem::rip());
                    self.evex_enc(e, EvexArgs { ll: VecLen::L256, reg: h5(rd), vvvv: h5(rn), rm, mask: Mask::NONE, bcst: false, imm: 0 })
                } else {
                    let (map, pp, w, opc) = op.to_vex().expect("VexAluPool256 op has a VEX map");
                    enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), Mem::rip())
                };
                self.pool_fix.push((at as u32, idx));
            }
            MInst::VUn { op, rd, rn } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, h(rd), h(rn), h(rn));
                } else {
                    self.sse(op, h(rd), h(rn));
                }
            }
            MInst::VUnMem { op, rd, mem } => {
                let m = self.amode(mem);
                self.sse_m(op, h(rd), m);
            }
            MInst::VUnImm { op, rd, rn, imm } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, h(rd), h(rn), h(rn));
                } else {
                    self.sse(op, h(rd), h(rn));
                }
                self.b(imm);
            }
            MInst::VShiftImm { op, ext, rd, rn, amt } => {
                self.vshift_imm(op, ext, h(rd), h(rn), amt);
            }
            MInst::VInsr { size, rd, rn, rm, lane } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                let op = match size {
                    0 => sse::PINSRB,
                    1 => sse::PINSRW,
                    _ => sse::PINSRD,
                };
                if self.frame.avx {
                    let (map, pp, _, opc) = op.to_vex().expect("PINSR op has VEX map");
                    enc::vex_rr(self.code, map, pp, size == 3, false, opc, d, n, m);
                    self.b(lane);
                } else {
                    self.two_addr_x(d, n, false, |me, d| {
                        enc::rr(me.code, op.pfx(), size == 3, op.opc(), d, m, 0);
                        me.b(lane);
                    });
                }
            }
            MInst::VExtr { size, rd, rn, lane } => {
                let (d, n) = (h(rd), h(rn));
                if lane == 0 && size >= 2 {
                    self.movdq_from_xmm(size == 3, n, d);
                } else if self.frame.avx {
                    match size {
                        0 => enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, false, 0x14, n, 0, d),
                        1 => enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, false, 0xC5, d, 0, n),
                        _ => enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, size == 3, false, 0x16, n, 0, d),
                    }
                    self.b(lane);
                } else {
                    let op = match size {
                        0 => sse::PEXTRB,
                        1 => sse::PEXTRW,
                        _ => sse::PEXTRD,
                    };
                    enc::rr(self.code, op.pfx(), size == 3, op.opc(), n, d, 0);
                    self.b(lane);
                }
            }
            MInst::VExtrHiF64 { rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                if d == n {
                    self.sse(sse::UNPCKHPD, d, d);
                } else if self.frame.avx {
                    self.sse3(sse::MOVHLPS, d, n, n);
                } else {
                    // `movhlps` keeps the high half of `d`: zero it first, or
                    // the extract waits for whatever last wrote `d` (in a
                    // loop, often the previous iteration's `divsd`).
                    self.sse(sse::XORPS, d, d);
                    self.sse(sse::MOVHLPS, d, n);
                }
            }
            MInst::VMovmsk { op, rd, rn } => self.sse(op, h(rd), h(rn)),
            MInst::FNegAbs { abs, sz, rd, rn } => {
                self.sign_mask(sz, abs);
                let op = if abs { sse::ANDPS } else { sse::XORPS };
                let (d, n) = (h(rd), h(rn));
                self.movaps(d, n);
                self.sse(op, d, self.frame.xscratch);
            }
            MInst::FCopysign { sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.sign_mask(sz, false);
                self.xscratch_mask = None;
                self.movaps(d, self.frame.xscratch);
                self.sse(sse::ANDPS, d, m);
                self.sse(sse::ANDNPS, self.frame.xscratch, n);
                self.sse(sse::ORPS, d, self.frame.xscratch);
            }
            MInst::FMinMax { max, any_zero, sz, rd, rn, rm } => {
                self.xscratch_mask = None;
                let (d, a, b) = (h(rd), h(rn), h(rm));
                let (cmp, sub) = match sz {
                    FSz::H => unreachable!("f16 minmax is promoted to f32"),
                    FSz::S => (sse::UCOMISS, sse::SUBSS),
                    FSz::D => (sse::UCOMISD, sse::SUBSD),
                };
                self.sse(cmp, a, b);
                if !self.cold && self.allow_cold_stubs && !self.in_pre_prologue {
                    let (ord, short) = self.branch_ord(NONE);
                    let jp_fixup = self.fixups.len();
                    if short {
                        self.b(0x70 + Cc::P.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Rel8);
                    } else {
                        self.b(0x0F);
                        self.b(0x80 + Cc::P.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
                    }
                    self.fminmax_ordered(max, any_zero, sz, d, a, b);
                    let resume_off = self.pos();
                    self.fminmax_stubs.push(FMinMaxStub { sz, d, a, b, jp_fixup, resume_off, loc: self.cur_row });
                } else {
                    let nan = self.jcc8(Cc::P);
                    self.fminmax_ordered(max, any_zero, sz, d, a, b);
                    let done = self.jmp8();
                    // A NaN operand: the other one; of two NaNs the first,
                    // quieted, as the vector form and the reference do
                    // (`a - 0` is `a`, quieted if it is a NaN).
                    self.bind8(nan);
                    self.sse(cmp, b, b);
                    self.movaps(d, b);
                    let done2 = self.jcc8(Cc::Np);
                    self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
                    self.movaps(d, a);
                    self.sse(sub, d, self.frame.xscratch);
                    self.bind8(done);
                    self.bind8(done2);
                }
            }
            MInst::FRoundAway { sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                self.sign_mask(sz, false);
                self.xscratch_mask = None;
                self.sse(sse::ANDPS, self.frame.xscratch, n);
                let (c, add, round) = match sz {
                    FSz::H => unreachable!("f16 round is promoted to f32"),
                    FSz::S => (0x3EFF_FFFFu64, sse::ADDSS, sse::ROUNDSS),
                    FSz::D => (0x3FDF_FFFF_FFFF_FFFFu64, sse::ADDSD, sse::ROUNDSD),
                };
                self.fconst(sz, d, c);
                self.sse(sse::ORPS, d, self.frame.xscratch);
                self.sse(add, d, n);
                self.sse(round, d, d);
                self.b(0x0B);
            }
            MInst::FCmp { sz, rn, rm } => {
                let opc = match sz {
                    FSz::S => sse::UCOMISS,
                    FSz::D => sse::UCOMISD,
                    FSz::H => unreachable!("f16 comparisons lower through f32"),
                };
                self.sse(opc, h(rn), h(rm));
            }
            MInst::FCmpMem { sz, rn, mem } => {
                let m = self.amode(mem);
                let opc = match sz {
                    FSz::S => sse::UCOMISS,
                    FSz::D => sse::UCOMISD,
                    FSz::H => unreachable!("f16 comparisons lower through f32"),
                };
                self.sse_m(opc, h(rn), m);
            }
            MInst::IntToF { isz, fsz, rd, rn } => {
                let d = h(rd);
                self.sse(sse::XORPS, d, d);
                self.cvtsi2f(isz, fsz, d, h(rn));
            }
            MInst::U64ToF { fsz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                self.sse(sse::XORPS, d, d);
                self.test_rr(Sz::Q, n, n);
                if self.allow_cold_stubs && !self.in_pre_prologue {
                    let (ord, short) = self.branch_ord(NONE);
                    let js_fixup = self.fixups.len();
                    if short {
                        self.b(0x70 + Cc::S.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Rel8);
                    } else {
                        self.b(0x0F);
                        self.b(0x80 + Cc::S.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
                    }
                    self.cvtsi2f(Sz::Q, fsz, d, n);
                    let resume_off = self.pos();
                    self.u64tof_stubs.push(U64ToFStub { fsz, d, n, js_fixup, resume_off, loc: self.cur_row });
                } else {
                    let big = self.jcc8(Cc::S);
                    self.cvtsi2f(Sz::Q, fsz, d, n);
                    let done = self.jmp8();
                    self.bind8(big);
                    self.emit_u64tof_slow_path(fsz, d, n);
                    self.bind8(done);
                }
            }
            MInst::FToInt { signed, isz, fsz, rd, rn } => {
                self.xscratch_mask = None;
                self.f_to_int(signed, isz, fsz, h(rd), h(rn));
            }
            MInst::CvtFToSi { truncate, isz, fsz, rd, rn } => self.cvtf2si(truncate, isz, fsz, h(rd), h(rn)),
            MInst::GprToXmm { sz, rd, rn } => {
                if sz == Sz::W {
                    enc::rr(self.code, 0, false, 0x0FB7, R11H, h(rn), 0);
                    self.movdq_to_xmm(false, h(rd), R11H);
                } else {
                    self.movdq_to_xmm(sz == Sz::Q, h(rd), h(rn));
                }
            }
            MInst::XmmToGpr { sz, rd, rn } => {
                if sz == Sz::W {
                    self.movdq_from_xmm(false, h(rn), h(rd));
                    enc::rr(self.code, 0, false, 0x0FB7, h(rd), h(rd), 0);
                } else {
                    self.movdq_from_xmm(sz == Sz::Q, h(rn), h(rd));
                }
            }
            MInst::F16Cvt { kind, rd, rn } => self.f16_cvt(kind, h(rd), h(rn)),

            MInst::LockCmpxchg { sz, mem, rnew } => {
                let m = self.amode(mem);
                self.lock_cmpxchg(sz, m, h(rnew));
            }
            MInst::LockXadd { sz, sub, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                if sub {
                    enc::rr(self.code, 0, true, 0xF7, 3, R11H, 0);
                }
                self.b(0xF0);
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x0FC0),
                    Sz::W => (0x66, 0x0FC1),
                    _ => (0, 0x0FC1),
                };
                enc::rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::Xchg { sz, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x86),
                    Sz::W => (0x66, 0x87),
                    _ => (0, 0x87),
                };
                enc::rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::AtomicRmwLoop { op, sz, mem, rs } => {
                let m = self.amode(mem);
                let s = h(rs);
                self.loadz(sz, 0, m);
                let top = self.code.len();
                self.mov_rr(Sz::Q, R11H, 0);
                let osz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                match op {
                    RmwOp::And => self.grp1_rr(4, osz, R11H, s),
                    RmwOp::Or => self.grp1_rr(1, osz, R11H, s),
                    RmwOp::Xor => self.grp1_rr(6, osz, R11H, s),
                    RmwOp::Nand => {
                        self.grp1_rr(4, osz, R11H, s);
                        enc::rr(self.code, 0, osz == Sz::Q, 0xF7, 2, R11H, 0);
                    }
                    RmwOp::Smin | RmwOp::Smax | RmwOp::Umin | RmwOp::Umax => {
                        self.grp1_rr(7, sz, R11H, s);
                        let cc = match op {
                            RmwOp::Smin => Cc::G,
                            RmwOp::Smax => Cc::L,
                            RmwOp::Umin => Cc::A,
                            _ => Cc::B,
                        };
                        self.cmov(osz, cc, R11H, s);
                    }
                }
                self.lock_cmpxchg(sz, m, R11H);
                self.jcc8_back(Cc::Ne, top);
            }
            // lock or qword ptr [rsp], 0 (clobbers EFLAGS; keeps_flags() is false).
            // Uses 8-byte width at [rsp] to match the 8-byte return address (avoiding
            // partial STLF stalls) without relying on a red zone (safe on Linux/macOS/Windows).
            MInst::SeqCstFence => self.code.extend_from_slice(&[0xF0, 0x48, 0x83, 0x0C, 0x24, 0x00]),
            MInst::Mfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xF0]),
            MInst::Lfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
            MInst::Sfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xF8]),

            MInst::SymbolAddr { rd, target, offset, got } => {
                let d = h(rd);
                if got {
                    let at = enc::rm(self.code, 0, true, 0x8B, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotPcRel32, target, 0);
                    if offset != 0 {
                        self.lea(Sz::Q, d, Mem::base(d, offset));
                    }
                } else {
                    let at = enc::rm(self.code, 0, true, 0x8D, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                }
            }
            MInst::TlsAddr { target, .. } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && !self.frame.win64 {
                    enc::vzeroupper(self.code);
                }
                self.unwind_barriers.push(self.pos());
                if self.frame.win64 {
                    // eax = module TLS slot, rcx = TEB.ThreadLocalStoragePointer.
                    let at = self.code.len() + 2;
                    self.code.extend_from_slice(&[0x8b, 0x05, 0, 0, 0, 0]);
                    self.reloc(at, RelocKind::X86PcRel32, RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex), 0);
                    self.code.extend_from_slice(&[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]);
                    self.code.extend_from_slice(&[0x48, 0x8b, 0x04, 0xc1]); // mov rax, [rcx+rax*8]
                    self.code.extend_from_slice(&[0x48, 0x8d, 0x80]); // lea rax, [rax+disp32]
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86SecRel32, target, 0);
                } else if !self.darwin {
                    // ELF general dynamic, in the fixed 16-byte form linkers
                    // relax to initial-exec or local-exec in executables:
                    //   data16 lea rdi, [rip + sym@TLSGD]
                    //   data16 data16 rex.W call __tls_get_addr@PLT
                    self.code.extend_from_slice(&[0x66, 0x48, 0x8D, 0x3D]);
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TlsGd, target, 0);
                    self.code.extend_from_slice(&[0x66, 0x66, 0x48, 0xE8]);
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr), 0);
                } else {
                    // mov rdi, [rip + sym@TLVP]; call [rdi]
                    let at = enc::rm(self.code, 0, true, 0x8B, 7, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86TlvPcRel32, target, 0);
                    enc::rm(self.code, 0, false, 0xFF, 2, Mem::base(7, 0), false);
                }
            }
            MInst::TlsExec { rd, target, initial } => {
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25, 0, 0, 0, 0]);
                if initial {
                    let at = enc::rm(self.code, 0, true, 0x03, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotTpOff32, target, 0);
                } else {
                    // lea rd, [rd + disp32]: always a 32-bit displacement for the relocation.
                    self.code.extend_from_slice(&[0x48 | (d >> 3) << 2 | d >> 3, 0x8D, 0x80 | (d & 7) << 3 | (d & 7)]);
                    if d & 7 == 4 {
                        self.code.push(0x24);
                    }
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TpOff32, target, 0);
                }
            }
            MInst::StackAddr { rd, slot, off } => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, h(rd), m);
            }

            MInst::Call { target, info } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    self.mov_ri(0, n as u64);
                }
                let start = self.pos();
                self.line_row(info);
                self.direct_call(target, info, 0x15);
                self.finish_call(start, self.infos[info as usize].nounwind);
            }
            // rbx is callee-saved and `cpuid` writes it: r8 keeps it.
            MInst::RawCall { kind: 0, win64_args, .. } => {
                self.unwind_barriers.push(self.pos());
                let (leaf, subleaf) = if win64_args { (RCX, RDX) } else { (RDI, RSI) };
                self.mov_rr(Sz::L, hw(RAX), hw(leaf));
                self.mov_rr(Sz::L, hw(RCX), hw(subleaf));
                self.code.extend_from_slice(&[
                0x49, 0x89, 0xD8, // mov r8, rbx
                0x0F, 0xA2, // cpuid
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE3, 0x20, // shl rbx, 32
                0x48, 0x09, 0xD8, // or rax, rbx
                0x89, 0xC9, // mov ecx, ecx
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xCA, // or rdx, rcx
                0x4C, 0x89, 0xC3, // mov rbx, r8
                ]);
            }
            MInst::RawCall { win64_args, .. } => {
                self.unwind_barriers.push(self.pos());
                if !win64_args { self.mov_rr(Sz::L, hw(RCX), hw(RDI)); }
                self.code.extend_from_slice(&[
                0x0F, 0x01, 0xD0, // xgetbv
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xD0, // or rax, rdx
                ]);
            }
            MInst::Asm { idx, .. } => {
                self.xscratch_mask = None;
                self.unwind_barriers.push(self.pos());
                let (r11_in, r11_out, xmm15_in, xmm15_out) = {
                    let b = &self.asm[idx as usize];
                    (b.r11_in, b.r11_out, b.xmm15_in, b.xmm15_out)
                };
                if let Some((slot, ty)) = r11_in {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    self.loadz(if ty == forge_ir::Type::I32 { Sz::L } else { Sz::Q }, R11H, m);
                }
                if let Some((slot, ty)) = xmm15_in {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    let op = match ty {
                        forge_ir::Type::F32 => sse::MOVSS,
                        forge_ir::Type::F64 => sse::MOVSD,
                        _ => sse::MOVUPS,
                    };
                    self.sse_m(op, hw(XMM15), m);
                }
                let blob = &self.asm[idx as usize];
                if blob.align > 1 {
                    // `place_aligned_asm` moves the code to its aligned offset in this room.
                    self.asm_pads.push((self.pos(), blob.align, blob.code.len() as u32));
                    write_nops(self.code, blob.align as usize - 1);
                }
                let start = self.code.len();
                self.code.extend_from_slice(&self.asm[idx as usize].code);
                for i in 0..self.asm[idx as usize].relocs.len() {
                    let r = self.asm[idx as usize].relocs[i];
                    self.reloc(start + r.offset as usize, r.kind, r.target, r.addend);
                }
                if let Some((slot, ty)) = r11_out {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    self.store(if ty == forge_ir::Type::I32 { Sz::L } else { Sz::Q }, R11H, m);
                }
                if let Some((slot, ty)) = xmm15_out {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    let op = match ty {
                        forge_ir::Type::F32 => sse::MOVSS_ST,
                        forge_ir::Type::F64 => sse::MOVSD_ST,
                        _ => sse::MOVUPS_ST,
                    };
                    self.sse_m(op, hw(XMM15), m);
                }
            }
            MInst::CallInd { rn, info } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let mut r = h(rn);
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    if r == 0 {
                        self.mov_rr(Sz::Q, R11H, 0);
                        r = R11H;
                    }
                    self.mov_ri(0, n as u64);
                }
                let start = self.pos();
                self.line_row(info);
                enc::rr(self.code, 0, false, 0xFF, 2, r, 0);
                self.finish_call(start, false);
            }
            MInst::Ret { info } => {
                let emit_vzero = self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm;
                if self.in_pre_prologue {
                    if emit_vzero {
                        enc::vzeroupper(self.code);
                    }
                    self.b(0xC3);
                    self.dead_end = self.pos();
                } else {
                    // One copy of a long epilogue: the returns after the first
                    // jump to it.
                    // A cold return can pay a taken branch as soon as even a
                    // rel32 jump is no longer than the complete restore and RET.
                    let min = if self.cold { 5 } else { SHARED_EPILOGUE_MIN };
                    if self.epilogue_at != NONE && self.epilogue_len >= min {
                        self.jmp_to(NONE, self.epilogue_at, self.epilogue_at);
                    } else {
                        let start = self.pos();
                        if emit_vzero {
                            enc::vzeroupper(self.code);
                        }
                        self.epilogue();
                        self.b(0xC3);
                        self.end_epilogue();
                        if self.epilogue_at == NONE {
                            self.epilogue_at = start;
                            self.epilogue_len = self.pos() - start;
                        }
                    }
                    self.dead_end = self.pos();
                }
            }
            MInst::TailCall { target, info } => {
                if self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                self.epilogue();
                self.direct_call(target, info, 0x25);
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::TailCallInd { rn, info } => {
                if self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let mut r = h(rn);
                if self.frame.needs_frame && (r == RBPH || self.frame.saved.iter().any(|&p| hw(p) == r)) {
                    self.mov_rr(Sz::Q, R11H, r);
                    r = R11H;
                }
                self.epilogue();
                enc::rr(self.code, 0, self.frame.win64, 0xFF, 4, r, 0);
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::TailCallIndMem { mem, info } => {
                if self.frame.needs_vzeroupper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let m = self.amode(mem);
                // The epilogue moves rsp and restores rbp and the saved
                // registers: an address made of those is read before it.
                let restored = |r: u8| r == RSPH || (self.frame.needs_frame && (r == RBPH || self.frame.saved.iter().any(|&p| hw(p) == r)));
                // The x64 unwinder takes a `jmp [mem]` ending a framed
                // epilogue only with ModRM mod=00: no displacement, and no
                // rbp/r13 base (whose mod=00 encoding means something else).
                let unwindable = !(self.frame.win64 && self.frame.needs_frame) || (m.disp == 0 && m.base & 7 != 5);
                if restored(m.base) || restored(m.index) || !unwindable {
                    enc::rm(self.code, 0, true, 0x8B, R11H, m, false);
                    self.epilogue();
                    enc::rr(self.code, 0, self.frame.win64, 0xFF, 4, R11H, 0);
                } else {
                    self.epilogue();
                    enc::rm(self.code, 0, self.frame.win64, 0xFF, 4, m, false);
                }
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::Jump { target } => {
                if forward[target as usize] == next {
                    self.num_insts -= 1;
                } else if let Some((test, cc, taken, not_taken)) = self.entry_test(forward[target as usize], next, forward) {
                    self.emit_inst(&test, NONE, forward, jt, false)?;
                    self.emit_cond_br(cc, taken, not_taken, next, forward);
                } else if let Some(k) = self.decoder_entry(forward[target as usize], next) {
                    self.decoder_entries[k].copied = true;
                    for ((start, end), next) in self.decoder_entries[k].tests {
                        for i in start..end {
                            self.scratch_busy = false;
                            self.xscratch_busy = false;
                            let inst = self.insts[i as usize];
                            // Only the branch at the end reads flags.
                            self.emit_inst(&inst, next, forward, jt, i + 2 == end)?;
                        }
                    }
                } else if let Some((start, end)) = self.join_test(forward[target as usize], next, forward) {
                    for i in start..end {
                        self.scratch_busy = false;
                        self.xscratch_busy = false;
                        let inst = self.insts[i as usize];
                        // Only the branch at the end reads flags.
                        self.emit_inst(&inst, next, forward, jt, i + 2 == end)?;
                    }
                } else {
                    self.jmp_label(target, forward);
                }
            }
            MInst::Invoke { normal, pad, catch, noreturn } => {
                self.call_sites.push((self.last_call.0, self.last_call.1, pad, catch));
                let after_call = self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.pos();
                self.last_call = (NONE, 0);
                if noreturn && after_call {
                    // The normal edge is never taken.
                    self.dead_end = self.pos();
                    self.num_insts -= 1;
                } else if forward[normal as usize] != next {
                    self.jmp_label(normal, forward);
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::CondBr { cc, taken, not_taken } => {
                self.emit_cond_br(cc, taken, not_taken, next, forward);
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                let (e, l, g) = (forward[eq as usize], forward[lt as usize], forward[gt as usize]);
                if e == l && l == g {
                    if e != next {
                        self.jmp_label(eq, forward);
                    }
                } else if l == g {
                    self.emit_cond_br(Cc::E, eq, lt, next, forward);
                } else if e == l {
                    self.emit_cond_br(Cc::Be, eq, gt, next, forward);
                } else if e == g {
                    self.emit_cond_br(Cc::Ae, eq, lt, next, forward);
                } else if l == next {
                    self.jcc_label(Cc::A, gt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                } else if g == next {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                } else if e == next {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::A, gt, forward);
                } else {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                    self.jmp_label(gt, forward);
                }
            }
            MInst::JumpTable { idx, tmp, start, len } => {
                let (i, t) = (h(idx), h(tmp));
                // lea r11, [rip + table] (patched locally or by an ELF relocation)
                let at = enc::rm(self.code, 0, true, 0x8D, R11H, Mem::rip(), false);
                // Sign-extend into tmp, keeping a live index intact.
                let (opcode, shift) = if self.short_tables { (0x0fbf, 1) } else { (0x63, 2) };
                enc::rm(self.code, 0, true, opcode, t, Mem { base: R11H, index: i, shift, disp: 0 }, false);
                self.grp1_rr(0, Sz::Q, t, R11H);
                enc::rr(self.code, 0, false, 0xFF, 4, t, 0);
                self.jt_tables.push((at as u32, start, len));
                self.dead_end = self.pos();
            }
            MInst::LoadTable { op, rd, idx, start, len } => {
                let (d, i) = (h(rd), h(idx));
                let base = if d == i { R11H } else { d };
                let at = enc::rm(self.code, 0, true, 0x8D, base, Mem::rip(), false);
                let values = &self.table_values[start as usize..(start + len) as usize];
                let width = op.bytes();
                push_value_table(self.value_tables, at as u32, values, width);
                self.load_reg(op, d, Mem { base, index: i, shift: width.trailing_zeros() as u8, disp: 0 });
            }
            MInst::Trap { after_noreturn, .. } => {
                // Nothing after a call that does not return (as LLVM does
                // for Rust): one instruction per panic site.
                if !(after_noreturn && self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.pos()) {
                    self.unwind_barriers.push(self.pos());
                    self.b(0x0F);
                    self.b(0x0B);
                } else {
                    self.num_insts -= 1;
                }
                self.dead_end = self.pos();
            }
            MInst::MemInline { kind, dst, src, len } => self.mem_inline(kind, h(dst), h(src), len as i32),
        }
        if matches!(
            *mi,
            MInst::Cmp { .. }
                | MInst::CmpImm { .. }
                | MInst::CmpMem { .. }
                | MInst::CmpMemImm { .. }
                | MInst::Test { .. }
                | MInst::TestImm { .. }
                | MInst::Alu { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
                | MInst::AluImm { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
                | MInst::AluMem { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
        ) && self.pos() > inst_start
        {
            self.last_fuse_start = inst_start;
            self.last_fuse_end = self.pos();
        }
        Ok(())
    }

    fn test_rr(&mut self, sz: Sz, a: u8, b: u8) {
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, 0x84, 3),
            Sz::W => (0x66, 0x85, 0),
            _ => (0, 0x85, 0),
        };
        enc::rr(self.code, pfx, sz == Sz::Q, opc, b, a, byte);
    }
    fn shift_cl(&mut self, op: ShOp, sz: Sz, d: u8) {
        match sz {
            Sz::B => enc::rr(self.code, 0, false, 0xD2, op as u8, d, 2),
            Sz::W => enc::rr(self.code, 0x66, false, 0xD3, op as u8, d, 0),
            _ => enc::rr(self.code, 0, sz == Sz::Q, 0xD3, op as u8, d, 0),
        }
    }
    fn shift_imm(&mut self, op: ShOp, sz: Sz, d: u8, amt: u8) {
        let opcode = if amt == 1 { 0xd0 } else { 0xc0 } + u32::from(sz != Sz::B);
        enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, op as u8, d, if sz == Sz::B { 2 } else { 0 });
        if amt != 1 {
            self.b(amt);
        }
    }
    fn cvtsi2f(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if self.frame.avx {
            let pp = match fsz {
                FSz::S => VexPp::PF3,
                FSz::D => VexPp::PF2,
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            };
            enc::vex_rr(self.code, VexMap::Of, pp, isz == Sz::Q, false, 0x2A, d, d, n);
            return;
        }
        let pfx = match fsz {
            FSz::S => 0xF3,
            FSz::D => 0xF2,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        enc::rr(self.code, pfx, isz == Sz::Q, 0x0F2A, d, n, 0);
    }
    /// cvt{,t}ss2si / cvt{,t}sd2si
    fn cvtf2si(&mut self, truncate: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if self.frame.avx {
            let opc = if truncate { 0x2C } else { 0x2D };
            let pp = match fsz {
                FSz::S => VexPp::PF3,
                FSz::D => VexPp::PF2,
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            };
            enc::vex_rr(self.code, VexMap::Of, pp, isz == Sz::Q, false, opc, d, 0, n);
            return;
        }
        let opc = if truncate { 0x0F2C } else { 0x0F2D };
        let pfx = match fsz {
            FSz::S => 0xF3,
            FSz::D => 0xF2,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        enc::rr(self.code, pfx, isz == Sz::Q, opc, d, n, 0);
    }
    /// cvttss2si / cvttsd2si
    fn cvttf2si(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        self.cvtf2si(true, isz, fsz, d, n);
    }
    fn lock_cmpxchg(&mut self, sz: Sz, m: Mem, r: u8) {
        self.b(0xF0);
        let (pfx, opc) = match sz {
            Sz::B => (0, 0x0FB0),
            Sz::W => (0x66, 0x0FB1),
            _ => (0, 0x0FB1),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc, r, m, sz == Sz::B);
    }

    /// Saturating float -> int conversion with NaN -> 0 (Rust `as`).
    fn f_to_int(&mut self, signed: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if !self.cold && self.allow_cold_stubs && !self.in_pre_prologue {
            let cc = if signed {
                self.cvttf2si(isz, fsz, d, n);
                self.grp1_ri(7, isz, d, 1);
                Cc::O
            } else if isz == Sz::L {
                self.cvttf2si(Sz::Q, fsz, d, n);
                self.mov_rr(Sz::L, R11H, d);
                self.grp1_rr(7, Sz::Q, R11H, d);
                Cc::Ne
            } else {
                self.cvttf2si(Sz::Q, fsz, d, n);
                self.test_rr(Sz::Q, d, d);
                Cc::S
            };
            let (ord, short) = self.branch_ord(NONE);
            let br_fixup = self.fixups.len();
            if short {
                self.b(0x70 + cc.enc());
                self.branch_field(NONE, NONE, ord, FixKind::Rel8);
            } else {
                self.b(0x0F);
                self.b(0x80 + cc.enc());
                self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
            }
            let resume_off = self.pos();
            self.ftoint_stubs.push(FToIntStub { signed, isz, fsz, d, n, br_fixup, resume_off, loc: self.cur_row });
            return;
        }
        let ucomis = match fsz {
            FSz::S => sse::UCOMISS,
            FSz::D => sse::UCOMISD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        if signed {
            self.cvttf2si(isz, fsz, d, n);
            // The "integer indefinite" result (INT_MIN) marks NaN/overflow.
            self.grp1_ri(7, isz, d, 1);
            let done = self.jcc8(Cc::No);
            self.sse(ucomis, n, n);
            let nan = self.jcc8(Cc::P);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, if isz == Sz::Q { i64::MAX as u64 } else { i32::MAX as u64 });
            let done3 = self.jmp8();
            self.bind8(nan);
            self.mov_ri(d, 0);
            self.bind8(done);
            self.bind8(done2);
            self.bind8(done3);
        } else if isz == Sz::L {
            self.cvttf2si(Sz::Q, fsz, d, n);
            self.mov_rr(Sz::L, R11H, d);
            self.grp1_rr(7, Sz::Q, R11H, d);
            let done = self.jcc8(Cc::E);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            self.mov_ri(d, 0);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, u32::MAX as u64);
            self.bind8(done);
            self.bind8(done2);
        } else {
            self.cvttf2si(Sz::Q, fsz, d, n);
            self.test_rr(Sz::Q, d, d);
            let done = self.jcc8(Cc::Ns);
            self.sse(ucomis, n, n);
            let zero = self.jcc8(Cc::P);
            // xscratch = n - 2^63
            match fsz {
                FSz::S => {
                    self.mov_ri(R11H, 0xDF00_0000);
                    self.movdq_to_xmm(false, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSS, self.frame.xscratch, n);
                    self.movdq_from_xmm(false, self.frame.xscratch, R11H);
                    self.test_rr(Sz::L, R11H, R11H);
                }
                FSz::D => {
                    self.mov_ri(R11H, 0xC3E0_0000_0000_0000);
                    self.movdq_to_xmm(true, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSD, self.frame.xscratch, n);
                    self.movdq_from_xmm(true, self.frame.xscratch, R11H);
                    self.test_rr(Sz::Q, R11H, R11H);
                }
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            }
            let zero2 = self.jcc8(Cc::S);
            self.cvttf2si(Sz::Q, fsz, d, self.frame.xscratch);
            self.test_rr(Sz::Q, d, d);
            let max = self.jcc8(Cc::S);
            // btc d, 63
            enc::rr(self.code, 0, true, 0x0FBA, 7, d, 0);
            self.b(63);
            let done2 = self.jmp8();
            self.bind8(max);
            self.mov_ri(d, u64::MAX);
            let done3 = self.jmp8();
            self.bind8(zero);
            self.bind8(zero2);
            self.mov_ri(d, 0);
            self.bind8(done);
            self.bind8(done2);
            self.bind8(done3);
        }
    }

    /// Software IEEE-754 scalar binary16 conversions (`HToS`, `SToH`, `DToH`).
    /// Uses only baseline x86-64 SSE2 + GPRs (`RAX`, `RCX`, `RDX`, `R11`).
    fn f16_cvt(&mut self, kind: F16CvtKind, d: u8, n: u8) {
        const RAXH: u8 = hw(RAX);
        const RCXH: u8 = hw(RCX);
        const RDXH: u8 = hw(RDX);
        match kind {
            F16CvtKind::HToS => {
                // eax = low 32 bits of rn
                self.movdq_from_xmm(false, n, RAXH);
                // edx = (eax & 0x8000) << 16  (f32 sign bit)
                self.mov_rr(Sz::L, RDXH, RAXH);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                self.shift_imm(ShOp::Shl, Sz::L, RDXH, 16);
                // eax = eax & 0x7fff  (exp + mant)
                self.grp1_ri(4, Sz::L, RAXH, 0x7fff);
                // cmp eax, 0x7c00; jae inf_or_nan
                self.grp1_ri(7, Sz::L, RAXH, 0x7c00);
                let inf_or_nan = self.jcc32(Cc::Ae);
                // cmp eax, 0x0400; jb sub_or_zero
                self.grp1_ri(7, Sz::L, RAXH, 0x0400);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: (eax << 13) + 0x3800_0000
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 13);
                self.grp1_ri(0, Sz::L, RAXH, 0x3800_0000u32 as i32);
                let done1 = self.jmp32();
                // Subnormal or zero
                self.bind32(sub_or_zero);
                self.test_rr(Sz::L, RAXH, RAXH);
                let done2 = self.jcc32(Cc::E);
                // bsr ecx, eax (0..=9)
                enc::rr(self.code, 0, false, 0x0FBD, RCXH, RAXH, 0);
                // r11d = (ecx + 103) << 23
                self.mov_rr(Sz::L, R11H, RCXH);
                self.grp1_ri(0, Sz::L, R11H, 103);
                self.shift_imm(ShOp::Shl, Sz::L, R11H, 23);
                // ecx = 23 - ecx (14..=23)
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 23);
                // eax = ((eax << cl) & 0x007f_ffff) | r11d
                self.shift_cl(ShOp::Shl, Sz::L, RAXH);
                self.grp1_ri(4, Sz::L, RAXH, 0x007f_ffff);
                self.grp1_rr(1, Sz::L, RAXH, R11H);
                let done3 = self.jmp32();
                // Inf or NaN: ((eax & 0x03ff) << 13) | 0x7f80_0000
                self.bind32(inf_or_nan);
                self.grp1_ri(4, Sz::L, RAXH, 0x03ff);
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 13);
                self.grp1_ri(1, Sz::L, RAXH, 0x7f80_0000u32 as i32);
                // Done: eax |= edx; movd d, eax
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
            F16CvtKind::SToH => {
                // eax = f32 bits
                self.movdq_from_xmm(false, n, RAXH);
                // edx = (eax >> 16) & 0x8000  (f16 sign bit)
                self.mov_rr(Sz::L, RDXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, RDXH, 16);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                // eax = abs = eax & 0x7fff_ffff
                self.grp1_ri(4, Sz::L, RAXH, 0x7fff_ffff);
                // ecx = exp = eax >> 23
                self.mov_rr(Sz::L, RCXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, RCXH, 23);
                // cmp ecx, 0xff; je inf_or_nan
                self.grp1_ri(7, Sz::L, RCXH, 0xff);
                let inf_or_nan = self.jcc32(Cc::E);
                // cmp ecx, 0x8f; jae overflow  (|x| >= 65536.0)
                self.grp1_ri(7, Sz::L, RCXH, 0x8f);
                let overflow = self.jcc32(Cc::Ae);
                // cmp ecx, 0x71; jb sub_or_zero  (|x| < 2^-14)
                self.grp1_ri(7, Sz::L, RCXH, 0x71);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: ((eax - 0x3800_0000) + ((eax >> 13) & 1) + 0x0fff) >> 13
                self.grp1_ri(5, Sz::L, RAXH, 0x3800_0000u32 as i32);
                self.mov_rr(Sz::L, R11H, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, R11H, 13);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                self.grp1_ri(0, Sz::L, RAXH, 0x0fff);
                self.shift_imm(ShOp::Shr, Sz::L, RAXH, 13);
                let done1 = self.jmp32();
                // Subnormal or underflow
                self.bind32(sub_or_zero);
                // cmp ecx, 0x66; jb underflow  (|x| < 2^-25)
                self.grp1_ri(7, Sz::L, RCXH, 0x66);
                let underflow = self.jcc32(Cc::B);
                // shift = 126 - exp (14..=24) in ecx
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 126);
                // mant = (eax & 0x007f_ffff) | 0x0080_0000
                self.grp1_ri(4, Sz::L, RAXH, 0x007f_ffff);
                self.grp1_ri(1, Sz::L, RAXH, 0x0080_0000);
                // q_lsb = (mant >> cl) & 1
                self.mov_rr(Sz::L, R11H, RAXH);
                self.shift_cl(ShOp::Shr, Sz::L, R11H);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                // half_minus_1 = ((1u32 << cl) >> 1) - 1
                self.mov_ri(R11H, 1);
                self.shift_cl(ShOp::Shl, Sz::L, R11H);
                self.shift_imm(ShOp::Shr, Sz::L, R11H, 1);
                self.grp1_ri(5, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                self.shift_cl(ShOp::Shr, Sz::L, RAXH);
                let done2 = self.jmp32();
                // Underflow -> 0
                self.bind32(underflow);
                self.grp1_rr(6, Sz::L, RAXH, RAXH);
                let done3 = self.jmp32();
                // Inf or NaN
                self.bind32(inf_or_nan);
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 9);
                let is_inf = self.jcc32(Cc::E);
                // NaN: quiet + top 9 payload bits
                self.shift_imm(ShOp::Shr, Sz::L, RAXH, 22);
                self.grp1_ri(1, Sz::L, RAXH, 0x7e00);
                let done4 = self.jmp32();
                // Overflow / Inf -> 0x7c00
                self.bind32(overflow);
                self.bind32(is_inf);
                self.mov_ri(RAXH, 0x7c00);
                // Done
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.bind32(done4);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
            F16CvtKind::DToH => {
                // rax = f64 bits
                self.movdq_from_xmm(true, n, RAXH);
                // edx = ((rax >> 48) & 0x8000)  (f16 sign bit)
                self.mov_rr(Sz::Q, RDXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, RDXH, 48);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                // rax = abs = rax & 0x7fff_ffff_ffff_ffff
                self.mov_ri(R11H, 0x7fff_ffff_ffff_ffff);
                self.grp1_rr(4, Sz::Q, RAXH, R11H);
                // rcx = exp = rax >> 52 (0..=2047)
                self.mov_rr(Sz::Q, RCXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, RCXH, 52);
                // cmp ecx, 0x7ff; je inf_or_nan
                self.grp1_ri(7, Sz::L, RCXH, 0x7ff);
                let inf_or_nan = self.jcc32(Cc::E);
                // cmp ecx, 0x40f; jae overflow  (|x| >= 65536.0)
                self.grp1_ri(7, Sz::L, RCXH, 0x40f);
                let overflow = self.jcc32(Cc::Ae);
                // cmp ecx, 0x3f1; jb sub_or_zero  (|x| < 2^-14)
                self.grp1_ri(7, Sz::L, RCXH, 0x3f1);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: ((rax - 0x3f00_0000_0000_0000) + ((rax >> 42) & 1) + 0x0000_01ff_ffff_ffff) >> 42
                self.mov_ri(R11H, 0x3f00_0000_0000_0000);
                self.grp1_rr(5, Sz::Q, RAXH, R11H);
                self.mov_rr(Sz::Q, R11H, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, R11H, 42);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.mov_ri(R11H, 0x0000_01ff_ffff_ffff);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.shift_imm(ShOp::Shr, Sz::Q, RAXH, 42);
                let done1 = self.jmp32();
                // Subnormal or underflow
                self.bind32(sub_or_zero);
                // cmp ecx, 0x3e6; jb underflow  (|x| < 2^-25)
                self.grp1_ri(7, Sz::L, RCXH, 0x3e6);
                let underflow = self.jcc32(Cc::B);
                // shift = 1051 - exp (43..=53) in ecx
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 1051);
                // mant = (rax & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
                self.mov_ri(R11H, 0x000f_ffff_ffff_ffff);
                self.grp1_rr(4, Sz::Q, RAXH, R11H);
                self.mov_ri(R11H, 0x0010_0000_0000_0000);
                self.grp1_rr(1, Sz::Q, RAXH, R11H);
                // q_lsb = (mant >> cl) & 1
                self.mov_rr(Sz::Q, R11H, RAXH);
                self.shift_cl(ShOp::Shr, Sz::Q, R11H);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                // half_minus_1 = ((1u64 << cl) >> 1) - 1
                self.mov_ri(R11H, 1);
                self.shift_cl(ShOp::Shl, Sz::Q, R11H);
                self.shift_imm(ShOp::Shr, Sz::Q, R11H, 1);
                self.grp1_ri(5, Sz::Q, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.shift_cl(ShOp::Shr, Sz::Q, RAXH);
                let done2 = self.jmp32();
                // Underflow -> 0
                self.bind32(underflow);
                self.grp1_rr(6, Sz::L, RAXH, RAXH);
                let done3 = self.jmp32();
                // Inf or NaN
                self.bind32(inf_or_nan);
                self.shift_imm(ShOp::Shl, Sz::Q, RAXH, 12);
                let is_inf = self.jcc32(Cc::E);
                // NaN: quiet + top 9 payload bits
                self.shift_imm(ShOp::Shr, Sz::Q, RAXH, 54);
                self.grp1_ri(1, Sz::L, RAXH, 0x7e00);
                let done4 = self.jmp32();
                // Overflow / Inf -> 0x7c00
                self.bind32(overflow);
                self.bind32(is_inf);
                self.mov_ri(RAXH, 0x7c00);
                // Done
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.bind32(done4);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
        }
    }

    fn mem_inline(&mut self, kind: MemKind, dst: u8, src: u8, len: i32) {
        self.xscratch_mask = None;
        let d = |off: i32| Mem::base(dst, off);
        let s = |off: i32| Mem::base(src, off);
        match kind {
            MemKind::Copy => {
                // Chunks of the widest vector the function already holds
                // (`copy_chunk`) and narrower ones down to 16 bytes, then
                // one 16-byte chunk overlapping the one before.
                let x = self.frame.xscratch;
                let chunk = |me: &mut Self, w: i32, off: i32| match w {
                    64 => {
                        me.vmovdqu512_ld(x, s(off));
                        me.vmovdqu512_st(x, d(off));
                    }
                    32 => {
                        me.vmovups256_ld(x, s(off));
                        me.vmovups256_st(x, d(off));
                    }
                    _ => {
                        me.sse_m(sse::MOVUPS, x, s(off));
                        me.sse_m(sse::MOVUPS_ST, x, d(off));
                    }
                };
                let widest = copy_chunk(self.frame.ymm, self.frame.zmm) as i32;
                let mut off = 0;
                for w in [64, 32, 16] {
                    while w <= widest && len - off >= w {
                        chunk(self, w, off);
                        off += w;
                    }
                }
                let rem = len - off;
                if rem == 0 {
                    return;
                }
                if len >= 16 {
                    chunk(self, 16, len - 16);
                    return;
                }
                let sz = if rem >= 8 {
                    Sz::Q
                } else if rem >= 4 {
                    Sz::L
                } else if rem >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.loadz(sz, R11H, s(off));
                self.store(sz, R11H, d(off));
                if rem > n {
                    self.loadz(sz, R11H, s(len - n));
                    self.store(sz, R11H, d(len - n));
                }
            }
            MemKind::Move => {
                // Everything is read before anything is written.
                if len == 16 {
                    self.sse_m(sse::MOVUPS, self.frame.xscratch, s(0));
                    self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(0));
                } else if len >= 8 {
                    self.loadz(Sz::Q, R11H, s(0));
                    self.movq_load(self.frame.xscratch, s(len - 8));
                    self.store(Sz::Q, R11H, d(0));
                    self.movq_store(self.frame.xscratch, d(len - 8));
                } else if len >= 4 {
                    self.loadz(Sz::L, R11H, s(0));
                    self.movd_load(self.frame.xscratch, s(len - 4));
                    self.store(Sz::L, R11H, d(0));
                    self.movd_store(self.frame.xscratch, d(len - 4));
                } else {
                    let sz = if len == 2 { Sz::W } else { Sz::B };
                    self.loadz(sz, R11H, s(0));
                    self.store(sz, R11H, d(0));
                }
            }
            MemKind::Set => {
                if len >= 16 {
                    self.movdq_to_xmm(true, self.frame.xscratch, src);
                    self.sse(sse::PUNPCKLQDQ, self.frame.xscratch, self.frame.xscratch);
                    let mut off = 0;
                    while len - off >= 16 {
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(off));
                        off += 16;
                    }
                    if off < len {
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(len - 16));
                    }
                    return;
                }
                let sz = if len >= 8 {
                    Sz::Q
                } else if len >= 4 {
                    Sz::L
                } else if len >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.store(sz, src, d(0));
                if len > n {
                    self.store(sz, src, d(len - n));
                }
            }
        }
    }
}

/// Encodes one instruction whose operands are all physical registers, as it
/// would be emitted in a frameless function (no stack slots; calls and
/// literal-pool constants get zero displacements). For encoding tests.
/// `flags_live`: the condition flags are read after the instruction.
pub fn encode_inst(mi: &MInst, flags_live: bool) -> Result<Vec<u8>, CodegenError> {
    encode_inst_with(mi, flags_live, crate::X86Features::default(), false)
}

/// Like [`encode_inst`], with AVX / AVX2 / YMM feature flags enabled.
pub fn encode_inst_avx(mi: &MInst, flags_live: bool, avx2: bool, ymm: bool) -> Result<Vec<u8>, CodegenError> {
    encode_inst_with(mi, flags_live, crate::X86Features { avx: true, avx2, ..Default::default() }, ymm)
}

fn encode_inst_with(mi: &MInst, flags_live: bool, features: crate::X86Features, ymm: bool) -> Result<Vec<u8>, CodegenError> {
    let frame = Frame {
        win64: false,
        win64_abi: false,
        msvc: false,
        avx: features.avx,
        avx2: features.avx2,
        ymm,
        zmm: features.avx512f,
        features,
        needs_vzeroupper: false,
        xscratch: 15,
        needs_frame: false,
        fp: false,
        fp_bias: 0,
        saved: Vec::new(),
        saved_xmm: Vec::new(),
        locals: 0,
        realign: 0,
        spill_off: Vec::new(),
        funclet: false,
        parent_slots: Vec::new(),
        unwind_help: None,
    };
    let infos = [CallInfo::default()];
    let (mut code, mut fixups, mut relocs, mut pool, mut pool_fix) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut lines = Vec::new();
    let mut prologue_end = 0;
    let mut em = Emitter {
        seh_record: &mut Vec::new(),
        prologue_end: &mut prologue_end,
        cfi_rows: &mut Vec::new(),
        insts: std::slice::from_ref(mi),
        infos: &infos,
        asm: &[],
        call_locs: &[],
        inst_locs: &[],
        cur_row: 0,
        lines: &mut lines,
        remat_def: &[],
        table_values: &[],
        short_tables: false,
        consts512: &[],
        consts256: &[],
        value_tables: &mut Vec::new(),
        jt_tables: &mut Vec::new(),
        code: &mut code,
        fixups: &mut fixups,
        relocs: &mut relocs,
        pool: &mut pool,
        pool_fix: &mut pool_fix,
        unwind_barriers: &mut Vec::new(),
        call_offs: &mut Vec::new(),
        asm_pads: &mut Vec::new(),
        frame: &frame,
        slot_off: &[],
        bound: vec![NONE; 4],
        scratch_busy: false,
        gap_flags_live: true,
        xscratch_busy: false,
        xscratch_mask: None,
        vpermb_mask: None,
        compress_mask: None,
        rsp_bias: 0,
        num_insts: 0,
        darwin: true,
        last_call: (NONE, 0),
        call_sites: Vec::new(),
        short_br: &[],
        br_ord: 0,
        trap_at: NONE,
        epilogue_at: NONE,
        epilogue_len: 0,
        cold: false,
        cur_src_block: NONE,
        dead_end: NONE,
        setcc_zeroed: false,
        in_pre_prologue: false,
        loop_header_of: &mut [],
        label_falls_in: &mut [],
        loop_of: &[],
        loop_parent: &[],
        u64tof_stubs: Vec::new(),
        fminmax_stubs: Vec::new(),
        ftoint_stubs: Vec::new(),
        allow_cold_stubs: false,
        entry_tests: &[],
        join_tests: &[],
        loop_tops: &[],
        decoder_entries: &mut [],
        last_fuse_start: NONE,
        last_fuse_end: NONE,
    };
    em.emit_inst(mi, 0, &[0, 1, 2, 3], &[], flags_live)?;
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::VReg;

    /// AVX-512 with IFMA, VL, BW and VBMI, as dalek's IFMA and byte-permute
    /// backends compile.
    fn encode_evex(mi: &MInst) -> Vec<u8> {
        let features = crate::X86Features {
            avx: true,
            avx2: true,
            fma: true,
            avx512f: true,
            avx512vl: true,
            avx512bw: true,
            avx512ifma: true,
            avx512vbmi: true,
            ..Default::default()
        };
        encode_inst_with(mi, false, features, true).unwrap()
    }

    /// On random code, the dead definitions are those found by walking every
    /// block again in each round, with sets of live registers computed anew.
    #[test]
    fn dead_definitions_are_those_a_walk_of_every_block_finds() {
        use crate::regs::{RBX, RCX, RDX, caller_saved};
        use forge_codegen::{Edit, PRegSet};
        /// The registers live into `insts`, `live` those after them. `mark`:
        /// what defines a dead register goes, and reads nothing.
        fn walk(lc: &LowerCtx, edits: &[Edit], insts: std::ops::Range<u32>, mut live: u32, dead: &mut [bool], mark: bool) -> u32 {
            let bit = |p: PReg| if is_ra_preg(p) { 1u32 << p.0 } else { 0 };
            for i in insts.rev() {
                let mut mi = lc.insts[i as usize];
                dead[i as usize] |= mark && dead_def_reg(mi).is_some_and(|p| live & bit(p) == 0);
                if !dead[i as usize] {
                    let (mut reads, mut writes) = (0, 0);
                    mi.visit_operands(&lc.call_infos, &mut |r, k| {
                        *(if k == OperandKind::Use { &mut reads } else { &mut writes }) |= bit(r.to_preg());
                    });
                    if let Some(clobbers) = mi.clobbers(&lc.call_infos) {
                        clobbers.iter().for_each(|p| writes |= bit(p));
                    }
                    live = live & !writes | reads;
                }
                for e in edits.iter().rev().filter(|e| e.gap == i) {
                    if let Loc::Reg(p) = e.to {
                        live &= !bit(p);
                    }
                    if let Loc::Reg(p) = e.from {
                        live |= bit(p);
                    }
                }
            }
            live
        }

        let mut seed = 1u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut rounds = [0; 5];
        for case in 0..4000 {
            // Half of the functions only branch to later blocks.
            let (n, ahead) = (1 + below(7), case % 2 == 0);
            let mut lc = LowerCtx::default();
            lc.num_mblock_ids = n as u32;
            let mut ec = EmitCtx { tails_from: NONE, ..Default::default() };
            // 0: what `ret` returns; 1: a call.
            lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(RAX), ..Default::default() });
            lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(RCX), clobbers: caller_saved(), ..Default::default() });
            for id in 0..n {
                let start = lc.insts.len() as u32;
                for _ in 0..below(6) {
                    let [rd, rn] = [0; 2].map(|_| Reg::preg([RAX, RCX, RDX, RBX][below(4)]));
                    let mem = AMode::Base { base: rn, disp: 8 };
                    lc.insts.push(match below(12) {
                        0 | 1 => MInst::MovImm { sz: Sz::Q, rd, value: 7 },
                        2..=6 => MInst::Mov { rd, rm: rn },
                        7..=9 => MInst::Lea { sz: Sz::Q, rd, mem },
                        10 => MInst::AluMemReg { sz: Sz::Q, op: AluOp::Add, mem, rs: rd },
                        _ => MInst::Call { target: RelocTarget::LibCall(forge_codegen::LibCall::Memcpy), info: 1 },
                    });
                }
                let [taken, not_taken] = [0; 2].map(|_| if ahead { (id + 1 + below(2)).min(n - 1) } else { below(n) } as u32);
                match below(7) {
                    _ if ahead && id + 1 == n => lc.insts.push(MInst::Ret { info: 0 }),
                    0 | 1 => lc.insts.push(MInst::Jump { target: taken }),
                    2..=4 => lc.insts.push(MInst::CondBr { cc: Cc::E, taken, not_taken }),
                    5 => lc.insts.push(MInst::Ret { info: 0 }),
                    // Falls into the next block.
                    _ => {}
                }
                let end = lc.insts.len() as u32;
                lc.mblocks.push(MBlock { id: id as u32, start, end, ..Default::default() });
                for gap in (start..end).filter(|_| below(6) == 0).collect::<Vec<_>>() {
                    let [from, to] = [0; 2].map(|_| [Loc::Reg(RAX), Loc::Reg(RCX), Loc::Reg(RDX), Loc::Reg(RBX), Loc::Stack(0)][below(5)]);
                    ec.ra_out.edits.push(Edit { gap, from, to, class: RegClass::Int });
                }
            }
            lc.emit_seq = (0..n as u32).collect();
            for k in (2..n).rev().filter(|_| !ahead) {
                lc.emit_seq.swap(k, 1 + below(k));
            }
            compute_forwarding(&lc, &mut ec);
            compute_dead_insts(&lc, &mut ec);

            let edits = &ec.ra_out.edits;
            let seq: Vec<usize> = lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || ec.forward[li] == li as u32).collect();
            let range = |li: usize| lc.mblocks[li].start..lc.mblocks[li].end;
            let live_out = |k: usize, live_in: &[u32]| {
                let to = |t: u32| if seq.contains(&(ec.forward[t as usize] as usize)) { live_in[ec.forward[t as usize] as usize] } else { 0 };
                match range(seq[k]).last().map(|i| lc.insts[i as usize]) {
                    None | Some(MInst::Ret { .. }) => 0,
                    Some(MInst::Jump { target }) => to(target),
                    Some(MInst::CondBr { taken, not_taken, .. }) => to(taken) | to(not_taken),
                    Some(_) => seq.get(k + 1).map_or(0, |&li| live_in[li]),
                }
            };
            let mut dead = vec![false; lc.insts.len()];
            let mut round = 0;
            while round < 4 {
                let mut live_in = vec![0; n];
                loop {
                    let before = live_in.clone();
                    for (k, &li) in seq.iter().enumerate() {
                        live_in[li] = walk(&lc, edits, range(li), live_out(k, &live_in), &mut dead, false);
                    }
                    if live_in == before {
                        break;
                    }
                }
                let before = dead.clone();
                for (k, &li) in seq.iter().enumerate() {
                    walk(&lc, edits, range(li), live_out(k, &live_in), &mut dead, true);
                }
                if dead == before {
                    break;
                }
                round += 1;
            }
            rounds[round] += 1;
            assert_eq!(ec.dead_inst, dead, "{:?}\n{:?}\n{:?}\n{edits:?}", lc.insts, lc.mblocks, lc.emit_seq);
        }
        assert!(rounds.iter().all(|&n| n > 0), "{rounds:?}");
    }

    /// `op rd, rn, rm` (`op rd, rm` without a `vvvv` operand).
    fn evex_bytes(op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8) -> Vec<u8> {
        assert!(matches!(op.form.dst, evex::Dst::Reg));
        let vvvv = if op.form.vvvv.is_some() { rn } else { 0 };
        let mut code = Vec::new();
        op.encode(&mut code, evex::EvexArgs { ll, reg: rd, vvvv, rm: RegMem::Reg(rm), mask: Mask::NONE, bcst: false, imm });
        code
    }

    /// `vpternlog` whose destination holds its second or third input reads
    /// that input from the destination, its truth table permuted: one
    /// instruction. `vpmadd52luq` there (its accumulator elsewhere) goes
    /// through the scratch register: its inputs do not commute with it.
    #[test]
    fn evex_ternary_reads_the_input_its_destination_holds() {
        use crate::inst::tern_permute;
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L256;
        for imm in [0x96, 0xe8, 0xca, 0x1b] {
            let tern = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm });
            assert_eq!(tern(1, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 1, 2, 3, imm));
            assert_eq!(tern(2, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 2, 1, 3, tern_permute(imm, [1, 0, 2])));
            assert_eq!(tern(3, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 3, 2, 1, tern_permute(imm, [2, 1, 0])));
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(&evex::VPTERNLOGQ, ll, 4, 2, 3, imm));
            assert_eq!(tern(4, 1, 2, 3), copied);
        }
        let madd = encode_evex(&MInst::EvexTern { op: &evex::VPMADD52LUQ, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 });
        let mut want = evex_bytes(&evex::VMOVDQA64, ll, 15, 1, 1, 0);
        want.extend(evex_bytes(&evex::VPMADD52LUQ, ll, 15, 2, 3, 0));
        want.extend(evex_bytes(&evex::VMOVDQA64, ll, 2, 15, 15, 0));
        assert_eq!(madd, want);
        assert!(!MInst::EvexTern { op: &evex::VPMADD52LUQ, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
        assert!(MInst::EvexTern { op: &evex::VPTERNLOGD, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
    }

    /// `vpermi2* rd, a, b` reads its index from `rd`, while `vpermt2* rd,
    /// idx, b` reads the first table from `rd`. When the result takes the
    /// first table's register it uses the `vpermt2*` form; elsewhere it
    /// copies the index into the destination first.
    #[test]
    fn evex_permute2_reads_either_tied_input_from_its_destination() {
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L512;
        for (i2, t2) in [
            (&evex::VPERMI2B, &evex::VPERMT2B),
            (&evex::VPERMI2W, &evex::VPERMT2W),
            (&evex::VPERMI2D, &evex::VPERMT2D),
            (&evex::VPERMI2Q, &evex::VPERMT2Q),
            (&evex::VPERMI2PS, &evex::VPERMT2PS),
            (&evex::VPERMI2PD, &evex::VPERMT2PD),
        ] {
            assert_eq!(crate::inst::permt2(i2).map(|o| o.name), Some(t2.name));
            assert!(crate::inst::permt2(t2).is_none());
            assert!(MInst::EvexTern { op: i2, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            assert!(!MInst::EvexTern { op: t2, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            // `rd`, index, first table, second table.
            let perm = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: i2, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm: 0 });
            // `rd` is the index: `vpermi2*` in place.
            assert_eq!(perm(1, 1, 2, 3), evex_bytes(i2, ll, 1, 2, 3, 0));
            // `rd` is the first table: `vpermt2*` in place.
            assert_eq!(perm(2, 1, 2, 3), evex_bytes(t2, ll, 2, 1, 3, 0));
            // `rd` is elsewhere: copy the index into `rd`, then `vpermi2*`.
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(i2, ll, 4, 2, 3, 0));
            assert_eq!(perm(4, 1, 2, 3), copied);
            // `rd` is the second table: work in the scratch register.
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 15, 1, 1, 0);
            copied.extend(evex_bytes(i2, ll, 15, 2, 3, 0));
            copied.extend(evex_bytes(&evex::VMOVDQA64, ll, 3, 15, 15, 0));
            assert_eq!(perm(3, 1, 2, 3), copied);
        }
    }

    /// `vfmadd231 rd, b, c` with the addend in `rd`; `rd` holding a factor
    /// takes `vfmadd213 rd, other factor, addend` instead: one instruction
    /// either way, `rd` elsewhere a copy of the addend first.
    #[test]
    fn evex_fma_reads_the_input_its_destination_holds() {
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L512;
        for (op231, op213) in [
            (&evex::VFMADD231PS, &evex::VFMADD213PS),
            (&evex::VFMADD231PD, &evex::VFMADD213PD),
            (&evex::VFMSUB231PS, &evex::VFMSUB213PS),
            (&evex::VFMSUB231PD, &evex::VFMSUB213PD),
            (&evex::VFNMADD231PS, &evex::VFNMADD213PS),
            (&evex::VFNMADD231PD, &evex::VFNMADD213PD),
            (&evex::VFNMSUB231PS, &evex::VFNMSUB213PS),
            (&evex::VFNMSUB231PD, &evex::VFNMSUB213PD),
        ] {
            assert_eq!(crate::inst::fma213(op231).map(|o| o.name), Some(op213.name));
            let fma = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: op231, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm: 0 });
            // rd = a + b * c
            assert_eq!(fma(1, 1, 2, 3), evex_bytes(op231, ll, 1, 2, 3, 0));
            assert_eq!(fma(2, 1, 2, 3), evex_bytes(op213, ll, 2, 3, 1, 0));
            assert_eq!(fma(3, 1, 2, 3), evex_bytes(op213, ll, 3, 2, 1, 0));
            assert_eq!(fma(2, 1, 2, 2), evex_bytes(op213, ll, 2, 2, 1, 0));
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(op231, ll, 4, 2, 3, 0));
            assert_eq!(fma(4, 1, 2, 3), copied);
            assert!(MInst::EvexTern { op: op231, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            assert!(crate::inst::fma213(op213).is_none());
        }
    }

    /// The memory form reads its first two inputs in either order.
    #[test]
    fn evex_ternary_memory_form_reads_either_register_input_from_its_destination() {
        use crate::inst::tern_permute;
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let mem = AMode::Base { base: Reg::preg(crate::regs::RDI), disp: 64 };
        let m = Mem::base(7, 64);
        let enc = |rd, ra, rb| encode_evex(&MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll: VecLen::L512, rd: x(rd), ra: x(ra), rb: x(rb), mem, bcst: false, imm: 0xe8 });
        let bytes = |d: u8, b: u8, imm: u8| {
            let mut code = Vec::new();
            evex::VPTERNLOGQ.encode(&mut code, evex::EvexArgs { ll: VecLen::L512, reg: d, vvvv: b, rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm });
            code
        };
        assert_eq!(enc(1, 1, 2), bytes(1, 2, 0xe8));
        assert_eq!(enc(2, 1, 2), bytes(2, 1, tern_permute(0xe8, [1, 0, 2])));
        let mut copied = evex_bytes(&evex::VMOVDQA64, VecLen::L512, 3, 1, 1, 0);
        copied.extend(bytes(3, 2, 0xe8));
        assert_eq!(enc(3, 1, 2), copied);
    }

    /// Encodes an EVEX register instruction of any `Dst` layout for byte comparison.
    fn evex_rr_bytes(op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8) -> Vec<u8> {
        let (reg, vvvv, src) = match op.form.dst {
            evex::Dst::Reg => (rd, if op.form.vvvv.is_some() { rn } else { 0 }, rm),
            evex::Dst::Rm => (rm, 0, rd),
            evex::Dst::Vvvv => (0, rd, rm),
        };
        let mut code = Vec::new();
        op.encode(&mut code, evex::EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(src), mask: Mask::NONE, bcst: false, imm });
        code
    }

    /// `vperm2i128` must emit its EVEX `vshufi64x2` twin whenever any operand
    /// of the original instruction is in `xmm16..xmm31`, including immediates
    /// like `1` (drops `rm`) or `0x22` (drops `rn`) where the dropped operand
    /// is the only upper register.
    #[test]
    fn vperm2i128_emits_evex_twin_when_any_original_operand_is_upper() {
        let s = |n: u8| Reg::preg(crate::regs::simd(n));
        let features = crate::X86Features { avx: true, avx2: true, avx512f: true, avx512vl: true, ..Default::default() };
        let enc = |mi: &MInst| encode_inst_with(mi, false, features, true).unwrap();

        // Exact aho-corasick FatAVX2 reproducer: rd=ymm8, rn=ymm0, rm=ymm18, imm=1.
        let diag = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: s(8), rn: s(0), rm: s(18), imm: 1 };
        assert_eq!(enc(&diag), evex_rr_bytes(&evex::VSHUFI64X2, VecLen::L256, 8, 0, 0, 1));

        // Sweep every non-zeroing immediate across all 8 low/upper operand combinations.
        for imm in 0..=255u8 {
            if imm & 0x88 != 0 {
                continue;
            }
            for mask in 0..8u8 {
                let rd = if mask & 1 != 0 { 16 } else { 1 };
                let rn = if mask & 2 != 0 { 18 } else { 2 };
                let rm = if mask & 4 != 0 { 31 } else { 3 };
                let mi = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: s(rd), rn: s(rn), rm: s(rm), imm };
                let got = enc(&mi);
                if mask == 0 {
                    // All operands below ymm16 keep the shorter VEX encoding.
                    assert_eq!(got[0], 0xC4, "all-low imm={imm:#x} expected VEX");
                    assert_eq!(*got.last().unwrap(), imm);
                } else {
                    let from = |bit: u8| if imm & bit != 0 { rm } else { rn };
                    let want_imm = (imm & 1) | ((imm >> 4 & 1) << 1);
                    let want = evex_rr_bytes(&evex::VSHUFI64X2, VecLen::L256, rd, from(0x02), from(0x20), want_imm);
                    assert_eq!(got, want, "upper vperm2i128 mask={mask:#b} imm={imm:#x}");
                }
            }
        }
    }

    #[test]
    fn qword_memory_bit_update_encodings_preserve_full_width() {
        let mem = AMode::Base { base: rr(RDI), disp: 0 };
        for (op, modrm) in [(BitMemOp::Set, 0x2f), (BitMemOp::Reset, 0x37), (BitMemOp::Complement, 0x3f)] {
            let mi = MInst::BitMemImm { op, mem, bit: 63 };
            assert_eq!(encode_inst(&mi, false).unwrap(), [0x48, 0x0f, 0xba, modrm, 63]);
            assert!(!mi.keeps_flags());
            assert!(!mi.reads_flags());
        }
        let indexed = AMode::Index { base: rr(R12), index: rr(R13), shift: 3, disp: 8 };
        let mi = MInst::BitMemImm { op: BitMemOp::Reset, mem: indexed, bit: 34 };
        assert_eq!(encode_inst(&mi, false).unwrap(), [0x4b, 0x0f, 0xba, 0x74, 0xec, 8, 34]);
    }

    #[test]
    fn scalar_bmi_encodings_and_flags() {
        let rd = rr(PReg(9));
        let rn = rr(PReg(12));
        let rm = rr(PReg(13));
        for (op, bytes, preserves) in [
            (BmiOp::Shlx, [0xc4, 0x42, 0x91, 0xf7, 0xcc], true),
            (BmiOp::Shrx, [0xc4, 0x42, 0x93, 0xf7, 0xcc], true),
            (BmiOp::Sarx, [0xc4, 0x42, 0x92, 0xf7, 0xcc], true),
            (BmiOp::Andn, [0xc4, 0x42, 0x98, 0xf2, 0xcd], false),
            (BmiOp::Bzhi, [0xc4, 0x42, 0x90, 0xf5, 0xcc], false),
        ] {
            let mi = MInst::Bmi { op, sz: Sz::Q, rd, rn, rm };
            assert_eq!(encode_inst(&mi, false).unwrap(), bytes);
            assert_eq!(mi.keeps_flags(), preserves);
            assert!(!mi.wants_reuse());
            let mut narrow = bytes;
            narrow[2] &= 0x7f;
            assert_eq!(encode_inst(&MInst::Bmi { op, sz: Sz::L, rd, rn, rm }, false).unwrap(), narrow);
        }
        for (op, bytes) in [
            (BitOp::Blsi, &[0xc4, 0xc2, 0xb0, 0xf3, 0xdc][..]),
            (BitOp::Blsr, &[0xc4, 0xc2, 0xb0, 0xf3, 0xcc][..]),
            (BitOp::Lzcnt, &[0xf3, 0x4d, 0x0f, 0xbd, 0xcc][..]),
            (BitOp::Tzcnt, &[0xf3, 0x4d, 0x0f, 0xbc, 0xcc][..]),
        ] {
            let mi = MInst::Bit { op, sz: Sz::Q, rd, rn };
            assert_eq!(encode_inst(&mi, false).unwrap(), bytes);
            assert!(!mi.keeps_flags());
            let mut narrow = bytes.to_vec();
            if narrow[0] == 0xc4 { narrow[2] &= 0x7f; } else { narrow[1] &= !8; }
            assert_eq!(encode_inst(&MInst::Bit { op, sz: Sz::L, rd, rn }, false).unwrap(), narrow);
        }
        let mi = MInst::ShiftImm { op: ShOp::Ror, sz: Sz::Q, rd, rn, amt: 13 };
        let bmi2 = crate::X86Features::from_names(["bmi2"]);
        assert_eq!(encode_inst_with(&mi, false, bmi2, false).unwrap(), [0xc4, 0x43, 0xfb, 0xf0, 0xcc, 13]);
        assert_ne!(encode_inst(&mi, false).unwrap()[0], 0xc4);
        assert_ne!(encode_inst_with(&mi, true, bmi2, false).unwrap()[0], 0xc4);
    }

    #[test]
    fn vpdpbusd_vex_encodes_both_widths_and_preserves_aliased_sources() {
        let x = |n| Reg::preg(crate::regs::xmm(n));
        let avx_vnni = crate::X86Features::from_names(["avxvnni"]);
        for wide in [false, true] {
            let mi = |dst| MInst::Vpdpbusd { wide, rd: x(dst), acc: x(0), rn: x(1), rm: x(2) };
            let bytes = |dst| encode_inst_with(&mi(dst), false, avx_vnni, wide).unwrap();
            // {vex} vpdpbusd ymm0, ymm1, ymm2 (without L when using xmm).
            assert_eq!(bytes(0), [0xc4, 0xe2, 0x71 | (u8::from(wide) << 2), 0x50, 0xc2]);
            for src in [1, 2] {
                // Use scratch for the accumulator so copying it does not
                // overwrite either input. Copy the result back afterward.
                let code = bytes(src);
                assert_eq!(code.len(), 14);
                assert_eq!(&code[..4], &[0xc5, 0x78 | (u8::from(wide) << 2), 0x28, 0xf8]);
                assert_eq!(&code[4..9], &[0xc4, 0x62, 0x71 | (u8::from(wide) << 2), 0x50, 0xfa]);
            }
        }
    }

    /// Every `upper::as_evex` twin and `vpblendd` upper lowering encodes
    /// without panicking across all low/upper operand slot combinations and
    /// emits exact EVEX bytes whenever an operand is in `xmm16..xmm31`.
    #[test]
    fn all_upper_twins_encode_cleanly_across_operand_slots() {
        let s = |n: u8| Reg::preg(crate::regs::simd(n));
        let features = crate::X86Features { avx: true, avx2: true, avx512f: true, avx512vl: true, avx512bw: true, ..Default::default() };
        let enc = |mi: &MInst| encode_inst_with(mi, false, features, true).unwrap();
        let ll = VecLen::L256;

        // VConcat -> vinserti32x4
        for mask in 0..8u8 {
            let rd = if mask & 1 != 0 { 16 } else { 1 };
            let lo = if mask & 2 != 0 { 20 } else { 2 };
            let hi = if mask & 4 != 0 { 31 } else { 3 };
            let got = enc(&MInst::VConcat { rd: s(rd), lo: s(lo), hi: s(hi) });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VINSERTI32X4, ll, rd, lo, hi, 1), "VConcat mask={mask:#b}");
            }
        }

        // VHalfHi -> vextracti32x4 (Dst::Rm)
        for mask in 0..4u8 {
            let rd = if mask & 1 != 0 { 17 } else { 1 };
            let rn = if mask & 2 != 0 { 29 } else { 2 };
            let got = enc(&MInst::VHalfHi { rd: s(rd), rn: s(rn) });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VEXTRACTI32X4, ll, rd, rn, rn, 1), "VHalfHi mask={mask:#b}");
            }
        }

        // VexAlu256 twins
        for (op, ev) in [
            (sse::PADDD, &evex::VPADDD),
            (sse::PADDQ, &evex::VPADDQ),
            (sse::PSUBD, &evex::VPSUBD),
            (sse::PSUBQ, &evex::VPSUBQ),
            (sse::PMULLD, &evex::VPMULLD),
            (sse::PMULUDQ, &evex::VPMULUDQ),
            (sse::PMULDQ, &evex::VPMULDQ),
            (sse::PAND, &evex::VPANDQ),
            (sse::PANDN, &evex::VPANDNQ),
            (sse::POR, &evex::VPORQ),
            (sse::PXOR, &evex::VPXORQ),
            (sse::PUNPCKLDQ, &evex::VPUNPCKLDQ),
            (sse::PUNPCKHDQ, &evex::VPUNPCKHDQ),
            (sse::PUNPCKLQDQ, &evex::VPUNPCKLQDQ),
            (sse::PUNPCKHQDQ, &evex::VPUNPCKHQDQ),
        ] {
            for mask in 0..8u8 {
                let rd = if mask & 1 != 0 { 16 } else { 1 };
                let rn = if mask & 2 != 0 { 22 } else { 2 };
                let rm = if mask & 4 != 0 { 30 } else { 3 };
                let got = enc(&MInst::VexAlu256 { op, rd: s(rd), rn: s(rn), rm: s(rm) });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5), "{} low expected VEX", ev.name);
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rm, 0), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // PALIGNR -> vpalignr
        for mask in 0..8u8 {
            let rd = if mask & 1 != 0 { 16 } else { 1 };
            let rn = if mask & 2 != 0 { 19 } else { 2 };
            let rm = if mask & 4 != 0 { 28 } else { 3 };
            let got = enc(&MInst::VexAluImm256 { op: sse::PALIGNR, rd: s(rd), rn: s(rn), rm: s(rm), imm: 8 });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VPALIGNR, ll, rd, rn, rm, 8), "PALIGNR mask={mask:#b}");
            }
        }

        // VexUn256 (vpbroadcastd, vpbroadcastq)
        for (op, ev) in [(sse::VPBROADCASTD, &evex::VPBROADCASTD), (sse::VPBROADCASTQ, &evex::VPBROADCASTQ)] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 18 } else { 1 };
                let rn = if mask & 2 != 0 { 25 } else { 2 };
                let got = enc(&MInst::VexUn256 { op, rd: s(rd), rn: s(rn) });
                if mask == 0 {
                    assert_eq!(got[0], 0xC4);
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 0), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VexUnImm256 (vpermq, vpshufd)
        for (op, ev) in [(sse::VPERMQ, &evex::VPERMQ_I), (sse::PSHUFD, &evex::VPSHUFD)] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 19 } else { 1 };
                let rn = if mask & 2 != 0 { 26 } else { 2 };
                let got = enc(&MInst::VexUnImm256 { op, rd: s(rd), rn: s(rn), imm: 0x4E });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5));
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 0x4E), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VexShiftImm256 (Dst::Vvvv)
        for (op, ext, ev) in [
            (sse::PSHIFTD, 2, &evex::VPSRLD_I),
            (sse::PSHIFTD, 4, &evex::VPSRAD_I),
            (sse::PSHIFTD, 6, &evex::VPSLLD_I),
            (sse::PSHIFTQ, 2, &evex::VPSRLQ_I),
            (sse::PSHIFTQ, 6, &evex::VPSLLQ_I),
        ] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 21 } else { 1 };
                let rn = if mask & 2 != 0 { 27 } else { 2 };
                let got = enc(&MInst::VexShiftImm256 { op, ext, rd: s(rd), rn: s(rn), amt: 7 });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5));
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 7), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VPBLENDD upper lowering (blend_upper via vpternlogq or vmovdqa64)
        for (rd, rn, rm) in [
            (16, 1, 2),
            (1, 18, 2),
            (1, 2, 31),
            (16, 16, 2),
            (18, 1, 18),
            (20, 21, 21),
            (20, 20, 20),
            (16, 18, 31),
        ] {
            let got = enc(&MInst::VexAluImm256 { op: sse::VPBLENDD, rd: s(rd), rn: s(rn), rm: s(rm), imm: 0xAA });
            if rn == rm && rd == rn {
                assert!(got.is_empty());
            } else {
                assert!(got.contains(&0x62), "VPBLENDD ({rd},{rn},{rm}) should emit EVEX");
            }
        }
    }

    fn optimize(insts: &[MInst], edge_uses: &[VReg]) -> Vec<MInst> {
        let mut lc = LowerCtx::default();
        lc.insts.extend_from_slice(insts);
        lc.vreg_class.resize(4, RegClass::Int);
        lc.args_pool.extend_from_slice(edge_uses);
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
        machine_dce(&mut lc, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        lc.insts
    }

    #[test]
    fn redirect_across_independent_instructions_but_preserve_live_registers() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let load = |rd| MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: rr(RDI), disp: 0 } };
        let store = |rs| MInst::Store { op: StoreOp::Q64, rs, mem: AMode::Base { base: rr(RSI), disp: 8 } };
        let copy = MInst::Mov { rd: rr(RAX), rm: tmp };
        let gap = store(rr(RDX));
        for n in 0..=3 {
            let mut code = vec![load(tmp)];
            code.extend(std::iter::repeat_n(gap, n));
            code.push(copy);
            let mut want = code[..code.len() - 1].to_vec();
            want[0] = load(rr(RAX));
            assert_eq!(optimize(&code, &[]), want);
            assert_eq!(optimize(&code, &[VReg(0)]), code);
        }
        for barrier in [store(rr(RAX)), store(tmp), MInst::MovImm { rd: rr(RAX), sz: Sz::Q, value: 4 },
            MInst::CallInd { rn: rr(RCX), info: 0 }] {
            let code = [load(tmp), barrier, copy];
            assert_eq!(optimize(&code, &[]), code);
        }
    }

    #[test]
    fn extensions_require_a_full_register_proof() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let ext = |signed, from, rn| MInst::Ext { signed, from, to: Sz::Q, rd: rr(RAX), rn };
        let mul = |rd, sz| MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn: rr(RDI), rm: rr(RSI) };
        assert_eq!(optimize(&[mul(tmp, Sz::L), ext(false, Sz::L, tmp)], &[]), [mul(rr(RAX), Sz::L)]);
        for (sz, signed, from) in [(Sz::Q, false, Sz::L), (Sz::L, true, Sz::L), (Sz::L, false, Sz::W)] {
            let code = [mul(tmp, sz), ext(signed, from, tmp)];
            assert_eq!(optimize(&code, &[]), code);
        }
        let abi_input = ext(false, Sz::L, rr(RDI));
        assert_eq!(optimize(&[abi_input], &[]), [abi_input]);
    }

    #[test]
    fn allocated_copies_observe_register_writes_calls_and_gap_edits() {
        let copy = MInst::Mov { rd: rr(RCX), rm: rr(RDX) };
        let shift = MInst::Shift { op: ShOp::Shr, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX) };
        for (middle, gap, elided) in [
            (shift, false, true), (shift, true, false),
            (MInst::MovImm { rd: rr(RDX), sz: Sz::Q, value: 0 }, false, false),
            (MInst::CallInd { rn: rr(RDI), info: 0 }, false, false),
        ] {
            let mut lc = LowerCtx::default();
            lc.insts = vec![copy, middle, copy];
            lc.mblocks.push(MBlock { end: 3, ..MBlock::default() });
            lc.call_infos.push(CallInfo::default());
            let mut ra = RaOutput::default();
            for mi in &mut lc.insts {
                mi.visit_operands(&lc.call_infos, &mut |r, _| ra.allocs.push(r.to_preg()));
            }
            if gap {
                ra.edits.push(forge_codegen::regalloc::Edit { gap: 2, from: Loc::Stack(0), to: Loc::Reg(RCX), class: RegClass::Int });
            }
            apply_allocations(&mut lc, &ra);
            assert_eq!(elided_copy(&lc.insts[2]), elided);
        }
    }

    #[test]
    fn result_flag_reuse_respects_width_carry_and_every_reader() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let test = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };
        for op in [AluOp::Add, AluOp::Sub, AluOp::And, AluOp::Or, AluOp::Xor] {
            let alu = MInst::Alu { op, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            let cmp = MInst::CmpImm { sz: Sz::Q, rn: tmp, imm: 0 };
            assert_eq!(optimize(&[alu, cmp, set(Cc::Ns)], &[]), [alu, set(Cc::Ns)]);
            let narrow = MInst::Test { sz: Sz::L, rn: tmp, rm: tmp };
            assert_eq!(optimize(&[alu, narrow, set(Cc::Ne)], &[]), [alu, narrow, set(Cc::Ne)]);
            let both = [alu, test, set(Cc::E), set(Cc::B)];
            if matches!(op, AluOp::Add | AluOp::Sub) {
                assert_eq!(optimize(&both, &[]), both);
            } else {
                assert_eq!(optimize(&both, &[]), [alu, set(Cc::E), set(Cc::B)]);
            }
            let clobbered = [alu, set(Cc::FEq), test, set(Cc::E)];
            assert_eq!(optimize(&clobbered, &[]), clobbered);
        }
    }

    #[test]
    fn immediate_shift_result_flags_across_neutral_instructions() {
        let tmp = Reg::vreg(VReg(0));
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };
        let load = MInst::Load { op: LoadOp::Q64, rd: rr(RDX), mem: AMode::Base { base: rr(RSI), disp: 0 } };
        for sz in [Sz::L, Sz::Q] {
            let test = MInst::Test { sz, rn: tmp, rm: tmp };
            for op in [ShOp::Shl, ShOp::Shr, ShOp::Sar] {
                for amt in [1, 2, sz.bits() as u8 - 1] {
                    let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt };
                    for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::P, Cc::Np] {
                        assert_eq!(optimize(&[shift, load, test, set(cc)], &[]), [shift, load, set(cc)]);
                    }
                    for cc in [Cc::B, Cc::Ae, Cc::O, Cc::No, Cc::L, Cc::G] {
                        let code = [shift, load, test, set(cc)];
                        assert_eq!(optimize(&code, &[]), code);
                    }
                    let code = [shift, load, test, set(Cc::E), set(Cc::B)];
                    assert_eq!(optimize(&code, &[]), code);
                }
                for amt in [0, sz.bits() as u8] {
                    let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt };
                    let code = [shift, test, set(Cc::E)];
                    assert_eq!(optimize(&code, &[]), code);
                }
            }
            for op in [ShOp::Rol, ShOp::Ror] {
                let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt: 1 };
                let code = [shift, test, set(Cc::E)];
                assert_eq!(optimize(&code, &[]), code);
            }
        }
        // Allocation may choose a distinct destination and the LEA spelling of
        // small left shifts. Once TEST has been dropped, that spelling is illegal.
        let shift = MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RAX), rn: rr(RDI), amt: 1 };
        let no_flags = encode_inst(&shift, false).unwrap();
        let with_flags = encode_inst(&shift, true).unwrap();
        assert!(no_flags.contains(&0x8d), "{no_flags:02x?}");
        assert!(!with_flags.contains(&0x8d) && with_flags.contains(&0xd1), "{with_flags:02x?}");
    }

    #[test]
    fn zext32_alu_flags_satisfy_qword_test_only_for_valid_flags() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let test_q = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };

        // `andl $3, tmp` clears bit 31 and zero-extends to 64 bits: every TEST flag matches `testq`.
        let low_and = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), imm: 3 };
        for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::B, Cc::L, Cc::G] {
            assert_eq!(optimize(&[low_and, test_q, set(cc)], &[]), [low_and, set(cc)], "{cc:?}");
        }

        // `andl $0x8000_0003, tmp` can set bit 31 (SF=1), whereas `testq` always produces SF=0.
        let high_and = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), imm: 0x8000_0003u32 as i32 };
        for cc in [Cc::E, Cc::Ne, Cc::B, Cc::A, Cc::O, Cc::P] {
            assert_eq!(optimize(&[high_and, test_q, set(cc)], &[]), [high_and, set(cc)], "{cc:?}");
        }
        for cc in [Cc::S, Cc::Ns, Cc::L, Cc::Ge, Cc::Le, Cc::G] {
            let code = [high_and, test_q, set(cc)];
            assert_eq!(optimize(&code, &[]), code, "{cc:?}");
        }
        // Dropping an earlier ZF-only `testq` must not let a later SF reader skip its own `testq`.
        assert_eq!(
            optimize(&[high_and, test_q, set(Cc::Ne), test_q, set(Cc::S)], &[]),
            [high_and, set(Cc::Ne), test_q, set(Cc::S)],
        );

        // 32-bit ADD/SUB only agree with 64-bit TEST on ZF and PF.
        for op in [AluOp::Add, AluOp::Sub] {
            let alu32 = MInst::Alu { op, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            for cc in [Cc::E, Cc::Ne, Cc::P, Cc::Np] {
                assert_eq!(optimize(&[alu32, test_q, set(cc)], &[]), [alu32, set(cc)], "{op:?} {cc:?}");
            }
            for cc in [Cc::S, Cc::Ns, Cc::B, Cc::O, Cc::L] {
                let code = [alu32, test_q, set(cc)];
                assert_eq!(optimize(&code, &[]), code, "{op:?} {cc:?}");
            }
        }

        // A 32-bit `testl` does not zero-extend the register, so a following `testq` must stay.
        let test_l = MInst::Test { sz: Sz::L, rn: rr(RDI), rm: rr(RDI) };
        let test_q_rdi = MInst::Test { sz: Sz::Q, rn: rr(RDI), rm: rr(RDI) };
        let non_writing = [test_l, test_q_rdi, set(Cc::E)];
        assert_eq!(optimize(&non_writing, &[]), non_writing);
    }

    #[test]
    fn profiled_edge_move_forwarding_keeps_warm_fallthrough() {
        // Allocation order gives cold edge 1 the first equivalent move.
        // Emission order is entry -> warm edge 2 -> join -> cold edge 1.
        let build = |cold: bool, shared_tail: bool, profiled: bool| {
            let mut lc = LowerCtx::default();
            lc.insts = vec![
                MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
                MInst::Jump { target: 3 },
                MInst::Jump { target: 3 },
                MInst::Ret { info: 0 },
            ];
            lc.mblocks = (0..4).map(|id| MBlock {
                id,
                ir_block: id,
                start: id,
                end: id + 1,
                cold: id == 1 && cold,
                ..Default::default()
            }).collect();
            lc.num_mblock_ids = 4;
            lc.emit_seq = vec![0, 2, 3, 1];
            lc.has_emit_order = true;
            if profiled {
                lc.pgo_entry_count = Some(1000);
                lc.pgo_block_counts = vec![1000, 10, 990, 1000];
            }
            let mut ec = EmitCtx { tails_from: NONE, ..Default::default() };
            if shared_tail {
                // Give the cold candidate the first shared-tail id. The
                // actual block order stays unchanged.
                lc.mblocks[1].id = 4;
                lc.insts[0] = MInst::CondBr { cc: Cc::E, taken: 4, not_taken: 2 };
                lc.num_mblock_ids = 5;
                ec.tails_from = 4;
            }
            ec.ra_out.edits = vec![
                forge_codegen::Edit { gap: 1, from: Loc::Reg(RAX), to: Loc::Reg(RBX), class: RegClass::Int },
                forge_codegen::Edit { gap: 2, from: Loc::Reg(RAX), to: Loc::Reg(RBX), class: RegClass::Int },
            ];
            compute_forwarding(&lc, &mut ec);
            ec.forward
        };
        // Cold/warm selection, and adjacency preference even when both
        // copies are warm. Both paths execute identical allocator edits.
        assert_eq!(build(true, false, true), [0, 2, 2, 3]);
        assert_eq!(build(false, false, true), [0, 2, 2, 3]);
        // An existing shared tail must be kept, but must not become the
        // representative of a warm edge through an out-of-line cold block.
        let shared = build(true, true, true);
        assert_eq!(shared[2], 2);
        assert_eq!(shared[4], 4);
        let no_pgo = build(true, false, false);
        assert_eq!(no_pgo[1], no_pgo[2]);
    }

    #[test]
    fn dead_compares_after_branch_forwarding_and_overwritten_flags() {
        let test = MInst::Test { sz: Sz::L, rn: rr(RCX), rm: rr(RCX) };
        let copy = MInst::Mov { rd: rr(RDX), rm: rr(RCX) };
        let cmp = MInst::CmpImm { sz: Sz::Q, rn: rr(RDX), imm: 9 };
        let br = MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 };
        let mem = MInst::CmpMemImm { sz: Sz::Q, mem: AMode::Base { base: rr(RDI), disp: 0 }, imm: 0 };
        let adc = MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), imm: 0, flags: false };
        let check = |insts: &[MInst], forward: &[u32]| {
            let mut lc = LowerCtx::default();
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
            let mut dead = vec![false; insts.len()];
            dead_integer_compares(&lc, forward, &mut dead, &[0]);
            dead
        };
        assert_eq!(check(&[test, copy, cmp, br], &[0, 1, 2]), [true, false, false, false]);
        assert_eq!(check(&[test, copy, cmp, br], &[0, 2, 2]), [true, false, true, false]);
        assert_eq!(check(&[mem, copy, br], &[0, 2, 2]), [false, false, false]);
        assert_eq!(check(&[test, adc, br], &[0, 2, 2]), [false, false, false]);
        assert_eq!(check(&[test, MInst::Setcc { cc: Cc::E, rd: rr(RAX) }, cmp, br], &[0, 2, 2]), [false, false, true, false]);
        let br3 = MInst::CmpBr3 { eq: 1, lt: 2, gt: 3 };
        assert_eq!(check(&[cmp, br3], &[0, 3, 3, 3]), [true, false]);
        assert_eq!(check(&[cmp, br3], &[0, 2, 2, 3]), [false, false]);
    }

    #[test]
    fn zero_spills_combine_only_within_a_free_scratch_gap() {
        use forge_codegen::Edit;
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
            MInst::Ret { info: 0 },
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 0 },
        ];
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: 2, ir_block: NONE, ..MBlock::default() });
        lc.num_mblock_ids = 1;
        lc.emit_seq.push(0);
        let f = Function::new("spills", forge_ir::Signature::new(&[], &[]));
        let spill = |gap, s| Edit { gap, from: Loc::Remat(0), to: Loc::Stack(s), class: RegClass::Int };
        let emit = |edits| {
            let mut ec = EmitCtx::default();
            ec.ra_out.edits = edits;
            ec.ra_out.num_spill_slots = 2;
            ec.remat_def.push(2);
            ec.scratch_bool.resize(2, false);
            ec.forward.push(0);
            let frame = layout_frame(&lc, &mut ec, &reg_env(), &f, &Default::default(), false).unwrap();
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };
        let together = emit(vec![spill(0, 1), spill(0, 0)]);
        assert!(together.windows(2).any(|w| w == [0x0f, 0x11]));
        let separated = emit(vec![spill(0, 0), spill(1, 1)]);
        let save = Edit { gap: 0, from: Loc::Reg(xmm(0)), to: Loc::Scratch, class: RegClass::Vector };
        let restore = Edit { from: Loc::Scratch, to: Loc::Reg(xmm(1)), ..save };
        let busy = emit(vec![save, spill(0, 0), spill(0, 1), restore]);
        for code in [separated, busy] {
            assert_eq!(code.iter().filter(|&&b| b == 0xc7).count(), 2, "{code:02x?}");
        }
    }

    #[test]
    fn remat_non_simm32_to_spill_slot_uses_single_64bit_store_when_r11_free() {
        use forge_codegen::Edit;
        let emit_for = |val: u64, busy_scratch: bool| {
            let mut lc = LowerCtx::default();
            lc.insts = vec![
                MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
                MInst::Ret { info: 0 },
                MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: val },
            ];
            lc.call_infos.push(CallInfo::default());
            lc.mblocks.push(MBlock { end: 2, ir_block: NONE, ..MBlock::default() });
            lc.num_mblock_ids = 1;
            lc.emit_seq.push(0);
            let f = Function::new("imm_spill", forge_ir::Signature::new(&[], &[]));
            let mut ec = EmitCtx::default();
            let spill = Edit { gap: 0, from: Loc::Remat(0), to: Loc::Stack(0), class: RegClass::Int };
            ec.ra_out.edits = if busy_scratch {
                vec![
                    Edit { gap: 0, from: Loc::Reg(RAX), to: Loc::Scratch, class: RegClass::Int },
                    spill,
                    Edit { gap: 0, from: Loc::Scratch, to: Loc::Reg(RCX), class: RegClass::Int },
                ]
            } else {
                vec![spill]
            };
            ec.ra_out.num_spill_slots = 1;
            ec.remat_def.push(2);
            ec.scratch_bool.resize(2, false);
            ec.forward.push(0);
            let frame = layout_frame(&lc, &mut ec, &reg_env(), &f, &Default::default(), false).unwrap();
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };

        // 0xffff_fffe (Peekable None sentinel) does not fit in simm32.
        // When r11 is free, store_imm64 must load r11d (41 bb fe ff ff ff) and
        // emit one 64-bit store (movq %r11, mem: opcode 0x89 with REX.WR), not
        // two 32-bit movl imm, mem stores (0xc7).
        let free_u32 = emit_for(0xffff_fffe, false);
        assert!(
            free_u32.windows(6).any(|w| w == [0x41, 0xbb, 0xfe, 0xff, 0xff, 0xff]),
            "expected movl $0xfffffffe, %r11d: {free_u32:02x?}"
        );
        assert_eq!(
            free_u32.iter().filter(|&&b| b == 0xc7).count(),
            0,
            "must not emit split 32-bit movl imm stores when r11 is free: {free_u32:02x?}"
        );

        // Full 64-bit immediate when r11 is free: movabsq imm64, %r11 (49 bb ...) + one 64-bit store.
        let free_u64 = emit_for(0x0123_4567_89ab_cdef, false);
        assert!(
            free_u64.windows(2).any(|w| w == [0x49, 0xbb]),
            "expected movabsq imm64, %r11: {free_u64:02x?}"
        );
        assert_eq!(
            free_u64.iter().filter(|&&b| b == 0xc7).count(),
            0,
            "must not emit split 32-bit movl imm stores for u64 when r11 is free: {free_u64:02x?}"
        );

        // When r11 is busy (holding a parallel-move cycle scratch value), fall
        // back to two 32-bit movl imm stores (two 0xc7 opcodes) without clobbering r11.
        let busy_u32 = emit_for(0xffff_fffe, true);
        assert_eq!(
            busy_u32.iter().filter(|&&b| b == 0xc7).count(),
            2,
            "expected two 32-bit movl imm fallback stores when r11 is busy: {busy_u32:02x?}"
        );
    }

    /// `machine_dce` on one block.
    fn stores(insts: &[MInst]) -> Vec<MInst> {
        let mut lc = LowerCtx::default();
        lc.insts.extend_from_slice(insts);
        lc.vreg_class.resize(4, RegClass::Int);
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
        machine_dce(&mut lc, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        assert_eq!(lc.mblocks[0].end as usize, lc.insts.len());
        lc.insts
    }

    #[test]
    fn zero_store_pairs_merge_only_across_what_cannot_observe_them() {
        let base = Reg::vreg(forge_codegen::VReg(0));
        let other = Reg::vreg(forge_codegen::VReg(1));
        let at = |disp| AMode::Base { base, disp };
        let zero = |disp| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: at(disp) };
        // The register the pass makes: the first vreg after the lowering's.
        let z = Reg::vreg(forge_codegen::VReg(4));
        let vconst = MInst::VConst { rd: z, bits: [0, 0] };
        let wide = |disp| MInst::Store { op: StoreOp::V128, rs: z, mem: at(disp) };
        // Both orders; the merged store is at the lower address, in the
        // place of the second one.
        assert_eq!(stores(&[zero(8), zero(16)]), [vconst, wide(8)]);
        assert_eq!(stores(&[zero(16), zero(8)]), [vconst, wide(8)]);
        // Later pairs reuse the register; then lone stores of 8 and 4 bytes.
        let lone4 = MInst::StoreImm { sz: Sz::L, imm: 0, mem: at(100) };
        assert_eq!(
            stores(&[zero(0), zero(8), zero(32), zero(24), zero(64), lone4]),
            [
                vconst,
                wide(0),
                wide(24),
                MInst::Store { op: StoreOp::F64, rs: z, mem: at(64) },
                MInst::Store { op: StoreOp::F32, rs: z, mem: at(100) },
            ]
        );
        // Without a pair nothing changes: lone stores, a gap, narrow or
        // non-zero stores, a physical base (an instruction may rewrite it
        // without naming it).
        let narrow = |disp| MInst::StoreImm { sz: Sz::L, imm: 0, mem: at(disp) };
        let one = |disp| MInst::StoreImm { sz: Sz::Q, imm: 1, mem: at(disp) };
        let phys = |disp| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: AMode::Base { base: rr(RDI), disp } };
        for code in [vec![zero(8)], vec![zero(8), zero(24)], vec![narrow(8), narrow(12)], vec![one(8), one(16)], vec![phys(8), phys(16)], vec![zero(8), lone4]] {
            assert_eq!(stores(&code), code);
        }
        // What the first store may pass: pure definitions of other
        // registers, immediate stores to other bytes of the same base.
        let def = |rd| MInst::MovImm { sz: Sz::Q, rd, value: 3 };
        let used = MInst::Store { op: StoreOp::Q64, rs: other, mem: AMode::Base { base: rr(RSI), disp: 0 } };
        assert_eq!(stores(&[zero(8), def(other), zero(16), used]), [vconst, def(other), wide(8), used]);
        assert_eq!(stores(&[zero(8), one(32), zero(16)]), [vconst, one(32), wide(8)]);
        // (With the register at hand, the narrow zero stores use it too.)
        let low4 = |disp| MInst::Store { op: StoreOp::F32, rs: z, mem: at(disp) };
        assert_eq!(stores(&[zero(8), narrow(4), narrow(16), zero(0)]), [vconst, low4(4), low4(16), wide(0)]);
        // What it may not pass.
        let load = |mem| MInst::Load { op: LoadOp::Q64, rd: other, mem };
        let reg_store = |mem| MInst::Store { op: StoreOp::Q64, rs: other, mem };
        let elsewhere = AMode::Base { base: other, disp: 64 };
        let slot = AMode::Slot { slot: 0, off: 0 };
        for barrier in [
            // Its own bytes, written or read.
            narrow(12),
            MInst::StoreImm { sz: Sz::B, imm: 0, mem: at(15) },
            load(at(8)),
            // Memory that may be the same: another register, a stack slot.
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem: elsewhere },
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem: slot },
            load(elsewhere),
            // A store of a register may be an atomic one (it publishes the
            // plain stores before it), even to other bytes of the base.
            reg_store(at(64)),
            reg_store(elsewhere),
            // The address changes; anything may happen in a call; flags
            // and arithmetic are not looked into.
            def(base),
            MInst::CallInd { rn: other, info: 0 },
            MInst::SeqCstFence,
            MInst::Mfence,
            MInst::Lfence,
            MInst::Sfence,
            MInst::CmpImm { sz: Sz::Q, rn: other, imm: 1 },
        ] {
            let code = [def(other), zero(8), barrier, zero(16), used];
            assert_eq!(stores(&code), code, "{barrier:?}");
        }
        // Stack slots: another slot is apart, the same bytes are not.
        let on_slot = |slot, off| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: AMode::Slot { slot, off } };
        let slot_store = |op, slot| MInst::Store { op, rs: z, mem: AMode::Slot { slot, off: 0 } };
        let got = stores(&[on_slot(0, 0), on_slot(1, 0), on_slot(0, 8)]);
        assert_eq!(got, [vconst, slot_store(StoreOp::F64, 1), slot_store(StoreOp::V128, 0)]);
        let code = [on_slot(0, 0), MInst::StoreImm { sz: Sz::L, imm: 0, mem: AMode::Slot { slot: 0, off: 4 } }, on_slot(0, 8)];
        assert_eq!(stores(&code), code);
        // The register does not outlive a call, nor the window of the search.
        let call = MInst::CallInd { rn: other, info: 0 };
        assert_eq!(stores(&[def(other), zero(0), zero(8), call, zero(64)]), [def(other), vconst, wide(0), call, zero(64)]);
        let mut far = vec![zero(8)];
        far.extend((0..20).map(|k| one(64 + 8 * k)));
        far.push(zero(16));
        assert_eq!(stores(&far), far);
    }

    #[test]
    fn setcc_is_zeroed_first_only_when_the_compare_leaves_its_register_alone() {
        let infos = [CallInfo::default()];
        let set = |cc, rd| MInst::Setcc { cc, rd: rr(rd) };
        let mem = |base| AMode::Base { base: rr(base), disp: 8 };
        let index = AMode::Index { base: rr(RDI), index: rr(RAX), shift: 3, disp: 0 };
        // Every pure comparison, with the result in a register it does
        // not read.
        for first in [
            MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) },
            MInst::CmpImm { sz: Sz::L, rn: rr(RDI), imm: 7 },
            MInst::CmpMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RDI) },
            MInst::CmpMemImm { sz: Sz::B, mem: mem(RDI), imm: 1 },
            MInst::Test { sz: Sz::Q, rn: rr(RDI), rm: rr(RDI) },
            MInst::TestImm { sz: Sz::L, rn: rr(RSI), imm: 8 },
            MInst::TestMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RDI) },
            MInst::TestMemImm { sz: Sz::B, mem: mem(RDI), imm: 1 },
            MInst::FCmp { sz: FSz::D, rn: rr(PReg(16)), rm: rr(PReg(17)) },
        ] {
            assert_eq!(setcc_zero_first(first, set(Cc::B, RAX), &infos), Some(0), "{first:?}");
            assert_eq!(setcc_zero_first(first, set(Cc::FEq, RDX), &infos), Some(2), "{first:?}");
            // Not before another instruction than the `setcc`.
            assert_eq!(setcc_zero_first(first, MInst::Mov { rd: rr(RAX), rm: rr(RDX) }, &infos), None);
        }
        // The comparison reads the register: as an operand, a base, an index.
        for first in [
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RSI) },
            MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RAX) },
            MInst::CmpImm { sz: Sz::L, rn: rr(RAX), imm: 7 },
            MInst::Test { sz: Sz::Q, rn: rr(RAX), rm: rr(RAX) },
            MInst::CmpMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RAX) },
            MInst::CmpMemImm { sz: Sz::B, mem: index, imm: 1 },
            MInst::TestMemImm { sz: Sz::B, mem: mem(RAX), imm: 1 },
        ] {
            assert_eq!(setcc_zero_first(first, set(Cc::E, RAX), &infos), None, "{first:?}");
        }
        // Instructions that keep some flags, read them, or write a register.
        for first in [
            MInst::Bt { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) },
            MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::Load { op: LoadOp::Q64, rd: rr(RDI), mem: mem(RSI) },
            set(Cc::A, RCX),
            MInst::CallInd { rn: rr(RDI), info: 0 },
        ] {
            assert_eq!(setcc_zero_first(first, set(Cc::B, RAX), &infos), None, "{first:?}");
        }
    }

    #[test]
    fn threading_resolves_long_chains_and_keeps_a_loop_target() {
        let mut jumps: Vec<_> = (1..=200).collect();
        jumps[199] = NONE;
        let mut targets = vec![NONE; jumps.len()];
        resolve_jump_chains(&jumps, &mut targets);
        assert!(targets.iter().all(|&t| t == 199));
        jumps[199] = 175;
        resolve_jump_chains(&jumps, &mut targets);
        let loop_head = targets[0];
        assert!(loop_head >= 175 && targets.iter().all(|&t| t == loop_head));
    }

    #[test]
    fn align_loops_handles_many_loops_and_reports_applied_alignment() {
        // 8,000 sequential tight loops: must stay O(N log P), align every header
        // to 32B, and resolve all Rel8 backedges cleanly.
        const N: usize = 8_000;
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE; N];
        lc.loop_of = (0..N as u32).collect();
        ec.forward = (0..N as u32).collect();
        ec.loop_header_of = (0..N as u32).collect();
        ec.label_off = Vec::with_capacity(N);
        // 3-byte prologue so loop 0 starts unaligned.
        ec.code.extend_from_slice(&[0x31, 0xc0, 0x90]);
        for i in 0..N as u32 {
            let hdr = ec.code.len() as u32;
            ec.label_off.push(hdr);
            // 10 bytes of body + 2-byte `jne hdr` (12B loop <= 32B -> want 32).
            ec.code.extend_from_slice(&[0x48, 0xff, 0xc0, 0x48, 0xff, 0xc0, 0x48, 0x39, 0xf8, 0x75, 0x00]);
            let at = ec.code.len() as u32 - 1;
            ec.fixups.push(Fixup { at, label: i, target: NONE, jt_base: NONE, ord: NONE, src_block: i, kind: FixKind::Rel8, fuse_len: 0 });
        }
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        assert_eq!(align, 32);
        resolve(&mut ec).unwrap();
        for &off in &ec.label_off {
            assert_eq!(off % 32, 0, "loop header at {off} not 32B-aligned");
        }

        // Downgrade 32B -> 16B and skip (0) when a spanning Rel8 branch lacks slack.
        let run_case = |hdr_off: u32, span_after_hdr: u32| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            ec.forward = vec![0, 1];
            ec.loop_header_of = vec![0, NONE];
            // Forward Rel8 branch at byte 0..2 jumping over the loop header at `hdr_off` to `end_lbl`.
            let end_off = hdr_off + span_after_hdr;
            ec.code.resize(end_off as usize + 1, 0xcc);
            ec.code[0] = 0x74; // je rel8
            ec.code[1] = 0x00;
            ec.code[hdr_off as usize + 8] = 0x75; // jne rel8 backedge
            ec.code[hdr_off as usize + 9] = 0x00;
            ec.label_off = vec![hdr_off, end_off];
            ec.fixups.push(Fixup { at: 1, label: 1, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 });
            ec.fixups.push(Fixup { at: hdr_off + 9, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            let a = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            (a, ec.label_off[0])
        };
        // Header at 10 (needs +22 for 32B, +6 for 16B). `orig_disp = 118` -> slack = 9:
        // 32B (+22) fails, downgrades to 16B (+6) -> succeeds, returns 16!
        assert_eq!(run_case(10, 110), (16, 16));
        // Header at 10 (needs +22 for 32B, +6 for 16B). `orig_disp = 124` -> slack = 3:
        // both 32B and 16B fail -> skipped, returns 0!
        assert_eq!(run_case(10, 116), (0, 10));
    }

    #[test]
    fn thread_jumps_retargets_chains_and_exposes_loop_header() {
        // Layout:
        //   0: je L1 (0F 84 rel32, 6B)
        //   6: jmp L1 (E9 rel32, 5B)
        //  11: L_hdr: nop (1B); jmp L1 (E9 rel32, 5B)   [backedge via trampoline]
        //  17: L1: jmp L2 (EB rel8, 2B)
        //  19: L2: jmp L_hdr (E9 rel32, 5B)
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        // Labels: 0 = entry, 1 = L_hdr, 2 = L1, 3 = L2.
        ec.forward = vec![0, 1, 2, 3];
        ec.loop_header_of = vec![NONE, 0, NONE, NONE];
        ec.label_off = vec![0, 11, 17, 19];
        ec.code = vec![
            0x0F, 0x84, 0, 0, 0, 0, // 0: je L1
            0xE9, 0, 0, 0, 0, // 6: jmp L1
            0x90, 0xE9, 0, 0, 0, 0, // 11: L_hdr: nop; jmp L1
            0xEB, 0, // 17: L1: jmp L2
            0xE9, 0, 0, 0, 0, // 19: L2: jmp L_hdr
        ];
        ec.fixups = vec![
            Fixup { at: 2, label: 2, target: NONE, jt_base: NONE, ord: 0, src_block: NONE, kind: FixKind::Jcc32, fuse_len: 0 },
            Fixup { at: 7, label: 2, target: NONE, jt_base: NONE, ord: 1, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 },
            Fixup { at: 13, label: 2, target: NONE, jt_base: NONE, ord: 2, src_block: 0, kind: FixKind::Jmp32, fuse_len: 0 },
            Fixup { at: 18, label: 3, target: NONE, jt_base: NONE, ord: 3, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
            Fixup { at: 20, label: 1, target: NONE, jt_base: NONE, ord: 4, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 },
        ];
        assert!(thread_jumps(&mut ec));
        // Every branch to L1 now targets L_hdr (label 1) directly.
        assert_eq!(ec.fixups[0].label, 1);
        assert_eq!(ec.fixups[1].label, 1);
        assert_eq!(ec.fixups[2].label, 1);
        assert_eq!(ec.fixups[3].label, 1);
        // Relaxation + loop alignment now see the real loop backedge to L_hdr.
        relax(&mut ec, &mut []);
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        assert!(align >= 16, "expected L_hdr to be aligned, got {align}");
        resolve(&mut ec).unwrap();
        assert_eq!(ec.label_off[1] % align, 0);
    }

    #[test]
    fn align_loops_pgo_gates_cold_loops_and_aligns_hot_loops() {
        let run = |entry_cnt: Option<u64>, loop_cnt: u64, skip: bool| -> u32 {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            lc.pgo_entry_count = entry_cnt;
            lc.skip_fetch_padding = skip;
            if entry_cnt.is_some() {
                lc.loop_pgo = vec![loop_cnt];
            }
            let mut ec = EmitCtx {
                forward: vec![0, 1],
                loop_header_of: vec![NONE, 0],
                label_off: vec![0, 5],
                code: vec![0x90; 16],
                fixups: vec![Fixup {
                    at: 10,
                    label: 1,
                    target: NONE,
                    jt_base: NONE,
                    ord: 0,
                    src_block: 0,
                    kind: FixKind::Rel8,
                    fuse_len: 0,
                }],
                ..Default::default()
            };
            align_loops(&lc, &mut ec, &mut [], 0)
        };
        assert_eq!(run(Some(0), 0, false), 0);
        assert_eq!(run(Some(100), 0, false), 0);
        assert_eq!(run(Some(100), 1, false), 0);
        assert!(run(Some(100), 1000, false) >= 16);
        assert_eq!(run(None, 0, true), 0);
        assert_eq!(run(Some(100), 1000, true), 0);
    }

    #[test]
    fn align_loops_gives_loops_with_calls_sixteen_bytes() {
        // A 13-byte loop at offset 3 (`call; inc; cmp; jne`): 32-byte
        // aligned as a tight loop, 16-byte aligned once the call counts.
        let run = |call_at: Option<u32>| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            ec.forward = vec![0];
            ec.loop_header_of = vec![0];
            ec.label_off = vec![3];
            ec.code = vec![0x31, 0xc0, 0x90, 0xe8, 0, 0, 0, 0, 0x48, 0xff, 0xc0, 0x48, 0x39, 0xf8, 0x75, 0x00];
            ec.fixups.push(Fixup { at: 15, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            ec.call_offs = call_at.into_iter().collect();
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            if let Some(&at) = ec.call_offs.first() {
                assert_eq!(at, ec.label_off[0], "the call moves with the loop");
            }
            (align, ec.label_off[0])
        };
        assert_eq!(run(None), (32, 32));
        assert_eq!(run(Some(3)), (16, 16));
    }

    #[test]
    fn fold_trivial_jumps_removes_fallthrough_and_inverts_hop() {
        // 0: je L_after (74 rel8, 2B)
        // 2: jmp L_end  (EB rel8, 2B)   <- private hop: folds with je -> jne L_end
        // 4: L_after: jmp L_next (EB rel8, 2B) <- fallthrough jump: removed
        // 6: L_next: nop (1B)
        // 7: L_end: ret (1B)
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2, 3],
            label_off: vec![0, 4, 6, 7],
            code: vec![
                0x74, 0, // 0: je L_after (4)
                0xEB, 0, // 2: jmp L_end (7)
                0xEB, 0, // 4: L_after: jmp L_next (6)
                0x90, // 6: L_next: nop
                0xC3, // 7: L_end: ret
            ],
            fixups: vec![
                Fixup { at: 1, label: 1, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 3, label: 3, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 5, label: 2, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
            ],
            ..Default::default()
        };
        let removed = fold_trivial_jumps(&mut ec, &mut [], 0);
        assert_eq!(removed, 4);
        resolve(&mut ec).unwrap();
        // Remaining: `jne +1 (L_end); nop; ret` => 4 bytes total.
        assert_eq!(ec.code, vec![0x75, 0x01, 0x90, 0xC3]);
    }

    #[test]
    fn add_imm_and_stack_addr_remat_emit_lea_preserving_flags() {
        use forge_codegen::PRegSet;
        // Tiny register env: 2 caller-saved (RDI, RSI) and 2 callee-saved (RBX, R12).
        // `base` and `other` fill both callee-saved regs across the call;
        // `sa` (StackAddr) and `derived` (AluImm Add +24) spill and rematerialize
        // with 0 spill slots, using LEA (0x8D) rather than ADD so RFLAGS is preserved.
        let env = RegEnv {
            allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
            callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut lc = LowerCtx::default();
        let mk_vreg = |lc: &mut LowerCtx| {
            let v = forge_codegen::VReg(lc.vreg_class.len() as u32);
            lc.vreg_class.push(RegClass::Int);
            Reg::vreg(v)
        };
        let base = mk_vreg(&mut lc);
        let other = mk_vreg(&mut lc);
        let sa = mk_vreg(&mut lc);
        let derived = mk_vreg(&mut lc);
        let sum1 = mk_vreg(&mut lc);
        let sum2 = mk_vreg(&mut lc);
        let call_clob = PRegSet::EMPTY.with(RDI).with(RSI);
        let ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: call_clob, vararg_xmm: None, nounwind: true, keeps_ymm: false, got: false });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RDI),
            defs: PRegSet::EMPTY,
            clobbers: PRegSet::EMPTY,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            got: false,
        });
        lc.insts = vec![
            MInst::Mov { rd: base, rm: Reg::preg(RDI) },
            MInst::Mov { rd: other, rm: Reg::preg(RSI) },
            MInst::StackAddr { rd: sa, slot: 0, off: 8 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: derived, rn: base, imm: 24 },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
            // Compare sets RFLAGS before using `derived`; rematerialization of
            // `derived` must emit LEA (0x8D), never ADD, to keep RFLAGS intact.
            MInst::CmpImm { sz: Sz::Q, rn: other, imm: 0 },
            MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: derived, rm: base },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum2, rn: sum1, rm: sa },
            MInst::Mov { rd: Reg::preg(RDI), rm: sum2 },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            cold: false,
            sunk: false,
            ir_block: NONE,
            shared_tail: false,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        lc.has_calls = true;
        let mut f = Function::new("remat_x86", forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]));
        f.create_stack_slot(32, 8);
        let decls = forge_ir::ModuleDecls::default();
        let mut ec = EmitCtx::default();
        let compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
        assert_eq!(ec.ra_out.num_spill_slots, 0, "expected 0 spill slots, edits={:?}", ec.ra_out.edits);
        assert!(
            ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::Remat(_))),
            "expected StackAddr Loc::Remat edit: {:?}",
            ec.ra_out.edits
        );
        assert!(
            ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::RematBase(_, Some(_)))),
            "expected AddImm Loc::RematBase edit: {:?}",
            ec.ra_out.edits
        );
        // Verify the emitted code contains exactly ONE LEA (0x8D) with disp8=24
        // (the rematerialization after the call) and the dead original AddImm
        // definition before the call was elided.
        assert!(
            ec.ra_out.dead_remat_defs.iter().any(|&(v, _)| v == derived.as_vreg().unwrap().0),
            "expected dead_remat_defs to contain `derived`: {:?}",
            ec.ra_out.dead_remat_defs
        );
        assert!(elided_copy(&lc.insts[3]), "dead AddImm def must be elided: {:?}", lc.insts[3]);
        let lea_24_count = compiled.code.windows(3).filter(|w| w[0] == 0x8d && w[2] == 24).count()
            + compiled.code.windows(4).filter(|w| w[0] == 0x8d && w[2] == 0x24 && w[3] == 24).count();
        assert_eq!(lea_24_count, 1, "expected exactly 1 LEA +24 (no dead original def) in {:02x?}", compiled.code);
        // Verify no `add r64, 24` (0x83 /0 0x18) was emitted anywhere.
        let has_add_imm_24 = compiled.code.windows(3).any(|w| w[0] == 0x83 && (w[1] & 0xf8) == 0xc0 && w[2] == 24);
        assert!(!has_add_imm_24, "must use LEA, not ADD, and elide dead def: {:02x?}", compiled.code);
    }

    #[test]
    fn shl_remat_emits_lea_preserving_flags() {
        use forge_codegen::PRegSet;
        // `scaled = base << amt` is live across the call with both callee-saved
        // regs taken, so it is rematerialized from `base` between the compare and
        // the `cmov`: it must be a LEA, never a flag-clobbering SHL.
        for amt in [1, 3] {
            let env = RegEnv {
                allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
                callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
                partially_saved: PRegSet::EMPTY,
                vector_units: 2,
            };
            let mut lc = LowerCtx::default();
            let mk_vreg = |lc: &mut LowerCtx| {
                let v = forge_codegen::VReg(lc.vreg_class.len() as u32);
                lc.vreg_class.push(RegClass::Int);
                Reg::vreg(v)
            };
            let base = mk_vreg(&mut lc);
            let other = mk_vreg(&mut lc);
            let scaled = mk_vreg(&mut lc);
            let sum1 = mk_vreg(&mut lc);
            let ci = lc.call_infos.len() as u32;
            let clobbers = PRegSet::EMPTY.with(RDI).with(RSI);
            lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers, vararg_xmm: None, nounwind: true, keeps_ymm: false, got: false });
            let ret_ci = lc.call_infos.len() as u32;
            let uses = PRegSet::EMPTY.with(RDI);
            lc.call_infos.push(CallInfo { uses, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY, vararg_xmm: None, nounwind: true, keeps_ymm: false, got: false });
            lc.insts = vec![
                MInst::Mov { rd: base, rm: Reg::preg(RDI) },
                MInst::Mov { rd: other, rm: Reg::preg(RSI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: scaled, rn: base, amt },
                MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
                MInst::CmpImm { sz: Sz::Q, rn: other, imm: 0 },
                MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: scaled, rm: base },
                MInst::Mov { rd: Reg::preg(RDI), rm: sum1 },
                MInst::Ret { info: ret_ci },
            ];
            lc.mblocks.push(crate::lower::MBlock {
                id: 0,
                cold: false,
                sunk: false,
                ir_block: NONE,
                shared_tail: false,
                start: 0,
                end: lc.insts.len() as u32,
                params: (0, 0),
                args: (0, 0),
            });
            lc.num_mblock_ids = 1;
            lc.emit_seq = vec![0];
            lc.has_calls = true;
            let f = Function::new("shl_remat", forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]));
            let decls = forge_ir::ModuleDecls::default();
            let mut ec = EmitCtx::default();
            let compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
            assert!(
                ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, _) if v == scaled.as_vreg().unwrap().0)),
                "expected a Loc::RematBase edit of the shift: {:?}",
                ec.ra_out.edits
            );
            assert!(elided_copy(&lc.insts[2]), "dead shift def must be elided: {:?}", lc.insts[2]);
            let code = &compiled.code;
            let shl = code.windows(2).any(|w| matches!(w[0], 0xC1 | 0xD1) && w[1] & 0xF8 == 0xE0);
            assert!(!shl, "amt {amt}: remat of a shift must not emit SHL: {code:02x?}");
            let lea_sib = code.windows(2).any(|w| w[0] == 0x8D && w[1] & 0x07 == 0x04);
            assert!(lea_sib, "amt {amt}: expected an indexed LEA: {code:02x?}");
        }
    }

    #[test]
    fn dead_remat_def_preserves_live_flags_for_setcc() {
        use forge_codegen::PRegSet;
        let env = RegEnv {
            allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
            callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut lc = LowerCtx::default();
        let mk_vreg = |lc: &mut LowerCtx| {
            let v = forge_codegen::VReg(lc.vreg_class.len() as u32);
            lc.vreg_class.push(RegClass::Int);
            Reg::vreg(v)
        };
        let base = mk_vreg(&mut lc);
        let other = mk_vreg(&mut lc);
        let sa = mk_vreg(&mut lc);
        let derived = mk_vreg(&mut lc);
        let sum1 = mk_vreg(&mut lc);
        let sum2 = mk_vreg(&mut lc);
        let z = mk_vreg(&mut lc);
        let sum3 = mk_vreg(&mut lc);
        let call_clob = PRegSet::EMPTY.with(RDI).with(RSI);
        let ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY,
            defs: PRegSet::EMPTY,
            clobbers: call_clob,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            got: false,
        });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RDI),
            defs: PRegSet::EMPTY,
            clobbers: PRegSet::EMPTY,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            got: false,
        });
        lc.insts = vec![
            MInst::Mov { rd: base, rm: Reg::preg(RDI) },
            MInst::Mov { rd: other, rm: Reg::preg(RSI) },
            MInst::StackAddr { rd: sa, slot: 0, off: 8 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: derived, rn: base, imm: 24 },
            // `machine_dce` drops this TEST because the preceding ADD already sets ZF.
            MInst::Test { sz: Sz::Q, rn: derived, rm: derived },
            MInst::Setcc { cc: Cc::E, rd: z },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum3, rn: other, rm: z },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
            MInst::CmpImm { sz: Sz::Q, rn: sum3, imm: 0 },
            MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: derived, rm: base },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum2, rn: sum1, rm: sa },
            MInst::Mov { rd: Reg::preg(RDI), rm: sum2 },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            cold: false,
            sunk: false,
            ir_block: NONE,
            shared_tail: false,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        lc.has_calls = true;
        let mut f = Function::new(
            "remat_flags",
            forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]),
        );
        f.create_stack_slot(32, 8);
        let decls = forge_ir::ModuleDecls::default();
        let mut ec = EmitCtx::default();
        let _compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
        let setcc_at = (0..lc.insts.len()).find(|&i| matches!(lc.insts[i], MInst::Setcc { .. })).unwrap();
        let prev = (0..setcc_at).rev().find(|&i| !elided_copy(&lc.insts[i])).unwrap();
        assert!(
            matches!(lc.insts[prev], MInst::AluImm { op: AluOp::Add, imm: 24, .. }),
            "SETE no longer reads the flags of base+24; preceded by {:?}",
            lc.insts[prev]
        );
    }

    #[test]
    fn disjoint_local_slots_shrink_x86_64_frame() {
        let mut f = Function::new("slot_color_x86", forge_ir::Signature::new(&[], &[forge_ir::Type::I64]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(forge_ir::Type::I64, 1);
        b.store(forge_ir::MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(forge_ir::Type::I64, forge_ir::MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(forge_ir::Type::I64, 2);
        b.store(forge_ir::MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(forge_ir::Type::I64, forge_ir::MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        let env = crate::regs::reg_env();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, true).unwrap();
        assert_eq!(ec.slot_off[0], ec.slot_off[1]);
        assert!(fr.fp);
        assert_eq!(fr.locals, 64);
        // On ELF this leaf has no frame record: rsp moves past the return
        // address to a 16-byte boundary.
        let mut ec = EmitCtx::default();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, false).unwrap();
        assert_eq!(ec.slot_off[0], ec.slot_off[1]);
        assert!(!fr.fp);
        assert_eq!(fr.locals, 72);
    }

    /// The offsets from rsp of a frame with `scalars` 8-byte spills, then two
    /// vector spills, and a 32-byte slot aligned to `slot_align`.
    #[test]
    fn vector_spills_use_the_alignment_of_a_realigned_frame() {
        use forge_codegen::Edit;
        let layout = |env: &RegEnv, setup: &dyn Fn(&mut LowerCtx), slot_align: u32, scalars: u32| {
            let mut lc = LowerCtx::default();
            lc.has_calls = true;
            lc.zmm = env.vector_units == 8;
            lc.ymm = env.vector_units == 4;
            setup(&mut lc);
            let mut f = Function::new("spills", forge_ir::Signature::new(&[], &[]));
            f.create_stack_slot(32, slot_align);
            let mut ec = EmitCtx::default();
            let first = scalars.next_multiple_of(2);
            ec.ra_out.num_spill_slots = first + 2 * env.vector_units;
            let edit = |s, class| Edit { gap: 0, from: Loc::Stack(s), to: Loc::Scratch, class };
            ec.ra_out.edits = (0..scalars).map(|s| edit(s, RegClass::Int)).collect();
            ec.ra_out.edits.extend((0..2).map(|v| edit(first + v * env.vector_units, RegClass::Vector)));
            let frame = layout_frame(&lc, &mut ec, env, &f, &Default::default(), false).unwrap();
            let at = |v: u32| frame.spill_off[(first + v * env.vector_units) as usize];
            // The units of a vector stay together, and nothing overlaps.
            let size = 8 * u64::from(env.vector_units);
            let mut used: Vec<(u64, u64)> = (0..scalars).map(|s| (frame.spill_off[s as usize], 8)).collect();
            used.extend([(at(0), size), (at(1), size), (ec.slot_off[0], 32)]);
            used.sort_unstable();
            assert!(used.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "{used:?}");
            assert!(used.iter().all(|&(o, n)| o + n <= frame.locals), "{used:?} in {}", frame.locals);
            for v in 0..2 {
                let base = first + v * env.vector_units;
                assert!((0..env.vector_units).all(|k| frame.spill_off[(base + k) as usize] == at(v) + 8 * u64::from(k)));
            }
            (frame.realign, [at(0), at(1)], ec.slot_off[0], frame.locals)
        };
        let plain: &dyn Fn(&mut LowerCtx) = &|_| {};
        let ymm = crate::regs::avx_reg_env();
        for scalars in 0..=16u32 {
            for align in [32, 64, 4096] {
                let (realign, at, slot, _) = layout(&ymm, plain, align, scalars);
                assert_eq!(realign, align);
                assert_eq!(slot % u64::from(align), 0);
                assert!(at.iter().all(|o| o % 32 == 0), "{scalars} scalars, slot align {align}: {at:?}");
            }
            // Overaligned outgoing arguments align rsp just the same.
            let (realign, at, ..) = layout(&ymm, &|lc| lc.outgoing_align = 32, 16, scalars);
            assert_eq!(realign, 32);
            assert!(at.iter().all(|o| o % 32 == 0), "{scalars} scalars: {at:?}");
        }
        // Six scalars take 48 bytes: 16 more align the vectors. Without the
        // alignment of rsp there is no padding (the 32-byte slot comes before
        // the vectors there), Win64 included.
        assert_eq!(layout(&ymm, plain, 32, 6).1, [64, 96]);
        assert_eq!(layout(&ymm, plain, 16, 6).1, [80, 112]);
        let win64 = |scalars| layout(&crate::regs::win64_avx_reg_env(), &|lc| lc.win64 = true, 32, scalars);
        assert!((0..=16).all(|n| win64(n).0 == 0));
        assert!((0..=16).any(|n| win64(n).1.map(|o| o % 32) == [16, 16]));
        // A 16-byte vector needs no more than 16 bytes, and a 64-byte one
        // keeps the offsets its displacements are encoded with.
        let xmm = |align| layout(&reg_env(), plain, align, 5).1.map(|o| o % 16);
        assert_eq!((xmm(16), xmm(32)), ([0, 0], [0, 0]));
        let zmm = |align| layout(&crate::regs::avx512_reg_env(), plain, align, 5).1.map(|o| o % 64);
        assert_eq!((zmm(16), zmm(32), zmm(64)), ([0, 0], [0, 0], [0, 0]));
    }

    #[test]
    fn huge_stack_slot_places_small_slots_in_rsp_window_and_rejects_unreachable() {
        let mut f = Function::new("huge_stack_x86", forge_ir::Signature::new(&[], &[forge_ir::Type::I8]));
        let huge = f.create_stack_slot(u32::MAX, 1);
        let small = f.create_stack_slot(16, 8);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p_huge = b.stack_addr(huge, 0);
        let c = b.iconst(forge_ir::Type::I8, 123);
        b.store(forge_ir::MemFlags::trusted(), c, p_huge, 2);
        let p_small = b.stack_addr(small, 0);
        b.store(forge_ir::MemFlags::trusted(), c, p_small, 0);
        let v = b.load(forge_ir::Type::I8, forge_ir::MemFlags::trusted(), p_huge, 2);
        b.ret(&[v]);

        let lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        let env = crate::regs::reg_env();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, false).unwrap();
        // Past a stack-probe page: a frame record, even in an ELF leaf.
        assert!(fr.fp);
        assert!(fr.locals >= 1u64 << 32);
        assert!(ec.slot_off[small.index()] < ec.slot_off[huge.index()]);
        assert!(ec.slot_off[huge.index()] <= X86_FRAME_MAX);

        // Two 4 GiB slots make the second slot's base unreachable from both rsp and rbp.
        let mut f2 = Function::new("too_huge_x86", forge_ir::Signature::new(&[], &[]));
        f2.create_stack_slot(u32::MAX, 1);
        f2.create_stack_slot(u32::MAX, 1);
        let mut ec2 = EmitCtx::default();
        assert!(layout_frame(&lc, &mut ec2, &env, &f2, &decls, false).is_err());
    }

    #[test]
    fn align_loops_avoids_32b_jcc_boundary_crossing_on_16b_loop() {
        // 34-byte loop (> 32B -> normally 16B aligned) whose fused `cmp` (3B at +29)
        // + `jne` (2B at +32) crosses byte +32 when the header is at 0 mod 32,
        // but sits cleanly inside [32, 64) when the header is at 16 mod 32.
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        ec.forward = vec![0];
        ec.loop_header_of = vec![0];
        ec.label_falls_in = vec![false];
        let mut code = vec![0x90u8; 2];
        let hdr = code.len() as u32;
        ec.label_off = vec![hdr];
        code.extend(std::iter::repeat_n(0x90u8, 29));
        code.extend_from_slice(&[0x49, 0x3b, 0x1f]);
        code.extend_from_slice(&[0x75, 0x00]);
        let at = code.len() as u32 - 1;
        ec.code = code;
        ec.fixups.push(Fixup { at, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 3 });
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        resolve(&mut ec).unwrap();
        assert_eq!(align, 32);
        assert_eq!(ec.label_off[0] % 32, 16, "header should pick clean 16 mod 32 parity");
    }

    #[test]
    fn short_loop_with_a_second_return_path_respects_branch_and_table_ranges() {
        // A conditional backedge to h and a later short jump into its body.
        // The exit before h can constrain padding independently of either.
        let run = |h: u32, span: u32, exit: bool, table: bool, side: bool, jump_in: bool| {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            let mut ec = EmitCtx {
                short_tables: table,
                forward: vec![0, 1, 2],
                loop_header_of: vec![0, NONE, NONE],
                label_falls_in: vec![false, true, false],
                label_off: vec![h, h + 3, 10],
                code: vec![0x90; if table { 32_737 } else { (h + span + 20) as usize }],
                ..Default::default()
            };
            let mut branch = |at: u32, label, opcode, fuse_len| {
                ec.code[at as usize - 1] = opcode;
                ec.code[at as usize] = 0;
                ec.fixups.push(Fixup { at, label, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len });
            };
            if jump_in {
                branch(h - 1, 1, 0xeb, 0);
            }
            if exit {
                branch(h + 12, 2, 0x74, 0);
            }
            branch(h + span - 1, 0, 0x75, 3);
            if side {
                branch(h + span + 19, 1, 0xeb, 0);
            }
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            if exit {
                assert_eq!(ec.code[ec.label_off[0] as usize + 12] as i8, -115);
            }
            if table {
                // A first table at 32768 can just reach code offset 0.
                let base = ec.code.len().next_multiple_of(4);
                assert!(i16::try_from(-(base as i32)).is_ok());
            }
            (align, ec.label_off[0])
        };
        assert_eq!(run(2, 20, false, false, true, true), (64, 64));
        assert_eq!(run(2, 42, false, false, true, true), (64, 64));
        assert_eq!(run(2, 20, false, false, false, true), (32, 32));
        // Even an outer loop must not execute extra NOPs on entry. The
        // label metadata may predate the removal of a jump to the next block.
        assert_eq!(run(2, 20, false, false, true, false), (32, 32));
        assert_eq!(run(65, 20, false, true, true, true), (32, 96));
        // A -115 displacement leaves 13 bytes. Both 64 and 32 need 16.
        assert_eq!(run(112, 20, true, false, true, true), (16, 112));
        // The fused comparison would cross a 32-byte boundary at phase 0.
        assert_eq!(run(2, 34, false, false, true, true), (32, 16));
    }

    /// Padding goes before the end of a function only where it never runs, and
    /// only if the end is short enough for one line.
    #[test]
    fn only_a_short_return_that_nothing_falls_into_is_kept_in_one_line() {
        let ends = |before: [u8; 2], jumps: bool, len: u32, last: u8, inside: bool| {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0, NONE];
            ec.forward = vec![0, 1, 2];
            ec.label_off = vec![4, 60, 60 + len];
            ec.code = vec![0x90; 90];
            ec.code[58..60].copy_from_slice(&before);
            // (As in `add ebx, eax`.)
            ec.code[61] = 0xc3;
            ec.code[59 + len as usize] = last;
            let branch = |at: u32, label: u32, src_block: u32| Fixup { at, label, target: NONE, jt_base: NONE, ord: NONE, src_block, kind: FixKind::Rel8, fuse_len: 0 };
            ec.fixups = vec![branch(11, 1, u32::from(!inside)), branch(31, 0, 0)];
            if jumps {
                ec.fixups.push(branch(59, 0, 0));
            }
            let mut out = smallvec::SmallVec::new();
            returns_behind_loops(&lc, &ec, &[(4, 32)], &[0], &mut out);
            out.to_vec()
        };
        assert_eq!(ends([0xeb, 0], true, 5, 0xc3, true), [(60, 4, 5)]);
        assert_eq!(ends([0xeb, 0], true, 16, 0xc3, true), [(60, 4, 16)]);
        assert_eq!(ends([0x5b, 0xc3], false, 5, 0xc3, true), [(60, 4, 5)]);
        // A conditional branch or another instruction before it.
        assert!(ends([0x74, 0], true, 5, 0xc3, true).is_empty());
        assert!(ends([0x31, 0xc0], false, 5, 0xc3, true).is_empty());
        // Too long, no return, not a way out of the loop.
        assert!(ends([0xeb, 0], true, 17, 0xc3, true).is_empty());
        assert!(ends([0xeb, 0], true, 5, 0x90, true).is_empty());
        assert!(ends([0xeb, 0], true, 5, 0xc3, false).is_empty());
    }

    #[test]
    fn short_loop_with_longer_paths_starts_where_they_touch_the_fewest_lines() {
        // A loop at `h`, entered by a jump over its padding or fallen into.
        // Its branches: opcode, last byte, target (both from the header).
        let run = |h: u32, jumped_over: bool, branches: &[(u8, i32, i32)], call: Option<u32>, table: bool| {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            let mut ec = EmitCtx { short_tables: table, code: vec![0x90; h as usize + 200], ..Default::default() };
            ec.call_offs.extend(call.map(|at| h + at));
            let mut branch = |opcode: u8, last: i32, target: i32| {
                let (at, target) = (h.wrapping_add_signed(last), h.wrapping_add_signed(target));
                let label = ec.label_off.iter().position(|&l| l == target).unwrap_or_else(|| {
                    ec.label_off.push(target);
                    ec.label_off.len() - 1
                }) as u32;
                ec.code[at as usize - 1] = opcode;
                ec.fixups.push(Fixup { at, label, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            };
            if jumped_over {
                branch(0xeb, -1, 3);
            }
            for &(opcode, last, target) in branches {
                branch(opcode, last, target);
            }
            let labels = ec.label_off.len();
            let header = ec.label_off.iter().position(|&l| l == h).unwrap();
            ec.forward = (0..labels as u32).collect();
            ec.label_falls_in = vec![false; labels];
            ec.loop_header_of = vec![NONE; labels];
            ec.loop_header_of[header] = 0;
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            (align, ec.label_off[header])
        };
        // Three jumps back to 3, after two tests. 3..=40 and 77..=91 are a line
        // each, and so are 3..=61 and 92..=120.
        let decoder = [(0x79, 21, 0), (0x72, 40, 77), (0x73, 61, 92), (0xeb, 76, 3), (0xeb, 91, 3), (0xeb, 120, 3)];
        assert_eq!(run(10, true, &decoder, None, false), (64, 64));
        // Where the short loop would end on a 32-byte boundary, two bytes
        // further cost no line.
        let mut longer = decoder;
        longer[0] = (0x79, 31, 0);
        assert_eq!(run(10, true, &longer, None, false), (64, 64 + 2));
        // They do here: the last end is up to 127.
        longer[5] = (0xeb, 127, 3);
        assert_eq!(run(10, true, &longer, None, false), (64, 64));
        // One jump back, two ends that run into it. 102..=131 is in one line
        // from 26 on, and nothing else gets more of them.
        let one_back = [(0x79, 33, 0), (0x7d, 55, 113), (0x7d, 75, 102), (0xeb, 131, 8)];
        assert_eq!(run(10, true, &one_back, None, false), (64, 26));
        assert_eq!(run(40, true, &one_back, None, false), (64, 64 + 26));
        // The turn goes up to the last branch into an end.
        let mut twice = one_back.to_vec();
        twice.insert(1, (0x7d, 45, 102));
        assert_eq!(run(10, true, &twice, None, false), (64, 26));
        // A short loop that would not fit in the line there keeps it whole.
        let mut wider = one_back;
        wider[0] = (0x79, 39, 0);
        assert_eq!(run(10, true, &wider, None, false), (64, 64));
        // The jumps may also go back to the header itself.
        let to_header = [(0x79, 43, 0), (0x72, 64, 102), (0x73, 86, 117), (0xeb, 101, 0), (0xeb, 116, 0), (0xeb, 126, 0)];
        assert_eq!(run(10, true, &to_header, None, false), (64, 64));
        // The other rules hold for a single longer path, for a call in one of
        // the paths, for padding that runs, and with half-width jump tables.
        assert_eq!(run(10, true, &[(0x79, 22, 0), (0x7d, 44, 105), (0xeb, 119, 3)], None, false), (64, 64));
        assert_eq!(run(10, true, &decoder, Some(100), false), (64, 64));
        assert_eq!(run(10, false, &decoder, None, false), (32, 32));
        assert_eq!(run(10, true, &decoder, None, true), (32, 32));
        // A short branch over the header with 30 bytes to spare.
        let mut near = vec![(0x79, 21, 0), (0x74, 30, -67)];
        near.extend_from_slice(&decoder[1..]);
        assert_eq!(run(80, true, &near, None, false), (32, 64 + 32));
    }

    #[test]
    fn align_loops_caps_fallthrough_32b_padding_for_nested_loops_only() {
        let run = |nested: bool| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = if nested { vec![NONE, 0] } else { vec![NONE, NONE] };
            lc.loop_of = vec![1];
            ec.forward = vec![0];
            ec.loop_header_of = vec![1];
            ec.label_falls_in = vec![true];
            let mut code = vec![0x90u8; 8];
            let hdr = code.len() as u32;
            ec.label_off = vec![hdr];
            code.extend(std::iter::repeat_n(0x90u8, 20));
            code.extend_from_slice(&[0x75, 0x00]);
            let at = code.len() as u32 - 1;
            ec.code = code;
            ec.fixups.push(Fixup { at, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            (align, ec.label_off[0])
        };
        assert_eq!(run(true), (16, 16), "nested fallthrough loop caps padding at 15B");
        assert_eq!(run(false), (32, 32), "top-level loop keeps full 32B alignment");
    }

    #[test]
    fn fast_o0_handles_tied_fixed_regs_calls_and_large_frames() {
        use forge_codegen::TargetIsa;
        let mut src = String::from(
            "decl @helper(i64, i64, i64, i64) -> i64 import\n\
             func @stress_x86(i64, i64, i64, f64, v128) -> i64 export {\n",
        );
        for i in 0..8 {
            src.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
        }
        src.push_str(
            "block0(a: i64, b: i64, c: i64, fx: f64, vx: v128):\n\
               zero = iconst.i64 0\n\
               jump block1(a, b, zero)\n\
             block1(x: i64, y: i64, i: i64):\n\
               lim = iconst.i64 8\n\
               cond = icmp ult i, lim\n\
               brif cond, block2, block3\n\
             block2:\n\
               s1 = ishl x, y\n\
               s2 = sshr s1, c\n\
               s3 = ushr s2, b\n\
               one = iconst.i64 1\n\
               denom = bor y, one\n\
               q = sdiv s3, denom\n\
               rem = srem s3, denom\n\
               prod = imul q, x\n\
               diff = isub prod, rem\n\
               gt = icmp sgt diff, x\n\
               sel = select gt, diff, y\n\
               fa = fadd fx, fx\n\
               fb = fsub fa, fx\n\
               fm = fmin fa, fb\n\
               fi = ftos_sat.i64 fm\n\
               va = viadd.i64x2 vx, vx\n\
               vl = extractlane.i64x2 va, 0\n\
               res = call @helper(sel, fi, vl, c)\n\
               nx = iadd res, x\n\
               ni = iadd i, one\n\
               jump block1(nx, y, ni)\n\
             block3:\n",
        );
        let mut acc = "x".to_string();
        for i in 0..8 {
            src.push_str(&format!(
                "  lifetime_start ss{i}\n\
                   p{i} = stack_addr ss{i}\n\
                   store {acc}, p{i}\n\
                   v{i} = load.i64 p{i}\n\
                   lifetime_end ss{i}\n"
            ));
            acc = format!("v{i}");
        }
        src.push_str(&format!("  return {acc}\n}}\n"));

        let module = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&module).unwrap();
        let (_, f) = module.defined_funcs().next().unwrap();

        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"] {
            let isa = crate::X64Isa::new(forge_codegen::Triple::parse(triple_str).unwrap());
            let mut fast_ctx = forge_codegen::CodegenContext::new();
            fast_ctx.fast = true;
            let mut full_ctx = forge_codegen::CodegenContext::new();

            let fast_cf = isa.compile_function(&module.decls, f, &mut fast_ctx).unwrap();
            let full_cf = isa.compile_function(&module.decls, f, &mut full_ctx).unwrap();
            assert!(!fast_cf.code.is_empty(), "{triple_str}: empty fast code");
            assert!(!full_cf.code.is_empty(), "{triple_str}: empty full code");

            // Frame layout on >4 KiB sequential slots must still color them into ~1 KiB.
            let mut lc = LowerCtx::default();
            lc.win64 = triple_str.contains("windows");
            lc.msvc = triple_str.contains("msvc");
            lc.fast = true;
            let mut ec_fast = EmitCtx::default();
            let env = if lc.win64 { crate::regs::win64_reg_env() } else { crate::regs::reg_env() };
            let fr_fast = layout_frame(&lc, &mut ec_fast, &env, f, &module.decls, false).unwrap();
            lc.fast = false;
            let mut ec_full = EmitCtx::default();
            let fr_full = layout_frame(&lc, &mut ec_full, &env, f, &module.decls, false).unwrap();
            assert!(
                fr_fast.locals <= 2048,
                "{triple_str}: fast -O0 must still color >4 KiB frames, got {} bytes",
                fr_fast.locals
            );
            assert_eq!(fr_fast.locals, fr_full.locals, "{triple_str}: >4 KiB frame size diverged");

            // Switching the same context back to fast=false must match a fresh full compile.
            fast_ctx.fast = false;
            let parity_cf = isa.compile_function(&module.decls, f, &mut fast_ctx).unwrap();
            assert_eq!(parity_cf.code, full_cf.code, "{triple_str}: fast=false parity mismatch");
            assert_eq!(parity_cf.relocs, full_cf.relocs, "{triple_str}: reloc parity mismatch");
        }
    }

    #[test]
    fn symbol_addr_hoists_out_of_call_free_and_side_call_loops_with_cap() {
        use forge_codegen::TargetIsa;
        let triple = forge_codegen::Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let isa = crate::X64Isa::new(triple);

        // 1. Call-free byte-scan loop: `symbol_addr @tbl` hoists to preheader
        //    so its relocation appears BEFORE the loop body.
        let call_free_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
func @scan(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z), block3(len)
block1(i: i64):
  sym = symbol_addr @tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block3(i), block2
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ugt len, i1
  brif more, block1(i1), block3(len)
block3(res: i64):
  return res
}
"#;
        let m = forge_ir::parse::parse_module(call_free_ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        // Hoisted into block0 (preheader), not emitted in block1 (loop header).
        let b0 = &lc.mblocks[0];
        let b1 = &lc.mblocks[1];
        assert!(
            lc.insts[b0.start as usize..b0.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })),
            "expected SymbolAddr hoisted into preheader"
        );
        assert!(
            !lc.insts[b1.start as usize..b1.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })),
            "expected no SymbolAddr remaining in loop body"
        );
        let cf = isa.compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::new()).unwrap();
        assert_eq!(cf.relocs.len(), 1, "expected a single hoisted table relocation");

        // 2. Loop with a rare side-call: `symbol_addr @tbl` on the call-free
        //    fast cycle is hoisted and marked `remat_keep_across_call`.
        let side_call_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
decl @on_hit(i8) import
func @scan_cb(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z, z), block4(z)
block1(i: i64, hits: i64):
  sym = symbol_addr @tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block2, block3(hits)
block2:
  call @on_hit(e)
  one = iconst.i64 1
  h1 = iadd hits, one
  jump block3(h1)
block3(h: i64):
  one2 = iconst.i64 1
  i1 = iadd i, one2
  more = icmp ugt len, i1
  brif more, block1(i1, h), block4(h)
block4(res: i64):
  return res
}
"#;
        let m2 = forge_ir::parse::parse_module(side_call_ir).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        let (_, f2) = m2.defined_funcs().next().unwrap();
        let mut lc2 = LowerCtx::default();
        crate::lower::Lower { f: f2, decls: &m2.decls, c: &mut lc2, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!lc2.remat_keep_across_call.is_empty(), "expected remat_keep_across_call set for fast-cycle symbol");
        let cf2 = isa.compile_function(&m2.decls, f2, &mut forge_codegen::CodegenContext::new()).unwrap();
        let tbl_relocs = cf2.relocs.iter().filter(|r| matches!(r.target, forge_codegen::RelocTarget::Data(_))).count();
        assert_eq!(tbl_relocs, 1, "expected table address kept in callee-saved reg across side call");

        // 3. Per-loop cap: a loop referencing 4 distinct lookup tables hoists
        //    at most 2 to avoid register-pressure blowups.
        let capped_ir = r#"
data @t0 local rodata align 1 = "\01\02"
data @t1 local rodata align 1 = "\03\04"
data @t2 local rodata align 1 = "\05\06"
data @t3 local rodata align 1 = "\07\08"
func @four_tables(i64, i64) -> i64 export {
block0(n: i64, idx: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  s0 = symbol_addr @t0
  s1 = symbol_addr @t1
  s2 = symbol_addr @t2
  s3 = symbol_addr @t3
  p0 = iadd s0, idx
  p1 = iadd s1, idx
  p2 = iadd s2, idx
  p3 = iadd s3, idx
  b0 = load.i8 notrap p0
  b1 = load.i8 notrap p1
  b2 = load.i8 notrap p2
  b3 = load.i8 notrap p3
  u0 = uext.i64 b0
  u1 = uext.i64 b1
  u2 = uext.i64 b2
  u3 = uext.i64 b3
  a0 = iadd u0, u1
  a1 = iadd u2, u3
  a2 = iadd a0, a1
  acc1 = iadd acc, a2
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, acc1), block2
block2:
  return acc1
}
"#;
        let m3 = forge_ir::parse::parse_module(capped_ir).unwrap();
        forge_ir::verify::verify_module(&m3).unwrap();
        let (_, f3) = m3.defined_funcs().next().unwrap();
        let mut lc3 = LowerCtx::default();
        crate::lower::Lower { f: f3, decls: &m3.decls, c: &mut lc3, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pre_syms = lc3.insts[lc3.mblocks[0].start as usize..lc3.mblocks[0].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        assert_eq!(pre_syms, 2, "expected per-loop symbol hoist cap of 2");

        // 4. GOT-indirect (`import`) symbols must not be hoisted out of loops.
        let got_ir = r#"
data @ext_tbl import rodata align 1 = ""
func @scan_ext(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z), block3(len)
block1(i: i64):
  sym = symbol_addr @ext_tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block3(i), block2
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ugt len, i1
  brif more, block1(i1), block3(len)
block3(res: i64):
  return res
}
"#;
        let m4 = forge_ir::parse::parse_module(got_ir).unwrap();
        forge_ir::verify::verify_module(&m4).unwrap();
        let (_, f4) = m4.defined_funcs().next().unwrap();
        let mut lc4 = LowerCtx::default();
        crate::lower::Lower { f: f4, decls: &m4.decls, c: &mut lc4, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pre_has_sym = lc4
            .mblocks
            .iter()
            .filter(|mb| mb.ir_block == 0)
            .any(|mb| lc4.insts[mb.start as usize..mb.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })));
        let body_has_got_sym = lc4
            .mblocks
            .iter()
            .filter(|mb| mb.ir_block == 1)
            .any(|mb| lc4.insts[mb.start as usize..mb.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { got: true, .. })));
        assert!(!pre_has_sym, "expected GOT symbol not hoisted into preheader");
        assert!(
            body_has_got_sym,
            "expected GOT symbol kept inside loop body: mblocks={:?}, insts={:?}",
            lc4.mblocks, lc4.insts
        );

        // 5. Pre-existing entry-block `SymbolAddr` (not hoisted for the loop)
        //    must not be flagged in `remat_keep_across_call`.
        let pre_entry_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
decl @on_hit(i8) import
func @scan_pre_entry(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  sym = symbol_addr @tbl
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z, z), block4(z)
block1(i: i64, hits: i64):
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block2, block3(hits)
block2:
  call @on_hit(e)
  one = iconst.i64 1
  h1 = iadd hits, one
  jump block3(h1)
block3(h: i64):
  one2 = iconst.i64 1
  i1 = iadd i, one2
  more = icmp ugt len, i1
  brif more, block1(i1, h), block4(h)
block4(res: i64):
  return res
}
"#;
        let m5 = forge_ir::parse::parse_module(pre_entry_ir).unwrap();
        forge_ir::verify::verify_module(&m5).unwrap();
        let (_, f5) = m5.defined_funcs().next().unwrap();
        let mut lc5 = LowerCtx::default();
        crate::lower::Lower { f: f5, decls: &m5.decls, c: &mut lc5, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            lc5.remat_keep_across_call.is_empty(),
            "pre-existing entry-block symbol must not be flagged in remat_keep_across_call"
        );
    }

    #[test]
    fn hoist_pool_consts_hoists_repeated_fabs_and_folds_avx_load() {
        let ir = r#"func @sum_abs(i64, i64) -> v128 export target_features "avx" {
block0(p: i64, n: i64):
  z = vconst 0, 0
  i0 = iconst.i64 0
  ok0 = icmp ult i0, n
  brif ok0, block1(i0, z), block2(z)
block1(i: i64, acc: v128):
  five = iconst.i64 5
  off = ishl i, five
  a0 = iadd p, off
  v0 = load.v128 notrap a0
  v1 = load.v128 notrap a0+16
  f0 = vfabs.f32x4 v0
  f1 = vfabs.f32x4 v1
  s0 = vfadd.f32x4 acc, f0
  s1 = vfadd.f32x4 s0, f1
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, s1), block2(s1)
block2(res: v128):
  return res
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        lc.avx = true;
        crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pool_before = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        assert_eq!(pool_before, 2, "expected 2 VAluPoolV before hoist");
        hoist_pool_consts(&mut lc);
        let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        let mem_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::ANDPS, .. })).count();
        let loads_after = lc.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count();
        assert_eq!(pool_after, 0, "repeated VAluPoolV should be hoisted");
        assert_eq!(mem_after, 2, "single-use V128 loads should fold into VAluMem ANDPS on AVX");
        assert_eq!(loads_after, 0, "folded V128 loads should be dropped");
        use forge_codegen::TargetIsa;
        let isa = crate::X64Isa::new(crate::Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = forge_codegen::CodegenContext::default();
        isa.compile_function(&m.decls, f, &mut ctx).unwrap();
    }

    #[test]
    fn hoist_pool_consts_avx_load_fold_bails_when_addr_reg_redefined() {
        use crate::lower::MBlock;
        use forge_codegen::reg::{RegClass, VReg};
        let build = |use_index: bool, clobber: fn(Reg, Reg) -> MInst| -> LowerCtx {
            let mut lc = LowerCtx::default();
            lc.avx = true;
            let mut alloc = |cls: RegClass| -> Reg {
                let id = lc.vreg_class.len() as u32;
                lc.vreg_class.push(cls);
                Reg::vreg(VReg(id))
            };
            let base = alloc(RegClass::Int);
            let idx = alloc(RegClass::Int);
            let other = alloc(RegClass::Int);
            let v0 = alloc(RegClass::Float);
            let v1 = alloc(RegClass::Float);
            let r0 = alloc(RegClass::Float);
            let r1 = alloc(RegClass::Float);
            let mem0 = if use_index {
                AMode::Index { base, index: idx, shift: 0, disp: 0 }
            } else {
                AMode::Base { base, disp: 0 }
            };
            let mem1 = AMode::Base { base: other, disp: 0 };
            let clobber_reg = if use_index { idx } else { base };

            // block 0: preheader -> block 1
            lc.num_mblock_ids = 2;
            lc.loop_parent = vec![u32::MAX];
            lc.loop_of = vec![u32::MAX, 0];
            let b0_start = lc.insts.len() as u32;
            lc.insts.push(MInst::Jump { target: 1 });
            let b0_end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { id: 0, ir_block: 0, start: b0_start, end: b0_end, ..MBlock::default() });

            // block 1: self-loop with two VAluPoolV ANDPS ops; first load's
            // base/index reg is redefined before the VAluPoolV use.
            let b1_start = lc.insts.len() as u32;
            lc.insts.push(MInst::Load { op: LoadOp::V128, rd: v0, mem: mem0 });
            lc.insts.push(clobber(clobber_reg, other));
            lc.insts.push(MInst::VAluPoolV {
                op: sse::ANDPS,
                rd: r0,
                rn: v0,
                bits: [0x7fff_ffff_7fff_ffff, 0x7fff_ffff_7fff_ffff],
                wide: false,
            });
            lc.insts.push(MInst::Load { op: LoadOp::V128, rd: v1, mem: mem1 });
            lc.insts.push(MInst::VAluPoolV {
                op: sse::ANDPS,
                rd: r1,
                rn: v1,
                bits: [0x7fff_ffff_7fff_ffff, 0x7fff_ffff_7fff_ffff],
                wide: false,
            });
            lc.insts.push(MInst::Jump { target: 1 });
            let b1_end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { id: 1, ir_block: 1, start: b1_start, end: b1_end, ..MBlock::default() });
            lc
        };

        type ClobberFn = fn(Reg, Reg) -> MInst;
        let cases: [(&str, bool, ClobberFn); 4] = [
            ("mov redefines base", false, |dst, src| MInst::Mov { rd: dst, rm: src }),
            ("lea redefines base", false, |dst, src| MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Base { base: src, disp: 16 } }),
            ("load redefines base", false, |dst, src| MInst::Load { op: LoadOp::Q64, rd: dst, mem: AMode::Base { base: src, disp: 0 } }),
            ("lea redefines index", true, |dst, src| MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Base { base: src, disp: 8 } }),
        ];

        for (label, use_index, clobber) in cases {
            let mut lc = build(use_index, clobber);
            hoist_pool_consts(&mut lc);
            let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
            let mem_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::ANDPS, .. })).count();
            let loads_after = lc.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count();
            assert_eq!(pool_after, 0, "{label}: VAluPoolV should still hoist");
            assert_eq!(mem_after, 1, "{label}: only the unclobbered second load may fold into VAluMem");
            assert_eq!(loads_after, 1, "{label}: clobbered first V128 load must NOT be folded/dropped");
        }
    }

    #[test]
    fn hoist_pool_consts_skips_under_high_vector_register_pressure() {
        use crate::lower::MBlock;
        use forge_codegen::reg::{RegClass, VReg};
        let mut lc = LowerCtx::default();
        lc.avx = true;
        let mut alloc = |cls: RegClass| -> Reg {
            let id = lc.vreg_class.len() as u32;
            lc.vreg_class.push(cls);
            Reg::vreg(VReg(id))
        };
        // 15 loop-carried vector registers saturate the 15-reg YMM file.
        let live_vecs: Vec<Reg> = (0..15).map(|_| alloc(RegClass::Vector)).collect();
        let tmp: Vec<Reg> = (0..13).map(|_| alloc(RegClass::Vector)).collect();
        let r0 = alloc(RegClass::Vector);
        let r1 = alloc(RegClass::Vector);

        lc.num_mblock_ids = 2;
        lc.loop_parent = vec![u32::MAX];
        lc.loop_of = vec![u32::MAX, 0];
        let b0_start = lc.insts.len() as u32;
        lc.insts.push(MInst::Jump { target: 1 });
        let b0_end = lc.insts.len() as u32;
        lc.mblocks.push(MBlock { id: 0, ir_block: 0, start: b0_start, end: b0_end, ..MBlock::default() });

        let p_start = lc.params_pool.len() as u32;
        for &v in &live_vecs {
            lc.params_pool.push(v.as_vreg().unwrap());
        }
        let p_end = lc.params_pool.len() as u32;
        let b1_start = lc.insts.len() as u32;
        for (idx, &v) in live_vecs[..13].iter().enumerate() {
            lc.insts.push(MInst::VexAlu256 { op: sse::PADDD, rd: tmp[idx], rn: v, rm: live_vecs[13] });
        }
        lc.insts.push(MInst::VAluPoolV {
            op: sse::PSHUFB,
            rd: r0,
            rn: live_vecs[13],
            bits: [0x0100_0302_0504_0706, 0x0908_0b0a_0d0c_0f0e],
            wide: true,
        });
        lc.insts.push(MInst::VAluPoolV {
            op: sse::PSHUFB,
            rd: r1,
            rn: live_vecs[14],
            bits: [0x0100_0302_0504_0706, 0x0908_0b0a_0d0c_0f0e],
            wide: true,
        });
        lc.insts.push(MInst::Jump { target: 1 });
        let b1_end = lc.insts.len() as u32;
        lc.mblocks.push(MBlock { id: 1, ir_block: 1, params: (p_start, p_end), start: b1_start, end: b1_end, ..MBlock::default() });

        hoist_pool_consts(&mut lc);
        let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        assert_eq!(pool_after, 2, "high-pressure vector loop must keep VAluPoolV folded instead of hoisting");
    }

    #[test]
    fn opt_size_function_alignment_is_one_unless_required() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};

        let compile = |triple: &str, ir: &str, relocatable_jt: bool, cold: Option<bool>| -> CompiledFunction {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = crate::X64Isa::new(Triple::parse(triple).unwrap());
            let mut ctx = CodegenContext::default();
            ctx.relocatable_jump_tables = relocatable_jt;
            ctx.function_cold = cold;
            isa.compile_function(&m.decls, f, &mut ctx).unwrap()
        };
        let linux = "x86_64-unknown-linux-gnu";
        let darwin = "x86_64-apple-darwin";
        let win64 = "x86_64-pc-windows-msvc";

        // 1. Plain -Oz and -Os functions (including loops) align to 1 byte on all x86-64 targets.
        for triple in [linux, darwin, win64] {
            for policy in ["s", "z"] {
                let simple = format!(
                    "func @plain(i64, i64) -> i64 export {{\n  opt_size {policy}\nblock0(a: i64, b: i64):\n  r = iadd a, b\n  return r\n}}\n"
                );
                let cf = compile(triple, &simple, false, None);
                assert_eq!(cf.align, 1, "{triple}: opt_size {policy} plain function must have align 1");

                let looped = format!(
                    "func @looped(i64, i64) -> i64 export {{\n  opt_size {policy}\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}}\n"
                );
                let cf = compile(triple, &looped, false, None);
                assert_eq!(cf.align, 1, "{triple}: opt_size {policy} loop function must have align 1");
            }
        }

        // 2. Non-size-optimized functions preserve existing alignment (small
        // power-of-two >= 4, loops >= 16, link-isolated cold non-opt_size == 4).
        let plain_speed = "func @plain(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = iadd a, b\n  return r\n}\n";
        let cf_plain_speed = compile(linux, plain_speed, false, None);
        assert!(cf_plain_speed.align >= 4 && cf_plain_speed.align.is_power_of_two(), "got {}", cf_plain_speed.align);

        let loop_speed = "func @looped(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}\n";
        let cf_loop_speed = compile(linux, loop_speed, false, None);
        assert!(cf_loop_speed.align >= 16, "O2/O3 loop function must stay >= 16B aligned, got {}", cf_loop_speed.align);
        let cf_loop_cold = compile(darwin, loop_speed, false, Some(true));
        assert_eq!(cf_loop_cold.align, 4, "link-isolated cold non-opt_size function keeps 4-byte floor");

        // 3. Explicit function alignment attribute is preserved under -Oz.
        let explicit_align = "func @aligned(i64) -> i64 export align 16 {\n  opt_size z\nblock0(x: i64):\n  return x\n}\n";
        let cf_explicit = compile(linux, explicit_align, false, None);
        assert_eq!(cf_explicit.align, 16, "-Oz function with explicit align 16 must preserve align 16");

        // 4. A literal is outside the code: it keeps its own alignment, and
        // the function the 1 byte of -Oz.
        let literal_pool = "func @fp(f64) -> f64 export {\n  opt_size z\nblock0(x: f64):\n  c = fconst.f64 0x400921fb54442d18\n  r = fadd x, c\n  return r\n}\n";
        let cf_pool = compile(linux, literal_pool, false, None);
        assert_eq!(cf_pool.align, 1, "a literal does not align the function that reads it");
        let [pi] = &cf_pool.constants[..] else { panic!("{:?}", cf_pool.constants) };
        assert_eq!((&pi.bytes[..], pi.align, pi.refs.len()), (&0x400921fb54442d18u64.to_le_bytes()[..], 8, 1));

        // 5. So does a switch value table (8 bytes).
        let mut vt_cases = Vec::new();
        let mut vt_arms = String::new();
        for i in 0..8u64 {
            vt_cases.push(format!("{i}: block{}", i + 1));
            let val = 0x0123_4567_89ab_cdef_i64.wrapping_mul(i as i64 | 1);
            vt_arms.push_str(&format!("block{}:\n  v{i} = iconst.i64 {val}\n  jump block10(v{i})\n", i + 1));
        }
        let value_table_ir = format!(
            "func @vt(i32) -> i64 export {{\n  opt_size z\nblock0(x: i32):\n  switch x, block9 [{}]\n{vt_arms}block9:\n  d = iconst.i64 7\n  jump block10(d)\nblock10(r: i64):\n  return r\n}}\n",
            vt_cases.join(", ")
        );
        let cf_vt = compile(linux, &value_table_ir, false, None);
        assert_eq!(cf_vt.align, 1, "a value table does not align the function that reads it");
        let [table] = &cf_vt.constants[..] else { panic!("{:?}", cf_vt.constants) };
        assert_eq!((table.bytes.len(), table.align, table.refs.len()), (8 * 8, 8, 1));

        // 6. Inline jump table alignment (4 bytes) is preserved under -Oz;
        // out-of-line relocatable jump tables keep 1-byte function alignment.
        let mut jt_cases = Vec::new();
        let mut jt_arms = String::new();
        for i in 0..8u64 {
            jt_cases.push(format!("{i}: block{}", i + 1));
            jt_arms.push_str(&format!(
                "block{}:\n  k{i} = iconst.i64 {}\n  r{i} = iadd y, k{i}\n  return r{i}\n",
                i + 1,
                (i + 1) * 100
            ));
        }
        let jt_ir = format!(
            "func @jt(i32, i64) -> i64 export {{\n  opt_size z\nblock0(x: i32, y: i64):\n  switch x, block9 [{}]\n{jt_arms}block9:\n  return y\n}}\n",
            jt_cases.join(", ")
        );
        let cf_jt_inline = compile(linux, &jt_ir, false, None);
        assert!(cf_jt_inline.jump_tables.is_empty(), "expected inline jump table");
        assert_eq!(cf_jt_inline.align, 4, "-Oz function with inline jump table must preserve 4-byte alignment");
        let cf_jt_reloc = compile(linux, &jt_ir, true, None);
        assert!(!cf_jt_reloc.jump_tables.is_empty(), "expected out-of-line relocatable jump table");
        assert_eq!(cf_jt_reloc.align, 1, "-Oz function with out-of-line jump table keeps 1-byte alignment");
    }

}
