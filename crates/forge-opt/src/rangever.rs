//! Loop versioning on range checks (`range_version`).
//!
//! ```text
//! p:  jump h(0, s)                       p:  g = n <= len_a - 1 && 1 <= len_a && n <= len_b
//! h(i, q):                                   brif g, h'(0, s), h(0, s)
//!     brif q == s + n, exit, b0          h'(i, q):                (the copy)
//! b0: brif i + 1 < len_a, b1, panic          brif q == s + n, exit, b0'
//! b1: brif i < len_b, b2, panic          b0': jump b1'
//! b2: ...                                b1': jump b2'
//!     jump h(i + 1, q + 1)               b2': ...
//!                                            jump h'(i + 1, q + 1)
//!                                        h(i, q): (the loop as it was)
//! ```
//! A loop that indexes slices with its induction variable, against lengths
//! its own test does not bound (`for (i, c) in s.iter().enumerate() {
//! row[i + 1] = .. row[i] .. }`: the test is on the iterator, the checks on
//! `row`), runs a compare and a branch per index every trip. Each such check is the
//! index `x0 + t` against a bound `len` fixed in the loop, where `t` counts
//! the trips: before the loop, `x0 <= len && n <= len - x0`, with `n` the
//! trips the loop's own test allows, says every check of every trip passes.
//! When it holds, a copy of the loop without the checks runs; otherwise
//! the loop as it was, which fails the same check at the same trip with the
//! same values. Every trip of either copy does what the loop did, so this
//! is the same program; only the branches the guard decided go.
//!
//! The loop qualifies when:
//! * it is an innermost non-cold loop of at most [`MAX_BODY`] instructions
//!   and [`MAX_BLOCKS`] blocks, with no calls, invokes, landing pads, or
//!   switches inside the loop body;
//! * it has one outside entry edge (not an `invoke`; a `brif` or `switch`
//!   edge is split into a fresh guard block) and one latch;
//! * its header ends with its exit test, with one side out of the loop and
//!   the other in it: `q == e` (or `!=`) for a parameter `q` (or a sum of
//!   parameters and invariants) that moves by `+/- 2^k` (`k <= MAX_EXIT_SHIFT`)
//!   each trip, so the body runs for trips `0 .. n` with `n = dist >> k`
//!   (guarded on `dist` being aligned to `2^k`); or `q < e` (unsigned or
//!   signed) with a positive step `2^k`, with `q0 <= e` and alignment added
//!   to the guard;
//! * every exit edge from a loop block other than the header goes to a
//!   trap/panic exit (`Trap` or `noreturn` call), so early-exit search loops
//!   (such as DFA state machines) are never cloned;
//! * each check is a `brif` of an unsigned `x < len` (any of its four
//!   spellings) in a block of the loop other than the header, whose failing
//!   side leaves the loop, with `len` defined before it and `x` a sum of the
//!   header's parameters and invariants that moves by `+2^k`
//!   (`k <= MAX_CHECK_SHIFT`) or `-1` each trip, of the test's type;
//! * every value of the loop used after it is either behind the failing side
//!   of one of those checks (the panic that reports the index, which the copy
//!   never reaches), or defined in the header and used only in blocks dominated
//!   by the normal exit (forwarded as block parameters across the exit merge,
//!   when the loop has a statically known trip count of at least
//!   [`MIN_LIVE_OUT_TRIPS`]);
//! * the loop is not the scalar tail of a SIMD loop or fully-unrolled vector
//!   body emitted by `loop_vectorize`.
//!
//! The sums are those of [`crate::carry`] (wrapping, at most 64 bits wide,
//! with the parameters' steps from what the latch passes them). Only at
//! `O3`, for loops of at most [`MAX_BODY`] instructions.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::carry::{Lin, MAX_WALK, lin};
use crate::util::*;

/// Largest loop (instructions of all its blocks) that is copied.
const MAX_BODY: usize = 96;
/// Most blocks in a versioned loop (matches `loop_vectorize`'s chain cap).
const MAX_BLOCKS: usize = 16;
/// Loops versioned per function.
const MAX_LOOPS: usize = 8;
/// Blocks from a use after the loop up to the check that fails into it.
const MAX_CHAIN: usize = 8;
/// Checks versioned per loop.
const MAX_CHECKS: usize = 8;
/// Maximum power-of-two shift for exit steps (up to 64-byte element stride).
const MAX_EXIT_SHIFT: u32 = 6;
/// Maximum power-of-two shift for forward check strides (up to 16x).
const MAX_CHECK_SHIFT: u32 = 4;
/// Minimum statically known trip count required to version a loop whose
/// header values are live-out (amortizing entry guard overhead on loops
/// that `loop_vectorize` declined).
const MIN_LIVE_OUT_TRIPS: u64 = 32;

/// Whether `b` contains vector memory or arithmetic ops emitted by
/// `loop_vectorize`.
fn has_simd_ops(f: &Function, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| match *f.inst(i) {
        InstData::Load { ty, .. } => ty.is_vector(),
        InstData::Store { value, .. } => f.value_type(value).is_vector(),
        InstData::VBinary { .. }
        | InstData::VUnary { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. } => true,
        _ => false,
    })
}

/// Whether `b` belongs to a loop whose own blocks contain SIMD ops and that
/// does not contain `outside`.
fn is_simd_loop_exit_pred(
    f: &Function,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    outside: Block,
) -> bool {
    let Some(lp) = li.block_loop[b.index()] else {
        return false;
    };
    !li.loops[lp as usize].blocks.contains(&outside)
        && li.loops[lp as usize]
            .blocks
            .iter()
            .any(|&lb| li.block_loop[lb.index()] == Some(lp) && has_simd_ops(f, lb))
}

/// Whether `b` is an exit block of a SIMD loop (a SIMD self-loop emitted by
/// `loop_vectorize`, a `runroll`-cloned SIMD loop, or a merge of their exits,
/// possibly through one jump bridge).
fn is_simd_exit(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    depth: usize,
) -> bool {
    let preds = cfg.preds(b);
    if preds.is_empty() {
        return false;
    }
    preds.iter().all(|&p| {
        if p == b {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, b) {
            return true;
        }
        depth > 0
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
            && is_simd_exit(f, cfg, li, p, depth - 1)
    })
}

/// Whether `b` is a straight-line SIMD body (such as a fully-unrolled vector
/// loop) or a single-predecessor jump bridge from one.
fn is_simd_straight_body(f: &Function, cfg: &forge_ir::analysis::Cfg, mut b: Block) -> bool {
    for _ in 0..2 {
        if has_simd_ops(f, b) {
            return true;
        }
        let &[p] = cfg.preds(b) else { return false };
        if p == b
            || !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
        {
            return false;
        }
        b = p;
    }
    false
}

/// Whether `ph` is the preheader of a vectorized loop's scalar tail/epilogue
/// emitted by `loop_vectorize` (directly after a SIMD loop, behind a `licm`
/// merge preheader, after a `runroll`-cloned SIMD loop, or after a
/// fully-unrolled straight-line SIMD body).
pub(crate) fn is_vector_tail(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    li: &forge_ir::analysis::LoopInfo,
    ph: Block,
    entry_args: &[Value],
) -> bool {
    if is_simd_exit(f, cfg, li, ph, 1) {
        return true;
    }
    let preds = cfg.preds(ph);
    if preds.len() < 2 {
        return false;
    }
    let ph_is_jump = matches!(f.terminator(ph).map(|t| f.inst(t)), Some(InstData::Jump { .. }));
    let forwards_ph_param =
        entry_args.iter().any(|&a| matches!(f.value_def(f.resolve(a)), ValueDef::Param(b, _) if b == ph));
    preds.iter().any(|&p| {
        if (ph_is_jump || forwards_ph_param) && is_simd_exit(f, cfg, li, p, 1) {
            return true;
        }
        if !forwards_ph_param {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, ph) && preds.iter().any(|&q| q != p && dt.dominates(q, p)) {
            return true;
        }
        ph_is_jump
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == ph)
            && is_simd_straight_body(f, cfg, p)
    })
}

/// Statically known trip count of the loop when `dist` folds to a constant
/// aligned to `1 << step_shift` and any ordered start guard always holds.
fn constant_trips(
    f: &Function,
    ty: Type,
    dist: &Lin,
    step_shift: u32,
    start: &Option<(Lin, Value, bool)>,
) -> Option<u64> {
    if let Some((lo0, hi, signed)) = start
        && start_truth(f, ty, lo0, *hi, *signed) != Some(true)
    {
        return None;
    }
    let mut raw = u128::from(dist.k);
    for &(v, c) in &dist.terms {
        let (_, bits) = iconst_of(f, v)?;
        raw = raw.wrapping_add(bits.wrapping_mul(u128::from(c)));
    }
    let d = mask(ty, raw) as u64;
    let step_mask = (1u64 << step_shift) - 1;
    if (d & step_mask) != 0 {
        return None;
    }
    Some(d >> step_shift)
}

/// If `dd` (mod `ty`'s width) is `+2^sh` or `-2^sh` with `sh <= max_shift`
/// and `sh < ty.bits()`, returns `(sh, is_positive)`.
fn pow2_step(ty: Type, dd: u64, max_shift: u32) -> Option<(u32, bool)> {
    let bits = ty.bits();
    let m = mask(ty, u128::from(dd)) as u64;
    if m != 0 && m.is_power_of_two() {
        let sh = m.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, true));
        }
    }
    let neg = mask(ty, u128::from(dd.wrapping_neg())) as u64;
    if neg != 0 && neg.is_power_of_two() {
        let sh = neg.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, false));
        }
    }
    None
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut done: SmallVec<[Block; 8]> = SmallVec::new();
    let mut changed = false;
    for _ in 0..MAX_LOOPS {
        let Some(c) = pick(f, cx.decls, &done) else { break };
        done.push(c.header);
        let copy = version(f, &c);
        done.push(copy);
        changed = true;
    }
    changed
}

/// Whether `b` (or a short unconditional-jump / `invoke` normal-edge chain
/// from `b`) unconditionally traps or calls a `noreturn` function (e.g. a
/// slice bounds-check panic under either `panic=abort` or `panic=unwind`).
fn is_trap_exit(f: &Function, decls: &ModuleDecls, mut b: Block) -> bool {
    for _ in 0..4 {
        let insts = f.block_insts(b);
        for &i in insts {
            match *f.inst(i) {
                InstData::Trap { .. } => return true,
                InstData::Call { callee, .. } if decls.func(callee).noreturn => return true,
                _ => {}
            }
        }
        let Some(&last) = insts.last() else { return false };
        let next = match *f.inst(last) {
            InstData::Jump { dest } => dest.block,
            InstData::Invoke { normal, .. } => normal.block,
            _ => return false,
        };
        if next == b {
            return false;
        }
        b = next;
    }
    false
}

#[derive(Copy, Clone)]
enum CheckStep {
    /// Forward by `1 << sh` per trip (`sh == 0` is unit stride).
    Forward(u32),
    /// Backward by `1` per trip (`x0 - t`).
    BackwardUnit,
}

struct Check {
    /// The block the check ends.
    block: Block,
    /// The edge taken when the index is in range.
    keep: usize,
    /// The index on the first trip.
    x0: Lin,
    /// How the index advances per trip.
    step: CheckStep,
    len: Value,
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// The single outside entry edge into the loop: `(terminator, edge_idx)`.
    entry: (Inst, usize),
    /// Normal exit block and which edge of `header`'s terminator leaves to it.
    out: Block,
    exit_edge: usize,
    /// Whether `out` has `header` as its sole predecessor (so live-out params attach directly to `out`).
    out_sole_pred: bool,
    /// Values defined in `header` used directly after the normal exit (not behind a failing check),
    /// paired with their outside user blocks dominated by `out`.
    live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]>,
    ty: Type,
    /// Raw distance `dist` before dividing by `1 << step_shift` to obtain `n`.
    dist: Lin,
    /// Power-of-two shift of the exit induction step (`0` means step +/-1).
    step_shift: u32,
    /// `lo0 <= hi` (unsigned or signed), for an ordered `<` exit test.
    start: Option<(Lin, Value, bool /* signed */)>,
    checks: SmallVec<[Check; 4]>,
}

/// `x` on trip `t` of the loop with header `h`, as `x0 + t * dx`: the
/// header's parameters, by their values on the way in (`entry`) and their
/// steps; every other term must be defined before the loop.
fn at_trip(
    f: &Function,
    x: &Lin,
    h: Block,
    entry: &[Value],
    steps: &[Option<u64>],
    invariant: &impl Fn(Value) -> bool,
) -> Option<(Lin, u64)> {
    let mut x0 = Lin { terms: SmallVec::new(), k: x.k };
    let mut dx = 0u64;
    for &(v, c) in &x.terms {
        match f.value_def(v) {
            ValueDef::Param(b, k) if b == h => {
                let step = (*steps.get(k as usize)?)?;
                let mut budget = MAX_WALK;
                x0.add_scaled(&lin(f, *entry.get(k as usize)?, &mut budget)?, c)?;
                dx = dx.wrapping_add(step.wrapping_mul(c));
            }
            _ if invariant(v) => x0.add_scaled(&Lin::atom(v), c)?,
            _ => return None,
        }
    }
    Some((x0.sorted(), dx))
}

fn value_lin(f: &Function, v: Value) -> Option<Lin> {
    let mut budget = MAX_WALK;
    Some(lin(f, v, &mut budget)?.sorted())
}

fn pick(f: &Function, decls: &ModuleDecls, done: &[Block]) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock: Option<Vec<Block>> = None;
    let mut users: Option<Vec<SmallVec<[Block; 2]>>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || l.blocks.len() > MAX_BLOCKS {
            continue;
        }
        // Only version innermost loops: outer loops containing inner loops
        // (such as DFA / search drivers) bloat code with no vectorization payoff.
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > MAX_BODY {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            if f.blocks[b.index()].cold || li.block_loop[b.index()] != Some(idx as u32) {
                continue 'loops;
            }
            in_loop.insert(b.index());
            // Refuse invokes/landing pads (cannot be cloned safely) and
            // calls/switches (state-machine / search loops that will not
            // vectorize and regress I-cache when cloned).
            if f.block_insts(b).iter().any(|&i| {
                matches!(
                    *f.inst(i),
                    InstData::LandingPad
                        | InstData::Invoke { .. }
                        | InstData::Switch { .. }
                        | InstData::Call { .. }
                        | InstData::CallIndirect { .. }
                )
            }) {
                continue 'loops;
            }
        }
        // One outside entry edge (not an invoke) and one latch.
        let (mut ph, mut latch) = (None, None);
        for &p in cfg.preds(h) {
            if !dt.is_reachable(p) {
                continue 'loops;
            }
            let slot = if in_loop.contains(p.index()) { &mut latch } else { &mut ph };
            if slot.replace(p).is_some_and(|q| q != p) {
                continue 'loops;
            }
        }
        let (Some(ph), Some(latch)) = (ph, latch) else { continue };
        let Some(et) = f.terminator(ph) else { continue };
        if matches!(*f.inst(et), InstData::Invoke { .. }) {
            continue;
        }
        let entry_edges: SmallVec<[usize; 2]> = (0..num_edges(f, et)).filter(|&e| edge(f, et, e).block == h).collect();
        let [ee] = entry_edges[..] else { continue };
        let dest = edge(f, et, ee);
        let entry_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
        if is_vector_tail(f, cfg, dt, li, ph, &entry_args) {
            continue;
        }
        let Some(lt) = f.terminator(latch) else { continue };
        let back: SmallVec<[usize; 2]> = (0..num_edges(f, lt)).filter(|&e| edge(f, lt, e).block == h).collect();
        let [be] = back[..] else { continue };
        // The exit test: the trips the body runs (checked before building
        // `inst_blocks` and computing linear steps).
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let (body_on_true, out) = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
            (true, false) => (true, else_dest.block),
            (false, true) => (false, then_dest.block),
            _ => continue,
        };
        if out == h {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else { continue };
        let ty = f.value_type(a);
        if !ty.is_int() || ty.bits() > 64 || f.value_type(b) != ty {
            continue;
        }
        // Range checks must live in a loop block other than the header, and
        // every body exit edge (`bb != h`) must be a trap/panic exit so
        // early-exit search loops (e.g. DFA match/dead exits) are not cloned.
        let mut body_trap_brifs = 0usize;
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue 'loops };
            let mut exits = 0usize;
            for e in 0..num_edges(f, t) {
                let target = edge(f, t, e).block;
                if !in_loop.contains(target.index()) {
                    if !is_trap_exit(f, decls, target) {
                        continue 'loops;
                    }
                    exits += 1;
                }
            }
            if matches!(*f.inst(t), InstData::Brif { .. }) && exits > 0 {
                body_trap_brifs += 1;
            }
        }
        if body_trap_brifs == 0 {
            continue;
        }
        let latch_args: SmallVec<[Value; 8]> = f.list(edge(f, lt, be).args).iter().copied().collect();
        let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
        let invariant = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => !in_loop.contains(b.index()),
            ValueDef::Result(i, _) => iblock.get(i.index()).is_some_and(|b| b.is_valid() && !in_loop.contains(b.index())),
            ValueDef::Alias(_) => false,
        };
        // Each parameter's step: what the latch passes it, less itself.
        let steps: SmallVec<[Option<u64>; 8]> = f
            .block_params(h)
            .iter()
            .zip(&latch_args)
            .map(|(&q, &a)| {
                let mut d = value_lin(f, a)?;
                d.add_scaled(&Lin::atom(q), u64::MAX)?;
                d.terms.is_empty().then_some(d.k)
            })
            .collect();
        // The condition that keeps the body running.
        let cc = if body_on_true { cc } else { cc.inverse() };
        let trip = |v: &Lin| at_trip(f, v, h, &entry_args, &steps, &invariant);
        let (dist, step_shift, start) = match cc {
            IntCC::Ne => {
                let Some(mut d) = value_lin(f, a) else { continue };
                let Some(lb) = value_lin(f, b) else { continue };
                if d.add_scaled(&lb, u64::MAX).is_none() {
                    continue;
                }
                let Some((d0, dd)) = trip(&d.sorted()) else { continue };
                let Some((sh, pos)) = pow2_step(ty, dd, MAX_EXIT_SHIFT) else { continue };
                // `d0 + t * dd == 0 (mod 2^W)` first at `t = dist >> sh`
                // provided `dist & ((1 << sh) - 1) == 0`.
                let dist = if pos { d0.scaled(u64::MAX).sorted() } else { d0 };
                (dist, sh, None)
            }
            IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt => {
                let signed = matches!(cc, IntCC::Slt | IntCC::Sgt);
                let (lo, hi) = if matches!(cc, IntCC::Ult | IntCC::Slt) { (a, b) } else { (b, a) };
                let hi = f.resolve(hi);
                let hi_const = iconst_of(f, hi);
                if !invariant(hi) && hi_const.is_none() {
                    continue;
                }
                let Some((lo0, dx)) = value_lin(f, lo).and_then(|x| trip(&x)) else { continue };
                let Some((sh, true)) = pow2_step(ty, dx, MAX_EXIT_SHIFT) else { continue };
                let mut dist = if let Some((_, bits)) = hi_const {
                    Lin { terms: SmallVec::new(), k: bits as u64 }
                } else {
                    Lin::atom(hi)
                };
                if dist.add_scaled(&lo0, u64::MAX).is_none() {
                    continue;
                }
                let start = (lo0, hi, signed);
                if start_truth(f, ty, &start.0, start.1, signed) == Some(false) {
                    continue;
                }
                (dist.sorted(), sh, Some(start))
            }
            _ => continue,
        };
        // The checks.
        let mut checks: SmallVec<[Check; 4]> = SmallVec::new();
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
            let Some(&InstData::Icmp { cc, args: [p, q] }) = f.value_inst_data(cond) else { continue };
            let (x, len, keep) = match cc {
                IntCC::Ult => (p, q, 0),
                IntCC::Ugt => (q, p, 0),
                IntCC::Uge => (p, q, 1),
                IntCC::Ule => (q, p, 1),
                _ => continue,
            };
            let (kept, failed) = if keep == 0 { (then_dest.block, else_dest.block) } else { (else_dest.block, then_dest.block) };
            if !in_loop.contains(kept.index()) || in_loop.contains(failed.index()) || kept == failed {
                continue;
            }
            let len = f.resolve(len);
            if f.value_type(x) != ty || f.value_type(len) != ty || !invariant(len) {
                continue;
            }
            let Some((x0, dx)) = value_lin(f, x).and_then(|x| trip(&x)) else { continue };
            let step = match pow2_step(ty, dx, MAX_CHECK_SHIFT) {
                Some((sh, true)) => CheckStep::Forward(sh),
                Some((0, false)) => CheckStep::BackwardUnit,
                _ => continue,
            };
            if checks.len() == MAX_CHECKS {
                break;
            }
            checks.push(Check { block: bb, keep, x0, step, len });
        }
        // Only version when every trap-exit check in the loop body is proven
        // by the guard: leaving uneliminated panic checks inside the cloned
        // copy still blocks loop vectorization while paying guard + code-size
        // overhead on every loop entry (e.g. short inner match-copy loops).
        if checks.is_empty() || checks.len() != body_trap_brifs {
            continue;
        }
        // What the guard computes is made of values of the preheader's
        // type.
        let typed = |l: &Lin| l.terms.iter().all(|&(v, _)| f.value_type(v) == ty);
        if !typed(&dist) || !checks.iter().all(|c| typed(&c.x0)) || start.as_ref().is_some_and(|s| !typed(&s.0)) {
            continue;
        }
        // Values of the loop used after it: either behind the failing side of
        // a check (which the copy drops), or defined in the header and used
        // only in blocks dominated by the normal exit (forwarded via block
        // params on the exit merge).
        let users = users.get_or_insert_with(|| outside_users(f));
        let in_header = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => b == h,
            ValueDef::Result(i, _) => iblock.get(i.index()).copied() == Some(h),
            ValueDef::Alias(_) => false,
        };
        let out_preds = cfg.preds(out);
        let out_sole_pred = out_preds == [h];
        let out_dominated_by_h =
            out_sole_pred || out_preds.iter().all(|&p| p == h || (dt.is_reachable(p) && dt.dominates(out, p)));
        let behind_check = |u: Block| -> bool {
            let mut cur = u;
            for _ in 0..MAX_CHAIN {
                let [p] = cfg.preds(cur) else { return false };
                if in_loop.contains(p.index()) {
                    return checks.iter().any(|c| {
                        c.block == *p
                            && f.terminator(*p)
                                .is_some_and(|t| edge(f, t, 1 - c.keep).block == cur && edge(f, t, c.keep).block != cur)
                    });
                }
                cur = *p;
            }
            false
        };
        let mut live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]> = SmallVec::new();
        for &bb in &l.blocks {
            let params = f.block_params(bb).iter().copied();
            let results = f.block_insts(bb).iter().flat_map(|&i| f.inst_results(i));
            for v in params.chain(results) {
                let mut out_users: SmallVec<[Block; 2]> = SmallVec::new();
                for &u in users.get(v.index()).map_or(&[][..], |u| &u[..]) {
                    if in_loop.contains(u.index()) || behind_check(u) {
                        continue;
                    }
                    if in_header(v) && out_dominated_by_h && dt.dominates(out, u) {
                        out_users.push(u);
                        continue;
                    }
                    continue 'loops;
                }
                if !out_users.is_empty() {
                    live_outs.push((v, out_users));
                }
            }
        }
        // Live-out header forwarding versions loops that `loop_vectorize`
        // declined (such as serial accumulator chains). On unknown or short
        // trip counts, the entry guard and exit merge cost more than the
        // removed bounds checks; require a statically known trip count that
        // amortizes the guard.
        if !live_outs.is_empty()
            && constant_trips(f, ty, &dist, step_shift, &start).is_none_or(|n| n < MIN_LIVE_OUT_TRIPS)
        {
            continue;
        }
        let exit_edge = if body_on_true { 1 } else { 0 };
        return Some(Candidate {
            header: h,
            blocks: l.blocks.clone(),
            entry: (et, ee),
            out,
            exit_edge,
            out_sole_pred,
            live_outs,
            ty,
            dist,
            step_shift,
            start,
            checks,
        });
    }
    None
}

/// The blocks that use each value (by the value's index, aliases
/// resolved), each once: one walk of the function for every loop
/// [`pick`] looks at.
fn outside_users(f: &Function) -> Vec<SmallVec<[Block; 2]>> {
    let mut users: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &u in &f.layout {
        for &i in f.block_insts(u) {
            f.for_each_arg(i, |v| {
                let us = &mut users[f.resolve(v).index()];
                if us.last() != Some(&u) {
                    us.push(u);
                }
            });
        }
    }
    users
}

/// Whether the ordered start guard `lo0 <= hi` is already decided by
/// constants: `Some(true)` if it always holds (omit it), `Some(false)` if
/// it never holds (do not version), `None` if it depends on entry values.
fn start_truth(f: &Function, ty: Type, lo0: &Lin, hi: Value, signed: bool) -> Option<bool> {
    let cc = if signed { IntCC::Sle } else { IntCC::Ule };
    let lo = lo0.terms.is_empty().then(|| mask(ty, u128::from(lo0.k)));
    let hi_bits = iconst_of(f, hi).map(|(_, bits)| bits);
    if let (Some(a), Some(b)) = (lo, hi_bits) {
        return Some(crate::fold::icmp(cc, ty, a, b));
    }
    let full = mask(ty, u128::MAX);
    let taut = if signed {
        let smin = -(1i128 << (ty.bits() - 1));
        let smax = (1i128 << (ty.bits() - 1)) - 1;
        lo.is_some_and(|a| sext(ty, a) == smin) || hi_bits.is_some_and(|b| sext(ty, b) == smax)
    } else {
        lo == Some(0) || hi_bits == Some(full)
    };
    taut.then_some(true)
}

/// If `dist` is exactly `base << shift` and that shift cannot lose any
/// bits of `base` (so `(base << shift) >>u shift == base`), returns
/// `base`: the step count is then `base` itself.
fn shift_base(f: &Function, ty: Type, dist: &Lin, shift: u32) -> Option<Value> {
    if shift == 0 || shift >= ty.bits() || mask(ty, u128::from(dist.k)) != 0 || dist.terms.len() != 1 {
        return None;
    }
    let (base, coef) = dist.terms[0];
    if mask(ty, u128::from(coef)) != (1u128 << shift) {
        return None;
    }
    let full = mask(ty, u128::MAX);
    (crate::instcombine::umax_of(f, base, 0) <= full >> shift).then_some(base)
}

/// Emits `l` (of type `ty`) at the end of `b`.
fn emit_lin(f: &mut Function, b: Block, l: &Lin, ty: Type) -> Value {
    let emit = |f: &mut Function, d: InstData| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let neg1 = mask(ty, u128::from(u64::MAX));
    let mut acc: Option<Value> = None;
    let mut subs: SmallVec<[Value; 4]> = SmallVec::new();
    for &(v, c) in &l.terms {
        let cm = mask(ty, u128::from(c));
        if cm == 0 {
            continue;
        }
        if cm == neg1 {
            subs.push(v);
            continue;
        }
        let term = if cm == 1 {
            v
        } else if cm.is_power_of_two() && cm.trailing_zeros() < ty.bits() {
            let sh = emit(f, const_data(ty, u128::from(cm.trailing_zeros())).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Ishl, args: [v, sh] })
        } else {
            let k = emit(f, const_data(ty, cm).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Imul, args: [v, k] })
        };
        acc = Some(match acc {
            None => term,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, term] }),
        });
    }
    let k = mask(ty, u128::from(l.k));
    if k != 0 {
        let kv = emit(f, const_data(ty, k).expect("integer constant"));
        acc = Some(match acc {
            None => kv,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, kv] }),
        });
    }
    for v in subs {
        acc = Some(match acc {
            None => emit(f, InstData::Unary { op: UnaryOp::Ineg, ty, arg: v }),
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Isub, args: [a, v] }),
        });
    }
    acc.unwrap_or_else(|| emit(f, const_data(ty, 0).expect("integer constant")))
}

fn version(f: &mut Function, c: &Candidate) -> Block {
    let (bmap, vmap) = crate::tagsplit::clone_blocks_mapped(f, &c.blocks);
    let copy = bmap[&c.header];
    // Forward header values used directly after the normal exit through
    // block parameters on the exit merge (preserving dominance now that
    // both `c.header` and `copy` exit to `c.out`).
    if !c.live_outs.is_empty() {
        let ht = f.terminator(c.header).expect("header has exit terminator");
        let ct = f.terminator(copy).expect("cloned header has exit terminator");
        let mut orig_args: SmallVec<[Value; 8]> = f.list(edge(f, ht, c.exit_edge).args).iter().copied().collect();
        let mut copy_args: SmallVec<[Value; 8]> = f.list(edge(f, ct, c.exit_edge).args).iter().copied().collect();
        let mut merged_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(c.live_outs.len());
        if c.out_sole_pred {
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(c.out, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let orig_list = f.make_list(&orig_args);
            let copy_list = f.make_list(&copy_args);
            edge_mut(f, ht, c.exit_edge).args = orig_list;
            edge_mut(f, ct, c.exit_edge).args = copy_list;
        } else {
            let join = f.create_block();
            let mut forward_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(orig_args.len());
            for &a in &orig_args {
                forward_params.push(f.append_block_param(join, f.value_type(a)));
            }
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(join, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let to_out = f.block_call(c.out, &forward_params);
            let j = f.make_inst(InstData::Jump { dest: to_out }, &[]);
            f.append_inst(join, j);
            let pos = f.layout.iter().position(|&b| b == c.out).unwrap();
            f.layout.insert(pos, join);
            *edge_mut(f, ht, c.exit_edge) = f.block_call(join, &orig_args);
            *edge_mut(f, ct, c.exit_edge) = f.block_call(join, &copy_args);
        }
        if f.has_aliases() {
            resolve_aliases(f);
        }
        for ((v, out_users), p_v) in c.live_outs.iter().zip(merged_params) {
            for &u in out_users {
                let n = f.block_insts(u).len();
                for idx in 0..n {
                    let inst = f.block_insts(u)[idx];
                    f.map_args(inst, |a| if a == *v { p_v } else { a });
                }
            }
        }
    }
    // In the copy, every check passes.
    for ch in &c.checks {
        let t = f.terminator(bmap[&ch.block]).expect("a check ends its block");
        let dest = edge(f, t, ch.keep);
        *f.inst_mut(t) = InstData::Jump { dest };
    }
    // Collapse check-eliminated unconditional jump chains inside the cloned
    // body right away so downstream passes (`carry_store`, `slp`, `bump`)
    // see one body block instead of artificial split boundaries.
    let mut cloned: SmallVec<[Block; 16]> = c.blocks.iter().map(|b| bmap[b]).collect();
    loop {
        let mut merged_any = false;
        let mut idx = 0;
        while idx < cloned.len() {
            let b = cloned[idx];
            let next_b = match f.terminator(b).map(|t| *f.inst(t)) {
                Some(InstData::Jump { dest })
                    if dest.block != b
                        && dest.block != copy
                        && f.list(dest.args).is_empty()
                        && f.block_params(dest.block).is_empty()
                        && cloned.contains(&dest.block) =>
                {
                    let dst = dest.block;
                    let mut preds = 0usize;
                    for &cb in &cloned {
                        if let Some(ct) = f.terminator(cb) {
                            for e in 0..num_edges(f, ct) {
                                if edge(f, ct, e).block == dst {
                                    preds += 1;
                                }
                            }
                        }
                    }
                    (preds == 1).then_some(dst)
                }
                _ => None,
            };
            if let Some(dst) = next_b {
                f.blocks[b.index()].insts.pop();
                let moved = std::mem::take(&mut f.blocks[dst.index()].insts);
                f.blocks[b.index()].insts.extend(moved);
                if let Some(pos) = f.layout.iter().position(|&x| x == dst) {
                    f.layout.remove(pos);
                }
                if let Some(pos) = cloned.iter().position(|&x| x == dst) {
                    cloned.remove(pos);
                    if pos < idx {
                        idx -= 1;
                    }
                }
                merged_any = true;
            } else {
                idx += 1;
            }
        }
        if !merged_any {
            break;
        }
    }
    // Emit the guard in the preheader when it is a plain jump, or split the
    // single entry edge from a branch/switch into a fresh guard block.
    let (et, ee) = c.entry;
    let dest = edge(f, et, ee);
    let guard_blk = if matches!(*f.inst(et), InstData::Jump { .. }) {
        let ph = {
            let blocks = inst_blocks(f);
            blocks[et.index()]
        };
        f.blocks[ph.index()].insts.pop();
        ph
    } else {
        let gb = f.create_block();
        let empty = f.make_list(&[]);
        *edge_mut(f, et, ee) = BlockCall { block: gb, args: empty };
        let pos = f.layout.iter().position(|&b| b == c.header).unwrap();
        f.layout.insert(pos, gb);
        gb
    };
    let ty = c.ty;
    let emit = |f: &mut Function, d: InstData, t: Type| {
        let (i, v) = make1(f, d, t);
        f.append_inst(guard_blk, i);
        v
    };
    let folded_n = shift_base(f, ty, &c.dist, c.step_shift);
    let emitted_dist = folded_n.is_none().then(|| emit_lin(f, guard_blk, &c.dist, ty));
    let mut ok: Option<Value> = None;
    let mut and = |f: &mut Function, x: Value| match iconst_of(f, x).map(|(_, bits)| bits) {
        Some(0) => ok = Some(x),
        Some(_) => {}
        None => {
            if ok.is_some_and(|o| iconst_of(f, o).is_some_and(|(_, bits)| bits == 0)) {
                return;
            }
            ok = Some(match ok {
                None => x,
                Some(o) => emit(f, InstData::Binary { op: BinaryOp::Band, args: [o, x] }, Type::I8),
            });
        }
    };
    if let Some((lo0, hi, signed)) = &c.start
        && start_truth(f, ty, lo0, *hi, *signed) != Some(true)
    {
        let lo0 = emit_lin(f, guard_blk, lo0, ty);
        let hi_val = if let Some((_, bits)) = iconst_of(f, *hi) {
            emit(f, const_data(ty, bits).expect("integer constant"), ty)
        } else {
            *hi
        };
        let cc = if *signed { IntCC::Sle } else { IntCC::Ule };
        let ge = emit(f, InstData::Icmp { cc, args: [lo0, hi_val] }, Type::I8);
        and(f, ge);
    }
    let n = if let Some(base) = folded_n {
        base
    } else {
        let dist = emitted_dist.expect("distance emitted when not folded");
        if c.step_shift == 0 {
            dist
        } else {
            let step_mask = (1u64 << c.step_shift) - 1;
            let always_aligned =
                (c.dist.k & step_mask) == 0 && c.dist.terms.iter().all(|&(_, coef)| (coef & step_mask) == 0);
            if !always_aligned {
                let m = emit(f, const_data(ty, u128::from(step_mask)).expect("integer constant"), ty);
                let rem = emit(f, InstData::Binary { op: BinaryOp::Band, args: [dist, m] }, ty);
                let zero = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                let aligned = emit(f, InstData::Icmp { cc: IntCC::Eq, args: [rem, zero] }, Type::I8);
                and(f, aligned);
            }
            let sh = emit(f, const_data(ty, u128::from(c.step_shift)).expect("integer constant"), ty);
            emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [dist, sh] }, ty)
        }
    };
    let mut n_zero: Option<Value> = None;
    let mut n_minus_one: Option<Value> = None;
    let mut one_val: Option<Value> = None;
    for ch in &c.checks {
        let x0_zero = ch.x0.terms.is_empty() && mask(ty, u128::from(ch.x0.k)) == 0;
        if matches!(ch.step, CheckStep::Forward(0)) && x0_zero {
            let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, ch.len] }, Type::I8);
            and(f, all);
            continue;
        }
        let x0 = emit_lin(f, guard_blk, &ch.x0, ty);
        match ch.step {
            CheckStep::Forward(0) => {
                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [x0, ch.len] }, Type::I8);
                and(f, fits);
                let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, x0] }, ty);
                let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, room] }, Type::I8);
                and(f, all);
            }
            CheckStep::Forward(k) => {
                let nz = *n_zero.get_or_insert_with(|| {
                    let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                    emit(f, InstData::Icmp { cc: IntCC::Eq, args: [n, z] }, Type::I8)
                });
                let one = *one_val.get_or_insert_with(|| emit(f, const_data(ty, 1).expect("integer constant"), ty));
                let nm1 = *n_minus_one.get_or_insert_with(|| emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty));
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, ch.len] }, Type::I8);
                let len_m1 = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, one] }, ty);
                let room = if x0_zero {
                    len_m1
                } else {
                    emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len_m1, x0] }, ty)
                };
                let sh = emit(f, const_data(ty, u128::from(k)).expect("integer constant"), ty);
                let max_steps = emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [room, sh] }, ty);
                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [nm1, max_steps] }, Type::I8);
                let both = emit(f, InstData::Binary { op: BinaryOp::Band, args: [in0, fits] }, Type::I8);
                let pass = emit(f, InstData::Binary { op: BinaryOp::Bor, args: [nz, both] }, Type::I8);
                and(f, pass);
            }
            CheckStep::BackwardUnit => {
                let nz = *n_zero.get_or_insert_with(|| {
                    let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                    emit(f, InstData::Icmp { cc: IntCC::Eq, args: [n, z] }, Type::I8)
                });
                let one = *one_val.get_or_insert_with(|| emit(f, const_data(ty, 1).expect("integer constant"), ty));
                let nm1 = *n_minus_one.get_or_insert_with(|| emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty));
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, ch.len] }, Type::I8);
                let no_underflow = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [nm1, x0] }, Type::I8);
                let both = emit(f, InstData::Binary { op: BinaryOp::Band, args: [in0, no_underflow] }, Type::I8);
                let pass = emit(f, InstData::Binary { op: BinaryOp::Bor, args: [nz, both] }, Type::I8);
                and(f, pass);
            }
        }
    }
    let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let then_dest = f.block_call(copy, &args);
    let guard = match ok {
        Some(cond) => f.make_inst(InstData::Brif { cond, then_dest, else_dest: dest }, &[]),
        // Every guard was trivially true: the check-free copy always runs.
        None => f.make_inst(InstData::Jump { dest: then_dest }, &[]),
    };
    f.append_inst(guard_blk, guard);
    f.emit_order.clear();
    pipe_fast_mark_cfg_dirty();
    copy
}

#[cfg(test)]
mod tests {
    use crate::{OptLevel, PassCtx, run_pass};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    /// Pointer-stepped `iter_mut().enumerate()` over `f32` slices (step = 4 bytes)
    /// versions cleanly and preserves MedicV2's partial writes before a panic on
    /// short slices.
    #[test]
    fn pointer_stepped_enumerate_versions_and_preserves_partial_writes() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @kernel(i64, i64, i64, i64, i64, i64) local {
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64):
  sh = iconst.i64 2
  bytes = ishl n, sh
  end = iadd buf, bytes
  z = iconst.i64 0
  jump block1(buf, z)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block5, block2
block2:
  four = iconst.i64 4
  pnext = iadd pnn, four
  one = iconst.i64 1
  inext = iadd i, one
  al = load.f32 notrap p
  oka = icmp ult i, na
  brif oka, block3, block6
block3:
  off = ishl i, sh
  pa = iadd a, off
  x = load.f32 notrap pa
  okb = icmp ult i, nb
  brif okb, block4, block7
block4:
  pb = iadd b, off
  y = load.f32 notrap pb
  diff = fsub y, x
  prod = fmul al, diff
  res = fadd x, prod
  store notrap res, p
  jump block1(pnext, inext)
block5:
  return
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7: cold
  call @panic_bounds(i, nb)
  trap 1
}
func @drive(i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 4
  ss2 = slot 16 align 4
block0(n: i64, na: i64, nb: i64):
  buf = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  f0 = fconst.f32 0x0
  fhalf = fconst.f32 0x3f000000
  f1 = fconst.f32 0x3f800000
  f2 = fconst.f32 0x40000000
  f4 = fconst.f32 0x40800000
  store f0, buf
  store fhalf, buf+4
  store f1, buf+8
  store f2, a
  store f2, a+4
  store f2, a+8
  store f4, b
  store f4, b+4
  store f4, b+8
  call @kernel(buf, n, a, na, b, nb)
  r0 = load.i32 buf
  r1 = load.i32 buf+4
  r2 = load.i32 buf+8
  x0 = uext.i64 r0
  x1 = uext.i64 r1
  x2 = uext.i64 r2
  s1 = iadd x0, x1
  s2 = iadd s1, x2
  return s2
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Original keeps the 2 panic calls; cloned copy removes both checks.
        assert_eq!(text.matches("call @panic_bounds").count(), 2, "{text}");
        assert_eq!(text.matches("store notrap ").count(), 2, "{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        // Includes MedicV2's partial-write panic case (n=3, na=3, nb=2).
        for (n, na, nb) in [(0, 0, 0), (1, 1, 1), (3, 3, 3), (3, 3, 2), (3, 1, 3), (2, 0, 2)] {
            let args = [Val::i64(n), Val::i64(na), Val::i64(nb)];
            check_refines(&run_outcome(&orig, drive, &args, 50_000), &run_outcome(&m, drive, &args, 50_000))
                .unwrap_or_else(|e| panic!("n={n} na={na} nb={nb}: {e}"));
        }
    }

    /// Signed `<` exit test, reverse check `n - 1 - i`, and a `brif` preheader
    /// (as left by `loop_unswitch`) all version soundly.
    #[test]
    fn signed_exit_reverse_check_and_brif_preheader_version_soundly() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @rev_copy(i8, i64, i64, i64, i64) -> i64 export {
block0(flag: i8, n: i64, src: i64, len: i64, init: i64):
  z = iconst.i64 0
  brif flag, block1(z, init), block6(init)
block1(i: i64, acc: i64):
  go = icmp slt i, n
  brif go, block2, block6(acc)
block2:
  one = iconst.i64 1
  nm1 = isub n, one
  rev = isub nm1, i
  ok = icmp ult rev, len
  brif ok, block3, block5
block3:
  sh = iconst.i64 3
  off = ishl rev, sh
  p = iadd src, off
  v = load.i64 notrap p
  acc2 = iadd acc, v
  inext = iadd i, one
  jump block1(inext, acc2)
block5: cold
  call @panic_bounds(rev, len)
  trap 1
block6(res: i64):
  return res
}
func @drive(i8, i64, i64) -> i64 export {
  ss0 = slot 64 align 8
block0(flag: i8, n: i64, len: i64):
  p = stack_addr ss0
  c1 = iconst.i64 11
  c2 = iconst.i64 22
  c3 = iconst.i64 33
  c4 = iconst.i64 44
  store c1, p
  store c2, p+8
  store c3, p+16
  store c4, p+24
  z = iconst.i64 0
  r = call @rev_copy(flag, n, p, len, z)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rev_copy").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();

        let drive = orig.decls.func_by_name("drive").unwrap();
        for flag in [0i8, 1] {
            for n in [-2i64, 0, 1, 3, 4, 5] {
                for len in [0i64, 2, 4, 8] {
                    let args = [Val::i8(flag), Val::i64(n), Val::i64(len)];
                    check_refines(&run_outcome(&orig, drive, &args, 50_000), &run_outcome(&m, drive, &args, 50_000))
                        .unwrap_or_else(|e| panic!("flag={flag} n={n} len={len}: {e}"));
                }
            }
        }
    }

    /// DFA / state-machine search loops with data-dependent early exits,
    /// calls, switches, or inner loops must not be versioned: cloning them
    /// bloats I-cache with no vectorization payoff.
    #[test]
    fn dfa_search_loops_with_early_exits_calls_switches_or_inner_loops_are_skipped() {
        let multi_exit_dfa = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_find_fwd(i64, i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64, special: i64):
  z = iconst.i64 0
  nonempty = icmp ult z, end
  brif nonempty, block1(z, z), block7(z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block7(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block6
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  b64 = uext.i64 byte
  nsid = iadd sid, b64
  is_spec = icmp uge nsid, special
  brif is_spec, block7(nsid), block4
block4:
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next, nsid)
block6: cold
  call @panic_bounds(at, len)
  trap 1
block7(res: i64):
  return res
}
"#;
        let call_in_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
decl @step_state(i64, i8) -> i64 import
func @dfa_call(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block5(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block4
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  nsid = call @step_state(sid, byte)
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next, nsid)
block4: cold
  call @panic_bounds(at, len)
  trap 1
block5(res: i64):
  return res
}
"#;
        let switch_in_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_switch(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block7(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block6
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  switch byte, block4(sid) [0: block4(sid), 1: block5(sid)]
block4(s1: i64):
  one = iconst.i64 1
  ns1 = iadd s1, one
  jump block8(ns1)
block5(s2: i64):
  two = iconst.i64 2
  ns2 = iadd s2, two
  jump block8(ns2)
block8(ns: i64):
  step = iconst.i64 1
  next = iadd at, step
  jump block1(next, ns)
block6: cold
  call @panic_bounds(at, len)
  trap 1
block7(res: i64):
  return res
}
"#;
        let outer_with_inner_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_nested(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, acc: i64):
  go = icmp ult at, end
  brif go, block2, block6(acc)
block2:
  ok = icmp ult at, len
  brif ok, block3, block5
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  b64 = uext.i64 byte
  jump block4(b64, acc)
block4(k: i64, s: i64):
  one = iconst.i64 1
  zero = iconst.i64 0
  more = icmp ugt k, zero
  brif more, block4_step(k, s), block4_done(s)
block4_step(k2: i64, s2: i64):
  knext = isub k2, one
  snext = iadd s2, one
  jump block4(knext, snext)
block4_done(s3: i64):
  next = iadd at, one
  jump block1(next, s3)
block5: cold
  call @panic_bounds(at, len)
  trap 1
block6(res: i64):
  return res
}
"#;
        for (name, src) in [
            ("dfa_find_fwd", multi_exit_dfa),
            ("dfa_call", call_in_loop),
            ("dfa_switch", switch_in_loop),
            ("dfa_nested", outer_with_inner_loop),
        ] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    /// Unsigned `0 <=u hi` is always true and omitted from the guard;
    /// signed `0 <=s hi` is not, since `hi < 0` means no trips.
    #[test]
    fn unsigned_zero_start_guard_omitted_signed_kept() {
        let make = |cc: &str| {
            format!(
                r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @loop(i64, i64) -> i64 export {{
block0(n: i64, len: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp {cc} i, n
  brif go, block2, block5
block2:
  ok = icmp ult i, len
  brif ok, block3, block4
block3:
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block4: cold
  call @panic_bounds(i, len)
  trap 1
block5:
  return z
}}
"#
            )
        };
        let run = |src: &str, cases: &[(i64, i64)]| {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("loop").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            for &(n, len) in cases {
                let args = [Val::i64(n), Val::i64(len)];
                check_refines(&run_outcome(&orig, id, &args, 50_000), &run_outcome(&m, id, &args, 50_000))
                    .unwrap_or_else(|e| panic!("{src}\nn={n} len={len}: {e}"));
            }
            text
        };

        // Only the check's `n <=u len`; `0 <=u n` is gone.
        let unsigned = run(&make("ult"), &[(0, 0), (1, 0), (3, 4), (4, 3), (3, 3)]);
        assert_eq!(unsigned.matches("icmp ule").count(), 1, "{unsigned}");
        assert_eq!(unsigned.matches("icmp sle").count(), 0, "{unsigned}");

        // `0 <=s n` stays alongside the check's `n <=u len`.
        let signed = run(&make("slt"), &[(-2, 0), (-1, 4), (0, 0), (1, 0), (3, 4), (4, 3)]);
        assert_eq!(signed.matches("icmp sle").count(), 1, "{signed}");
        assert_eq!(signed.matches("icmp ule").count(), 1, "{signed}");
    }

    /// `(base << 2) >>u 2` folds to `base` only when `base` is known to
    /// fit the shift; an unbounded base keeps the shift, which masks off
    /// the top bits (the actual trip count of the wrapping loop).
    #[test]
    fn shift_round_trip_folds_only_without_overflow() {
        let make = |setup: &str, base: &str| {
            format!(
                r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @loop(i64, i64, i64) -> i64 export {{
block0(buf: i64, n: i64, len: i64):
  z = iconst.i64 0
{setup}  sh = iconst.i64 2
  bytes = ishl {base}, sh
  end = iadd buf, bytes
  jump block1(buf, z)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block5, block2
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  one = iconst.i64 1
  inext = iadd i, one
  four = iconst.i64 4
  pnext = iadd pnn, four
  jump block1(pnext, inext)
block5:
  r = iconst.i64 0
  return r
block6: cold
  call @panic_bounds(i, len)
  trap 1
}}
"#
            )
        };
        let text = |src: &str| {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("loop").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls))
        };

        // `band n, 255` fits `<< 2`: the guard uses `bounded` directly.
        let folded = text(&make("  m = iconst.i64 255\n  bounded = band n, m\n", "bounded"));
        assert!(!folded.contains("ushr"), "{folded}");
        assert_eq!(folded.matches("ishl").count(), 1, "{folded}");

        // An unbounded `n` can overflow `<< 2`, so the mask stays.
        let kept = text(&make("", "n"));
        assert_eq!(kept.matches("ushr").count(), 1, "{kept}");
    }

    /// Loops that would still keep an uneliminated trap-exit check in the
    /// cloned copy (such as a short step-4 match-copy loop with an extra
    /// wrap-around check) must not be partially versioned; loops whose
    /// non-trap body branch stays internal while all trap checks are proven
    /// still version, and `hi - lo0` emits `isub` rather than `imul -1`.
    #[test]
    fn skips_partial_trap_versioning_and_emits_isub_for_distance() {
        let partial = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @copy4(i64, i64, i64, i64, i64) export {
block0(buf: i64, out0: i64, end: i64, src0: i64, len: i64):
  jump block1(out0, src0)
block1(out_p: i64, src_p: i64):
  go = icmp ult out_p, end
  brif go, block2, block6
block2:
  three = iconst.i64 3
  s3 = iadd src_p, three
  ok1 = icmp ult s3, len
  brif ok1, block3, block5
block3:
  four = iconst.i64 4
  s4 = iadd src_p, four
  ok2 = icmp ule src_p, s4
  brif ok2, block4, block5
block4:
  p_src = iadd buf, src_p
  v = load.i32 notrap p_src
  p_out = iadd buf, out_p
  store notrap v, p_out
  onext = iadd out_p, four
  jump block1(onext, s4)
block5: cold
  z = iconst.i64 0
  call @panic_bounds(z, len)
  trap 1
block6:
  return
}
"#;
        let mut m = parse_module(partial).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("copy4").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(
            !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
            "partial trap-exit versioning must be skipped"
        );
        verify_module(&m).unwrap();

        // A loop with a non-trap internal branch plus one provable trap check
        // versions cleanly and computes `end - start` via `isub` (no `imul`).
        let full = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @fill_nonzero(i64, i64, i64, i64, i8) export {
block0(buf: i64, start: i64, end: i64, len: i64, flag: i8):
  jump block1(start)
block1(i: i64):
  go = icmp ult i, end
  brif go, block2, block7
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  brif flag, block4, block5
block4:
  p = iadd buf, i
  one8 = iconst.i8 1
  store notrap one8, p
  jump block5
block5:
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block6: cold
  call @panic_bounds(i, len)
  trap 1
block7:
  return
}
"#;
        let mut m2 = parse_module(full).unwrap();
        verify_module(&m2).unwrap();
        let id2 = m2.decls.func_by_name("fill_nonzero").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
        verify_module(&m2).unwrap();
        let ir = forge_ir::print::function_to_string(m2.body(id2).unwrap(), Some(&m2.decls));
        assert!(ir.contains("isub"), "expected isub in guard:\n{ir}");
        assert!(!ir.contains("imul"), "unexpected imul in guard:\n{ir}");
    }

    #[test]
    fn skips_vectorized_loop_epilogue_after_licm_preheader() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @scale_checked(i64, i64, i64, i64, f32) export {
  noalias_args 0 2
block0(src: i64, n: i64, dst: i64, dlen: i64, k: f32):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  ok = icmp ult i, dlen
  brif ok, block3, block5
block3:
  two = iconst.i64 2
  off = ishl i, two
  ps = iadd src, off
  pd = iadd dst, off
  x = load.f32 notrap ps
  y = fmul x, k
  store notrap y, pd
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block4:
  return
block5: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("scale_checked").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run_pass("loop_vectorize", f, &cx), "expected loop_vectorize to vectorize");
        run_pass("licm", f, &cx);
        assert!(
            !run_pass("range_version", f, &cx),
            "range_version must not clone the scalar epilogue of a vectorized loop:\n{}",
            forge_ir::print::function_to_string(f, Some(&m.decls))
        );
        verify_module(&m).unwrap();
    }

    /// Fixed-trip (>= 32) indexed dot product where the accumulator and loop
    /// counter are live-out from the loop header into the normal exit block
    /// (and `i` is also used in the bounds-check panic block). Eliminated check
    /// blocks inside the cloned body collapse into one block.
    #[test]
    fn live_out_header_values_version_and_preserve_panic_index() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dot32(i64, i64, i64) -> f32 local {
block0(a: i64, b: i64, nb: i64):
  z = iconst.i64 0
  s0 = fconst.f32 0x0
  jump block1(z, s0)
block1(i: i64, acc: f32):
  na = iconst.i64 32
  go = icmp ugt na, i
  brif go, block2, block4
block2:
  one = iconst.i64 1
  inext = iadd i, one
  two = iconst.i64 2
  off = ishl i, two
  pa = iadd a, off
  x = load.f32 notrap pa
  ok = icmp ugt nb, i
  brif ok, block3, block5
block3:
  pb = iadd b, off
  y = load.f32 notrap pb
  prod = fmul x, y
  acc2 = fadd acc, prod
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, nb)
  trap 1
}
func @drive(i64) -> i32 export {
  ss0 = slot 128 align 4
  ss1 = slot 128 align 4
block0(nb: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  z = iconst.i64 0
  n = iconst.i64 32
  f1 = fconst.f32 0x3f800000
  f2 = fconst.f32 0x40000000
  jump block1(z)
block1(k: i64):
  go = icmp ult k, n
  brif go, block2, block3
block2:
  sh = iconst.i64 2
  off = ishl k, sh
  pa = iadd a, off
  pb = iadd b, off
  store f1, pa
  store f2, pb
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  r = call @dot32(a, b, nb)
  bits = bitcast.i32 r
  return bits
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("dot32").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(ir.matches("call @panic_bounds").count(), 1, "{ir}");
        assert_eq!(ir.matches("fmul ").count(), 2, "{ir}");
        // Cloned loop has only its header + 1 collapsed body block (2 blocks total,
        // not 3 with an intermediate unconditional jump).
        assert_eq!(m.body(id).unwrap().layout.len(), 8, "{ir}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for nb in [0, 1, 15, 31, 32, 40] {
            let args = [Val::i64(nb)];
            check_refines(&run_outcome(&orig, drive, &args, 100_000), &run_outcome(&m, drive, &args, 100_000))
                .unwrap_or_else(|e| panic!("nb={nb}: {e}"));
        }
    }

    /// Header value used both in a panic block and in a subsequent loop header
    /// (so `out` has a backedge and requires a fresh join block).
    #[test]
    fn live_out_into_post_loop_header_inserts_join_and_refines() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @two_loops(i64, i64) -> i64 export {
block0(len: i64, extra: i64):
  n = iconst.i64 32
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4(z)
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  one = iconst.i64 1
  inext = iadd i, one
  acc2 = iadd acc, inext
  jump block1(inext, acc2)
block4(j: i64):
  more = icmp ult j, extra
  brif more, block5, block7
block5:
  one2 = iconst.i64 1
  jnext = iadd j, one2
  jump block4(jnext)
block6: cold
  call @panic_bounds(i, len)
  trap 1
block7:
  res = iadd acc, i
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("two_loops").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();

        for (len, extra) in [(0, 0), (1, 1), (16, 2), (31, 3), (32, 0), (40, 2)] {
            let args = [Val::i64(len), Val::i64(extra)];
            check_refines(&run_outcome(&orig, id, &args, 100_000), &run_outcome(&m, id, &args, 100_000))
                .unwrap_or_else(|e| panic!("len={len} extra={extra}: {e}"));
        }
    }

    /// Unknown-trip or short constant-trip loops with live-out header values
    /// (such as serial hash/polynomial chains) and scalar tails of SIMD loops
    /// must not be versioned.
    #[test]
    fn skips_short_or_unknown_live_out_and_vector_tail_loops() {
        let unknown_live_out = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @poly(i64, i64, i64, i64) -> i64 export {
block0(a: i64, n: i64, b: i64, len: i64):
  z = iconst.i64 0
  init = iconst.i64 7
  jump block1(z, init)
block1(i: i64, h: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  ok = icmp ult i, len
  brif ok, block3, block5
block3:
  sh = iconst.i64 3
  off = ishl i, sh
  pa = iadd a, off
  pb = iadd b, off
  va = load.i64 notrap pa
  vb = load.i64 notrap pb
  x = bxor va, vb
  c31 = iconst.i64 31
  hm = imul h, c31
  h2 = iadd hm, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, h2)
block4:
  return h
block5: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        let short_const_live_out = unknown_live_out
            .replace("func @poly(i64, i64, i64, i64)", "func @poly16(i64, i64, i64)")
            .replace("block0(a: i64, n: i64, b: i64, len: i64):", "block0(a: i64, b: i64, len: i64):\n  n = iconst.i64 16");
        let vector_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @tail(i64, i64, i64, i64) export {
block0(a: i64, n: i64, b: i64, len: i64):
  z = iconst.i64 0
  mask = iconst.i64 -4
  vn = band n, mask
  has_vec = icmp ne vn, z
  brif has_vec, block1(z), block3(z)
block1(vi: i64):
  sh = iconst.i64 2
  voff = ishl vi, sh
  pa = iadd a, voff
  pb = iadd b, voff
  vx = load.v128 notrap pa
  store notrap vx, pb
  four = iconst.i64 4
  vnext = iadd vi, four
  more = icmp ne vnext, vn
  brif more, block1(vnext), block2
block2:
  jump block3(vnext)
block3(start: i64):
  jump block4(start)
block4(i: i64):
  go = icmp ult i, n
  brif go, block5, block7
block5:
  ok = icmp ult i, len
  brif ok, block6, block8
block6:
  sh2 = iconst.i64 2
  off = ishl i, sh2
  pa2 = iadd a, off
  pb2 = iadd b, off
  x = load.i32 notrap pa2
  store notrap x, pb2
  one = iconst.i64 1
  inext = iadd i, one
  jump block4(inext)
block7:
  return
block8: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        for (name, src) in [
            ("poly", unknown_live_out),
            ("poly16", short_const_live_out.as_str()),
            ("tail", vector_tail),
        ] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    /// Scalar tails after a fully-unrolled straight-line SIMD body or a
    /// `runroll`-cloned SIMD loop merging into a shared exit must not be
    /// versioned (even when the scalar tail bound is an in-header constant).
    #[test]
    fn skips_unrolled_and_runrolled_vector_tail_loops() {
        let unrolled_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @unrolled_tail(i64, i64, i64, i64) export {
block0(dst: i64, dlen: i64, src: i64, slen: i64):
  z = iconst.i64 0
  c31 = iconst.i64 31
  ok_s = icmp ugt slen, c31
  ok_d = icmp ugt dlen, c31
  ok = band ok_s, ok_d
  brif ok, block1, block2(z)
block1:
  v1 = vconst 0x101010101010101, 0x101010101010101
  x0 = load.v128 notrap src
  x1 = load.v128 notrap src+16
  y0 = viadd.i8x16 x0, v1
  y1 = viadd.i8x16 x1, v1
  store notrap y0, dst
  store notrap y1, dst+16
  c32 = iconst.i64 32
  jump block2(c32)
block2(start: i64):
  jump block3(start)
block3(i: i64):
  n = iconst.i64 32
  go = icmp ult i, n
  brif go, block4, block6
block4:
  in_s = icmp ult i, slen
  brif in_s, block5, block7
block5:
  in_d = icmp ult i, dlen
  brif in_d, block8, block9
block8:
  ps = iadd src, i
  pd = iadd dst, i
  v = load.i8 notrap ps
  one8 = iconst.i8 1
  w = iadd v, one8
  store notrap w, pd
  one = iconst.i64 1
  inext = iadd i, one
  jump block3(inext)
block6:
  return
block7: cold
  call @panic_bounds(i, slen)
  trap 1
block9: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        let runrolled_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @runrolled_tail(i64, i64, i64, i64) export {
block0(dst: i64, dlen: i64, src: i64, slen: i64):
  z = iconst.i64 0
  c31 = iconst.i64 31
  c32 = iconst.i64 32
  ok_s = icmp ugt slen, c31
  ok_d = icmp ugt dlen, c31
  ok = band ok_s, ok_d
  brif ok, block1(z), block6(z)
block1(vi: i64):
  more4 = icmp ne vi, c32
  brif more4, block2, block3(vi)
block2:
  sh = iconst.i64 2
  off = ishl vi, sh
  ps = iadd src, off
  pd = iadd dst, off
  vx = load.v128 notrap ps
  store notrap vx, pd
  step = iconst.i64 32
  vnext = iadd vi, step
  cont = icmp ne vnext, c32
  brif cont, block1(vnext), block5
block3(ri: i64):
  jump block4(ri)
block4(vj: i64):
  sh2 = iconst.i64 2
  off2 = ishl vj, sh2
  ps2 = iadd src, off2
  pd2 = iadd dst, off2
  vx2 = load.v128 notrap ps2
  store notrap vx2, pd2
  four = iconst.i64 4
  vjnext = iadd vj, four
  cont2 = icmp ne vjnext, c32
  brif cont2, block4(vjnext), block5
block5:
  jump block6(c32)
block6(start: i64):
  jump block7(start)
block7(i: i64):
  n = iconst.i64 32
  go = icmp ult i, n
  brif go, block8, block11
block8:
  in_s = icmp ult i, slen
  brif in_s, block9, block12
block9:
  in_d = icmp ult i, dlen
  brif in_d, block10, block13
block10:
  sh3 = iconst.i64 2
  off3 = ishl i, sh3
  ps3 = iadd src, off3
  pd3 = iadd dst, off3
  x = load.i32 notrap ps3
  store notrap x, pd3
  one = iconst.i64 1
  inext = iadd i, one
  jump block7(inext)
block11:
  return
block12: cold
  call @panic_bounds(i, slen)
  trap 1
block13: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        for (name, src) in [("unrolled_tail", unrolled_tail), ("runrolled_tail", runrolled_tail)] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }
}
