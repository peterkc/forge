//! Loop unswitching.
//!
//! A loop that branches on a value computed outside it runs the same test on
//! every iteration (`match` on a captured enum, `if slice.is_empty()`, a
//! configuration flag):
//!
//! ```text
//! H(..):  ...; brif c, T, E        c defined before the loop
//! T:      ...; jump J
//! E:      ...; jump J
//! J:      ...; jump H
//! ```
//!
//! The test splits the loop into a diamond. Later loop passes want a single
//! chain from the header to the latch ([`crate::vectorize`]), and
//! if-conversion only flattens small pure diamonds, so the loop stays scalar.
//!
//! This pass unswitches one such branch per innermost loop: with one entry
//! edge and at most [`MAX_BODY`] instructions in the loop, the loop is cloned
//! and each copy keeps one destination of the branch (it becomes a `jump`),
//! with a new preheader branching on the same value to pick the copy. A `brif`
//! has two destinations; a `switch` is unswitched when its edges reach
//! exactly two distinct destinations (same block and arguments). Each copy
//! is then a plain chain for the passes that follow. Everything the loop
//! executes, including its exits, side effects and possible panics, still
//! happens once per iteration in exactly one copy, so the order of side
//! effects is unchanged. Outer loops that contain an inner loop are skipped:
//! unswitching them on an invariant guard such as an inner loop's zero-trip
//! check does not simplify or vectorize the inner loop, while cloning the nest
//! inflates code size and register pressure around the inner loop.
//!
//! For small, call-free x86-64 speed loops an invariant interior branch
//! may also choose between continuing and exiting the loop. The exiting
//! copy still executes everything before the original branch, including
//! the loop's zero-trip guard, loads, stores and bounds checks; only the
//! invariant test itself moves to the preheader. The other copy retains
//! the loop without the repeated test.
//!
//! At most [`MAX_UNSWITCHES`] distinct invariant conditions per function are
//! unswitched, creating at most [`MAX_CLONES`] clones in total (the third
//! condition applies only to loops of at most [`MAX_THIRD_BODY`]
//! instructions). Each condition is unswitched in every loop family that still
//! tests it, so independent selectors do not leave the original family scalar
//! after a clone was specialized. A family is cloned at most once per
//! condition. Early-exit branches have an independent budget and run only
//! after the diamond phase.

use forge_ir::*;
use forge_ir::analysis::{Cfg, DomTree};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Largest loop (all instructions of its blocks) that is unswitched.
const MAX_BODY: usize = 96;
/// Largest loop allowed for a third invariant condition (keeps 8-way copies small).
const MAX_THIRD_BODY: usize = 48;
/// Early-exit copies may not grow large loops merely to move one branch.
const MAX_EARLY_EXIT_BODY: usize = 48;
const MAX_EARLY_EXIT_BLOCKS: usize = 8;
/// Most distinct invariant conditions unswitched per function.
const MAX_UNSWITCHES: usize = 3;
/// Most loop clones created in one function.
const MAX_CLONES: usize = 7;
/// Most block parameters added to carry loop values past the loop's exits.
const MAX_EXPORTED_PARAMS: usize = 32;
/// Most parameters a block can have: they are indexed by `u16`.
const MAX_BLOCK_PARAMS: usize = u16::MAX as usize + 1;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let allow_early_exit = cx.decls.x86_64
        && cx.level >= crate::OptLevel::O3
        && f.opt_size == OptSize::None
        && f.pgo_entry_count.is_none();
    // Preserve the original diamond budget: specializing early exits must
    // not displace a diamond that unlocks vectorization.
    let mut changed = run_phase(f, cx, false);
    if allow_early_exit {
        changed |= run_phase(f, cx, true);
    }
    changed
}

fn run_phase(f: &mut Function, cx: &PassCtx, early_exit: bool) -> bool {
    let mut changed = false;
    let mut tried: Vec<Value> = Vec::new();
    let mut clones = 0usize;
    for round in 0..MAX_UNSWITCHES {
        if clones >= MAX_CLONES {
            break;
        }
        let max_body = if round < 2 { MAX_BODY } else { MAX_THIRD_BODY };
        let Some(first) = pick(f, None, &tried, &[], max_body, early_exit) else { break };
        let arg = first.arg;
        tried.push(arg);
        // Cover every existing family testing this condition, including the
        // original family when an earlier condition was unswitched in its
        // clone first. `done` bounds the round to one clone per family.
        let mut done: Vec<Block> = Vec::new();
        let mut next = Some(first);
        while let Some(cand) = next {
            if clones >= MAX_CLONES {
                break;
            }
            own_switch_tables(f);
            let Some(clone) = unswitch(f, &cand) else { break };
            clones += 1;
            changed = true;
            done.push(cand.header);
            done.push(clone);
            // The destination a copy cannot take is unreachable now: remove
            // it so the copy is a chain, and fold and drop specialization.
            for _ in 0..3 {
                let mut ch = crate::run_pass("cfg_simplify", f, cx);
                ch |= crate::run_pass("instcombine", f, cx);
                crate::run_pass("dce", f, cx);
                if !ch {
                    break;
                }
            }
            next = pick(f, Some(arg), &[], &done, max_body, early_exit);
        }
    }
    changed
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// The block of the invariant branch, the branch, and the value it tests
    /// (a `brif`'s condition or a `switch`'s argument).
    branch_block: Block,
    branch: Inst,
    /// The invariant value tested by the branch.
    arg: Value,
    /// One edge of the branch per copy; every edge belongs to the copy of
    /// the first edge to the same destination.
    edges: [usize; 2],
    /// The loop's single entry edge.
    entry: (Inst, usize),
    /// Values the loop defines that blocks after it use, and the blocks that
    /// carry them from the loop to those uses.
    outs: SmallVec<[OutsideUse; 2]>,
}

/// A value the loop defines that a block after it uses, and the blocks that
/// must pass it from the loop to that use.
struct OutsideUse {
    value: Value,
    /// Blocks outside the loop, each gaining a parameter for `value`.
    cone: SmallVec<[Block; 8]>,
}

fn value_block(f: &Function, blocks_of: &[Block], v: Value) -> Option<Block> {
    match f.value_def(v) {
        ValueDef::Param(b, _) => Some(b),
        ValueDef::Result(i, _) => {
            let b = blocks_of[i.index()];
            b.is_valid().then_some(b)
        }
        ValueDef::Alias(_) => None,
    }
}

/// Same destination: same block, and arguments equal after alias resolution.
fn same_dest(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

fn pick(
    f: &Function,
    wanted: Option<Value>,
    tried: &[Value],
    done: &[Block],
    max_body: usize,
    early_exit: bool,
) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let blocks_of = inst_blocks(f);
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || f.blocks[h.index()].cold {
            continue;
        }
        // Only unswitch innermost loops: outer loops containing an inner loop
        // cannot vectorize as a single chain, and cloning them on an invariant
        // guard (such as an inner loop's zero-trip check) leaves the inner loop
        // unchanged while bloating code and increasing register pressure.
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > max_body {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // A cloned invoke or landing pad would no longer be entered through
        // the edge it belongs to.
        for &b in &l.blocks {
            if f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad))
                || f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Invoke { .. }))
            {
                continue 'loops;
            }
        }
        // One entry edge.
        let mut entry: Option<(Inst, usize)> = None;
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                continue;
            }
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h && entry.replace((t, e)).is_some() {
                    continue 'loops;
                }
            }
        }
        let Some((et, ee)) = entry else { continue };
        let entry_block = blocks_of[et.index()];
        for &b in &l.blocks {
            if b == h {
                continue;
            }
            let Some(bt) = f.terminator(b) else { continue };
            let (arg, edges) = match *f.inst(bt) {
                InstData::Brif { cond, .. } => (f.resolve(cond), [0, 1]),
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let mut reps: SmallVec<[usize; 4]> = SmallVec::new();
                    for e in 0..sw.cases.len() + 1 {
                        let bc = edge(f, bt, e);
                        if !reps.iter().any(|&r| same_dest(f, bc, edge(f, bt, r))) {
                            reps.push(e);
                            if reps.len() > 2 {
                                break;
                            }
                        }
                    }
                    if reps.len() != 2 {
                        continue;
                    }
                    (f.resolve(arg), [reps[0], reps[1]])
                }
                _ => continue,
            };
            // Keep the original rule for invariant diamonds. The small
            // early-exit case may have exactly one outside edge, but only
            // for a brif (not an arbitrary switch) and never a header edge.
            // The full loop is cloned first, rather than shortcutting the
            // exiting copy: earlier effects and zero-trip guards stay in
            // both copies, even for an exit on the first iteration.
            let mut outside = 0;
            let mut header_edge = false;
            for e in 0..num_edges(f, bt) {
                let dest = edge(f, bt, e).block;
                header_edge |= dest == h;
                outside += usize::from(!in_loop.contains(dest.index()));
            }
            if header_edge {
                continue;
            }
            if (outside != 0) != early_exit {
                continue;
            }
            if early_exit
                && !(outside == 1
                    && matches!(*f.inst(bt), InstData::Brif { .. })
                    && size <= MAX_EARLY_EXIT_BODY
                    && l.blocks.len() <= MAX_EARLY_EXIT_BLOCKS
                    && !l.blocks.iter().any(|&bb| {
                        f.block_insts(bb).iter().any(|&i| f.inst(i).is_call())
                    }))
            {
                continue;
            }
            if const_of(f, arg).is_some() || tried.contains(&arg) || wanted.is_some_and(|v| v != arg) {
                continue;
            }
            let Some(ab) = value_block(f, &blocks_of, arg) else { continue };
            if in_loop.contains(ab.index()) || !dt.dominates(ab, entry_block) {
                continue;
            }
            // A value of the loop used after it would be defined by the
            // copy too: carry it to those uses in block parameters, unless
            // a block is not dominated by its definition, a block has no
            // room for another parameter, or there would be too many.
            let mut outs: SmallVec<[OutsideUse; 2]> = SmallVec::new();
            let mut exported = 0;
            for v in crate::peel::outside_uses(f, &l.blocks, &in_loop) {
                let Some(cone) = export_cone(f, &blocks_of, cfg, dt, &in_loop, v) else { continue 'loops };
                exported += cone.len();
                if exported > MAX_EXPORTED_PARAMS {
                    continue 'loops;
                }
                if cone.iter().any(|&c| {
                    let earlier = outs.iter().filter(|o| o.cone.contains(&c)).count();
                    f.block_params(c).len() + earlier + 1 > MAX_BLOCK_PARAMS
                }) {
                    continue 'loops;
                }
                outs.push(OutsideUse { value: v, cone });
            }
            return Some(Candidate {
                header: h,
                blocks: l.blocks.clone(),
                branch_block: b,
                branch: bt,
                arg,
                edges,
                entry: (et, ee),
                outs,
            });
        }
    }
    None
}

/// Blocks outside the loop that must pass `v` on their edges for a use after
/// the loop, from each use back to the loop. `None` when a block is not
/// dominated by the definition, or there are too many.
fn export_cone(
    f: &Function,
    blocks_of: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    in_loop: &BitSet,
    v: Value,
) -> Option<SmallVec<[Block; 8]>> {
    let v = f.resolve(v);
    let def = match f.value_def(v) {
        ValueDef::Param(b, _) => b,
        ValueDef::Result(i, _) => blocks_of[i.index()],
        ValueDef::Alias(_) => return None,
    };
    // The terminator is the last of a block's instructions.
    let uses = |b: Block| {
        let mut used = false;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |a| used |= f.resolve(a) == v);
        }
        used
    };
    let mut cone: SmallVec<[Block; 8]> = SmallVec::new();
    let mut seen: FxHashMap<Block, ()> = FxHashMap::default();
    let mut work: SmallVec<[Block; 8]> =
        f.layout.iter().copied().filter(|&b| !in_loop.contains(b.index()) && uses(b)).collect();
    while let Some(b) = work.pop() {
        if seen.insert(b, ()).is_some() {
            continue;
        }
        if !dt.dominates(def, b) {
            return None;
        }
        if in_loop.contains(b.index()) {
            continue;
        }
        cone.push(b);
        if cone.len() > MAX_EXPORTED_PARAMS {
            return None;
        }
        for &p in cfg.preds(b) {
            work.push(p);
        }
    }
    Some(cone)
}

/// Gives every block of each cone a parameter for the value, passes it on
/// every incoming edge (the loop's own value from the loop, the
/// predecessor's parameter from outside it) and uses it in the block.
fn export_outside_uses(f: &mut Function, uses: &[OutsideUse], in_loop: &BitSet) {
    let mut by_block: FxHashMap<Block, SmallVec<[(Value, Value); 2]>> = FxHashMap::default();
    for u in uses {
        for &b in &u.cone {
            let p = f.append_block_param(b, f.value_type(u.value));
            by_block.entry(b).or_default().push((u.value, p));
        }
    }
    for (&b, params) in &by_block {
        for &(v, p) in params {
            let mut m: FxHashMap<Value, Value> = FxHashMap::default();
            m.insert(f.resolve(v), p);
            // The terminator is among them.
            let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
            for i in insts {
                crate::unroll::remap_inst(f, i, &m);
            }
        }
    }
    let layout = f.layout.clone();
    for (&b, params) in &by_block {
        let old = f.block_params(b).len() - params.len();
        for &p in &layout {
            let Some(t) = f.terminator(p) else { continue };
            if !(0..num_edges(f, t)).any(|e| edge(f, t, e).block == b) {
                continue;
            }
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block != b {
                    continue;
                }
                let mut args: SmallVec<[Value; 8]> =
                    f.list(edge(f, t, e).args).iter().copied().collect();
                debug_assert_eq!(args.len(), old);
                for &(v, _) in params {
                    let pass = if in_loop.contains(p.index()) {
                        f.resolve(v)
                    } else {
                        by_block[&p].iter().find(|&&(w, _)| w == v).map(|&(_, q)| q).expect("cone is predecessor-closed")
                    };
                    args.push(pass);
                }
                let args = f.make_list(&args);
                *edge_mut(f, t, e) = BlockCall { block: b, args };
            }
        }
    }
}

/// Gives every switch of the layout, reachable or not, a table of its own.
/// Unswitching changes the edges of switches in place, and so does the
/// cleanup after it (`cfg_simplify` makes a covered case the default,
/// `instcombine` drops the cases a zero-extended selector cannot reach):
/// a switch sharing the table would change too. The copies and the
/// preheader that unswitching adds get tables of their own.
fn own_switch_tables(f: &mut Function) {
    let mut seen = BitSet::new(f.switches.len());
    for bi in 0..f.layout.len() {
        let Some(t) = f.terminator(f.layout[bi]) else { continue };
        let InstData::Switch { arg, table } = *f.inst(t) else { continue };
        if !seen.insert(table.index()) {
            let data = f.switches[table.index()].clone();
            let table = f.create_switch(data);
            f.insts[t.index()] = InstData::Switch { arg, table };
        }
    }
}

fn unswitch(f: &mut Function, c: &Candidate) -> Option<Block> {
    let h = c.header;
    if !c.outs.is_empty() {
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &c.blocks {
            in_loop.insert(b.index());
        }
        export_outside_uses(f, &c.outs, &in_loop);
    }
    let orig = *f.inst(c.branch);
    let target0 = edge(f, c.branch, c.edges[0]);
    let bmap = crate::tagsplit::clone_blocks(f, &c.blocks);
    let hc = bmap[&h];
    let bt_c = f.terminator(bmap[&c.branch_block])?;
    let target1 = edge(f, bt_c, c.edges[1]);
    f.insts[c.branch.index()] = InstData::Jump { dest: target0 };
    f.insts[bt_c.index()] = InstData::Jump { dest: target1 };
    // A new preheader picks the copy with the same branch.
    let ph = f.create_block();
    let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
    let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
    let plist = f.make_list(&params);
    let copy = |f: &Function, bc: BlockCall| if same_dest(f, bc, target0) { h } else { hc };
    let term = match orig {
        InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
            cond,
            then_dest: BlockCall { block: copy(f, then_dest), args: plist },
            else_dest: BlockCall { block: copy(f, else_dest), args: plist },
        },
        InstData::Switch { arg, table } => {
            let t = f.switches[table.index()].clone();
            let cases = t.cases.iter().map(|&(v, bc)| (v, BlockCall { block: copy(f, bc), args: plist })).collect();
            let default = BlockCall { block: copy(f, t.default), args: plist };
            InstData::Switch { arg, table: f.create_switch(SwitchData { cases, default }) }
        }
        _ => unreachable!(),
    };
    let j = f.make_inst(term, &[]);
    f.append_inst(ph, j);
    edge_mut(f, c.entry.0, c.entry.1).block = ph;
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, ph);
    pipe_fast_mark_cfg_dirty();
    Some(hc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OptLevel, PassCtx, run_pass, run_passes};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// A counted loop `for i in 0..n` that
    /// * branches on the loop-invariant `sel` between two loading arms,
    /// * then on the varying `p == 0.0` between two float arms,
    /// * and stores the result at `buf[i]`.
    ///
    /// `drive` points `a` and `b` at other parts of `@mem`.
    fn source() -> String {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                _ => (j % 5) as f64 - 1.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block8
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel, block3, block4
block3:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block5(xa)
block4:
  pb = iadd b, off
  xb = load.f64 notrap pb
  jump block5(xb)
block5(p: f64):
  z = fconst.f64 0x0
  iszero = fcmp eq p, z
  brif iszero, block6, block7
block6:
  d = fconst.f64 0x3fd8000000000000
  jump block9(d)
block7:
  sq = fmul p, p
  jump block9(sq)
block8:
  return
block9(v: f64):
  pd = iadd buf, off
  store notrap v, pd
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
}}
func @drive(i64, i8) export {{
block0(n: i64, sel: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  call @kernel(buf, n, a, b, sel)
  return
}}
"#
        )
    }

    /// The module before and after `passes` ran on `kernel`.
    fn optimize(source: &str, passes: &[&str]) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        run_passes(passes, optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    fn kernel(m: &Module) -> &Function {
        m.body(m.decls.func_by_name("kernel").unwrap()).unwrap()
    }

    fn vector_ops(m: &Module) -> Vec<InstData> {
        let f = kernel(m);
        f.layout_insts().map(|(_, i)| *f.inst(i)).filter(|d| matches!(d, InstData::VBinary { .. } | InstData::VSelect { .. })).collect()
    }

    fn has_vector_mul(m: &Module) -> bool {
        vector_ops(m).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. }))
    }

    /// Same results, stores and traps in the optimized module.
    fn check_over_grid(source: &str, passes: &[&str]) {
        let (original, optimized) = optimize(source, passes);
        let driver = original.decls.func_by_name("drive").unwrap();
        for sel in [0i8, 1, 2] {
            for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                let args = [Val::i64(n), Val::i8(sel)];
                let before = run_outcome(&original, driver, &args, 100_000);
                let after = run_outcome(&optimized, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} sel={sel}: {e}"));
            }
        }
    }

    const TO_VECTORIZE: &[&str] = &["loop_unswitch", "cfg_simplify", "instcombine", "dce", "ifconv", "loop_vectorize"];

    #[test]
    fn an_invariant_diamond_is_unswitched_so_the_loop_vectorizes() {
        let source = source();
        // The loading arms are not pure, so if-conversion leaves the
        // invariant diamond alone: the loop is not one chain and stays scalar.
        let (_, plain) = optimize(&source, &["cfg_simplify", "instcombine", "dce", "ifconv", "loop_vectorize"]);
        assert!(vector_ops(&plain).is_empty(), "{}", kernel(&plain));

        // Unswitched, each copy is a chain: if-conversion flattens the
        // varying float diamond and the loop vectorizes.
        let (_, optimized) = optimize(&source, TO_VECTORIZE);
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        // Both copies keep the scalar loop as the fallback.
        check_over_grid(&source, TO_VECTORIZE);
    }

    #[test]
    fn an_invariant_switch_is_unswitched_too() {
        let source = source().replace("  brif sel, block3, block4\n", "  switch sel, block4 [0: block3]\n");
        let (_, optimized) = optimize(&source, TO_VECTORIZE);
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        // Values other than 0 take the default, in the preheader too.
        check_over_grid(&source, TO_VECTORIZE);
    }

    #[test]
    fn the_invariant_branch_is_specialized_in_both_copies() {
        let source = source();
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        let body = m.bodies[k.index()].as_mut().unwrap();
        let blocks = body.layout.len();
        assert!(run_pass("loop_unswitch", body, &cx));
        assert!(body.layout.len() > blocks);
        forge_ir::verify::verify_function(body, Some(cx.decls)).unwrap();

        // Only the new preheader tests `sel`: both copies took one arm.
        let entry = body.entry_block().unwrap();
        let sel = body.block_params(entry)[4];
        let tests: Vec<Inst> = body
            .layout_insts()
            .filter(|&(_, i)| matches!(*body.inst(i), InstData::Brif { cond, .. } if body.resolve(cond) == sel))
            .map(|(_, i)| i)
            .collect();
        assert_eq!(tests.len(), 1);
        let InstData::Brif { then_dest, else_dest, .. } = *body.inst(tests[0]) else { unreachable!() };
        assert_ne!(then_dest.block, else_dest.block);
        let pb = body.layout.iter().copied().find(|&b| body.block_insts(b).contains(&tests[0])).unwrap();
        let cfg = forge_ir::analysis::Cfg::compute(body);
        // The preheader may have been merged into the entry block.
        assert!(pb == entry || (cfg.preds(pb).len() == 1 && cfg.preds(pb)[0] == entry));
        let dt = forge_ir::analysis::DomTree::compute(body, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(body, &cfg, &dt);
        for s in [then_dest.block, else_dest.block] {
            assert!(li.loops.iter().any(|l| l.header == s), "{s} is not a loop header");
        }
    }

    #[test]
    fn a_varying_branch_is_not_unswitched() {
        let source = source().replace("  brif sel, block3, block4\n", "  odd = icmp eq i, zero\n  brif odd, block3, block4\n");
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        assert!(!run_pass("loop_unswitch", m.bodies[k.index()].as_mut().unwrap(), &cx));
    }
    /// The issue's two independent `get()` selectors: `first.get(i)` and
    /// `second.get(i)` each choose between a buffer and a constant-like arm.
    fn two_selector_source() -> String {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                2 => (j % 5) as f64 - 1.0,
                _ => 0.375 * (j % 7) as f64 + 0.5,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, d: i64, sel_first: i8, sel_second: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block12
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block5(xa)
block4:
  pb = iadd b, off
  xb = load.f64 notrap pb
  jump block5(xb)
block5(p: f64):
  brif sel_second, block6, block7
block6:
  pc = iadd c, off
  ya = load.f64 notrap pc
  jump block8(ya)
block7:
  pd = iadd d, off
  yb = load.f64 notrap pd
  jump block8(yb)
block8(q: f64):
  z = fconst.f64 0x0
  iszero = fcmp eq p, z
  brif iszero, block9, block10
block9:
  k = fconst.f64 0x3fd8000000000000
  jump block11(k)
block10:
  diff = fsub q, p
  m = fmul p, diff
  r = fadd p, m
  jump block11(r)
block11(v: f64):
  pbuf = iadd buf, off
  store notrap v, pbuf
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block12:
  return
}}
func @drive(i64, i8, i8) export {{
block0(n: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  c768 = iconst.i64 768
  c = iadd buf, c768
  c1024 = iconst.i64 1024
  d = iadd buf, c1024
  call @kernel(buf, n, a, b, c, d, sel_first, sel_second)
  return
}}
"#
        )
    }

    #[test]
    fn two_independent_selectors_cover_all_four_families() {
        let source = two_selector_source();
        let (original, optimized) = optimize(&source, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vector_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b)
                        .iter()
                        .any(|&i| matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. }))
            })
            .count();
        assert_eq!(vector_loops, 4, "each selector family must vectorize:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for sel_first in [0i8, 1] {
            for sel_second in [0i8, 1] {
                for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                    let args = [Val::i64(n), Val::i8(sel_first), Val::i8(sel_second)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    let after = run_outcome(&optimized, driver, &args, 100_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("n={n} sel_first={sel_first} sel_second={sel_second}: {e}"));
                }
            }
        }
    }

    /// One branch exits a loop and one continues, with a varying loop
    /// guard and bounds check preceding the invariant branch. The exiting
    /// copy must still take a preceding trap or update memory, and the
    /// zero-trip case must execute neither. The post-loop use of `i`
    /// requires the existing export-cone machinery.
    #[test]
    fn invariant_early_exit_preserves_zero_trips_traps_and_stores() {
        let source = r#"
data @mem local data align 8 = "\00\00\00\00\00\00\00\00"
func @kernel(i64, i64, i8) -> i64 export {
block0(n: i64, limit: i64, sel: i8):
  p = symbol_addr @mem
  zero = iconst.i64 0
  store notrap zero, p
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  ok = icmp ult i, limit
  brif ok, block3, block6
block3:
  old = load.i64 notrap p
  one = iconst.i64 1
  updated = iadd old, one
  store notrap updated, p
  brif sel, block4, block5
block4:
  four = iconst.i64 4
  after = iadd updated, four
  store notrap after, p
  next = iadd i, one
  jump block1(next)
block5:
  return i
block6: cold
  trap 0
}
"#;
        for inverted in [false, true] {
            let source = if inverted {
                source.replace("brif sel, block4, block5", "brif sel, block5, block4")
            } else {
                source.to_owned()
            };
            let mut original = parse_module(&source).unwrap();
            original.decls.x86_64 = true;
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            let id = optimized.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
            assert!(run(optimized.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&optimized).unwrap();

            let f = kernel(&optimized);
            let cfg = Cfg::compute(f);
            let dt = DomTree::compute(f, &cfg);
            let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
            assert_eq!(li.loops.len(), 1, "{f}");
            let sel = f.block_params(f.entry_block().unwrap())[2];
            for &b in &li.loops[0].blocks {
                assert!(!f.terminator(b).is_some_and(|t| {
                    matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel)
                }), "{f}");
            }
            let mut traps = 0;
            for n in [0i64, 1, 2, 7, 16] {
                for limit in [0i64, 1, 2, 7, 16] {
                    for sel in [0i8, 1, 2] {
                        let args = [Val::i64(n), Val::i64(limit), Val::i8(sel)];
                        let before = run_outcome(&original, id, &args, 100_000);
                        let after = run_outcome(&optimized, id, &args, 100_000);
                        traps += usize::from(before.result.is_err());
                        check_refines(&before, &after)
                            .unwrap_or_else(|e| panic!("args={args:?}, inverted={inverted}: {e}"));
                        // A trap in the original is defined, not UB: also
                        // compare the stores which preceded it.
                        assert_eq!(before.result, after.result);
                        assert_eq!(before.data, after.data);
                    }
                }
            }
            assert!(traps > 0);
        }
    }

    #[test]
    fn early_exits_do_not_displace_vectorizable_diamonds() {
        // The switch visits three independent early-exit loops before the
        // diamond in DFS order (the picker walks reverse RPO). Each has
        // only one entry, even after the other loops have been cloned.
        let mut src = source()
            .replace("func @kernel(i64, i64, i64, i64, i8)", "func @kernel(i64, i64, i64, i64, i8, i8, i8, i8, i8)")
            .replace("b: i64, sel: i8):", "b: i64, sel: i8, e0: i8, e1: i8, e2: i8, mode: i8):")
            .replace("  jump block1(zero)", "  switch mode, block1(zero) [0: block_early0(zero), 1: block_early1(zero), 2: block_early2(zero)]")
            .replace("func @drive(i64, i8)", "func @drive(i64, i8, i8)")
            .replace("block0(n: i64, sel: i8):", "block0(n: i64, sel: i8, mode: i8):")
            .replace("call @kernel(buf, n, a, b, sel)", "call @kernel(buf, n, a, b, sel, sel, sel, sel, mode)");
        let mut tail = String::new();
        for k in 0..3 {
            tail += &format!(r#"
block_early{k}(j{k}: i64):
  go{k} = icmp ult j{k}, n
  brif go{k}, block_test{k}, block8
block_test{k}:
  brif e{k}, block_step{k}, block8
block_step{k}:
  v{k} = load.i64 notrap buf
  one{k} = iconst.i64 1
  sum{k} = iadd v{k}, one{k}
  store notrap sum{k}, buf
  next{k} = iadd j{k}, one{k}
  jump block_early{k}(next{k})
"#);
        }
        src = src.replace("}\nfunc @drive", &format!("{tail}}}\nfunc @drive"));
        let mut original = parse_module(&src).unwrap();
        original.decls.x86_64 = true;
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let id = optimized.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
        run_passes(TO_VECTORIZE, optimized.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        let f = kernel(&optimized);
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        let selectors = &f.block_params(f.entry_block().unwrap())[5..8];
        for lp in &li.loops {
            for &b in &lp.blocks {
                assert!(!f.terminator(b).is_some_and(|t| {
                    matches!(*f.inst(t), InstData::Brif { cond, .. } if selectors.contains(&f.resolve(cond)))
                }), "{f}");
            }
        }
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0, 1, 2, 7, 16, 32] {
            for sel in [0, 1, 2] {
                for mode in [0, 1, 2, 3] {
                    let args = [Val::i64(n), Val::i8(sel), Val::i8(mode)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    let after = run_outcome(&optimized, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap();
                    assert_eq!(before.data, after.data);
                }
            }
        }
    }

    /// 0xtlt/forge#191: both `Values::get` selectors and the bounds checks of
    /// the buffer arms, `buffer[i] = interpolate(buffer[i], first.get(i), second.get(i))`.
    /// The panic exits use the induction, which used to keep the loop from
    /// being unswitched, and so from being vectorized.
    fn two_selector_bounds_source() -> String {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                _ => (j % 5) as f64 - 1.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
decl @panic_bounds(i64, i64) import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64, sel_first: i8, sel_second: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block20
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  oka = icmp ult i, na
  brif oka, block5, block6
block5:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block7(xa)
block4:
  ka = fconst.f64 0x3ff0000000000000
  jump block7(ka)
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7(x: f64):
  brif sel_second, block8, block9
block8:
  okb = icmp ult i, nb
  brif okb, block10, block11
block10:
  pb = iadd b, off
  yb = load.f64 notrap pb
  jump block12(yb)
block9:
  kb = fconst.f64 0x4000000000000000
  jump block12(kb)
block11: cold
  call @panic_bounds(i, nb)
  trap 1
block12(y: f64):
  pbuf = iadd buf, off
  al = load.f64 notrap pbuf
  z = fconst.f64 0x0
  a0 = fcmp eq al, z
  brif a0, block13, block14
block13:
  jump block17(x)
block14:
  one = fconst.f64 0x3ff0000000000000
  a1 = fcmp eq al, one
  brif a1, block15, block16
block15:
  jump block17(y)
block16:
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  jump block17(r)
block17(v: f64):
  store notrap v, pbuf
  o = iconst.i64 1
  next = iadd i, o
  jump block1(next)
block20:
  return
}}
func @drive(i64, i64, i64, i8, i8) export {{
block0(n: i64, na: i64, nb: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  call @kernel(buf, n, a, na, b, nb, sel_first, sel_second)
  return
}}
"#
        )
    }

    #[test]
    fn two_selectors_with_bounds_checks_vectorize() {
        let source = two_selector_bounds_source();
        let (original, optimized) = optimize(&source, crate::pipeline_late(OptLevel::O2));
        assert!(
            vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, .. })),
            "{}",
            kernel(&optimized)
        );
        let driver = original.decls.func_by_name("drive").unwrap();
        let mut panics = 0;
        for sel_first in [0i8, 1] {
            for sel_second in [0i8, 1] {
                for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                    for short in [0, 1, n / 2, n.saturating_sub(1), n, 32] {
                        let args =
                            [Val::i64(n), Val::i64(short), Val::i64(short), Val::i8(sel_first), Val::i8(sel_second)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        panics += before.result.is_err() as usize;
                        let after = run_outcome(&optimized, driver, &args, 100_000);
                        check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                    }
                }
            }
        }
        assert!(panics > 0, "the grid must take the panic exits");
    }

    /// A loop whose exit block uses `exported` (1 or 2) values of the loop,
    /// with `extra` more parameters on that exit block, all passed `n` from
    /// the loop.
    fn exit_with_params(exported: usize, extra: usize) -> (Module, Block) {
        let exit = if exported == 1 { "  return i\n" } else { "  u = iadd i, t\n  return u\n" };
        let source = format!(
            r#"
func @kernel(i64, i8) -> i64 local {{
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  t = iadd i, n
  go = icmp ult i, n
  brif go, block2, block5
block2:
  brif sel, block3, block4
block3:
  jump block4
block4:
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block5:
{exit}}}
"#
        );
        let mut m = parse_module(&source).unwrap();
        let k = m.decls.func_by_name("kernel").unwrap();
        let f = m.bodies[k.index()].as_mut().unwrap();
        let n = f.block_params(f.entry_block().unwrap())[0];
        let exit = f
            .layout
            .iter()
            .copied()
            .find(|&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Return { .. })))
            .unwrap();
        for _ in 0..extra {
            f.append_block_param(exit, f.value_type(n));
        }
        let args = f.make_list(&vec![n; extra]);
        for b in f.layout.clone() {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == exit {
                    edge_mut(f, t, e).args = args;
                }
            }
        }
        (m, exit)
    }

    /// Block parameters are indexed by `u16`. An exit block without room for
    /// the values of the loop it uses keeps the loop as it is rather than
    /// panicking; with just enough room the loop is unswitched.
    #[test]
    fn an_exit_block_at_the_parameter_limit_keeps_its_loop() {
        const LIMIT: usize = u16::MAX as usize + 1;
        for (exported, extra, unswitched) in
            [(1, LIMIT, false), (1, LIMIT - 1, true), (2, LIMIT - 1, false), (2, LIMIT - 2, true)]
        {
            let (mut m, exit) = exit_with_params(exported, extra);
            verify_module(&m).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            let k = m.decls.func_by_name("kernel").unwrap();
            let body = m.bodies[k.index()].as_mut().unwrap();
            let what = format!("{exported} exported, {extra} parameters");
            assert_eq!(run_pass("loop_unswitch", body, &cx), unswitched, "{what}");
            forge_ir::verify::verify_function(body, Some(cx.decls)).unwrap();
            // Once unswitched, the cleanup drops the parameters that only pass `n`.
            if !unswitched {
                assert_eq!(body.block_params(exit).len(), extra, "{what}");
            }
            let cfg = forge_ir::analysis::Cfg::compute(body);
            let dt = forge_ir::analysis::DomTree::compute(body, &cfg);
            let li = forge_ir::analysis::LoopInfo::compute(body, &cfg, &dt);
            assert_eq!(li.loops.len(), if unswitched { 2 } else { 1 }, "{what}");
        }
    }

    /// `source` with its two switches sharing the table of the first, as a
    /// pass may leave them, before and after unswitching `kernel`.
    fn unswitch_with_shared_table(source: &str) -> (Module, Module) {
        let mut original = parse_module(source).unwrap();
        let k = original.decls.func_by_name("kernel").unwrap();
        let f = original.bodies[k.index()].as_mut().unwrap();
        let switches: Vec<Inst> =
            f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(*f.inst(i), InstData::Switch { .. })).collect();
        assert_eq!(switches.len(), 2);
        let InstData::Switch { table, .. } = *f.inst(switches[0]) else { unreachable!() };
        let InstData::Switch { arg, .. } = *f.inst(switches[1]) else { unreachable!() };
        f.insts[switches[1].index()] = InstData::Switch { arg, table };
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O2, attrs: None };
        assert!(run_pass("loop_unswitch", optimized.bodies[k.index()].as_mut().unwrap(), &cx), "{}", kernel(&optimized));
        verify_module(&optimized).unwrap_or_else(|e| panic!("{e}\n{}", kernel(&optimized)));
        let f = kernel(&optimized);
        let mut tables: Vec<usize> = f
            .layout
            .iter()
            .filter_map(|&b| f.terminator(b))
            .filter_map(|t| match *f.inst(t) {
                InstData::Switch { table, .. } => Some(table.index()),
                _ => None,
            })
            .collect();
        let switches = tables.len();
        tables.sort_unstable();
        tables.dedup();
        assert_eq!(tables.len(), switches, "every switch owns its table\n{f}");
        (original, optimized)
    }

    /// Same results and stores from `kernel(n, sel)`.
    fn check_kernel_over_grid(original: &Module, optimized: &Module) {
        let k = original.decls.func_by_name("kernel").unwrap();
        for sel in [0i8, 1, 2] {
            for n in [0i64, 1, 2, 3, 4, 5, 8, 200, 300] {
                let args = [Val::i64(n), Val::i8(sel)];
                let before = run_outcome(original, k, &args, 100_000);
                let after = run_outcome(optimized, k, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} sel={sel}: {e}"));
            }
        }
    }

    /// Two switches of the loop share one table with an edge to the exit,
    /// which uses the induction. Each switch passes the exported value to the
    /// exit once, rather than the shared table gaining it twice.
    #[test]
    fn two_loop_switches_sharing_a_table_pass_the_exported_value_once() {
        let source = r#"
func @kernel(i64, i8) -> i64 export {
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  brif sel, block3, block4
block3:
  switch i, block5 [3: block6]
block4:
  one4 = iconst.i64 1
  j = iadd i, one4
  switch j, block5 [3: block6]
block5:
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block6:
  return i
}
"#;
        let (original, optimized) = unswitch_with_shared_table(source);
        check_kernel_over_grid(&original, &optimized);
    }

    /// The entry switch shares its table with the latch of the loop. Moving
    /// the entry edge to the new preheader leaves the latch jumping to the
    /// header, so the preheader stays outside both loops.
    #[test]
    fn a_latch_sharing_the_entry_switch_table_keeps_its_targets() {
        let source = r#"
data @mem local data align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"
func @kernel(i64, i8) -> i64 export {
block0(n: i64, sel: i8):
  p = symbol_addr @mem
  zero = iconst.i64 0
  store notrap zero, p
  eight = iconst.i64 8
  q = iadd p, eight
  store notrap zero, q
  limit = iconst.i64 100
  big = icmp ugt n, limit
  switch big, block5 [0: block1]
block1:
  i = load.i64 notrap p
  go = icmp ult i, n
  brif go, block2, block5
block2:
  brif sel, block3, block4
block3:
  a = load.i64 notrap q
  three = iconst.i64 3
  b = iadd a, three
  store notrap b, q
  jump block4
block4:
  one = iconst.i64 1
  next = iadd i, one
  store notrap next, p
  c = load.i64 notrap q
  d = iadd c, one
  store notrap d, q
  done = icmp uge next, n
  switch done, block5 [0: block1]
block5:
  r = load.i64 notrap q
  return r
}
"#;
        let (original, optimized) = unswitch_with_shared_table(source);
        check_kernel_over_grid(&original, &optimized);
        let f = kernel(&optimized);
        let sel = f.block_params(f.entry_block().unwrap())[1];
        let tests_sel = |b: Block| {
            f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel))
        };
        let preheaders: Vec<Block> = f.layout.iter().copied().filter(|&b| tests_sel(b)).collect();
        assert_eq!(preheaders.len(), 1, "{f}");
        let into_preheader = f
            .layout
            .iter()
            .filter_map(|&b| f.terminator(b))
            .filter(|&t| (0..num_edges(f, t)).any(|e| edge(f, t, e).block == preheaders[0]))
            .count();
        assert_eq!(into_preheader, 1, "only the entry switch jumps to the preheader\n{f}");
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let dt = forge_ir::analysis::DomTree::compute(f, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        assert_eq!(li.loops.len(), 2, "{f}");
        assert!(li.loops.iter().all(|l| !l.blocks.contains(&preheaders[0])), "{f}");
    }

    /// A loop that tests the invariant `sel`, then switches with `cases` on
    /// `s`, defined by `select`, in its first two iterations and on `n` in
    /// the others. It returns the sum of what the destinations add, so its
    /// `acc` is used after it.
    fn early_and_late_switches(select: &str, cases: &str) -> String {
        format!(
            r#"
func @kernel(i64, i8) -> i64 export {{
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block11
block2:
  brif sel, block3, block4
block3:
  jump block4
block4:
  two = iconst.i64 2
  early = icmp ult i, two
  brif early, block5, block6
block5:
{select}
  switch s, block9 [{cases}]
block6:
  switch n, block9 [{cases}]
block7:
  k7 = iconst.i64 1
  jump block10(k7)
block8:
  k8 = iconst.i64 10
  jump block10(k8)
block9:
  k9 = iconst.i64 100
  jump block10(k9)
block10(add: i64):
  acc2 = iadd acc, add
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, acc2)
block11:
  return acc
}}
"#
        )
    }

    /// The early switch is on `i & 1`, which its cases cover, so the cleanup
    /// after unswitching makes one of them its default. The late switch on
    /// `n`, sharing its table, still takes the old default for `n >= 2`.
    /// Also when `sel` picks the switch instead, so that unswitching leaves
    /// the early switch unreachable in the copy that keeps the late one.
    #[test]
    fn a_covered_default_leaves_the_switch_sharing_its_table_alone() {
        let source = early_and_late_switches("  mask = iconst.i64 1\n  s = band i, mask", "0: block7, 1: block8");
        let by_sel = source.replace("  brif sel, block3, block4\n", "  brif sel, block6, block5\n");
        for source in [source, by_sel] {
            let (original, optimized) = unswitch_with_shared_table(&source);
            check_kernel_over_grid(&original, &optimized);
        }
    }

    /// The early switch is on a zero-extended `i8`, so the cleanup after
    /// unswitching drops its cases above 255. The late switch on `n`, sharing
    /// its table, still takes case 300.
    #[test]
    fn a_narrowed_switch_leaves_the_switch_sharing_its_table_alone() {
        let source = early_and_late_switches("  s = uext.i64 sel", "0: block7, 300: block8");
        let (original, optimized) = unswitch_with_shared_table(&source);
        check_kernel_over_grid(&original, &optimized);
    }

    /// Issue #191 `LerpSampler::sample_lerp` (`f32` `iter_mut().enumerate()`,
    /// two `Values::{Constant,Buffer}::get` selectors, bounds checks, and the
    /// 3-way `interpolate(a, x, y)` float diamond): all 4 families vectorize
    /// under O2 and O3, and MedicV2's `catch_unwind` partial-write case
    /// (`buffer=[0.0, 0.5, 1.0]`, `first=[2.0, 2.0, 2.0]`, `second=[4.0, 4.0]`)
    /// preserves the exact writes before panicking at index 2.
    #[test]
    fn sample_lerp_f32_vectorizes_all_four_families_and_preserves_partial_writes() {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x: f32 = match j / 32 {
                0 => match j % 4 {
                    0 => 0.0,
                    1 => 0.5,
                    2 => 1.0,
                    _ => 0.25,
                },
                1 => 2.0,
                _ => 4.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
decl @panic_bounds(i64, i64) import cold noreturn
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64, sel_first: i8, sel_second: i8):
  sh = iconst.i64 2
  bytes = ishl n, sh
  end = iadd buf, bytes
  zero = iconst.i64 0
  jump block1(buf, zero)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block20, block2
block2:
  four = iconst.i64 4
  pnext = iadd pnn, four
  one = iconst.i64 1
  inext = iadd i, one
  al = load.f32 notrap p
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  oka = icmp ult i, na
  brif oka, block5, block6
block5:
  pa = iadd a, off
  xa = load.f32 notrap pa
  jump block7(xa)
block4:
  ka = fconst.f32 0x40000000
  jump block7(ka)
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7(x: f32):
  brif sel_second, block8, block9
block8:
  okb = icmp ult i, nb
  brif okb, block10, block11
block10:
  pb = iadd b, off
  yb = load.f32 notrap pb
  jump block12(yb)
block9:
  kb = fconst.f32 0x40800000
  jump block12(kb)
block11: cold
  call @panic_bounds(i, nb)
  trap 1
block12(y: f32):
  z = fconst.f32 0x0
  a0 = fcmp eq al, z
  brif a0, block17(x), block14
block14:
  f1 = fconst.f32 0x3f800000
  a1 = fcmp eq al, f1
  brif a1, block17(y), block16
block16:
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  jump block17(r)
block17(v: f32):
  store notrap v, p
  jump block1(pnext, inext)
block20:
  return
}}
func @drive(i64, i64, i64, i8, i8) export {{
block0(n: i64, na: i64, nb: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c128 = iconst.i64 128
  a = iadd buf, c128
  c256 = iconst.i64 256
  b = iadd buf, c256
  call @kernel(buf, n, a, na, b, nb, sel_first, sel_second)
  return
}}
"#
        );
        for level in [OptLevel::O2, OptLevel::O3] {
            let original = parse_module(&src).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            let cx = PassCtx { decls: &optimized.decls, level, attrs: None };
            let kid = optimized.decls.func_by_name("kernel").unwrap();
            run_passes(crate::pipeline_late(level), optimized.bodies[kid.index()].as_mut().unwrap(), &cx);
            verify_module(&optimized).unwrap();
            let f = kernel(&optimized);
            let vec_loops = f
                .layout
                .iter()
                .filter(|&&b| {
                    f.successors(b).contains(&b)
                        && f.block_insts(b).iter().any(|&i| {
                            matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                        })
                })
                .count();
            assert_eq!(vec_loops, 4, "{level:?}: all 4 selector families must vectorize:\n{f}");

            let driver = original.decls.func_by_name("drive").unwrap();
            for sel_first in [0i8, 1] {
                for sel_second in [0i8, 1] {
                    // Includes MedicV2's exact case: (n=3, na=3, nb=2) and larger panic boundaries.
                    for (n, na, nb) in [(0, 0, 0), (3, 3, 2), (3, 2, 3), (8, 8, 8), (11, 11, 9), (16, 16, 16)] {
                        let args = [Val::i64(n), Val::i64(na), Val::i64(nb), Val::i8(sel_first), Val::i8(sel_second)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        let after = run_outcome(&optimized, driver, &args, 100_000);
                        check_refines(&before, &after)
                            .unwrap_or_else(|e| panic!("{level:?} n={n} na={na} nb={nb} sf={sel_first} ss={sel_second}: {e}"));
                    }
                }
            }
        }
    }

    /// Three independent invariant selectors in a small loop unswitch into 8
    /// clean loop families and vectorize.
    #[test]
    fn three_independent_selectors_unswitch_and_vectorize() {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x: f32 = (j % 11) as f32 * 0.25 - 1.0;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i8, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, s1: i8, s2: i8, s3: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block12
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  brif s1, block3, block4
block3:
  pa = iadd a, off
  va = load.f32 notrap pa
  jump block5(va)
block4:
  ka = fconst.f32 0x3f800000
  jump block5(ka)
block5(x: f32):
  brif s2, block6, block7
block6:
  pb = iadd b, off
  vb = load.f32 notrap pb
  jump block8(vb)
block7:
  kb = fconst.f32 0x40000000
  jump block8(kb)
block8(y: f32):
  brif s3, block9, block10
block9:
  pc = iadd c, off
  vc = load.f32 notrap pc
  jump block11(vc)
block10:
  kc = fconst.f32 0x40400000
  jump block11(kc)
block11(z: f32):
  m = fmul x, y
  r = fadd m, z
  pd = iadd buf, off
  store notrap r, pd
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block12:
  return
}}
func @drive(i64, i8, i8, i8) export {{
block0(n: i64, s1: i8, s2: i8, s3: i8):
  buf = symbol_addr @mem
  c128 = iconst.i64 128
  a = iadd buf, c128
  c256 = iconst.i64 256
  b = iadd buf, c256
  c384 = iconst.i64 384
  c = iadd buf, c384
  call @kernel(buf, n, a, b, c, s1, s2, s3)
  return
}}
"#
        );
        let (original, optimized) = optimize(&src, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vec_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b).iter().any(|&i| {
                        matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                    })
            })
            .count();
        assert_eq!(vec_loops, 8, "all 8 unswitched selector families must vectorize, got {vec_loops}:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for s1 in [0i8, 1] {
            for s2 in [0i8, 1] {
                for s3 in [0i8, 1] {
                    for n in [0i64, 1, 4, 7, 16] {
                        let args = [Val::i64(n), Val::i8(s1), Val::i8(s2), Val::i8(s3)];
                        check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                            .unwrap_or_else(|e| panic!("n={n} s=({s1},{s2},{s3}): {e}"));
                    }
                }
            }
        }
    }

    /// An outer loop whose only invariant branch guards an inner loop (such as
    /// a nested slice iterator checking `v.is_empty()`, as in `spectral_norm`)
    /// must not be unswitched: cloning the outer loop leaves the inner loop
    /// unchanged while adding a dead outer copy and inflating register pressure.
    #[test]
    fn outer_loop_guarding_inner_loop_is_not_unswitched() {
        let mut bytes = Vec::new();
        for j in 0..64 {
            let x: f64 = (j + 1) as f64 * 0.25;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64) -> i64 local {{
block0(out: i64, n: i64, v: i64, m: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 3
  empty = icmp eq m, zero
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  z = fconst.f64 0x0000000000000000
  brif empty, block5(z), block3
block3:
  jump block4(zero, z)
block4(j: i64, acc: f64):
  off = ishl j, sh
  pv = iadd v, off
  x = load.f64 notrap pv
  s = fadd acc, x
  nj = iadd j, one
  done = icmp eq nj, m
  brif done, block5(s), block4(nj, s)
block5(sum: f64):
  ooff = ishl i, sh
  po = iadd out, ooff
  store notrap sum, po
  ni = iadd i, one
  jump block1(ni)
block6:
  return i
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, m: i64):
  out = symbol_addr @mem
  c256 = iconst.i64 256
  v = iadd out, c256
  r = call @kernel(out, n, v, m)
  return r
}}
"#
        );
        let original = parse_module(&src).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
        let kid = optimized.decls.func_by_name("kernel").unwrap();
        let changed = run_pass("loop_unswitch", optimized.bodies[kid.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "outer loop containing an inner loop must not be unswitched:\n{}", kernel(&optimized));
        verify_module(&optimized).unwrap();
        let f = kernel(&optimized);
        let ana = analyses_loops(f);
        assert_eq!(ana.li().loops.len(), 2, "expected 1 outer and 1 inner loop:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 4] {
            for m in [0i64, 1, 4] {
                let args = [Val::i64(n), Val::i64(m)];
                check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                    .unwrap_or_else(|e| panic!("n={n} m={m}: {e}"));
            }
        }
    }

    /// An innermost loop nested inside an outer loop still unswitches on an
    /// invariant selector and vectorizes without cloning the outer loop.
    #[test]
    fn inner_loop_inside_outer_loop_still_unswitches_and_vectorizes() {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x: f32 = (j % 7) as f32 * 0.5 + 0.25;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i8) local {{
block0(buf: i64, rows: i64, cols: i64, a: i64, sel: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 2
  jump block1(zero)
block1(r: i64):
  rgo = icmp ult r, rows
  brif rgo, block2, block8
block2:
  row_elems = imul r, cols
  row_bytes = ishl row_elems, sh
  row_ptr = iadd buf, row_bytes
  jump block3(zero)
block3(c: i64):
  cgo = icmp ult c, cols
  brif cgo, block4, block7
block4:
  off = ishl c, sh
  brif sel, block5, block6
block5:
  pa = iadd a, off
  va = load.f32 notrap pa
  jump block9(va)
block6:
  ka = fconst.f32 0x3f800000
  jump block9(ka)
block9(x: f32):
  pd = iadd row_ptr, off
  prev = load.f32 notrap pd
  sum = fadd prev, x
  store notrap sum, pd
  nc = iadd c, one
  jump block3(nc)
block7:
  nr = iadd r, one
  jump block1(nr)
block8:
  return
}}
func @drive(i64, i64, i8) export {{
block0(rows: i64, cols: i64, sel: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  call @kernel(buf, rows, cols, a, sel)
  return
}}
"#
        );
        // After loop_unswitch alone: 1 outer loop + 2 unswitched inner copies.
        let (_, unswitched) = optimize(&src, &["loop_unswitch"]);
        let uf = kernel(&unswitched);
        let ana = analyses_loops(uf);
        assert_eq!(ana.li().loops.len(), 3, "expected 1 outer and 2 inner loops:\n{uf}");

        // Full O2 late pipeline vectorizes both inner families.
        let (original, optimized) = optimize(&src, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vec_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b).iter().any(|&i| {
                        matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                    })
            })
            .count();
        assert_eq!(vec_loops, 2, "both inner selector families must vectorize, got {vec_loops}:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for sel in [0i8, 1] {
            for rows in [0i64, 1, 3] {
                for cols in [0i64, 1, 4, 8] {
                    let args = [Val::i64(rows), Val::i64(cols), Val::i8(sel)];
                    check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                        .unwrap_or_else(|e| panic!("rows={rows} cols={cols} sel={sel}: {e}"));
                }
            }
        }
    }
}
