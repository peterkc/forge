//! Loop idioms (`loop_idiom`): a loop that fills memory with one byte
//! becomes a `memset`. The byte can be a runtime value defined outside the loop.
//!
//! ```text
//! H(p):  c = icmp ult p, n ; brif c, B, E(..)        G(p0): c = icmp ult p0, n ; brif c, M, E(..)
//! B:     store.i8 k, base + p                   =>   M:     memset base + p0, k, n - p0 ; jump E(..)
//!        jump H(p + 1)
//! ```
//! (`vec![true; n]`'s fill loop.) Wider stores of a constant whose bytes are
//! all equal count too (`base + (p << s)` with a `1 << s`-byte store, any
//! store offset: `resize(n, 0)` and `repeat(0).take(n)` over `u32`/`u64`);
//! the `memset` then covers `(n - p0) << s` bytes. `p` must be the only header param and
//! unused outside the loop, `n` and `base` loop-invariant, the exit edge's
//! arguments independent of the loop. A large fill runs at `memset` speed
//! (LLVM recognizes the same idiom); `ne` exit tests are accepted too.
//!
//! The bottom-tested fill that counts down (`Vec::extend(repeat(k).take(n))`
//! and `resize` after inlining) is the same idiom:
//!
//! ```text
//! H(c, i): store k, base + (i << s)            G(c0, i0): t = c0 + 1
//!          i' = i + 1                      =>             memset base + (i0 << s), k, t << s
//!          brif c, B, E(.. i' ..)                         jump E(.. i0 + t ..)
//! B:       jump H(c - 1, i')
//! ```
//! It runs `c0 + 1` times; `i'` may be used after the loop (the new length).
//!
//! A loop that copies adjacent elements forward becomes a `memcpy`
//! ([`try_copy`]):
//!
//! ```text
//! H(i, d, s): c = icmp ult i, n ; brif c, B, E(..)      G(i0, d0, s0): t = umax(n, i0) - i0
//! B:          x = load.i32 s                         =>                memcpy d0, s0, t << 2
//!             store x, d                                               jump E(..)
//!             jump H(i + 1, d + 4, s + 4)
//! ```
//! (`chunks_exact_mut(4).zip(words)` copying words out as bytes: the
//! `fill_bytes` of a block RNG.) Every header param steps by a constant, the
//! tested one by 1; both addresses advance by the element size, from a
//! pointer param or `base + (i << s)`. Blocks between `H` and the latch may
//! branch to a `trap 1` that is never reached. A param used after the loop
//! gets its final value, `p0 + step * t`.
//!
//! The source and the destination must be apart (`noalias` params, the alias
//! analysis). When the destination instead starts a constant distance below
//! the source (`a[i] = a[i + 1]`), every element is read before a store
//! reaches it: a `memmove`. Above the source the loop repeats what it wrote,
//! and stays a loop.

use forge_ir::analysis::Cfg;
use forge_ir::*;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, loc};
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let x86_64 = cx.decls.x86_64;
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        changed |= try_memset(f, h, b, x86_64) || try_memset_countdown(f, h, b, x86_64);
    }
    if changed {
        remove_unreachable_blocks(f);
        // `try_memset_countdown` aliases the value used after the loop.
        resolve_aliases(f);
    }
    changed | copy_loops(f, cx)
}

/// Most instructions in the body of a copy loop.
const MAX_COPY_BODY: usize = 48;

fn copy_loops(f: &mut Function, cx: &PassCtx) -> bool {
    // A copy stores what it loaded.
    let copies = |f: &Function| {
        f.layout_insts().any(|(_, i)| {
            matches!(*f.inst(i), InstData::Store { value, .. } if matches!(f.value_inst_data(f.resolve(value)), Some(InstData::Load { .. })))
        })
    };
    if !copies(f) {
        return false;
    }
    let mut cfg = Cfg::compute(f);
    let mut changed = false;
    for chain in crate::vectorize::chain_loops(f, &cfg) {
        if try_copy(f, cx, &cfg, &chain) {
            changed = true;
            remove_unreachable_blocks(f);
            cfg = Cfg::compute(f);
        }
    }
    changed
}

/// `c` if `v` is `p + c`, through `nonnull` and constant offsets.
pub(crate) fn step_from(f: &Function, mut v: Value, p: Value) -> Option<i64> {
    let mut c = 0i64;
    for _ in 0..8 {
        v = f.resolve(v);
        if v == p {
            return Some(c);
        }
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                let (a, b) = (f.resolve(a), f.resolve(b));
                if let Some(k) = iconst_sext(f, b) {
                    c = c.wrapping_add(k);
                    v = a;
                } else {
                    c = c.wrapping_add(iconst_sext(f, a)?);
                    v = b;
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                c = c.wrapping_sub(iconst_sext(f, f.resolve(b))?);
                v = a;
            }
            _ => return None,
        }
    }
    None
}

/// The loop `[H, B1, .., Bk]` of [`try_copy`]: the header params and what
/// each gains per iteration.
struct CopyLoop<'a> {
    chain: &'a [Block],
    body: Vec<Inst>,
    params: Vec<Value>,
    steps: Vec<i64>,
}

impl CopyLoop<'_> {
    fn defines(&self, f: &Function, v: Value) -> bool {
        match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => self.chain.contains(&b),
            ValueDef::Result(i, _) => self.body.contains(&i) || f.block_insts(self.chain[0]).contains(&i),
            ValueDef::Alias(_) => true,
        }
    }

    fn param(&self, f: &Function, v: Value) -> Option<usize> {
        let v = f.resolve(v);
        self.params.iter().position(|&p| p == v)
    }

    /// What `v` gains per iteration, modulo the pointer width, if it is
    /// linear in the header params: `v` is then its value in the first
    /// iteration plus that much per iteration.
    fn delta(&self, f: &Function, v: Value, fuel: &mut u32) -> Option<i64> {
        *fuel = fuel.checked_sub(1)?;
        if let Some(k) = self.param(f, v) {
            return Some(self.steps[k]);
        }
        if !self.defines(f, v) {
            return Some(0);
        }
        match *f.value_inst_data(f.resolve(v))? {
            InstData::Iconst { .. } => Some(0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.delta(f, arg, fuel),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => Some(self.delta(f, x, fuel)?.wrapping_add(self.delta(f, y, fuel)?)),
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => Some(self.delta(f, x, fuel)?.wrapping_sub(self.delta(f, y, fuel)?)),
            InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } => {
                let c = iconst_of(f, f.resolve(c))?.1;
                (c < u128::from(f.ptr_ty().bits())).then_some(())?;
                Some(self.delta(f, x, fuel)?.wrapping_shl(c as u32))
            }
            _ => None,
        }
    }

    /// The value of `v` (linear, see [`Self::delta`]) in the first
    /// iteration, computed in `out` from the entry values `entry` of the
    /// header params.
    fn at_entry(&self, f: &mut Function, v: Value, entry: &[Value], out: &mut Vec<Inst>) -> Value {
        let v = f.resolve(v);
        if let Some(k) = self.param(f, v) {
            return entry[k];
        }
        if !self.defines(f, v) {
            return v;
        }
        let ty = f.value_type(v);
        let data = match *f.value_inst_data(v).unwrap() {
            InstData::Unary { op, ty, arg } => InstData::Unary { op, ty, arg: self.at_entry(f, arg, entry, out) },
            InstData::Binary { op, args: [x, y] } => {
                let x = self.at_entry(f, x, entry, out);
                InstData::Binary { op, args: [x, self.at_entry(f, y, entry, out)] }
            }
            constant => constant,
        };
        let (i, r) = make1(f, data, ty);
        out.push(i);
        r
    }
}

/// The accesses at `a` and `b`, whatever their extents, are in different
/// objects.
fn apart(f: &Function, cfg: &Cfg, a: &Loc, b: &Loc) -> bool {
    let (Base::Val(x), Base::Val(y)) = (a.base, b.base) else { return false };
    // `AliasInfo` may keep the root of the first source of a loop param.
    crate::vectorize::noalias_roots(f, cfg).is_some_and(|roots| roots[x.index()].proven() && roots[y.index()].proven())
        && !AliasInfo::compute(f).may_alias(a, b)
}

/// The copy loop of the module docs, over the blocks `chain` (the header
/// first, the latch last).
fn try_copy(f: &mut Function, cx: &PassCtx, cfg: &Cfg, chain: &[Block]) -> bool {
    let (h, latch) = (chain[0], chain[chain.len() - 1]);
    let pty = f.ptr_ty();
    let params = f.block_params(h).to_vec();
    if params.iter().any(|&p| f.value_type(p) != pty)
        || chain.iter().any(|&b| f.entry_block() == Some(b))
        || chain[1..].iter().any(|&b| !f.block_params(b).is_empty())
        // The call would be the function itself.
        || matches!(f.name.as_str(), "memcpy" | "memmove")
    {
        return false;
    }
    let body: Vec<Inst> = chain[1..].iter().flat_map(|&b| f.block_insts(b).iter().copied()).collect();
    if body.len() > MAX_COPY_BODY {
        return false;
    }
    let norm = |x: i64| if f.ptr_32 { i64::from(x as i32) } else { x };
    // Latch: jump H(p + step, ..).
    let Some(InstData::Jump { dest }) = f.terminator(latch).map(|t| *f.inst(t)) else { return false };
    if dest.block != h || f.list(dest.args).len() != params.len() {
        return false;
    }
    let Some(steps) = params.iter().zip(f.list(dest.args)).map(|(&p, &next)| step_from(f, next, p).map(norm)).collect::<Option<Vec<i64>>>() else {
        return false;
    };
    let lp = CopyLoop { chain, body, params, steps };
    // Header: [consts] icmp; brif. Stay while i < n, or while i != n.
    let (&ht, hbody) = f.block_insts(h).split_last().unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let (stay_true, exit) = match (then_dest.block == chain[1], else_dest.block == chain[1]) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    if !hbody.iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. } | InstData::Iconst { .. })) {
        return false;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else { return false };
    let (iv, n) = match (cc, stay_true) {
        (IntCC::Ult, true) | (IntCC::Uge, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if lp.param(f, x).is_some() => (x, y),
        (IntCC::Ugt, true) | (IntCC::Ule, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if lp.param(f, y).is_some() => (y, x),
        _ => return false,
    };
    let (iv, n) = (lp.param(f, iv).unwrap(), f.resolve(n));
    let ne_form = matches!(cc, IntCC::Ne | IntCC::Eq);
    if lp.steps[iv] != 1 || lp.defines(f, n) {
        return false;
    }
    // The header test is the only way out: the other blocks go on, but for
    // traps that are never reached.
    for (k, &b) in chain.iter().enumerate().skip(1).take(chain.len() - 2) {
        match f.terminator(b).map(|t| *f.inst(t)) {
            Some(InstData::Jump { .. }) => {}
            Some(InstData::Brif { then_dest, else_dest, .. }) => {
                let side = if then_dest.block == chain[k + 1] { else_dest } else { then_dest };
                if !cx.decls.unreachable_traps || !never_reached(f, &side) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    // Body: one load, one store of it, and the arithmetic of the addresses,
    // the steps and the tests.
    let (mut load, mut store) = (None, None);
    for &i in &lp.body {
        match *f.inst(i) {
            InstData::Iconst { .. }
            | InstData::Icmp { .. }
            | InstData::Unary { op: UnaryOp::NonNull, .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Ishl, .. }
            | InstData::Jump { .. }
            | InstData::Brif { .. } => {}
            InstData::Load { .. } if load.is_none() => load = Some(i),
            InstData::Store { .. } if store.is_none() => store = Some(i),
            _ => return false,
        }
    }
    let (Some(load), Some(store)) = (load, store) else { return false };
    let InstData::Load { ty, flags: lf, addr: la, offset: lo } = *f.inst(load) else { return false };
    let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(store) else { return false };
    // As for a fill: with 32-bit addresses the accesses must not trap, or
    // the byte count could be the one that wraps around.
    if f.resolve(value) != f.first_result(load)
        || !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || [lf, sf].iter().any(|fl| fl.contains(MemFlags::VOLATILE) || (f.ptr_32 && !fl.contains(MemFlags::NOTRAP)))
    {
        return false;
    }
    // Both addresses move up by one element per iteration.
    let size = ty.bytes();
    let mut fuel = 64;
    for addr in [la, sa] {
        if lp.delta(f, addr, &mut fuel).map(norm) != Some(i64::from(size)) {
            return false;
        }
    }
    // Only header params are used after the loop.
    let exit_args: Vec<Value> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
    let mut live = vec![false; lp.params.len()];
    for &a in &exit_args {
        match lp.param(f, a) {
            Some(k) => live[k] = true,
            None if lp.defines(f, a) => return false,
            None => {}
        }
    }
    for &blk in &f.layout {
        if chain.contains(&blk) {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| match lp.param(f, v) {
                Some(k) => live[k] = true,
                None => bad |= lp.defines(f, v),
            });
            if bad {
                return false;
            }
        }
    }
    let mut entries: Vec<(Inst, usize)> = Vec::new();
    for &blk in &f.layout {
        if blk == latch {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        entries.extend((0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == h).map(|e| (t, e)));
    }
    if entries.is_empty() {
        return false;
    }
    let entry_args: Option<Vec<Value>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    let kind = if apart(f, cfg, &loc(f, la, i64::from(lo), u64::MAX), &loc(f, sa, i64::from(so), u64::MAX)) {
        MemOpKind::Copy
    } else {
        // The distance in the first iteration is the one in all of them.
        match crate::vectorize::const_addr_diff(f, la, lo, sa, so, entry_args.as_deref().map(|a| (h, a))) {
            Some(d) if d < 0 => MemOpKind::Move,
            _ => return false,
        }
    };
    // G, taking the entry edges: its params are the entry values, unless
    // the only edge gives them.
    let g = f.create_block();
    let merged = entry_args.is_none();
    let entry: Vec<Value> = entry_args.unwrap_or_else(|| lp.params.iter().map(|_| f.append_block_param(g, pty)).collect());
    let mut gi: Vec<Inst> = Vec::new();
    let ins = |f: &mut Function, gi: &mut Vec<Inst>, d: InstData| {
        let (i, v) = make1(f, d, pty);
        gi.push(i);
        v
    };
    let binary = |op, x, y| InstData::Binary { op, args: [x, y] };
    let trips = if iconst_of(f, entry[iv]).is_some_and(|(_, k)| k == 0) {
        n
    } else {
        let top = if ne_form { n } else { ins(f, &mut gi, binary(BinaryOp::Umax, n, entry[iv])) };
        ins(f, &mut gi, binary(BinaryOp::Isub, top, entry[iv]))
    };
    let addr = |f: &mut Function, gi: &mut Vec<Inst>, a: Value, offset: i32| {
        let a = lp.at_entry(f, a, &entry, gi);
        if offset == 0 {
            return a;
        }
        let oc = ins(f, gi, const_data(pty, offset as i64 as u64 as u128).unwrap());
        ins(f, gi, binary(BinaryOp::Iadd, a, oc))
    };
    let src = addr(f, &mut gi, la, lo);
    let dst = addr(f, &mut gi, sa, so);
    let len = if size == 1 {
        trips
    } else {
        let sc = ins(f, &mut gi, const_data(pty, u128::from(size.trailing_zeros())).unwrap());
        ins(f, &mut gi, binary(BinaryOp::Ishl, trips, sc))
    };
    gi.push(f.make_inst(InstData::MemOp { kind, args: [dst, src, len] }, &[]));
    // What a param is after the loop: p0 + step * trips.
    let finals: Vec<Value> = (0..entry.len())
        .map(|k| match lp.steps[k] {
            _ if !live[k] => entry[k],
            0 => entry[k],
            1 => ins(f, &mut gi, binary(BinaryOp::Iadd, entry[k], trips)),
            step => {
                let sc = ins(f, &mut gi, const_data(pty, step as u64 as u128).unwrap());
                let total = ins(f, &mut gi, binary(BinaryOp::Imul, trips, sc));
                ins(f, &mut gi, binary(BinaryOp::Iadd, entry[k], total))
            }
        })
        .collect();
    let out: Vec<Value> = exit_args.iter().map(|&a| lp.param(f, a).map_or(a, |k| finals[k])).collect();
    let ec = f.block_call(exit.block, &out);
    gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
    for i in gi {
        f.append_inst(g, i);
    }
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at, g);
    for (t, e) in entries {
        if merged {
            edge_mut(f, t, e).block = g;
        } else {
            let bc = f.block_call(g, &[]);
            *edge_mut(f, t, e) = bc;
        }
    }
    // The loop is unreachable now; what follows it reads the final values.
    let subst: Vec<(Value, Value)> = lp.params.iter().copied().zip(finals.iter().copied()).collect();
    for blk in f.layout.clone() {
        if chain.contains(&blk) || blk == g {
            continue;
        }
        for i in f.block_insts(blk).to_vec() {
            let mut reads = false;
            f.for_each_arg(i, |v| reads |= lp.param(f, v).is_some());
            if reads {
                resolve_args(f, i);
                f.map_args(i, |v| subst.iter().find(|s| s.0 == v).map_or(v, |s| s.1));
            }
        }
    }
    true
}

/// The byte a store fills with: one value for every turn of a loop.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum FillByte {
    Invariant(Value),
    Constant(u8),
}

impl FillByte {
    pub(crate) fn from_store(f: &Function, value: Value, invariant: bool) -> Option<Self> {
        let value = f.resolve(value);
        let ty = f.value_type(value);
        if ty == Type::I8 && invariant {
            return Some(Self::Invariant(value));
        }
        let (_, bits) = const_of(f, value)?;
        let byte = bits as u8;
        (1..ty.bytes()).all(|i| (bits >> (8 * i)) as u8 == byte).then_some(Self::Constant(byte))
    }

    pub(crate) fn materialize(self, f: &mut Function, insts: &mut Vec<Inst>) -> Value {
        match self {
            Self::Invariant(v) => v,
            Self::Constant(byte) => {
                let (i, v) = make_const(f, Type::I8, u128::from(byte)).unwrap();
                insts.push(i);
                v
            }
        }
    }
}

/// The pointer form of [`try_memset`] (`for x in s.iter_mut() { *x = k }`).
///
/// Requires `MemFlags::NOTRAP` so that whenever `p != end` on entry, the loop
/// stays within a single valid object (implying `p < end` and
/// `(end - p) % sizeof(T) == 0`, with no address-space wraparound).
#[allow(clippy::too_many_arguments)]
fn memset_pointer_walk(f: &mut Function, h: Block, b: Block, p: Value, end: Value, store: Inst, exit: Block, exit_args: &[Value]) -> bool {
    if exit == h || exit == b {
        return false;
    }
    let InstData::Store { flags, value, offset, .. } = *f.inst(store) else { return false };
    let vty = f.value_type(value);
    if flags.contains(MemFlags::VOLATILE)
        || !flags.contains(MemFlags::NOTRAP)
        || !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64)
    {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    if in_loop(f, end) || exit_args.iter().any(|&a| in_loop(f, a)) {
        return false;
    }
    let invariant = !in_loop(f, value);
    let Some(byte) = FillByte::from_store(f, value, invariant) else { return false };
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= in_loop(f, f.resolve(v)));
            if bad {
                return false;
            }
        }
    }
    let pty = f.ptr_ty();
    f.blocks[h.index()].insts.clear();
    let m = f.create_block();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [p, end] }, Type::I8);
    f.append_inst(h, ci);
    let mc = f.block_call(m, &[]);
    let ec = f.block_call(exit, exit_args);
    let br = f.make_inst(InstData::Brif { cond: cv, then_dest: mc, else_dest: ec }, &[]);
    f.append_inst(h, br);
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at + 1, m);
    let mut mi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut mi);
    let (li, len) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [end, p] }, pty);
    mi.push(li);
    let mut dst = p;
    if offset != 0 {
        let (oi, oc) = make1(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [p, oc] }, pty);
        mi.extend([oi, ai]);
        dst = av;
    }
    mi.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [dst, k, len] }, &[]));
    let ec2 = f.block_call(exit, exit_args);
    mi.push(f.make_inst(InstData::Jump { dest: ec2 }, &[]));
    for i in mi {
        f.append_inst(m, i);
    }
    true
}

fn try_memset(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if f.name == "memset" {
        return false;
    }
    let hp = f.block_params(h);
    if hp.len() != 1 || f.entry_block() == Some(b) {
        return false;
    }
    let p = hp[0];
    let pty = f.ptr_ty();
    if f.value_type(p) != pty {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    // Header: [consts] icmp; brif.
    let hi = f.block_insts(h);
    let (&ht, hbody) = hi.split_last().unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    if !hbody.iter().all(|&i| {
        matches!(f.inst(i), InstData::Icmp { .. } | InstData::Iconst { .. })
            || (x86_64 && matches!(f.inst(i), InstData::Fconst { .. }))
    }) {
        return false;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else { return false };
    let (x, y) = (f.resolve(x), f.resolve(y));
    // Stay while p < n.
    let n = match (cc, stay_true) {
        (IntCC::Ult, true) | (IntCC::Uge, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if x == p => y,
        (IntCC::Ugt, true) | (IntCC::Ule, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if y == p => x,
        _ => return false,
    };
    let ne_form = matches!(cc, IntCC::Ne | IntCC::Eq);
    if in_loop(f, n) || f.list(exit.args).iter().any(|&a| in_loop(f, a)) {
        return false;
    }
    // Body (constants aside, in any order): [idx = p << s;] addr = base + (p | idx);
    // store k, addr + off; p' = p + 1; jump H(p').
    let bi: Vec<Inst> = f
        .block_insts(b)
        .iter()
        .copied()
        .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. }) && !(x86_64 && matches!(f.inst(i), InstData::Fconst { .. })))
        .collect();
    let Some((&bt, brest)) = bi.split_last() else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    if dest.block != h || f.list(dest.args).len() != 1 {
        return false;
    }
    let next = f.resolve(f.list(dest.args)[0]);
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in brest {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    // p' = p + 1.
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    // A slice iterator walks a pointer: store k at p + off, step p by the
    // store size, until p == end. The bytes are end - p0 from p0 + off.
    // Gated to x86-64: on AArch64 inline NEON vector fills outperform memset calls.
    let vsize = u128::from(f.value_type(value).bytes());
    if x86_64 && addr == p && ne_form && defs.len() == 1 && iconst_of(f, one).map(|x| x.1) == Some(vsize) {
        let exit_args: Vec<Value> = f.list(exit.args).to_vec();
        return memset_pointer_walk(f, h, b, p, n, store, exit.block, &exit_args);
    }
    if iconst_of(f, one).map(|x| x.1) != Some(1) {
        return false;
    }
    // addr = base + p or base + (p << s).
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // Every store writes the same byte, and the stores are adjacent. With
    // 32-bit addresses they must not trap either: `(n - p0) << s` bytes
    // (modulo 2^32) are the ones the loop writes unless it covers the whole
    // address space, address 0 included, which is in no object.
    let vty = f.value_type(value);
    let ok_ty = matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || (x86_64 && matches!(vty, Type::F32 | Type::F64));
    if flags.contains(MemFlags::VOLATILE)
        || (f.ptr_32 && !flags.contains(MemFlags::NOTRAP))
        || !ok_ty
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    // Nothing the loop defines is used outside it. Check the entry values
    // too, so a fill of 0..n can use n directly.
    let mut from_zero = f.entry_block() != Some(h);
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= in_loop(f, f.resolve(v)));
            if bad {
                return false;
            }
        }
        if from_zero && let Some(t) = f.terminator(blk) {
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    from_zero &= matches!(f.list(bc.args), &[v] if iconst_of(f, v).is_some_and(|(_, k)| k == 0));
                }
            });
        }
    }
    // Reuse the header and its initial index. The old body becomes unreachable.
    let p0 = p;
    let exit_args: Vec<Value> = f.list(exit.args).to_vec();
    f.blocks[h.index()].insts.clear();
    let m = if from_zero {
        // A zero-length memop touches no memory, even for a dangling base.
        h
    } else {
        let m = f.create_block();
        let (ci, cv) = make1(f, InstData::Icmp { cc: if ne_form { IntCC::Ne } else { IntCC::Ult }, args: [p0, n] }, Type::I8);
        f.append_inst(h, ci);
        let mc = f.block_call(m, &[]);
        let ec = f.block_call(exit.block, &exit_args);
        let br = f.make_inst(InstData::Brif { cond: cv, then_dest: mc, else_dest: ec }, &[]);
        f.append_inst(h, br);
        let at = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(at + 1, m);
        m
    };
    // M: memset base + (p0 << s) + off, byte, (n - p0) << s.
    let mut mi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut mi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make1(f, d, ty);
        mi.push(i);
        v
    };
    let mut lv = if from_zero { n } else { ins(f, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, pty) };
    let mut idx = p0;
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [lv, sc] }, pty);
        if !from_zero {
            idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
        }
    }
    let mut av = if from_zero { base } else { ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty) };
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    let ms = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]);
    let ec2 = f.block_call(exit.block, &exit_args);
    let j = f.make_inst(InstData::Jump { dest: ec2 }, &[]);
    mi.push(ms);
    mi.push(j);
    for i in mi {
        f.append_inst(m, i);
    }
    true
}

/// The countdown form (see the module docs): `H(c, i)` stores and tests
/// `c`, `B` decrements it.
fn try_memset_countdown(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if f.name == "memset" {
        return false;
    }
    let hp = f.block_params(h).to_vec();
    let pty = f.ptr_ty();
    if hp.len() != 2 || hp.iter().any(|&p| f.value_type(p) != pty) || matches!(f.entry_block(), Some(e) if e == h || e == b) {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    let no_consts = |f: &Function, blk: Block| -> Vec<Inst> {
        f.block_insts(blk)
            .iter()
            .copied()
            .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. }) && !(x86_64 && matches!(f.inst(i), InstData::Fconst { .. })))
            .collect()
    };
    // B: c' = c - 1; jump H(c', i') (either parameter order).
    let [dec, bt] = no_consts(f, b)[..] else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    let InstData::Binary { op, args: [d0, d1] } = *f.inst(dec) else { return false };
    let back: Vec<Value> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
    if dest.block != h || back.len() != 2 {
        return false;
    }
    let cn = f.first_result(dec);
    let ci = if back[0] == cn {
        0
    } else if back[1] == cn {
        1
    } else {
        return false;
    };
    let (c, p, next) = (hp[ci], hp[1 - ci], back[1 - ci]);
    let (d0, d1) = (f.resolve(d0), f.resolve(d1));
    let is_const = |f: &Function, v: Value, k: u64| iconst_of(f, v).map(|x| x.1) == Some(u128::from(k & pty.mask()));
    let steps_down = match op {
        BinaryOp::Iadd => (d0 == c && is_const(f, d1, u64::MAX)) || (d1 == c && is_const(f, d0, u64::MAX)),
        BinaryOp::Isub => d0 == c && is_const(f, d1, 1),
        _ => false,
    };
    if !steps_down {
        return false;
    }
    // H: [idx = i << s;] addr = base + (i | idx); store k, addr + off;
    // i' = i + 1; brif c, B, E (or on `c != 0`).
    let hi = no_consts(f, h);
    let Some((&ht, hbody)) = hi.split_last() else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let cond = f.resolve(cond);
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    let mut test = None;
    if cond != c {
        let Some(ti) = f.value_inst(cond) else { return false };
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(ti) else { return false };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let zero = if x == c { y } else if y == c { x } else { return false };
        if !is_const(f, zero, 0) || cc != if stay_true { IntCC::Ne } else { IntCC::Eq } {
            return false;
        }
        test = Some(ti);
    } else if !stay_true {
        return false;
    }
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in hbody {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            InstData::Icmp { .. } if Some(i) == test => {}
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    if !is_const(f, one, 1) {
        return false;
    }
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // One byte repeated, adjacent stores that cannot trap (so the count
    // `c0 + 1` does not wrap).
    let vty = f.value_type(value);
    let ok_ty = matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || (x86_64 && matches!(vty, Type::F32 | Type::F64));
    if flags.contains(MemFlags::VOLATILE)
        || !flags.contains(MemFlags::NOTRAP)
        || !ok_ty
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    // Only `i'` is used outside the loop.
    let exit_args: Vec<Value> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
    if exit_args.iter().any(|&a| a != next && in_loop(f, a)) {
        return false;
    }
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= f.resolve(v) != next && in_loop(f, v));
            if bad {
                return false;
            }
        }
    }
    // G(c0, i0), taking the entry edges.
    let g = f.create_block();
    let mut c0 = f.append_block_param(g, pty);
    let mut p0 = f.append_block_param(g, pty);
    if ci == 1 {
        std::mem::swap(&mut c0, &mut p0);
    }
    let mut gi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut gi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make1(f, d, ty);
        gi.push(i);
        v
    };
    let one = ins(f, const_data(pty, 1).unwrap(), pty);
    let trips = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [c0, one] }, pty);
    let end = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [p0, trips] }, pty);
    let (mut lv, mut idx) = (trips, p0);
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [trips, sc] }, pty);
        idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
    }
    let mut av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty);
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    gi.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]));
    let out: Vec<Value> = exit_args.iter().map(|&a| if a == next { end } else { a }).collect();
    let ec = f.block_call(exit.block, &out);
    gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
    for i in gi {
        f.append_inst(g, i);
    }
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at, g);
    for blk in f.layout.clone() {
        if blk == b || blk == g {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                edge_mut(f, t, e).block = g;
            }
        }
    }
    // H is unreachable now; what follows the loop reads `i'` from G.
    f.replace_uses(next, end);
    true
}

#[cfg(test)]
mod fill_tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    const BYTE_FILL: &str = "func @fill(ptr, i64, i64, i8) export {
block0(base: ptr, start: i64, end: i64, byte: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(start)
block1(i: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  addr = iadd base, i
  store notrap byte, addr+1
  next = iadd i, one
  jump block1(next)
block3:
  return
}";

    fn fill_pass(src: &str, expected: bool) -> Module {
        fill_pass_target(src, false, expected)
    }

    fn fill_pass_target(src: &str, x86_64: bool, expected: bool) -> Module {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.x86_64 = x86_64;
        let f = m.bodies[0].as_mut().unwrap();
        assert_eq!(run(f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None }), expected);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    #[test]
    fn invariant_byte_fills_respect_the_start_and_empty_range() {
        for (entry, from_zero) in [("jump block1(zero)", true), ("brif byte, block1(start), block1(zero)", false)] {
            let m = fill_pass(&BYTE_FILL.replace("jump block1(start)", entry), true);
            let f = m.bodies[0].as_ref().unwrap();
            let count = |op| f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count();
            assert_eq!(count("memset"), 1);
            assert_eq!(count("brif"), if from_zero { 0 } else { 2 });
            let mut vm = Interpreter::new(&m);
            vm.call("fill", &[Val::ptr(0), Val::u64(0), Val::u64(0), Val::i8(-1)]).unwrap();
            let base = vm.mem.malloc(18).unwrap();
            for (start, end, byte) in [(5, 3, 0x81), (3, 3, 0xff), (1, 17, 0xa5), (9, 13, 0)] {
                vm.mem.slice_mut(base, 18).unwrap().fill(0x55);
                vm.call("fill", &[Val::ptr(base), Val::u64(start), Val::u64(end), Val::i8(byte as i8)]).unwrap();
                let start = if from_zero || byte == 0 { 0 } else { start };
                for (i, &value) in vm.mem.slice(base, 18).unwrap().iter().enumerate() {
                    assert_eq!(value, if (start + 1..end + 1).contains(&(i as u64)) { byte } else { 0x55 });
                }
            }
        }
        fill_pass(&BYTE_FILL.replace("store notrap", "store volatile"), false);
        fill_pass(&BYTE_FILL.replace("store notrap byte", "varying = load.i8 addr\n  store notrap varying"), false);
    }

    #[test]
    fn o3_turns_an_indexed_not_equal_fill_into_a_memset() {
        let src = BYTE_FILL.replace("icmp ult i, end", "icmp ne i, end").replace("jump block1(start)", "jump block1(zero)");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let count = |op| f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count();
        assert_eq!((count("memset"), count("store"), count("brif")), (1, 0, 0), "{f}");
        let mut vm = Interpreter::new(&m);
        let base = vm.mem.malloc(40).unwrap();
        for n in [0, 1, 3, 4, 5, 31, 38] {
            vm.mem.slice_mut(base, 40).unwrap().fill(0x55);
            vm.call("fill", &[Val::ptr(base), Val::u64(0), Val::u64(n), Val::i8(-3)]).unwrap();
            for (i, &v) in vm.mem.slice(base, 40).unwrap().iter().enumerate() {
                assert_eq!(v, if (1..=n as usize).contains(&i) { 0xfd } else { 0x55 });
            }
        }
    }

    #[test]
    fn countdown_fill_uses_the_captured_byte_with_swapped_header_parameters() {
        let src = "func @fill(ptr, i64) -> i64 export {
block0(base: ptr, n: i64):
  byte = load.i8 base+1
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(i: i64, remaining: i64):
  addr = iadd base, i
  store notrap byte, addr
  next = iadd i, one
  brif remaining, block2, block3
block2:
  less = isub remaining, one
  jump block1(next, less)
block3:
  return next
}";
        let m = fill_pass(src, true);
        let mut vm = Interpreter::new(&m);
        let base = vm.mem.malloc(9).unwrap();
        vm.mem.slice_mut(base, 9).unwrap()[1] = 0x82;
        assert_eq!(vm.call("fill", &[Val::ptr(base), Val::u64(7)]).unwrap()[0].as_u64(), 8);
        assert_eq!(vm.mem.slice(base, 9).unwrap(), &[0x82, 0x82, 0x82, 0x82, 0x82, 0x82, 0x82, 0x82, 0]);
    }

    #[test]
    fn pointer_walk_and_float_zero_fills_are_x86_64_only_and_reject_unsound_cases() {
        // Slice-iterator pointer walk storing +0.0f32 -> memset on x86-64, inline on AArch64.
        let ptr_walk_f32 = "func @fill(ptr, ptr) export {
block0(p0: ptr, end: ptr):
  jump block1(p0)
block1(p: ptr):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  z = fconst.f32 0x0
  store notrap z, p
  step = iconst.i64 4
  next = iadd p, step
  jump block1(next)
block3:
  return
}";
        // Non-x86-64 (AArch64 / wasm32) keeps inline vector fill loops intact.
        fill_pass_target(ptr_walk_f32, false, false);
        let m = fill_pass_target(ptr_walk_f32, true, true);
        let f = m.bodies[0].as_ref().unwrap();
        let count = |op| f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count();
        assert_eq!((count("memset"), count("store")), (1, 0), "{f}");
        let mut vm = Interpreter::new(&m);
        let base = vm.mem.malloc(24).unwrap();
        // Empty slice (p == end) must not touch memory.
        vm.mem.slice_mut(base, 24).unwrap().fill(0x55);
        vm.call("fill", &[Val::ptr(base), Val::ptr(base)]).unwrap();
        assert!(vm.mem.slice(base, 24).unwrap().iter().all(|&b| b == 0x55));
        // Non-empty slice fills exact byte range.
        vm.call("fill", &[Val::ptr(base + 4), Val::ptr(base + 20)]).unwrap();
        for (i, &v) in vm.mem.slice(base, 24).unwrap().iter().enumerate() {
            assert_eq!(v, if (4..20).contains(&i) { 0 } else { 0x55 });
        }

        // Integer pointer walk is also x86-64 only.
        let ptr_walk_i8 = "func @fill(ptr, ptr, i8) export {
block0(p0: ptr, end: ptr, byte: i8):
  jump block1(p0)
block1(p: ptr):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  store notrap byte, p
  step = iconst.i64 1
  next = iadd p, step
  jump block1(next)
block3:
  return
}";
        fill_pass_target(ptr_walk_i8, false, false);
        fill_pass_target(ptr_walk_i8, true, true);

        // Pointer walk with non-zero store offset and +0.0f64.
        let ptr_walk_f64_off = "func @fill(ptr, ptr) export {
block0(p0: ptr, end: ptr):
  jump block1(p0)
block1(p: ptr):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  z = fconst.f64 0x0
  store notrap z, p+8
  step = iconst.i64 8
  next = iadd p, step
  jump block1(next)
block3:
  return
}";
        fill_pass_target(ptr_walk_f64_off, false, false);
        let m64 = fill_pass_target(ptr_walk_f64_off, true, true);
        let mut vm64 = Interpreter::new(&m64);
        let b64 = vm64.mem.malloc(32).unwrap();
        vm64.mem.slice_mut(b64, 32).unwrap().fill(0xaa);
        vm64.call("fill", &[Val::ptr(b64), Val::ptr(b64 + 16)]).unwrap();
        for (i, &v) in vm64.mem.slice(b64, 32).unwrap().iter().enumerate() {
            assert_eq!(v, if (8..24).contains(&i) { 0 } else { 0xaa });
        }

        // Negative zero (-0.0f32 = 0x8000_0000, -0.0f64 = 0x8000_0000_0000_0000) has
        // non-identical bytes and must NOT become a memset.
        fill_pass_target(&ptr_walk_f32.replace("fconst.f32 0x0", "fconst.f32 0x80000000"), true, false);
        fill_pass_target(&ptr_walk_f64_off.replace("fconst.f64 0x0", "fconst.f64 0x8000000000000000"), true, false);

        // Pointer walk without `notrap` must be rejected (guards wraparound / non-divisible length).
        fill_pass_target(&ptr_walk_f32.replace("store notrap", "store"), true, false);

        // Pointer walk passing loop phi `p` in `exit_args` must be rejected.
        let ptr_walk_exit_p = "func @fill(ptr, ptr) -> ptr export {
block0(p0: ptr, end: ptr):
  jump block1(p0)
block1(p: ptr):
  more = icmp ne p, end
  brif more, block2, block3(p)
block2:
  z = fconst.f32 0x0
  store notrap z, p
  step = iconst.i64 4
  next = iadd p, step
  jump block1(next)
block3(res: ptr):
  return res
}";
        fill_pass_target(ptr_walk_exit_p, true, false);

        // Indexed f32 +0.0 fill becomes memset on x86-64, stays inline on AArch64; -0.0 is rejected.
        let indexed_f32 = "func @fill(ptr, i64) export {
block0(base: ptr, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(zero)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  off = ishl i, two
  addr = iadd base, off
  z = fconst.f32 0x0
  store notrap z, addr
  next = iadd i, one
  jump block1(next)
block3:
  return
}";
        fill_pass_target(indexed_f32, false, false);
        fill_pass_target(indexed_f32, true, true);
        fill_pass_target(&indexed_f32.replace("fconst.f32 0x0", "fconst.f32 0x80000000"), true, false);
    }

    #[test]
    fn memset_function_is_not_rewritten_into_self_recursion() {
        let indexed_memset = BYTE_FILL.replace("func @fill(", "func @memset(");
        let countdown_memset = "func @memset(ptr, i64) -> i64 export {
block0(base: ptr, n: i64):
  byte = load.i8 base+1
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, n)
block1(i: i64, remaining: i64):
  addr = iadd base, i
  store notrap byte, addr
  next = iadd i, one
  brif remaining, block2, block3
block2:
  less = isub remaining, one
  jump block1(next, less)
block3:
  return next
}";
        let ptr_walk_memset = "func @memset(ptr, ptr, i8) export {
block0(p0: ptr, end: ptr, byte: i8):
  jump block1(p0)
block1(p: ptr):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  store notrap byte, p
  step = iconst.i64 1
  next = iadd p, step
  jump block1(next)
block3:
  return
}";
        for x86_64 in [false, true] {
            for src in [&indexed_memset, countdown_memset, ptr_walk_memset] {
                let m = fill_pass_target(src, x86_64, false);
                let f = m.bodies[0].as_ref().unwrap();
                assert!(
                    !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })),
                    "memset must not rewrite to MemOp::Set (x86_64={x86_64}):\n{f}"
                );
            }
        }
    }
}

#[cfg(test)]
mod fill_tests_32 {
    use super::*;

    const FILL_32: &str = "ptr32
func @fill(i32, i32, i32) export {
block0(base: i32, start: i32, end: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  k = iconst.i16 0x0707
  jump block1(start)
block1(i: i32):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  two = iconst.i32 1
  idx = ishl i, two
  addr = iadd base, idx
  store notrap k, addr-2
  next = iadd i, one
  jump block1(next)
block3:
  return
}";

    fn pass(src: &str) -> (bool, Module) {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let changed = run(f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
        forge_ir::verify::verify_module(&m).unwrap();
        (changed, m)
    }

    #[test]
    fn ptr32_fills_become_memsets_of_i32_lengths() {
        let (changed, m) = pass(FILL_32);
        assert!(changed);
        let f = m.bodies[0].as_ref().unwrap();
        let ms = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::MemOp { kind: MemOpKind::Set, args, .. } => Some(args),
            _ => None,
        });
        let [dst, _, len] = ms.unwrap_or_else(|| panic!("{f}"));
        assert_eq!((f.value_type(dst), f.value_type(len)), (Type::I32, Type::I32));
        // The negative offset stays an `i32` constant (-2).
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Iconst { ty: Type::I32, imm: 0xffff_fffe })), "{f}");
        // A store that may trap could be the one that wraps around: no fill.
        assert!(!pass(&FILL_32.replace("store notrap", "store")).0);
    }

    #[test]
    fn ptr32_countdown_fills_step_down_by_an_i32_minus_one() {
        let src = "ptr32
func @fill(i32, i32) -> i32 export {
block0(base: i32, n: i32):
  byte = load.i8 base+1
  zero = iconst.i32 0
  one = iconst.i32 1
  minus = iconst.i32 0xffffffff
  jump block1(zero, n)
block1(i: i32, remaining: i32):
  addr = iadd base, i
  store notrap byte, addr
  next = iadd i, one
  brif remaining, block2, block3
block2:
  less = iadd remaining, minus
  jump block1(next, less)
block3:
  return next
}";
        let (changed, m) = pass(src);
        assert!(changed);
        let f = m.bodies[0].as_ref().unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })), "{f}");
    }

    #[test]
    fn ptr32_pointer_walk_is_declined_on_non_x86_64() {
        let src = "ptr32
func @fill(i32, i32) export {
block0(p0: i32, end: i32):
  jump block1(p0)
block1(p: i32):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  z = fconst.f32 0x0
  store notrap z, p-4
  step = iconst.i32 4
  next = iadd p, step
  jump block1(next)
block3:
  return
}";
        assert!(!pass(src).0);
    }
}

#[cfg(test)]
mod copy_tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    /// `dst.chunks_exact_mut(4).zip(src)` copying words: four inductions
    /// and the two tests of the iterators, which never fail. Returns
    /// what the params are after the loop.
    const WORDS: &str = "unreachable_traps
func @copy(ptr, i64, ptr, i64) -> i64 export {
  noalias_args 0 2
block0(src: ptr, words: i64, dst: ptr, bytes: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  four = iconst.i64 4
  span = ishl words, two
  end = iadd src, span
  jump block1(zero, dst, bytes, src)
block1(i: i64, d: i64, rem: i64, s: i64):
  more = icmp ugt words, i
  brif more, block2, block7
block2:
  i2 = iadd i, one
  dn = nonnull.i64 d
  room = icmp ule four, rem
  brif room, block3, block4
block3:
  d2 = iadd four, dn
  back = iconst.i64 -4
  rem2 = iadd rem, back
  d3 = nonnull.i64 d2
  sn = nonnull.i64 s
  done = icmp eq end, sn
  brif done, block6, block5
block4: cold
  trap 1
block5:
  s2 = iadd four, sn
  x = load.i32 notrap s
  store notrap aligned x, d
  jump block1(i2, d3, rem2, s2)
block6: cold
  trap 1
block7:
  read = isub s, src
  written = isub d, dst
  a = iadd read, rem
  b = iadd a, written
  r = iadd b, i
  return r
}";

    /// `dst[i] = src[i]` for `i` in `start..end`, on `size`-byte elements.
    fn indexed(size: u32, cc: &str, restrict: bool) -> String {
        let (ty, shift) = (format!("i{}", 8 * size), size.trailing_zeros());
        let restrict = if restrict { "  noalias_args 0 1\n" } else { "" };
        format!(
            "func @copy(ptr, ptr, i64, i64) -> i64 export {{
{restrict}block0(dst: ptr, src: ptr, start: i64, end: i64):
  one = iconst.i64 1
  shift = iconst.i64 {shift}
  jump block1(start)
block1(i: i64):
  more = icmp {cc} i, end
  brif more, block2, block3
block2:
  at = ishl i, shift
  from = iadd src, at
  x = load.{ty} from+{size}
  to = iadd at, dst
  store x, to
  next = iadd i, one
  jump block1(next)
block3:
  return i
}}"
        )
    }

    fn pass(src: &str) -> (bool, Module) {
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let changed = run(f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
        forge_ir::verify::verify_module(&m).unwrap();
        (changed, m)
    }

    fn count(m: &Module, op: &str) -> usize {
        let f = m.bodies[0].as_ref().unwrap();
        f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count()
    }

    /// Folds `src` into `op` and nothing else: no load, store or branch is left.
    fn folded(src: &str, op: &str) -> Module {
        let (changed, m) = pass(src);
        assert!(changed, "{}", m.bodies[0].as_ref().unwrap());
        let left = ["memcpy", "memmove", "load", "store", "brif"].map(|o| (o, count(&m, o)));
        assert_eq!(left.iter().filter(|c| c.1 != 0).collect::<Vec<_>>(), [&(op, 1)], "{}", m.bodies[0].as_ref().unwrap());
        m
    }

    fn kept(src: &str) {
        let (changed, m) = pass(src);
        assert!(!changed && count(&m, "memcpy") + count(&m, "memmove") == 0, "{}", m.bodies[0].as_ref().unwrap());
    }

    /// The result of `copy` and the memory it leaves, from `mem` at an
    /// address that `args` gets.
    fn outcome(m: &Module, mem: &[u8], args: &dyn Fn(u64) -> Vec<Val>) -> (u64, Vec<u8>) {
        let mut vm = Interpreter::new(m);
        let len = mem.len() as u64;
        let base = vm.mem.malloc(len).unwrap();
        vm.mem.slice_mut(base, len).unwrap().copy_from_slice(mem);
        let r = vm.call("copy", &args(base)).unwrap()[0].as_u64();
        (r, vm.mem.slice(base, len).unwrap().to_vec())
    }

    /// The loop and what it became agree, and `expected` is what both leave.
    fn agree(src: &str, new: &Module, mem: &[u8], args: &dyn Fn(u64) -> Vec<Val>) -> (u64, Vec<u8>) {
        let old = forge_ir::parse::parse_module(src).unwrap();
        let (a, b) = (outcome(&old, mem, args), outcome(new, mem, args));
        assert_eq!(a, b);
        a
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 37 + 11) as u8).collect()
    }

    #[test]
    fn a_chunked_word_copy_becomes_one_memcpy_and_keeps_the_final_values() {
        let m = folded(WORDS, "memcpy");
        // Source words at 0, destination bytes at an odd address after them.
        let mem = pattern(160);
        for (words, slack) in [(0u64, 0u64), (0, 3), (1, 0), (1, 2), (5, 1), (16, 0), (16, 3)] {
            let bytes = 4 * words + slack;
            let (r, after) = agree(WORDS, &m, &mem, &|base| vec![Val::ptr(base), Val::u64(words), Val::ptr(base + 81), Val::u64(bytes)]);
            assert_eq!(r, 4 * words + slack + 4 * words + words);
            let n = 4 * words as usize;
            assert_eq!(after[81..81 + n], mem[..n]);
            assert_eq!((&after[..81], &after[81 + n..]), (&mem[..81], &mem[81 + n..]));
        }
    }

    #[test]
    fn the_iterator_tests_are_exits_unless_their_traps_are_never_reached() {
        kept(&WORDS.replace("unreachable_traps\n", ""));
        // A test that leaves the loop for real code is an early exit.
        kept(&WORDS.replace("block6: cold\n  trap 1", "block6: cold\n  return zero"));
        // Without `noalias` the slices could overlap either way.
        kept(&WORDS.replace("  noalias_args 0 2\n", ""));
        kept(&WORDS.replace("  noalias_args 0 2\n", "  noalias_args 0\n").replace("jump block1(zero, dst, bytes, src)", "jump block1(zero, end, bytes, src)"));
    }

    #[test]
    fn indexed_copies_of_every_width_respect_the_start_and_the_empty_range() {
        for size in [1u32, 2, 4, 8] {
            for cc in ["ult", "ne"] {
                let src = indexed(size, cc, true);
                let m = folded(&src, "memcpy");
                let mem = pattern(200);
                // (An `ne` loop that starts past its end never ends.)
                let ranges: &[(u64, u64)] = if cc == "ult" { &[(0, 0), (0, 1), (2, 9), (3, 3), (7, 2)] } else { &[(0, 0), (0, 1), (2, 9), (3, 3)] };
                for &(start, end) in ranges {
                    let (r, after) = agree(&src, &m, &mem, &|base| vec![Val::ptr(base + 3), Val::ptr(base + 100), Val::u64(start), Val::u64(end)]);
                    assert_eq!(r, start.max(end));
                    let (lo, n) = ((start * u64::from(size)) as usize, (end.saturating_sub(start) * u64::from(size)) as usize);
                    assert_eq!(after[3 + lo..3 + lo + n], mem[100 + size as usize + lo..][..n]);
                    assert_eq!((&after[..3 + lo], &after[3 + lo + n..]), (&mem[..3 + lo], &mem[3 + lo + n..]));
                }
            }
        }
    }

    #[test]
    fn overlapping_copies_move_down_and_stay_loops_up() {
        // `a[i] = a[i + 1]`: the destination is one element below the source.
        let down = indexed(4, "ult", false).replace("to = iadd at, dst", "to = iadd at, src");
        let m = folded(&down, "memmove");
        let mem = pattern(64);
        for (start, end) in [(0u64, 0u64), (0, 1), (0, 9), (3, 12), (5, 5)] {
            let (_, after) = agree(&down, &m, &mem, &|base| vec![Val::ptr(base), Val::ptr(base + 8), Val::u64(start), Val::u64(end)]);
            let (lo, n) = (8 + 4 * start as usize, 4 * (end - start) as usize);
            assert_eq!(after[lo..lo + n], mem[lo + 4..lo + 4 + n]);
        }
        // `a[i + 2] = a[i]` repeats its first elements: no `memmove` does.
        kept(&down.replace("store x, to", "store x, to+12"));
        // The same element: nothing to copy, and no distance below.
        kept(&down.replace("store x, to", "store x, to+4"));
        // Unrelated pointers may overlap either way.
        kept(&indexed(4, "ult", false));
        // One `noalias` param holds both ends: the distance is not known.
        kept(&indexed(1, "ult", false).replace("block0(dst:", "  noalias_args 1\nblock0(dst:").replace("to = iadd at, dst", "far = iadd src, end\n  to = iadd at, far"));
    }

    #[test]
    fn only_a_plain_forward_copy_of_whole_elements_folds() {
        let src = indexed(4, "ult", true);
        for (from, to) in [
            // A second store, a changed value, a volatile access.
            ("store x, to", "store x, to\n  store x, to+64"),
            ("store x, to", "y = iadd x, x\n  store y, to"),
            ("store x, to", "store volatile x, to"),
            ("x = load.i32 from+4", "x = load.i32 volatile from+4"),
            // Elements 8 bytes apart, a step of two, a signed bound.
            ("shift = iconst.i64 2", "shift = iconst.i64 3"),
            ("one = iconst.i64 1", "one = iconst.i64 2"),
            ("icmp ult i, end", "icmp slt i, end"),
            // The count is read after the loop through something else than the param.
            ("  return i", "  wide = uext.i64 more\n  return wide"),
        ] {
            assert!(src.contains(from));
            kept(&src.replace(from, to));
        }
        // A copy that goes down is not one that goes up.
        kept(&src.replace("next = iadd i, one", "next = isub i, one").replace("icmp ult i, end", "icmp ne i, end"));
    }

    #[test]
    fn merged_entries_pass_their_values_to_the_copy() {
        let src = indexed(2, "ult", true).replace("jump block1(start)", "brif start, block1(start), block1(end)");
        let (changed, m) = pass(&src);
        assert!(changed && count(&m, "memcpy") == 1 && count(&m, "load") == 0, "{}", m.bodies[0].as_ref().unwrap());
        let mem = pattern(96);
        for (start, end) in [(0u64, 6u64), (2, 6), (6, 6), (9, 4)] {
            let (r, _) = agree(&src, &m, &mem, &|base| vec![Val::ptr(base), Val::ptr(base + 48), Val::u64(start), Val::u64(end)]);
            assert_eq!(r, if start == 0 { end } else { start.max(end) });
        }
    }

    #[test]
    fn o3_folds_the_chunked_copy_and_agrees_with_the_loop() {
        let mut m = forge_ir::parse::parse_module(WORDS).unwrap();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        forge_ir::verify::verify_module(&m).unwrap();
        assert_eq!((count(&m, "memcpy"), count(&m, "load"), count(&m, "store")), (1, 0, 0), "{}", m.bodies[0].as_ref().unwrap());
        let mem = pattern(128);
        for words in [0u64, 1, 7, 15] {
            agree(WORDS, &m, &mem, &|base| vec![Val::ptr(base + 64), Val::u64(words), Val::ptr(base + 1), Val::u64(4 * words + 2)]);
        }
    }

    #[test]
    fn ptr32_copies_need_accesses_that_cannot_trap() {
        let src = indexed(4, "ult", true).replace("func @copy", "ptr32\nfunc @copy").replace("i64", "i32").replace("ptr,", "i32,").replace(": ptr", ": i32");
        kept(&src);
        let (changed, m) = pass(&src.replace("load.i32 from", "load.i32 notrap from").replace("store x", "store notrap x"));
        assert!(changed);
        let f = m.bodies[0].as_ref().unwrap();
        let args = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::MemOp { kind: MemOpKind::Copy, args } => Some(args),
            _ => None,
        });
        assert_eq!(args.unwrap_or_else(|| panic!("{f}")).map(|v| f.value_type(v)), [Type::I32; 3]);
    }
}

/// The destination only is `trap 1`: the front end says it is never
/// reached (`ModuleDecls::unreachable_traps`).
fn never_reached(f: &Function, bc: &BlockCall) -> bool {
    let insts = f.block_insts(bc.block);
    f.list(bc.args).is_empty() && insts.len() == 1 && matches!(*f.inst(insts[0]), InstData::Trap { code } if code.0 == 1)
}

/// The default of switch `t` is a block that only is `trap 1`, which the
/// front end says is never reached (an exhaustive `match`): the destination
/// with the most cases becomes the default, and is not tested for.
fn unreachable_default(f: &mut Function, t: Inst, table: SwitchRef) -> bool {
    let data = &f.switches[table.index()];
    if !never_reached(f, &data.default) || data.cases.is_empty() {
        return false;
    }
    let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
    // Preserve the unreachable default of a dense, multi-way dispatch.
    // The backend can omit its bounds check. Replacing it with a real
    // destination would lose that proof and require a test on every entry.
    let mut ordered = data.cases.clone();
    ordered.sort_by_key(|c| c.0);
    let range = ordered.last().unwrap().0.wrapping_sub(ordered[0].0).wrapping_add(1);
    let clusters = 1 + ordered.windows(2).filter(|w| !same(f, &w[0].1, &w[1].1)).count();
    if clusters >= 4 && range != 0 && range <= 3 * ordered.len() as u64 && range <= 1 << 16 {
        return false;
    }
    // The destination of the most cases (the last one among equals).
    let mut best = (0usize, data.cases[0].1);
    for &(_, bc) in data.cases.iter() {
        let n = data.cases.iter().filter(|c| same(f, &c.1, &bc)).count();
        if n >= best.0 {
            best = (n, bc);
        }
    }
    let dest = best.1;
    // Of equal case values the first one wins (SwitchData): dropping the
    // first copy of a key must not revive a later one with another target.
    let mut seen = rustc_hash::FxHashSet::default();
    let mut cases: Vec<(u64, BlockCall)> = Vec::with_capacity(data.cases.len());
    for &(k, bc) in data.cases.iter() {
        if seen.insert(k) && !same(f, &bc, &dest) {
            cases.push((k, bc));
        }
    }
    if cases.is_empty() {
        f.insts[t.index()] = InstData::Jump { dest };
        return true;
    }
    let data = &mut f.switches[table.index()];
    data.cases = cases;
    data.default = dest;
    true
}

/// Replaces the terminator `t` of `b` by
/// ```text
/// b: d = x - base ; brif (d ule top), t, miss
/// t: word = d < 64 ? low : high ; brif ((word >> (d % 64)) & 1), hit, miss
/// ```
/// A set fitting in one word needs no selection.
#[allow(clippy::too_many_arguments)]
fn bit_test(f: &mut Function, b: Block, t: Inst, x: Value, base: u64, top: u64, set: u128, hit: BlockCall, miss: BlockCall, word32: bool) {
    let ty = f.value_type(x);
    let mut new: Vec<Inst> = Vec::new();
    let d = if base == 0 {
        x
    } else {
        let (ci, cv) = make_const(f, ty, base as u128).unwrap();
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [x, cv] }, ty);
        new.extend([ci, si]);
        sv
    };
    let (ki, kv) = make_const(f, ty, top as u128).unwrap();
    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [d, kv] }, Type::I8);
    new.extend([ki, qi]);
    let tb = f.create_block();
    f.blocks[tb.index()].cold = f.blocks[b.index()].cold;
    let hitv: Vec<Value> = f.list(hit.args).to_vec();
    let missv: Vec<Value> = f.list(miss.args).to_vec();
    let tc = f.block_call(tb, &[]);
    let mc = f.block_call(miss.block, &missv);
    let br = f.make_inst(InstData::Brif { cond: qv, then_dest: tc, else_dest: mc }, &[]);
    let p = f.block_insts(b).iter().position(|&i| i == t).unwrap();
    f.blocks[b.index()].insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
    // A set of 32 bits fits an `i32` word; wasm32 then needs no `i64`.
    let wty = if word32 && top < 32 && ty != Type::I64 { Type::I32 } else { Type::I64 };
    let d64 = if ty == wty {
        d
    } else {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: wty, arg: d }, wty);
        f.append_inst(tb, i);
        v
    };
    let (si, low) = make_const(f, wty, (set as u64 & wty.mask()) as u128).unwrap();
    f.append_inst(tb, si);
    let word = if top < 64 {
        low
    } else {
        let (si, high) = make_const(f, Type::I64, set >> 64).unwrap();
        let (ki, limit) = make_const(f, ty, 64).unwrap();
        let (ci, first) = make1(f, InstData::Icmp { cc: IntCC::Ult, args: [d, limit] }, Type::I8);
        let (wi, word) = make1(f, InstData::Select { cond: first, args: [low, high] }, Type::I64);
        for i in [si, ki, ci, wi] {
            f.append_inst(tb, i);
        }
        word
    };
    // Integer shifts in Forge reduce the count modulo the word width.
    let (hi, hv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [word, d64] }, wty);
    let (oi, ov) = make_const(f, wty, 1).unwrap();
    let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, wty);
    for i in [hi, oi, bi] {
        f.append_inst(tb, i);
    }
    let hc = f.block_call(hit.block, &hitv);
    let mc2 = f.block_call(miss.block, &missv);
    let br2 = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
    f.append_inst(tb, br2);
    let at = f.layout.iter().position(|&blk| blk == b).unwrap();
    f.layout.insert(at + 1, tb);
}

/// Replace a sparse three-way byte switch in a call-free natural loop with
/// an upper-bound check and two bit tests. Treat distinct edge arguments
/// as distinct destinations even when both edges target the same block.
fn two_sparse_masks(
    f: &mut Function, b: Block, t: Inst, arg: Value, cases: &[(u64, BlockCall)],
    default: BlockCall, analysis: (&forge_ir::analysis::DomTree, &forge_ir::analysis::LoopInfo, &mut [usize]),
) -> bool {
    let (dt, loops, added_blocks) = analysis;
    if !matches!(f.value_type(arg), Type::I8 | Type::I16 | Type::I32 | Type::I64) {
        return false;
    }
    let same = |a: BlockCall, c: BlockCall| a.block == c.block && f.list(a.args) == f.list(c.args);
    let mut groups: Vec<(BlockCall, u64)> = Vec::new();
    let mut seen = 0u64;
    for &(key, dest) in cases {
        let bit = 1u64 << key;
        // The first of duplicate case labels wins; leave unusual switches
        // alone rather than changing their ordering.
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
        if same(dest, default) {
            continue;
        }
        if let Some((_, mask)) = groups.iter_mut().find(|(d, _)| same(*d, dest)) {
            *mask |= bit;
        } else {
            groups.push((dest, bit));
            if groups.len() > 2 {
                return false;
            }
        }
    }
    if groups.len() != 2 || groups.iter().any(|(_, mask)| mask.count_ones() < 2) {
        return false;
    }
    // Check both masks can pay for their extra register. Only the
    // innermost call-free loop is eligible; don't hoist through a call.
    let Some(li) = loops.block_loop[b.index()] else { return false };
    let lp = &loops.loops[li as usize];
    if lp.blocks.len() + added_blocks[li as usize] > 12 || lp.blocks.iter().any(|&bb| f.block_insts(bb).iter().any(|&i| f.inst(i).is_call())) {
        return false;
    }
    let Some(pre) = dt.idom(lp.header) else { return false };
    if lp.blocks.contains(&pre) || f.blocks[pre.index()].cold {
        return false;
    }

    // Test the larger group first. For whitespace this is the common
    // space/tab path, so line break and reject pay for the second mask.
    groups.sort_by_key(|(_, mask)| std::cmp::Reverse(mask.count_ones()));
    let top = u64::from(63 - (groups[0].1 | groups[1].1).leading_zeros());
    let ty = f.value_type(arg);
    let first = f.create_block();
    let second = f.create_block();
    for bb in [first, second] {
        f.blocks[bb.index()].cold = f.blocks[b.index()].cold;
    }
    let (ki, kv) = make_const(f, ty, top.into()).unwrap();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [arg, kv] }, Type::I8);
    let first_call = f.block_call(first, &[]);
    let guard = f.make_inst(InstData::Brif { cond: cv, then_dest: first_call, else_dest: default }, &[]);
    let at = f.block_insts(b).iter().position(|&i| i == t).unwrap();
    f.blocks[b.index()].insts.splice(at..at + 1, [ki, ci, guard]);

    let mut masks = Vec::new();
    for (_, bits) in &groups {
        let (mi, mv) = make_const(f, Type::I64, u128::from(*bits)).unwrap();
        let at = f.end_insert_pos(pre);
        f.blocks[pre.index()].insts.insert(at, mi);
        masks.push(mv);
    }
    let idx = if ty == Type::I64 {
        arg
    } else {
        let (ci, cv) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64);
        f.append_inst(first, ci);
        cv
    };
    let second_call = f.block_call(second, &[]);
    for (k, bb) in [first, second].into_iter().enumerate() {
        let (oi, ov) = make_const(f, Type::I64, 1).unwrap();
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [ov, idx] }, Type::I64);
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [masks[k], sv] }, Type::I64);
        for i in [oi, si, bi] {
            f.append_inst(bb, i);
        }
        let miss = if k == 0 { second_call } else { default };
        let branch = f.make_inst(InstData::Brif { cond: bv, then_dest: groups[k].0, else_dest: miss }, &[]);
        f.append_inst(bb, branch);
    }
    let at = f.layout.iter().position(|&bb| bb == b).unwrap();
    f.layout.splice(at + 1..at + 1, [first, second]);
    // The split preserves reachability and dominance between original
    // blocks. Account for its growth in this loop and its ancestors.
    let mut current = Some(li);
    while let Some(id) = current {
        added_blocks[id as usize] += 2;
        current = loops.loops[id as usize].parent;
    }
    true
}

/// The values `v` can have, when they are few: a constant, a three-way
/// comparison (`instcombine::ord3`), or a block parameter that only
/// receives such values (`depth` levels of parameters). False if unknown.
fn few_values(f: &Function, v: Value, cfg: &mut Option<forge_ir::analysis::Cfg>, depth: u32, out: &mut Vec<u128>) -> bool {
    let v = f.resolve(v);
    let add = |out: &mut Vec<u128>, x: u128| {
        if !out.contains(&x) {
            out.push(x);
        }
    };
    if let Some((_, c)) = iconst_of(f, v) {
        add(out, c);
        return true;
    }
    if let Some((_, _, _, vals)) = crate::instcombine::ord3(f, v, 0) {
        vals.iter().for_each(|&x| add(out, x));
        return true;
    }
    let ValueDef::Param(b, k) = f.value_def(v) else { return false };
    if depth == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds: Vec<Block> = cfg.get_or_insert_with(|| forge_ir::analysis::Cfg::compute(f)).preds(b).to_vec();
    if preds.is_empty() {
        return false;
    }
    for p in preds {
        let Some(t) = f.terminator(p) else { return false };
        let mut args: Vec<Value> = Vec::new();
        f.for_each_dest(t, |bc| {
            if bc.block == b {
                args.push(f.list(bc.args)[k as usize]);
            }
        });
        if args.is_empty() || !args.into_iter().all(|a| few_values(f, a, cfg, depth - 1, out)) {
            return false;
        }
    }
    out.len() <= 8
}

/// Tests of an `Ordering` against a constant that the passes after the
/// last `instcombine` left (a test duplicated into the blocks that compute
/// the comparison, `a.partial_cmp(&b) == Some(Less)` after inlining):
/// - of a three-way comparison itself: the compare of its operands
///   (`a.cmp(&b) == Less` is `a < b`);
/// - of a block parameter that only receives three-way comparisons and
///   constants: its outcome, when it is the same for all of them (never
///   `None`'s tag);
/// - selects whose condition became constant.
fn fold_ordering_tests(f: &mut Function) -> bool {
    let mut changed = false;
    let mut cfg = None;
    let mut vals: Vec<u128> = Vec::new();
    let mut selects: Vec<(Block, Inst)> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let (cc, t, c) = match *f.inst(i) {
                InstData::Icmp { cc, args: [x, y] } => {
                    if let Some((_, c)) = iconst_of(f, f.resolve(y)) {
                        (cc, x, c)
                    } else if let Some((_, c)) = iconst_of(f, f.resolve(x)) {
                        (cc.swap(), y, c)
                    } else {
                        continue;
                    }
                }
                InstData::Select { .. } => {
                    selects.push((b, i));
                    continue;
                }
                _ => continue,
            };
            let ty = f.value_type(t);
            let known = match crate::instcombine::ord_test(f, t, |v| crate::fold::icmp(cc, ty, v, c)) {
                Some(Err(cmp)) => {
                    f.insts[i.index()] = cmp;
                    changed = true;
                    continue;
                }
                Some(Ok(r)) => Some(r),
                None if matches!(f.value_def(f.resolve(t)), ValueDef::Param(..)) => {
                    vals.clear();
                    let test = |v: u128| crate::fold::icmp(cc, ty, v, c);
                    (few_values(f, t, &mut cfg, 2, &mut vals) && !vals.is_empty() && vals.iter().all(|&v| test(v) == test(vals[0]))).then(|| test(vals[0]))
                }
                None => None,
            };
            if let Some(r) = known {
                f.insts[i.index()] = InstData::Iconst { ty: Type::I8, imm: r as i64 };
                changed = true;
            }
        }
    }
    if !changed {
        return false;
    }
    let mut replaced = false;
    for (b, i) in selects {
        let InstData::Select { cond, args: [x, y] } = *f.inst(i) else { continue };
        if let Some((_, c)) = iconst_of(f, f.resolve(cond)) {
            let r = f.first_result(i);
            f.replace_uses(r, if c != 0 { x } else { y });
            f.blocks[b.index()].insts.retain(|&j| j != i);
            replaced = true;
        }
    }
    if replaced {
        resolve_aliases(f);
    }
    true
}

/// A `switch` whose cases form at most 3 clusters (runs of consecutive
/// values with the same destination) becomes a chain of `brif`s: `x == k`
/// or `(x - lo) ule (hi - lo)` per cluster, then the default. A jump table
/// for an enum tag with two or three outcomes (syn's `Entry` and token
/// matches) costs a bounds check, an address computation and an indirect
/// branch.
pub fn switch_to_branches(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut dropped = false;
    changed |= fold_ordering_tests(f);
    let mut sparse = Vec::new();
    for b in f.layout.clone() {
        let Some(t) = f.terminator(b) else { continue };
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && let Some((_, c)) = iconst_of(f, f.resolve(cond))
        {
            f.insts[t.index()] = InstData::Jump { dest: if c != 0 { then_dest } else { else_dest } };
            dropped = true;
            continue;
        }
        if cx.decls.unreachable_traps
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t)
        {
            // One side is never reached: the condition is known.
            let (no_then, no_else) = (never_reached(f, &then_dest), never_reached(f, &else_dest));
            if no_then != no_else {
                f.insts[t.index()] = InstData::Jump { dest: if no_then { else_dest } else { then_dest } };
                dropped = true;
            }
            continue;
        }
        let InstData::Switch { mut arg, table } = *f.inst(t) else { continue };
        if cx.decls.unreachable_traps && unreachable_default(f, t, table) {
            dropped = true;
            if !matches!(*f.inst(t), InstData::Switch { .. }) {
                continue;
            }
            // Revisit niche decoding after the exhaustive match has
            // acquired a real default. Instcombine saw the trap instead.
            if let Some(term) = crate::instcombine::guarded_switch(f, arg, table) {
                f.insts[t.index()] = term;
                let InstData::Switch { arg: new_arg, .. } = term else { continue };
                arg = new_arg;
            }
        }
        let data = f.switches[table.index()].clone();
        // (A switch of fewer cases is a compare tree in the backend, as
        // good as branches, unless it tests a three-way comparison: its
        // branches then compare the operands.)
        if data.cases.len() < 4 && crate::instcombine::ord3(f, arg, 0).is_none() {
            continue;
        }
        let ty = f.value_type(arg);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        let mut cases = data.cases.clone();
        // Case values are compared against the selector's bit pattern
        // zero-extended to u64 ([`SwitchData`]): one past the selector's
        // width can never match, and the tests below would fold it into the
        // type (`2^32 + 1` of an i32 selector is not `1`).
        cases.retain(|c| c.0 <= ty.mask());
        if cases.is_empty() {
            continue;
        }
        cases.sort_by_key(|c| c.0);
        let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
        let mut clusters: Vec<(u64, u64, BlockCall)> = Vec::new();
        for &(v, bc) in &cases {
            match clusters.last_mut() {
                Some((_, hi, d)) if hi.checked_add(1) == Some(v) && same(f, d, &bc) => *hi = v,
                _ => clusters.push((v, v, bc)),
            }
        }
        if clusters.len() >= 2 && clusters.iter().all(|c| same(f, &c.2, &clusters[0].2)) {
            // One destination for scattered small values (JSON whitespace:
            // 9, 10, 13, 32): a range check and a bit test. Values above
            // the largest member leave after one compare.
            let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
            // Scattered ASCII punctuation (e.g. regex metacharacters) spans
            // both halves of ASCII. A second word replaces a comparison tree
            // when there are many distinct runs.
            let two_words = max - min >= 64 && max - min < 128 && clusters.len() >= 6;
            let base = if max < 64 || (two_words && max < 128) { 0 } else { min };
            if max <= ty.mask() && (max - base < 64 || two_words) {
                let set = cases.iter().fold(0u128, |s, c| s | 1 << (c.0 - base));
                bit_test(f, b, t, arg, base, max - base, set, clusters[0].2, data.default, cx.decls.ptr_32);
                changed = true;
                continue;
            }
        }
        // A sparse switch with two non-default destinations needs two
        // membership masks, not a compare tree, on a hot call-free loop.
        // Use a common upper-bound guard and keep the mask constants at
        // the loop entry so the backend can retain them in registers.
        if cx.decls.x86_64 && cx.level >= crate::OptLevel::O3
            && f.opt_size == OptSize::None && f.pgo_entry_count.is_none()
            && clusters.len() >= 4 && cases.last().unwrap().0 < 64
        {
            sparse.push((b, t, arg, cases, data.default));
            continue;
        }
        if clusters.len() > 3 {
            continue;
        }
        // wasm32 (the only target with 32-bit pointers) lowers a dense
        // switch to one `br_table`: smaller and faster than the chain.
        let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
        if cx.decls.ptr_32 && clusters.len() >= 2 && max - min < 8 * cases.len() as u64 + 8 {
            continue;
        }
        // Build the chain: block b tests cluster 0, new blocks the others.
        let mut cur = b;
        let ins_pos = |f: &Function, blk: Block| f.block_insts(blk).len() - usize::from(blk == b);
        for (k, &(lo, hi, dest)) in clusters.iter().enumerate() {
            let mut new: Vec<Inst> = Vec::new();
            // A test of a three-way comparison (`match a.cmp(&b)`) is a
            // compare of its operands; no `instcombine` runs after this.
            let ord = crate::instcombine::ord_test(f, arg, |v| (lo as u128..=hi as u128).contains(&v));
            let cond = if let Some(Err(cmp)) = ord {
                let (qi, qv) = make1(f, cmp, Type::I8);
                new.push(qi);
                qv
            } else if lo == hi {
                let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                new.push(ci);
                let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [arg, cv] }, Type::I8);
                new.push(qi);
                qv
            } else {
                let sv = if lo == 0 {
                    arg
                } else {
                    let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                    new.push(ci);
                    let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, cv] }, ty);
                    new.push(si);
                    sv
                };
                let (ki, kv) = make_const(f, ty, (hi - lo) as u128).unwrap();
                new.push(ki);
                let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [sv, kv] }, Type::I8);
                new.push(qi);
                qv
            };
            let hit_args: Vec<Value> = f.list(dest.args).to_vec();
            let hit = f.block_call(dest.block, &hit_args);
            let (miss, next) = if k + 1 < clusters.len() {
                let nb = f.create_block();
                f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
                (f.block_call(nb, &[]), Some(nb))
            } else {
                let dargs: Vec<Value> = f.list(data.default.args).to_vec();
                (f.block_call(data.default.block, &dargs), None)
            };
            let br = f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: miss }, &[]);
            if cur == b {
                let p = ins_pos(f, b);
                let insts = &mut f.blocks[b.index()].insts;
                insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
            } else {
                for i in new {
                    f.append_inst(cur, i);
                }
                f.append_inst(cur, br);
            }
            if let Some(nb) = next {
                let at = f.layout.iter().position(|&x| x == cur).unwrap();
                f.layout.insert(at + 1, nb);
                cur = nb;
            }
        }
        changed = true;
    }
    // Analyze once, after the other CFG-changing rewrites. A bitmap split
    // only subdivides existing switch edges, so dominance and loop
    // membership for the original blocks remain valid for later candidates.
    if !sparse.is_empty() {
        use forge_ir::analysis::{DomTree, LoopInfo};
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let loops = LoopInfo::compute(f, &cfg, &dt);
        let mut added_blocks = vec![0; loops.loops.len()];
        for (b, t, arg, cases, default) in sparse {
            changed |= two_sparse_masks(f, b, t, arg, &cases, default, (&dt, &loops, &mut added_blocks));
        }
    }
    if dropped {
        // The traps nothing branches to any more.
        crate::util::remove_unreachable_blocks(f);
    }
    changed || dropped
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    fn classify(ty: Type, keys: &[u64], different_arg: bool) -> (Module, bool) {
        let cases = keys.iter().enumerate().map(|(i, key)| {
            let arg = if different_arg && i == 0 { "other" } else { "yes" };
            format!("{key}: block1({arg})")
        }).collect::<Vec<_>>().join(", ");
        let src = format!("func @class({ty}) -> i8 export {{
block0(x: {ty}):
  no = iconst.i8 0
  yes = iconst.i8 1
  other = iconst.i8 2
  switch x, block1(no) [{cases}]
block1(result: i8):
  return result
}}");
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let changed = switch_to_branches(f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None });
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    #[test]
    fn sparse_two_destination_switch_in_loop_preserves_edges() {
        let src = r#"
func @class(i8, i32) -> i8 export {
block0(x: i8, n: i32):
  zero = iconst.i8 0
  one = iconst.i8 1
  two = iconst.i8 2
  jump block1(n, zero)
block1(left: i32, flag: i8):
  done = iconst.i32 0
  stop = icmp eq left, done
  brif stop, block4(flag), block2
block2:
  switch x, block4(flag) [32: block3(two), 9: block3(two), 11: block3(two), 12: block3(two), 10: block3(one), 13: block3(one)]
block3(next: i8):
  dec = iconst.i32 1
  left2 = isub left, dec
  jump block1(left2, next)
block4(result: i8):
  return result
}
"#;
        let mut orig = forge_ir::parse::parse_module(src).unwrap();
        orig.decls.x86_64 = true;
        let mut m = orig.clone();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(switch_to_branches(f, &PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None }));
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { .. })));
        forge_ir::verify::verify_module(&m).unwrap();
        let mut orig_vm = Interpreter::new(&orig);
        let mut opt_vm = Interpreter::new(&m);
        for x in 0..=255u64 {
            for n in [0, 1, 7] {
                let args = [Val::new(Type::I8, x.into()), Val::i32(n)];
                assert_eq!(orig_vm.call("class", &args).unwrap(), opt_vm.call("class", &args).unwrap());
            }
        }
    }

    #[test]
    fn sparse_masks_dominate_both_invoke_edges() {
        let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
func @maybe_throw(i64) local {
block0(throw: i64):
  brif throw, block1, block2
block1:
  call @__forge_test_throw(throw)
  trap 1
block2:
  return
}
func @class(i8, i32, i64) -> i8 export {
block0(x: i8, n: i32, throw: i64):
  zero = iconst.i8 0
  one = iconst.i8 1
  two = iconst.i8 2
  call @maybe_throw(throw)
  invoke block_normal, catch block_catch
block_normal:
  jump block1(n, zero)
block_catch: cold
  exception = landingpad
  jump block1(n, zero)
block1(left: i32, flag: i8):
  done = iconst.i32 0
  stop = icmp eq left, done
  brif stop, block4(flag), block2
block2:
  switch x, block4(flag) [32: block3(two), 9: block3(two), 11: block3(two), 12: block3(two), 10: block3(one), 13: block3(one)]
block3(next: i8):
  dec = iconst.i32 1
  left2 = isub left, dec
  jump block1(left2, next)
block4(result: i8):
  return result
}
"#;
        let mut orig = forge_ir::parse::parse_module(src).unwrap();
        orig.decls.x86_64 = true;
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("class").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(switch_to_branches(f, &cx));
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { .. })));
        let entry = f.entry_block().unwrap();
        let insts = f.block_insts(entry);
        assert!(matches!(f.inst(insts[insts.len() - 2]), InstData::Call { .. }), "{f}");
        forge_ir::verify::verify_module(&m).unwrap();
        for x in 0..=255u64 {
            for n in [0, 1, 7] {
                for throw in [0, 1] {
                    let args = [Val::new(Type::I8, x.into()), Val::i32(n), Val::i64(throw)];
                    let before = forge_interp::run_outcome(&orig, id, &args, 10_000);
                    let after = forge_interp::run_outcome(&m, id, &args, 10_000);
                    forge_interp::check_refines(&before, &after).unwrap();
                    assert_eq!(before.result, after.result, "x={x}, n={n}, throw={throw}");
                }
            }
        }
    }

    #[test]
    fn two_word_character_sets_select_the_right_bit_and_edge_arguments() {
        // Include bits 63 and 127. Also check a nonzero base, including
        // values below it that wrap when the base is subtracted.
        for (ty, base) in [(Type::I8, 0), (Type::I8, 117), (Type::I64, u64::MAX - 127)] {
            let keys = [0, 7, 17, 38, 63, 64, 82, 95, 122, 127].map(|k| base + k);
            let (m, changed) = classify(ty, &keys, false);
            assert!(changed);
            let f = m.bodies[0].as_ref().unwrap();
            assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })));
            let mut vm = Interpreter::new(&m);
            for offset in 0..=255u64 {
                let x = base.wrapping_add(offset) & ty.mask();
                let got = vm.call("class", &[Val::new(ty, x.into())]).unwrap();
                assert_eq!(got[0].as_u64(), u64::from(keys.contains(&x)), "selector {x}");
            }
        }
    }

    #[test]
    fn a_shadowed_duplicate_case_keeps_its_first_destination() {
        // `5` appears twice: the first case wins, so `5` must return 10.
        // Making the busiest destination the default must not revive the
        // dead second `5: block2` when the first one is dropped.
        let src = r#"unreachable_traps
func @class(i32) -> i32 export {
block0(x: i32):
  switch x, block_def [5: block1, 5: block2, 6: block1, 7: block1]
block1:
  a = iconst.i32 10
  return a
block2:
  b = iconst.i32 20
  return b
block_def:
  trap 1
}"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(switch_to_branches(
            f,
            &PassCtx {
                decls: &m.decls,
                level: crate::OptLevel::O3,
                attrs: None
            }
        ));
        forge_ir::verify::verify_module(&m).unwrap();
        let mut orig_vm = Interpreter::new(&orig);
        let mut opt_vm = Interpreter::new(&m);
        for x in [5i32, 6, 7] {
            assert_eq!(
                orig_vm.call("class", &[Val::i32(x)]).unwrap(),
                opt_vm.call("class", &[Val::i32(x)]).unwrap(),
                "selector {x}"
            );
        }
    }

    #[test]
    fn character_set_requires_identical_hit_arguments_and_a_bounded_span() {
        let keys = [1, 7, 17, 38, 63, 64, 82, 128];
        assert!(!classify(Type::I32, &keys, true).1);
        assert!(!classify(Type::I32, &[0, 7, 17, 38, 63, 64, 82, 128], false).1);
    }

    #[test]
    fn a_top_case_label_does_not_overflow_the_cluster_range() {
        // Two cases at u64::MAX: the cluster range ends at the top label,
        // where extending it by one overflowed (a panic in debug builds).
        let (m, changed) = classify(Type::I64, &[1, 2, u64::MAX, u64::MAX], false);
        assert!(changed);
        let mut vm = Interpreter::new(&m);
        for x in [0u64, 1, 2, 3, u64::MAX - 1, u64::MAX] {
            let got = vm.call("class", &[Val::new(Type::I64, x.into())]).unwrap();
            assert_eq!(got[0].as_u64(), u64::from(matches!(x, 1 | 2 | u64::MAX)), "selector {x}");
        }
    }

    #[test]
    fn a_case_past_the_selector_width_never_matches() {
        // Case values are compared against the selector's bit pattern
        // zero-extended to u64 ([`SwitchData`]): `2^32 + 1` of an i32 selector
        // can never match, and it must not be folded into `1`, nor extend a
        // cluster past the width.
        for (keys, hits) in [
            (&[5u64, 6, 7, (1 << 32) + 1][..], &[5u64, 6, 7][..]),
            (&[250, 251, 252, u32::MAX as u64, 1 << 32][..], &[250, 251, 252, u32::MAX as u64][..]),
        ] {
            let (m, changed) = classify(Type::I32, keys, false);
            assert!(changed);
            let mut vm = Interpreter::new(&m);
            for x in 0..=260u32 {
                let got = vm.call("class", &[Val::i32(x as i32)]).unwrap();
                assert_eq!(got[0].as_u64(), u64::from(hits.contains(&(x as u64))), "selector {x}");
            }
        }
    }
}
