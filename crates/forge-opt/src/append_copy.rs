//! Batch a counted byte-copy loop when its input and destination have
//! room for every byte. Keep the original loop for growth, short inputs
//! and forward copies whose writes feed subsequent reads.
//!
//! Two recognizers: [`recognize`] takes a buffer that a block fills in and
//! starts empty, [`plan_append`] a buffer that exists already (a
//! `&mut Vec<u8>` argument, or a local with a prefix in it).
use crate::{
    PassCtx,
    alias::{AliasInfo, Base, Loc, decompose, loc},
    util::*,
};
use forge_ir::*;
use smallvec::SmallVec;

#[derive(Clone, Copy)]
enum InputBound {
    /// Pointer-end slice iterator (`cursor == end`).
    End(Value),
    /// Countdown-bounded reader/slice (`rem != 0`, `rem -= 1` per byte).
    Rem(usize),
}

struct CopyLoop {
    header: Block,
    latch: Block,
    bound: InputBound,
    count: usize,
    len: usize,
    cursor: usize,
    slot: Value,
    cap_off: i32,
    ptr_off: i32,
    len_off: i32,
    len_flags: MemFlags,
}

fn plain(f: &Function, b: Block) -> impl Iterator<Item = Inst> + '_ {
    f.block_insts(b)
        .iter()
        .copied()
        .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Unary { op: UnaryOp::NonNull, .. }))
}

fn root(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        v = f.resolve(v);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
        } else {
            break;
        }
    }
    v
}

fn other(args: [Value; 2], v: Value) -> Option<Value> {
    let [a, b] = args;
    if a == v { Some(b) } else { (b == v).then_some(a) }
}

fn stepped(f: &Function, v: Value, base: Value, step: i64) -> bool {
    let v = root(f, v);
    let base = root(f, base);
    let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(v) else {
        return false;
    };
    let (ra, rb) = (root(f, a), root(f, b));
    if ra == base && iconst_sext(f, b) == Some(step) {
        return true;
    }
    rb == base && iconst_sext(f, a) == Some(step)
}

fn recognize(f: &Function, h: Block) -> Option<CopyLoop> {
    // Every pointer, count and field is `usize` wide; the guards of
    // `expand` compare unsigned distances, which hold modulo 2^32 too.
    let pty = f.ptr_ty();
    let params = f.block_params(h);
    if !(params.len() == 3 || params.len() == 4) || params.iter().any(|&v| f.value_type(v) != pty) {
        return None;
    }
    let [test] = *f.block_insts(h) else { return None };
    let InstData::Brif { cond: count, then_dest, .. } = *f.inst(test) else { return None };
    let index = |v: Value| params.iter().position(|&p| p == root(f, v));
    let count_idx = index(count)?;
    let check = then_dest.block;
    let check_its: SmallVec<[Inst; 4]> = plain(f, check).collect();
    let (&check_term, check_rest) = check_its.split_last()?;

    let (bound, body, forced_cur_idx) = if params.len() == 3 {
        let [cmp] = *check_rest else { return None };
        let InstData::Icmp { cc: IntCC::Eq, args } = *f.inst(cmp) else { return None };
        let InstData::Brif { cond, else_dest, .. } = *f.inst(check_term) else { return None };
        if cond != f.first_result(cmp) {
            return None;
        }
        let cursor = args.into_iter().find(|&v| index(v).is_some() && root(f, v) != count)?;
        let end = other(args, cursor)?;
        (InputBound::End(end), else_dest.block, Some(index(cursor)?))
    } else {
        // Countdown-bounded input (`rem != 0`, `rem -= 1` per byte).
        if !check_rest.iter().all(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. })) {
            return None;
        }
        let InstData::Brif { cond, then_dest, .. } = *f.inst(check_term) else { return None };
        let rem_idx = index(cond)?;
        if rem_idx == count_idx || !then_dest.args.is_empty() {
            return None;
        }
        (InputBound::Rem(rem_idx), then_dest.block, None)
    };

    let mut byte = None;
    let mut cur_idx = forced_cur_idx;
    let mut cap = None;
    for i in plain(f, body) {
        match *f.inst(i) {
            InstData::Load { ty: Type::I8, addr, offset: 0, flags }
                if byte.is_none() && !flags.contains(MemFlags::VOLATILE) =>
            {
                let ci = index(addr)?;
                if let Some(prev) = cur_idx && prev != ci {
                    return None;
                }
                cur_idx = Some(ci);
                byte = Some(f.first_result(i));
            }
            InstData::Load { ty, addr, offset, flags } if ty == pty && cap.is_none() && !flags.contains(MemFlags::VOLATILE) => {
                cap = Some((f.first_result(i), addr, offset))
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } | InstData::Icmp { .. } | InstData::Brif { .. } => {}
            _ => return None,
        }
    }
    let cur_idx = cur_idx?;
    let cursor = params[cur_idx];
    let (cap, slot, cap_off) = cap?;
    if !matches!(f.value_inst_data(slot), Some(InstData::StackAddr { .. })) {
        return None;
    }
    let InstData::Brif { cond, else_dest, .. } = *f.inst(f.terminator(body)?) else { return None };
    let &InstData::Icmp { cc: IntCC::Eq, args } = f.value_inst_data(cond)? else { return None };
    let len = other(args, cap)?;
    let len_idx = index(len)?;
    if count_idx == cur_idx || count_idx == len_idx || cur_idx == len_idx {
        return None;
    }
    if let InputBound::Rem(ri) = bound && (ri == cur_idx || ri == len_idx) {
        return None;
    }
    let latch = else_dest.block;
    let its: SmallVec<[Inst; 6]> = plain(f, latch).collect();
    let &[ptr, add, write, inc, save, jump] = its.as_slice() else { return None };
    let InstData::Load { ty, addr, offset: ptr_off, flags } = *f.inst(ptr) else { return None };
    if ty != pty || addr != slot || flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(add) else { return None };
    if root(f, other(args, len)?) != f.first_result(ptr) {
        return None;
    }
    let InstData::Store { addr, offset: 0, value, flags } = *f.inst(write) else { return None };
    if addr != f.first_result(add) || value != byte? || flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    if !matches!(f.inst(inc), InstData::Binary { op: BinaryOp::Iadd, .. }) {
        return None;
    }
    let next_len = f.first_result(inc);
    if !stepped(f, next_len, len, 1) {
        return None;
    }
    let InstData::Store { addr, value, offset: len_off, flags: len_flags } = *f.inst(save) else { return None };
    if addr != slot || value != next_len || len_flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(jump) else { return None };
    let next = f.list(dest.args);
    if dest.block != h
        || next.len() != params.len()
        || next[len_idx] != next_len
        || !stepped(f, next[count_idx], count, -1)
        || !stepped(f, next[cur_idx], cursor, 1)
    {
        return None;
    }
    if let InputBound::Rem(ri) = bound && !stepped(f, next[ri], params[ri], -1) {
        return None;
    }
    if [h, check, body, latch].iter().any(|&b| b != h && !f.block_params(b).is_empty()) {
        return None;
    }
    Some(CopyLoop { header: h, latch, bound, count: count_idx, cursor: cur_idx, len: len_idx, slot, cap_off, ptr_off, len_off, len_flags })
}

fn expand(f: &mut Function, c: CopyLoop, cx: &PassCtx) -> Option<()> {
    let a = analyses_dom(f);
    let preds = a.cfg.preds(c.header);
    if preds.len() != 2 || !preds.contains(&c.latch) {
        return None;
    }
    let pre = *preds.iter().find(|&&p| p != c.latch)?;
    let term = f.terminator(pre)?;
    let InstData::Jump { dest } = *f.inst(term) else { return None };
    if dest.block != c.header {
        return None;
    }
    let pty = f.ptr_ty();
    let initial: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(dest.args));
    let expected = match c.bound {
        InputBound::End(_) => 3,
        InputBound::Rem(_) => 4,
    };
    if initial.len() != expected {
        return None;
    }
    let (n, src, zero) = (initial[c.count], initial[c.cursor], initial[c.len]);
    if f.iconst_value(zero) != Some(0) {
        return None;
    }
    // The three incoming stores supply the buffer fields. Non-volatile loads
    // inserted by loop promotion (e.g. cursor/remaining) cannot clobber them.
    let mut values = [None; 3];
    for &i in f.block_insts(pre).iter().rev().skip(1) {
        if f.inst(i).is_pure() {
            continue;
        }
        if let InstData::Load { flags, .. } = *f.inst(i) {
            if !flags.contains(MemFlags::VOLATILE) {
                continue;
            }
            break;
        }
        let InstData::Store { addr, flags, value, offset } = *f.inst(i) else { break };
        if addr != c.slot || f.value_type(value) != pty || flags.contains(MemFlags::VOLATILE) {
            break;
        }
        let k = [c.cap_off, c.ptr_off, c.len_off].iter().position(|&off| off == offset)?;
        if values[k].replace(value).is_some() {
            return None;
        }
        if values.iter().all(Option::is_some) {
            break;
        }
    }
    let [Some(cap), Some(dst), Some(old_len)] = values else { return None };
    if f.iconst_value(old_len) != Some(0) {
        return None;
    }
    let slot = loc(f, c.slot, 0, u64::MAX);
    if !matches!(slot.base, Base::Slot(_)) {
        return None;
    }
    let offsets = [c.cap_off, c.ptr_off, c.len_off];
    let word = f.ptr_bytes() as i32;
    if offsets.iter().enumerate().any(|(i, x)| offsets[i + 1..].iter().any(|y| x.abs_diff(*y) < word as u32)) {
        return None;
    }
    // For pointer-end loops, the endpoint must be available at the original entry.
    if let InputBound::End(end) = c.bound {
        let end_block = match f.value_def(end) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => *inst_blocks(f).get(i.index())?,
            _ => return None,
        };
        if !a.dt().dominates(end_block, pre) {
            return None;
        }
    }
    let alias = AliasInfo::compute_cx(f, cx);
    let range = |v| loc(f, v, 0, u64::MAX);
    let check_fields = [src, dst].map(|v| alias.may_alias(&range(v), &slot));
    let overlap = alias.may_alias(&range(src), &range(dst));
    let fast = f.create_block();
    f.layout.push(fast);
    f.emit_order.clear();
    f.blocks[pre.index()].insts.pop();
    let emit = |f: &mut Function, b, d, ty| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let bin = |f: &mut Function, b, op, x, y| emit(f, b, InstData::Binary { op, args: [x, y] }, pty);
    let bound = |f: &mut Function, limit| emit(f, pre, InstData::Icmp { cc: IntCC::Ule, args: [n, limit] }, Type::I8);
    let and = |f: &mut Function, x, y| emit(f, pre, InstData::Binary { op: BinaryOp::Band, args: [x, y] }, Type::I8);
    let available = match c.bound {
        InputBound::End(end) => bin(f, pre, BinaryOp::Isub, end, src),
        InputBound::Rem(ri) => initial[ri],
    };
    let fits = bound(f, available);
    let room = bound(f, cap);
    let mut ok = and(f, fits, room);
    // The growth path can expose the stack slot to an opaque call. If
    // alias analysis cannot separate the byte range from the fields,
    // check both unsigned distances, including when pointers wrap.
    if check_fields.contains(&true) {
        let lo = *offsets.iter().min()?;
        let hi = *offsets.iter().max()?;
        let constant = |f: &mut Function, imm: i64| emit(f, pre, const_data(pty, imm as u64 as u128).unwrap(), pty);
        let fields = if lo == 0 {
            c.slot
        } else {
            let offset = constant(f, i64::from(lo));
            bin(f, pre, BinaryOp::Iadd, c.slot, offset)
        };
        let span = constant(f, i64::from(hi) - i64::from(lo) + i64::from(word));
        for (ptr, check) in [src, dst].into_iter().zip(check_fields) {
            if check {
                let before = bin(f, pre, BinaryOp::Isub, fields, ptr);
                let after = bin(f, pre, BinaryOp::Isub, ptr, fields);
                let no_head = bound(f, before);
                let no_tail = emit(f, pre, InstData::Icmp { cc: IntCC::Ule, args: [span, after] }, Type::I8);
                ok = and(f, ok, no_head);
                ok = and(f, ok, no_tail);
            }
        }
    }
    if overlap {
        let distance = bin(f, pre, BinaryOp::Isub, dst, src);
        let safe = bound(f, distance);
        ok = and(f, ok, safe);
    }
    let nonempty = emit(f, pre, InstData::Icmp { cc: IntCC::Ne, args: [n, zero] }, Type::I8);
    ok = and(f, ok, nonempty);
    let then_dest = f.block_call(fast, &[]);
    let guard = f.make_inst(InstData::Brif { cond: ok, then_dest, else_dest: dest }, &[]);
    f.append_inst(pre, guard);
    let kind = if overlap { MemOpKind::Move } else { MemOpKind::Copy };
    let copy = f.make_inst(InstData::MemOp { kind, args: [dst, src, n] }, &[]);
    f.append_inst(fast, copy);
    let save = f.make_inst(InstData::Store { flags: c.len_flags, value: n, addr: c.slot, offset: c.len_off }, &[]);
    f.append_inst(fast, save);
    let mut done = initial;
    done[c.count] = zero;
    done[c.len] = n;
    done[c.cursor] = bin(f, fast, BinaryOp::Iadd, src, n);
    if let InputBound::Rem(ri) = c.bound {
        done[ri] = bin(f, fast, BinaryOp::Isub, done[ri], n);
    }
    let dest = f.block_call(c.header, &done);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(fast, jump);
    Some(())
}

// ------------------------------------------------- append to an existing buffer

/// Fewest bytes a batched copy is worth its checks and its call for.
const MIN_BATCH: i64 = 8;

/// Most blocks of one turn of the loop: two counted exits, the capacity
/// test and the store.
const MAX_PATH: usize = 4;

/// An address or a count, `base + offset`; a constant without a base.
type Place = (Option<Base>, i64);

/// Leaves the loop once a header parameter plus `off` is at `limit`.
#[derive(Clone, Copy)]
struct Exit {
    param: usize,
    off: i64,
    limit: Place,
    /// Or already past it: the test is an unsigned bound, not an equality.
    ordered: bool,
}

/// A loop that stores one input byte a turn at `data + len`, then `len + 1`
/// in the header of the buffer, unless `len` is the capacity.
struct Append {
    /// The edge that enters the loop: a block and one of its successors.
    entry: (Block, usize),
    header: Block,
    /// What a turn adds to each parameter of `header` (-1, 0 or 1).
    steps: SmallVec<[i64; 4]>,
    len: usize,
    exits: SmallVec<[Exit; 2]>,
    /// The first input byte: a parameter (an address, or an index from the
    /// place) plus an offset.
    src: (usize, Option<Place>, i64),
    /// The capacity, data and length fields, at their offsets from `buf`.
    buf: Base,
    cap: (i64, MemFlags),
    data: (i64, MemFlags),
    save: (i64, MemFlags),
    /// The ranges alias analysis cannot tell apart.
    src_meets_fields: bool,
    dst_meets_fields: bool,
    src_meets_dst: bool,
}

fn place(f: &Function, v: Value) -> Place {
    match iconst_sext(f, v) {
        Some(k) => (None, k),
        None => {
            let (base, off) = decompose(f, v, 0);
            (Some(base), off)
        }
    }
}

/// The successor a turn continues to. Counted exits are equality tests, or
/// unsigned bounds that a rising counter is below.
fn continues(f: &Function, term: Inst) -> Option<BlockCall> {
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else {
        let InstData::Jump { dest } = *f.inst(term) else { return None };
        return Some(dest);
    };
    match f.value_inst_data(cond) {
        Some(InstData::Icmp { cc: IntCC::Eq | IntCC::Uge | IntCC::Ule, .. }) => Some(else_dest),
        Some(InstData::Icmp { cc: IntCC::Ne | IntCC::Ult | IntCC::Ugt, .. }) => Some(then_dest),
        Some(InstData::Icmp { .. }) => None,
        _ => Some(then_dest),
    }
}

/// The blocks of one turn of a loop, from its capacity test `b`: `b`
/// compares a loaded word and goes on to a block that stores a byte. For
/// every other block of a function this reads a terminator and its
/// condition.
fn append_path(f: &Function, b: Block) -> Option<SmallVec<[Block; MAX_PATH]>> {
    let term = f.terminator(b)?;
    let InstData::Brif { cond, .. } = *f.inst(term) else { return None };
    let &InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args } = f.value_inst_data(cond)? else { return None };
    if !args.iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::Load { .. }))) {
        return None;
    }
    let mut next = continues(f, term)?.block;
    let stores_byte = |&i: &Inst| matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::I8);
    if !f.block_insts(next).iter().any(stores_byte) {
        return None;
    }
    let mut path = SmallVec::from_slice(&[b]);
    while next != b {
        if path.len() == MAX_PATH || path.contains(&next) {
            return None;
        }
        path.push(next);
        next = continues(f, f.terminator(next)?)?.block;
    }
    Some(path)
}

/// Proves that a turn through `path` appends one byte and does nothing
/// else. The other blocks of the loop, which grow the buffer, can do
/// anything: the batched copy stands for turns that do not reach them.
fn plan_append(f: &Function, path: &[Block], a: &Analyses, blocks: &[Block], alias: &AliasInfo) -> Option<Append> {
    let pty = f.ptr_ty();
    // One block of the path is entered from outside and has the state of
    // the loop as parameters.
    let mut heads = (0..path.len()).filter(|&k| !f.block_params(path[k]).is_empty());
    let head = heads.next()?;
    let header = path[head];
    let latch = path[(head + path.len() - 1) % path.len()];
    // Dominated by it, they read nothing that an earlier turn computed.
    let dt = a.dt();
    if heads.next().is_some()
        || f.blocks[header.index()].cold
        || !dt.is_reachable(header)
        || !path.iter().all(|&b| dt.dominates(header, b))
    {
        return None;
    }
    let pre = match *a.cfg.preds(header) {
        [p, q] if q == latch => p,
        [p, q] if p == latch => q,
        _ => return None,
    };
    let enter = f.terminator(pre)?;
    if !matches!(f.inst(enter), InstData::Jump { .. } | InstData::Brif { .. }) {
        return None;
    }
    let mut edges = (0..num_edges(f, enter)).filter(|&e| edge(f, enter, e).block == header);
    let entry = (pre, edges.next()?);
    if edges.next().is_some() {
        return None;
    }

    let params = f.block_params(header);
    let param = |base: Option<Base>| match base {
        Some(Base::Val(v)) => params.iter().position(|&p| p == v),
        _ => None,
    };
    // Known at the entry, and so the same in every turn: `header` and what
    // it dominates do not dominate `pre`.
    let fixed = |base: Option<Base>| match base {
        None | Some(Base::Slot(_) | Base::Sym(_)) => true,
        Some(Base::Val(v)) => {
            let b = match f.value_def(v) {
                ValueDef::Param(b, _) => b,
                ValueDef::Result(i, _) => blocks[i.index()],
                ValueDef::Alias(_) => return false,
            };
            b.is_valid() && dt.dominates(b, pre)
        }
        Some(Base::Tls(_) | Base::Unknown) => false,
    };
    let back = f.list(continues(f, f.terminator(latch)?)?.args);
    let mut steps: SmallVec<[i64; 4]> = SmallVec::new();
    for (&p, &v) in params.iter().zip(back) {
        let (base, step) = decompose(f, v, 0);
        if base != Base::Val(p) || !(step == 0 || (step.abs() == 1 && f.value_type(p) == pty)) {
            return None;
        }
        steps.push(step);
    }

    // A turn reads a byte and two words, and writes a byte and a word.
    let (mut words, mut input, mut output, mut save) = (SmallVec::<[Inst; 2]>::new(), None, None, None);
    for &i in path.iter().flat_map(|&b| f.block_insts(b)) {
        let ok = match *f.inst(i) {
            InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => false,
            InstData::Load { ty: Type::I8, .. } => input.replace(i).is_none(),
            InstData::Load { ty, .. } if ty == pty => {
                words.push(i);
                words.len() <= 2
            }
            InstData::Store { value, .. } if f.value_type(value) == Type::I8 => output.replace(i).is_none(),
            InstData::Store { value, .. } if f.value_type(value) == pty => save.replace(i).is_none(),
            InstData::Jump { .. } | InstData::Brif { .. } => true,
            ref d => d.is_pure(),
        };
        if !ok {
            return None;
        }
    }
    let (input, output, save) = (input?, output?, save?);

    // Its branches are one capacity test and the counted exits.
    let word = |v: Value| words.iter().copied().find(|&i| f.first_result(i) == f.resolve(v));
    let mut full = None;
    let mut exits: SmallVec<[Exit; 2]> = SmallVec::new();
    for &b in path {
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(b)?) else { continue };
        let (x, y, ordered) = match f.value_inst_data(cond) {
            Some(&InstData::Icmp { args: [x, _], .. }) if f.value_type(x) != pty => return None,
            Some(&InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] }) => {
                if let Some((i, len)) = word(x).map(|i| (i, y)).or_else(|| word(y).map(|i| (i, x))) {
                    if full.replace((i, place(f, len))).is_some() {
                        return None;
                    }
                    continue;
                }
                let (x, y) = (place(f, x), place(f, y));
                if param(x.0).is_some() { (x, y, false) } else { (y, x, false) }
            }
            // `continues` goes on while the low side is below the other.
            Some(&InstData::Icmp { cc: IntCC::Ult | IntCC::Uge, args: [x, y] }) => (place(f, x), place(f, y), true),
            Some(&InstData::Icmp { cc: IntCC::Ugt | IntCC::Ule, args: [x, y] }) => (place(f, y), place(f, x), true),
            Some(InstData::Icmp { .. }) => return None,
            _ if f.value_type(cond) != pty => return None,
            _ => (place(f, cond), (None, 0), false),
        };
        let param = param(x.0)?;
        if steps[param] == 0 || (ordered && steps[param] != 1) || !fixed(y.0) {
            return None;
        }
        exits.push(Exit { param, off: x.1, limit: y, ordered });
    }
    let (cap, (len, 0)) = full? else { return None };
    let len = param(len)?;
    let data = words.into_iter().find(|&i| i != cap)?;
    if exits.is_empty() || steps[len] != 1 {
        return None;
    }

    // The three fields are apart, in one object.
    let field = |i: Inst| match *f.inst(i) {
        InstData::Load { addr, offset, flags, .. } | InstData::Store { addr, offset, flags, .. } => {
            let (base, off) = decompose(f, addr, i64::from(offset));
            i32::try_from(off).is_ok().then_some((base, (off, flags)))
        }
        _ => None,
    };
    let ((buf, cap), (data_buf, data_field), (save_buf, save_field)) = (field(cap)?, field(data)?, field(save)?);
    let word = i64::from(f.ptr_bytes());
    let apart = |x: i64, y: i64| x.abs_diff(y) >= word as u64;
    if buf != data_buf
        || buf != save_buf
        || !fixed(Some(buf))
        || !(apart(cap.0, data_field.0) && apart(cap.0, save_field.0) && apart(data_field.0, save_field.0))
    {
        return None;
    }
    let InstData::Store { value, .. } = *f.inst(save) else { return None };
    if place(f, value) != (Some(Base::Val(params[len])), 1) {
        return None;
    }

    // The sum of two places, for an address with an index in it.
    let sum = |v: Base| match v {
        Base::Val(v) => match *f.value_inst_data(v)? {
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => Some((place(f, x), place(f, y))),
            _ => None,
        },
        _ => None,
    };
    let InstData::Store { addr, offset, value, .. } = *f.inst(output) else { return None };
    let (base, off) = decompose(f, addr, i64::from(offset));
    let (x, y) = sum(base)?;
    let (x, y) = if param(x.0) == Some(len) { (y, x) } else { (x, y) };
    let data_ptr = Base::Val(f.first_result(data));
    if f.resolve(value) != f.first_result(input)
        || x.0 != Some(data_ptr)
        || param(y.0) != Some(len)
        || off.wrapping_add(x.1).wrapping_add(y.1) != 0
    {
        return None;
    }
    let InstData::Load { addr, offset, .. } = *f.inst(input) else { return None };
    let (base, off) = decompose(f, addr, i64::from(offset));
    let src = if let Some(p) = param(Some(base)) {
        (p, None, off)
    } else {
        let (x, y) = sum(base)?;
        let (x, y) = if param(x.0).is_some() { (y, x) } else { (x, y) };
        (param(y.0)?, Some(x), off.wrapping_add(y.1))
    };
    if steps[src.0] != 1 || src.1.is_some_and(|object| !fixed(object.0)) {
        return None;
    }

    let offsets = [cap.0, data_field.0, save_field.0];
    let (lo, hi) = (*offsets.iter().min()?, *offsets.iter().max()?);
    // `expand_append` checks the bytes from `lo` to the end of `hi` as one
    // range. With 32-bit addresses, the size of a longer one would wrap.
    if hi - lo > i64::from(i32::MAX) {
        return None;
    }
    let fields = Loc { base: buf, off: lo, size: (hi - lo + word) as u64 };
    let src_range = Loc { base, off, size: u64::MAX };
    let dst_range = Loc { base: data_ptr, off: 0, size: u64::MAX };
    Some(Append {
        entry,
        header,
        steps,
        len,
        exits,
        src,
        buf,
        cap,
        data: data_field,
        save: save_field,
        src_meets_fields: alias.may_alias(&src_range, &fields),
        dst_meets_fields: alias.may_alias(&dst_range, &fields),
        src_meets_dst: alias.may_alias(&src_range, &dst_range),
    })
}

/// Appends instructions to a block.
struct Emit<'a> {
    f: &'a mut Function,
    at: Block,
}

impl Emit<'_> {
    fn one(&mut self, d: InstData, ty: Type) -> Value {
        let (i, v) = make1(self.f, d, ty);
        self.f.append_inst(self.at, i);
        v
    }
    fn int(&mut self, k: i64) -> Value {
        let ty = self.f.ptr_ty();
        self.one(const_data(ty, k as u64 as u128).unwrap(), ty)
    }
    fn bin(&mut self, op: BinaryOp, x: Value, y: Value) -> Value {
        let ty = self.f.ptr_ty();
        self.one(InstData::Binary { op, args: [x, y] }, ty)
    }
    fn offset(&mut self, v: Value, k: i64) -> Value {
        if k == 0 {
            return v;
        }
        let k = self.int(k);
        self.bin(BinaryOp::Iadd, v, k)
    }
    fn place(&mut self, (base, off): Place) -> Value {
        let ty = self.f.ptr_ty();
        match base {
            None => self.int(off),
            Some(Base::Val(v)) => self.offset(v, off),
            Some(Base::Slot(slot)) => {
                let v = self.one(InstData::StackAddr { slot, offset: 0 }, ty);
                self.offset(v, off)
            }
            Some(Base::Sym(sym)) => {
                let v = self.one(InstData::SymbolAddr { sym, offset: 0 }, ty);
                self.offset(v, off)
            }
            Some(Base::Tls(_) | Base::Unknown) => unreachable!("not a fixed place"),
        }
    }
    /// `ok`, and `x <= y` unsigned.
    fn and_ule(&mut self, ok: Option<Value>, x: Value, y: Value) -> Option<Value> {
        let c = self.one(InstData::Icmp { cc: IntCC::Ule, args: [x, y] }, Type::I8);
        Some(match ok {
            Some(ok) => self.one(InstData::Binary { op: BinaryOp::Band, args: [ok, c] }, Type::I8),
            None => c,
        })
    }
    /// `ok`, and the ranges `x..x + m` and `y..y + n` have no byte in
    /// common. Each starts past the end of the other one, as a distance
    /// modulo the address width.
    fn and_apart(&mut self, ok: Option<Value>, (x, m): (Value, Value), (y, n): (Value, Value)) -> Option<Value> {
        let to_y = self.bin(BinaryOp::Isub, y, x);
        let to_x = self.bin(BinaryOp::Isub, x, y);
        let ok = self.and_ule(ok, m, to_y);
        self.and_ule(ok, n, to_x)
    }
    /// Goes on in a new block if `ok`, and to the loop as it was if not.
    fn check(&mut self, ok: Option<Value>, scalar: (Block, &[Value])) {
        let Some(cond) = ok else { return };
        let next = self.f.append_block();
        let then_dest = self.f.block_call(next, &[]);
        let else_dest = self.f.block_call(scalar.0, scalar.1);
        let i = self.f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
        self.f.append_inst(self.at, i);
        self.at = next;
    }
}

/// Puts the batched copy on the edge that enters the loop. It stands for
/// the `turns` that end at the back edge, then enters the loop with the
/// state they leave. The loop does the last turn itself, and so
/// everything that leaves it is as before.
fn expand_append(f: &mut Function, p: &Append) {
    let pty = f.ptr_ty();
    let (pre, side) = p.entry;
    let enter = f.terminator(pre).expect("a terminator");
    let first: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(edge(f, enter, side).args));
    let old_blocks = f.blocks.len();
    let start = f.append_block();
    let to_start = f.block_call(start, &[]);
    *edge_mut(f, enter, side) = to_start;
    f.emit_order.clear();
    let scalar = (p.header, first.as_slice());
    let mut e = Emit { f, at: start };

    let (mut ok, mut turns) = (None, None);
    for x in &p.exits {
        let from = e.offset(first[x.param], x.off);
        let limit = e.place(x.limit);
        if x.ordered {
            ok = e.and_ule(ok, from, limit);
        }
        let n = if p.steps[x.param] == 1 { e.bin(BinaryOp::Isub, limit, from) } else { e.bin(BinaryOp::Isub, from, limit) };
        turns = Some(match turns {
            None => n,
            Some(m) => {
                let cond = e.one(InstData::Icmp { cc: IntCC::Ult, args: [m, n] }, Type::I8);
                e.one(InstData::Select { cond, args: [m, n] }, pty)
            }
        });
    }
    let turns = turns.expect("a counted exit");
    let least = e.int(MIN_BATCH);
    ok = e.and_ule(ok, least, turns);
    e.check(ok, scalar);

    // The first turn reads the capacity on every path, but the data
    // pointer only if there is room: an empty buffer may have none yet.
    let buf = e.place((Some(p.buf), 0));
    let load = |(off, flags): (i64, MemFlags)| InstData::Load { ty: pty, flags, addr: buf, offset: off as i32 };
    let len = first[p.len];
    let cap = e.one(load(p.cap), pty);
    let room = e.bin(BinaryOp::Isub, cap, len);
    let ok = e.and_ule(None, len, cap);
    let ok = e.and_ule(ok, turns, room);
    e.check(ok, scalar);

    let data = e.one(load(p.data), pty);
    let dst = e.bin(BinaryOp::Iadd, data, len);
    let (param, object, off) = p.src;
    let mut src = e.offset(first[param], off);
    if let Some(object) = object {
        let object = e.place(object);
        src = e.bin(BinaryOp::Iadd, object, src);
    }
    let mut ok = None;
    if p.src_meets_dst {
        ok = e.and_apart(ok, (src, turns), (dst, turns));
    }
    if p.src_meets_fields || p.dst_meets_fields {
        let offsets = [p.cap.0, p.data.0, p.save.0];
        let (lo, hi) = offsets.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let fields = e.offset(buf, lo);
        let size = e.int(hi - lo + i64::from(e.f.ptr_bytes()));
        for (range, meets) in [(src, p.src_meets_fields), (dst, p.dst_meets_fields)] {
            if meets {
                ok = e.and_apart(ok, (range, turns), (fields, size));
            }
        }
    }
    e.check(ok, scalar);

    let copy = e.f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dst, src, turns] }, &[]);
    e.f.append_inst(e.at, copy);
    let after: SmallVec<[Value; 4]> = first
        .iter()
        .zip(&p.steps)
        .map(|(&v, &step)| match step {
            0 => v,
            1 => e.bin(BinaryOp::Iadd, v, turns),
            _ => e.bin(BinaryOp::Isub, v, turns),
        })
        .collect();
    let save = InstData::Store { flags: p.save.1, value: after[p.len], addr: buf, offset: p.save.0 as i32 };
    let save = e.f.make_inst(save, &[]);
    e.f.append_inst(e.at, save);
    let dest = e.f.block_call(p.header, &after);
    let jump = e.f.make_inst(InstData::Jump { dest }, &[]);
    e.f.append_inst(e.at, jump);
    // The batch runs as often as the loop is entered. Blocks of earlier
    // passes that have no count yet are left to `repair_block_counts`.
    if !f.pgo_block_counts.is_empty() {
        f.pgo_block_counts.resize(old_blocks, crate::pgo::PGO_COUNT_UNKNOWN);
        let count = f.pgo_block_counts[pre.index()];
        f.pgo_block_counts.resize(f.blocks.len(), count);
        let trust = f.blocks[pre.index()].pgo_trust;
        f.blocks[old_blocks..].iter_mut().for_each(|b| b.pgo_trust = trust);
    }
}

fn append_existing(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None {
        return false;
    }
    let paths: SmallVec<[_; 2]> = f.layout.iter().filter_map(|&b| append_path(f, b)).collect();
    if paths.is_empty() {
        return false;
    }
    // All the loops are planned on the function as it is. A copy on the
    // edge into one loop changes nothing a plan says about another.
    let a = analyses_dom(f);
    let blocks = inst_blocks(f);
    let alias = AliasInfo::compute_cx(f, cx);
    let plans: SmallVec<[Append; 1]> = paths.iter().filter_map(|p| plan_append(f, p, &a, &blocks, &alias)).collect();
    for p in &plans {
        expand_append(f, p);
    }
    if !plans.is_empty() {
        pipe_fast_mark_cfg_dirty();
    }
    !plans.is_empty()
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut seen: SmallVec<[Block; 4]> = SmallVec::new();
    loop {
        let cand = f
            .layout
            .iter()
            .copied()
            .filter(|b| !seen.contains(b))
            .find_map(|h| recognize(f, h));
        let Some(c) = cand else { break };
        seen.push(c.header);
        if expand(f, c, cx).is_some() {
            changed = true;
            crate::util::pipe_fast_mark_cfg_dirty();
        }
    }
    changed | append_existing(f, cx)
}
