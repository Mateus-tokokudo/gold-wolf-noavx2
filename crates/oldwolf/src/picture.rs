//! Bounded shadow cascade searches and quad-local neighbour reads.
//! These passes consume only the current translation of the user's program.
use std::collections::{HashMap,HashSet};

pub(crate) fn instructions(w: &[u32]) -> impl Iterator<Item=&[u32]> {
    let mut rest = &w[5..];
    std::iter::from_fn(move || {
        let n = (*rest.first()? >> 16) as usize;
        if n==0 || n>rest.len() {return None}
        let (op,tail) = rest.split_at(n);
        rest=tail;
        Some(op)
    })
}

pub(crate) fn emit(w:&mut Vec<u32>,op:u32,args:&[u32]) {
    w.push(((args.len() as u32+1)<<16)|op);
    w.extend_from_slice(args);
}

fn fresh(bound:&mut u32)->u32 { let id=*bound; *bound+=1; id }

/// Holds the search for a shadow cascade whose last one is `count - 1`.
pub fn cascade(w:&mut Vec<u32>) { held(w,false) }

/// As [`cascade`], and also the searches that ask `count - 1 <= at`. Breakable
/// glass has two, one behind the other. Where the title says that it has no
/// cascade, `count - 1` is the largest number there is, and each pixel looks on
/// until its reads leave the buffer. The console's code is the same.
pub fn ends(w:&mut Vec<u32>) { held(w,true) }

/// Where the loops of a module are, by the numbers of its instructions.
fn loops(all:&[&[u32]])->Vec<std::ops::Range<usize>> {
    let mut at=HashMap::new();
    let mut found=Vec::new();
    let mut block=0;
    for (i,a) in all.iter().enumerate() {
        match a[0] as u16 {
            248=>{block=a[1]; at.insert(block,i);}
            246=>found.push((block,a[1])),
            _=>{}
        }
    }
    found.iter().filter_map(|(head,merge)|Some(*at.get(head)?..*at.get(merge)?)).collect()
}

/// Compares inside a loop with a `count - 1` that nothing holds: a search that
/// does not end when the count is 0.
#[cfg(test)]
pub(crate) fn open_searches(w:&[u32])->usize {
    let all:Vec<_>=instructions(w).collect();
    let minus:HashSet<u32>=all.iter().filter(|a|a[0]==(4<<16|43) && a[3]==u32::MAX).map(|a|a[2]).collect();
    let dec:HashSet<u32>=all.iter().filter(|a|a[0] as u16==128 && (minus.contains(&a[3]) || minus.contains(&a[4]))).map(|a|a[2]).collect();
    let loops=loops(&all);
    all.iter().enumerate().filter(|(i,a)|matches!(a[0] as u16,172|174|176|178)
        && (dec.contains(&a[3]) || dec.contains(&a[4])) && loops.iter().any(|l|l.contains(i))).count()
}

fn held(w:&mut Vec<u32>,all_forms:bool) {
    let mut uint=0;
    let mut glsl=0;
    let mut cap=None;
    let mut minus=HashSet::new();
    let mut dec=HashSet::new();
    let mut used=HashSet::new();
    for a in instructions(w) {
        match a[0] as u16 {
            21 if a[2..]==[32,0]=>uint=a[1],
            11 if a[2]==u32::from_le_bytes(*b"GLSL")=>glsl=a[1],
            43 if a.len()==4 && a[1]==uint => {
                if a[3]==u32::MAX { minus.insert(a[2]); }
                if (15..=64).contains(&a[3]) && cap.is_none_or(|(v,_)|v>a[3]) {cap=Some((a[3],a[2]))}
            }
            128 if minus.contains(&a[3]) || minus.contains(&a[4])=>{dec.insert(a[2]);}
            172|176=>used.extend(a[3..5].iter().copied()),
            _=>{}
        }
    }
    if all_forms {
        let all:Vec<_>=instructions(w).collect();
        for a in loops(&all).into_iter().flat_map(|l|&all[l]) {
            if matches!(a[0] as u16,174|178) {used.extend(a[3..5].iter().copied())}
        }
    }
    dec.retain(|id|used.contains(id));
    if dec.is_empty() || glsl==0 || uint==0 {return}
    let mut bound=w[3];
    let limit=cap.map_or_else(||fresh(&mut bound),|(_,id)|id);
    let mut add=cap.is_none();
    let mut out=w[..5].to_vec();
    for a in instructions(w){
        if add && a[0] as u16==54 {
            emit(&mut out,43,&[uint,limit,15]); add=false;
        }
        if a[0] as u16==128 && dec.contains(&a[2]){
            let tmp=fresh(&mut bound);
            emit(&mut out,128,&[a[1],tmp,a[3],a[4]]);
            emit(&mut out,12,&[uint,a[2],glsl,38,tmp,limit]);
        } else {out.extend_from_slice(a)}
    }
    out[3]=bound;
    *w=out;
}

/// A search in both forms: `at` goes on while `count - 1 > at`, or until
/// `count - 1 <= at`. `cascade` holds the first form, `ends` both, and a
/// `count - 1` that no loop asks for stays as it is.
#[test]
fn a_search_ends_in_both_forms() {
    let module=|compare:u32,in_loop:bool| {
        let mut w=vec![0x0723_0203,0x0001_0300,0,40,0];
        emit(&mut w,17,&[1]);
        emit(&mut w,11,&[1,u32::from_le_bytes(*b"GLSL"),u32::from_le_bytes(*b".std"),u32::from_le_bytes(*b".450"),0]);
        emit(&mut w,21,&[2,32,0]);
        emit(&mut w,43,&[2,3,u32::MAX]);
        emit(&mut w,54,&[4,5,0,6]);
        emit(&mut w,248,&[7]);
        emit(&mut w,128,&[2,20,19,3]);
        if !in_loop { emit(&mut w,compare,&[8,21,20,18]); }
        emit(&mut w,249,&[9]);
        emit(&mut w,248,&[9]);
        emit(&mut w,246,&[11,10,0]);
        emit(&mut w,249,&[12]);
        emit(&mut w,248,&[12]);
        if in_loop { emit(&mut w,compare,&[8,21,20,18]); }
        emit(&mut w,250,&[21,10,11]);
        emit(&mut w,248,&[10]);
        emit(&mut w,249,&[9]);
        emit(&mut w,248,&[11]);
        emit(&mut w,253,&[]);
        emit(&mut w,56,&[]);
        w
    };
    let held=|w:&[u32]|instructions(w).filter(|a|a[0] as u16==12 && a[4]==38).count();
    for (compare,first) in [(172,1),(176,1),(174,0),(178,0)] {
        let w=module(compare,true);
        assert_eq!(open_searches(&w),1);
        let (mut one,mut both)=(w.clone(),w);
        cascade(&mut one);
        ends(&mut both);
        assert_eq!((held(&one),open_searches(&one)),(first,1-first),"{compare}");
        assert_eq!((held(&both),open_searches(&both)),(1,0),"{compare}");
    }
    let outside=module(178,false);
    let mut same=outside.clone();
    ends(&mut same);
    assert_eq!(same,outside);
}

fn permutation(defs:&HashMap<u32,&[u32]>,x:u32)->Option<(u32,u32)>{
    let op=|id,kind:u16| defs.get(&id).copied().filter(|a|a[0] as u16==kind);
    let value=|id|op(id,43).map(|a|a[3]);
    let with=|id,kind,v|{
        let a=op(id,kind)?;
        if value(a[3])==Some(v) {Some(a[4])} else if value(a[4])==Some(v) {Some(a[3])} else {None}
    };
    let pair=op(with(x,199,63).unwrap_or(x),197)?;
    for (p,q) in [(pair[3],pair[4]),(pair[4],pair[3])]{
        let Some(lane)=with(p,199,!3) else {continue};
        let Some(sh)=with(q,199,3).and_then(|n|op(n,194)) else {continue};
        let Some(t)=op(sh[4],196) else {continue};
        if value(t[4])==Some(1) && with(t[3],199,3)==Some(lane) {
            return Some((value(sh[3])?&255,lane))
        }
    }
    None
}

pub fn quad(w:&mut Vec<u32>){
    let mut defs=HashMap::new();
    let (mut uint,mut boolean)=(0,0);
    let mut constants=HashMap::new();
    let mut need=Vec::new();
    let mut capability=false;
    for a in instructions(w){
        match a[0] as u16 {
            17 if a[1]==68=>capability=true,
            20=>boolean=a[1],
            21 if a[2..]==[32,0]=>uint=a[1],
            43 if a.len()==4=>{
                defs.insert(a[2],a);
                if a[1]==uint {constants.entry(a[3]).or_insert(a[2]);}
            }
            196|194|197|199=>{defs.insert(a[2],a);}
            _=>{}
        }
    }
    let mut bound=w[3];
    let mut constant=|v,b:&mut u32|*constants.entry(v).or_insert_with(||{
        let id=fresh(b); need.push((id,v)); id
    });
    let mut out=w[..5].to_vec();
    let mut insert=0;
    for a in instructions(w){
        let op=a[0] as u16;
        if !capability && op!=17 {emit(&mut out,17,&[68]);capability=true;}
        if insert==0 && op==54 {insert=out.len()}
        if op!=345 {out.extend_from_slice(a);continue}
        let Some((perm,lane))=permutation(&defs,a[5]) else {out.extend_from_slice(a);continue};
        let [ty,res,scope,x]=a[1..5].try_into().unwrap();
        let lanes=[0,1,2,3].map(|i| (perm>>(2*i))&3);
        if lanes.iter().all(|v|*v==lanes[0]){
            emit(&mut out,365,&[ty,res,scope,x,constant(lanes[0],&mut bound)]);
            continue;
        }
        let masks=[0usize,1,2,3].map(|i| i as u32 ^ lanes[i]);
        let mut current=None;
        let last=*masks.iter().max().unwrap();
        for by in 0..=last {
            if !masks.contains(&by) {continue}
            let read=if by==0 {x} else {
                let id=if current.is_none() && by==last {res} else {fresh(&mut bound)};
                emit(&mut out,366,&[ty,id,scope,x,constant(by-1,&mut bound)]);
                id
            };
            let Some(old)=current else {current=Some(read);continue};
            let q=fresh(&mut bound);
            emit(&mut out,199,&[uint,q,lane,constant(3,&mut bound)]);
            let mut here=None;
            for (j,m) in masks.iter().enumerate(){
                if *m!=by {continue}
                let eq=fresh(&mut bound);
                emit(&mut out,170,&[boolean,eq,q,constant(j as u32,&mut bound)]);
                here=Some(if let Some(prev)=here {
                    let id=fresh(&mut bound);
                    emit(&mut out,166,&[boolean,id,prev,eq]); id
                } else {eq});
            }
            let id=if by==last {res} else {fresh(&mut bound)};
            emit(&mut out,169,&[ty,id,here.unwrap(),read,old]);
            current=Some(id);
        }
        if last==0 {emit(&mut out,83,&[ty,res,x]);}
    }
    let mut added=Vec::new();
    for (id,v) in need {emit(&mut added,43,&[uint,id,v])}
    out.splice(insert..insert,added);
    out[3]=bound;
    *w=out;
}

/// Trims guarded multi-dword buffer loads whose trailing dwords are unused
/// (same pass as `overread.py`, needed for CPU-HiZ 20-byte constant records).
pub fn overread(w: &mut Vec<u32>) {
    let mut ops = Vec::new();
    let mut p = 5usize;
    while p < w.len() {
        let c = (w[p] >> 16) as usize;
        if c == 0 || p + c > w.len() { return; }
        ops.push(((w[p] & 0xffff) as u16, p, c));
        p += c;
    }
    let mut idx: HashMap<u32, (u16, usize)> = HashMap::new();
    let mut uses: HashMap<u32, u32> = HashMap::new();
    let mut con: HashMap<u32, u32> = HashMap::new();
    let mut uint = 0u32;
    for &(o, pos, c) in &ops {
        if o == 21 && c >= 4 && w[pos + 2] == 32 && w[pos + 3] == 0 { uint = w[pos + 1]; }
        if matches!(o, 5 | 6 | 7 | 8 | 71 | 72) { continue; }
        if o == 43 && c == 4 { con.insert(w[pos + 2], w[pos + 3]); }
        for &x in &w[pos + 1..pos + c] { *uses.entry(x).or_insert(0) += 1; }
        if matches!(o, 128 | 178 | 167 | 170 | 171) { idx.insert(w[pos + 2], (o, pos)); }
    }
    let mut fixes = Vec::new();
    for (j, &(o, pos, _)) in ops.iter().enumerate() {
        if o != 250 { continue; }
        let (cond, then_lbl, merge_lbl) = (w[pos + 1], w[pos + 2], w[pos + 3]);
        if j + 1 >= ops.len() || ops[j + 1].0 != 248 || w[ops[j + 1].1 + 1] != then_lbl { continue; }
        if idx.get(&cond).is_none_or(|&(op, _)| op != 167) { continue; }
        let mut add = None;
        let mut todo = vec![cond];
        let mut seen = 0;
        while let Some(id) = todo.pop() {
            if seen >= 8 { break; }
            seen += 1;
            let Some(&(op, qpos)) = idx.get(&id) else { continue };
            if op == 167 { todo.extend([w[qpos + 3], w[qpos + 4]]); }
            else if op == 178 && let Some(&(128, apos)) = idx.get(&w[qpos + 3]) { add = Some(apos); }
        }
        let Some(add_pos) = add else { continue };
        let mut k = j + 2;
        let mut loads = Vec::new();
        while k < ops.len() && matches!(ops[k].0, 120 | 124 | 128 | 194 | 65 | 66 | 61 | 199 | 196) {
            if ops[k].0 == 61 { loads.push(w[ops[k].1 + 2]); }
            k += 1;
        }
        if k >= ops.len() || ops[k].0 != 249 || loads.len() < 2 { continue; }
        k += 1;
        if k >= ops.len() || ops[k].0 != 248 || w[ops[k].1 + 1] != merge_lbl { continue; }
        k += 1;
        let mut phi = HashMap::new();
        while k < ops.len() && ops[k].0 == 245 {
            let (ppos, pc) = (ops[k].1, ops[k].2);
            for &x in w[ppos + 3..ppos + pc].iter().step_by(2) { phi.insert(x, w[ppos + 2]); }
            k += 1;
        }
        if !loads.iter().all(|l| phi.contains_key(l)) { continue; }
        if con.get(&w[add_pos + 4]).copied() != Some(4 * loads.len() as u32) { continue; }
        let mut used = 0usize;
        for (m, l) in loads.iter().enumerate() {
            if uses.get(&phi[l]).copied().unwrap_or(0) > 1 { used = m + 1; }
        }
        if used > 0 && used < loads.len() { fixes.push((add_pos, 4 * used as u32)); }
    }
    if fixes.is_empty() || uint == 0 { return; }
    let mut by_val: HashMap<u32, u32> = HashMap::new();
    for &(o, pos, c) in &ops {
        if o == 43 && c == 4 && w[pos + 1] == uint { by_val.entry(w[pos + 3]).or_insert(w[pos + 2]); }
    }
    let mut new_consts = Vec::new();
    for (add_pos, new_size) in fixes {
        let id = *by_val.entry(new_size).or_insert_with(|| {
            let id = w[3];
            w[3] += 1;
            new_consts.extend([(4 << 16) | 43, uint, id, new_size]);
            id
        });
        w[add_pos + 4] = id;
    }
    if !new_consts.is_empty() && let Some(&(_, at, _)) = ops.iter().find(|&&(o, _, _)| o == 54) {
        w.splice(at..at, new_consts);
    }
}

/// Scales the indoor fog density constant (`0.886227548` -> `0.0886227563`,
/// `shader-fog01` hand edit on `9d9a046b` and `eb9fd0ad`).
pub fn fog(w: &mut [u32]) {
    let mut f32_ty = 0u32;
    let mut p = 5usize;
    while p < w.len() {
        let wc = (w[p] >> 16) as usize;
        if wc == 0 || p + wc > w.len() { return; }
        let op = (w[p] & 0xffff) as u16;
        if op == 22 && wc == 3 && w[p + 2] == 32 { f32_ty = w[p + 1]; }
        if op == 43 && wc == 4 && w[p + 1] == f32_ty && w[p + 3] == 0x3f62_dfcf {
            w[p + 3] = 0x3db5_7fd9;
        }
        p += wc;
    }
}

/// Disables raw title-memory BDA reads (`addr >= 0x10000` -> `0x10000 > 0x10000`),
/// matching `noraw.py` (`shader-probe2`, `shader-probe3`, `shader-shadow4`).
pub fn noraw(w: &mut [u32]) {
    let mut u64_tys = HashSet::new();
    let mut min_bda = HashSet::new();
    let mut p = 5usize;
    while p < w.len() {
        let wc = (w[p] >> 16) as usize;
        if wc == 0 || p + wc > w.len() { return; }
        let op = (w[p] & 0xffff) as u16;
        if op == 21 && wc == 4 && w[p + 2] == 64 && w[p + 3] == 0 {
            u64_tys.insert(w[p + 1]);
        } else if op == 43 && wc == 5 && u64_tys.contains(&w[p + 1]) && w[p + 3] == 0x1_0000 && w[p + 4] == 0 {
            min_bda.insert(w[p + 2]);
        } else if op == 174 && wc == 5 && (min_bda.contains(&w[p + 3]) || min_bda.contains(&w[p + 4])) {
            let m = if min_bda.contains(&w[p + 3]) { w[p + 3] } else { w[p + 4] };
            w[p] = ((wc as u32) << 16) | 172;
            w[p + 3] = m;
            w[p + 4] = m;
        }
        p += wc;
    }
}

/// Rewrites a fragment shader's `Location 0` `vec4` RGB color writes into a
/// packed `R9G9B9E5` `uint` output (`OLDWOLF_E5_TARGET=1`, Polaris hair copy).
pub fn e5_pack(w: &mut Vec<u32>) {
    let mut ops = Vec::new();
    let mut p = 5usize;
    while p < w.len() {
        let wc = (w[p] >> 16) as usize;
        if wc == 0 || p + wc > w.len() { return; }
        ops.push(((w[p] & 0xffff) as u16, p, wc));
        p += wc;
    }
    let (mut f32_ty, mut u32_ty, mut bool_ty, mut glsl) = (0u32, 0u32, 0u32, 0u32);
    let mut loc0 = HashSet::new();
    let mut output_vars = HashSet::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut const_f32: HashMap<u32, u32> = HashMap::new();
    for &(op, pos, wc) in &ops {
        match op {
            11 if wc >= 3 && w[pos + 2] == u32::from_le_bytes(*b"GLSL") => glsl = w[pos + 1],
            20 if wc == 2 => bool_ty = w[pos + 1],
            21 if wc == 4 && w[pos + 2] == 32 && w[pos + 3] == 0 => u32_ty = w[pos + 1],
            22 if wc == 3 && w[pos + 2] == 32 => f32_ty = w[pos + 1],
            71 if wc == 4 && w[pos + 2] == 30 && w[pos + 3] == 0 => { loc0.insert(w[pos + 1]); }
            59 if wc >= 4 && w[pos + 3] == 3 => { output_vars.insert(w[pos + 2]); }
            43 if wc == 4 && w[pos + 1] == u32_ty => { const_u32.entry(w[pos + 3]).or_insert(w[pos + 2]); }
            43 if wc == 4 && w[pos + 1] == f32_ty => { const_f32.entry(w[pos + 3]).or_insert(w[pos + 2]); }
            _ => {}
        }
    }
    let Some(&out_var) = loc0.iter().find(|id| output_vars.contains(id)) else { return };
    if f32_ty == 0 || u32_ty == 0 || bool_ty == 0 || glsl == 0 { return; }
    let mut u32_val: HashMap<u32, u32> = const_u32.iter().map(|(&v, &id)| (id, v)).collect();
    for &(op, pos, wc) in &ops {
        if op == 43 && wc == 4 && w[pos + 1] == u32_ty { u32_val.insert(w[pos + 2], w[pos + 3]); }
    }
    let mut ac_chan: HashMap<u32, u32> = HashMap::new();
    let mut drop_pos = HashSet::new();
    let mut rgb = [0u32; 3];
    for &(op, pos, wc) in &ops {
        if op == 65 && wc == 5 && w[pos + 3] == out_var
            && let Some(&ch) = u32_val.get(&w[pos + 4])
        {
            ac_chan.insert(w[pos + 2], ch);
            drop_pos.insert(pos);
        } else if op == 62 && wc >= 3 && let Some(&ch) = ac_chan.get(&w[pos + 1]) {
            if (ch as usize) < 3 { rgb[ch as usize] = w[pos + 2]; }
            drop_pos.insert(pos);
        }
    }
    if rgb.contains(&0) { return; }

    let mut bound = w[3];
    let mut new_types = Vec::new();
    let out_ptr_u32 = fresh(&mut bound);
    emit(&mut new_types, 32, &[out_ptr_u32, 3, u32_ty]);
    let mut need_u = |v: u32, b: &mut u32, buf: &mut Vec<u32>| -> u32 {
        *const_u32.entry(v).or_insert_with(|| {
            let id = fresh(b);
            emit(buf, 43, &[u32_ty, id, v]);
            id
        })
    };
    let mut need_f = |v: f32, b: &mut u32, buf: &mut Vec<u32>| -> u32 {
        let bits = v.to_bits();
        *const_f32.entry(bits).or_insert_with(|| {
            let id = fresh(b);
            emit(buf, 43, &[f32_ty, id, bits]);
            id
        })
    };
    let c0 = need_f(0.0, &mut bound, &mut new_types);
    let cmax = need_f(65408.0, &mut bound, &mut new_types);
    let cmin = need_f(1.0 / 65536.0, &mut bound, &mut new_types);
    let chalf = need_f(0.5, &mut bound, &mut new_types);
    let c512 = need_f(512.0, &mut bound, &mut new_types);
    let u1 = need_u(1, &mut bound, &mut new_types);
    let u9 = need_u(9, &mut bound, &mut new_types);
    let u18 = need_u(18, &mut bound, &mut new_types);
    let u23 = need_u(23, &mut bound, &mut new_types);
    let u27 = need_u(27, &mut bound, &mut new_types);
    let u111 = need_u(111, &mut bound, &mut new_types);
    let u151 = need_u(151, &mut bound, &mut new_types);

    let mut pack_code = Vec::new();
    let mut clamped = [0u32; 3];
    for i in 0..3 {
        let gt = fresh(&mut bound);
        emit(&mut pack_code, 186, &[bool_ty, gt, rgb[i], c0]); // FOrdGreaterThan (NaN -> false)
        let lo = fresh(&mut bound);
        emit(&mut pack_code, 12, &[f32_ty, lo, glsl, 37, rgb[i], cmax]); // FMin
        let cl = fresh(&mut bound);
        emit(&mut pack_code, 169, &[f32_ty, cl, gt, lo, c0]); // Select
        clamped[i] = cl;
    }
    let m01 = fresh(&mut bound);
    emit(&mut pack_code, 12, &[f32_ty, m01, glsl, 40, clamped[0], clamped[1]]); // FMax
    let m2m = fresh(&mut bound);
    emit(&mut pack_code, 12, &[f32_ty, m2m, glsl, 40, clamped[2], cmin]); // FMax
    let top = fresh(&mut bound);
    emit(&mut pack_code, 12, &[f32_ty, top, glsl, 40, m01, m2m]); // FMax
    let top_u = fresh(&mut bound);
    emit(&mut pack_code, 124, &[u32_ty, top_u, top]); // Bitcast
    let top_exp = fresh(&mut bound);
    emit(&mut pack_code, 194, &[u32_ty, top_exp, top_u, u23]); // ShiftRightLogical
    let e = fresh(&mut bound);
    emit(&mut pack_code, 130, &[u32_ty, e, top_exp, u111]); // ISub (e = exp - 127 + 16)
    let up_exp = fresh(&mut bound);
    emit(&mut pack_code, 130, &[u32_ty, up_exp, u151, e]); // ISub (24 - e + 127)
    let up_u = fresh(&mut bound);
    emit(&mut pack_code, 196, &[u32_ty, up_u, up_exp, u23]); // ShiftLeftLogical
    let up = fresh(&mut bound);
    emit(&mut pack_code, 124, &[f32_ty, up, up_u]); // Bitcast
    let top_scaled = fresh(&mut bound);
    emit(&mut pack_code, 133, &[f32_ty, top_scaled, top, up]); // FMul
    let top_round = fresh(&mut bound);
    emit(&mut pack_code, 129, &[f32_ty, top_round, top_scaled, chalf]); // FAdd
    let top_floor = fresh(&mut bound);
    emit(&mut pack_code, 12, &[f32_ty, top_floor, glsl, 8, top_round]); // Floor
    let ovf = fresh(&mut bound);
    emit(&mut pack_code, 190, &[bool_ty, ovf, top_floor, c512]); // FOrdGreaterThanEqual
    let up_half = fresh(&mut bound);
    emit(&mut pack_code, 133, &[f32_ty, up_half, up, chalf]); // FMul
    let up2 = fresh(&mut bound);
    emit(&mut pack_code, 169, &[f32_ty, up2, ovf, up_half, up]); // Select
    let e_inc = fresh(&mut bound);
    emit(&mut pack_code, 128, &[u32_ty, e_inc, e, u1]); // IAdd
    let e2 = fresh(&mut bound);
    emit(&mut pack_code, 169, &[u32_ty, e2, ovf, e_inc, e]); // Select
    let mut m = [0u32; 3];
    for i in 0..3 {
        let sc = fresh(&mut bound);
        emit(&mut pack_code, 133, &[f32_ty, sc, clamped[i], up2]); // FMul
        let rd = fresh(&mut bound);
        emit(&mut pack_code, 129, &[f32_ty, rd, sc, chalf]); // FAdd
        let ui = fresh(&mut bound);
        emit(&mut pack_code, 109, &[u32_ty, ui, rd]); // ConvertFToU
        m[i] = ui;
    }
    let m1s = fresh(&mut bound);
    emit(&mut pack_code, 196, &[u32_ty, m1s, m[1], u9]);
    let m2s = fresh(&mut bound);
    emit(&mut pack_code, 196, &[u32_ty, m2s, m[2], u18]);
    let e2s = fresh(&mut bound);
    emit(&mut pack_code, 196, &[u32_ty, e2s, e2, u27]);
    let p01 = fresh(&mut bound);
    emit(&mut pack_code, 197, &[u32_ty, p01, m[0], m1s]);
    let p23 = fresh(&mut bound);
    emit(&mut pack_code, 197, &[u32_ty, p23, m2s, e2s]);
    let packed = fresh(&mut bound);
    emit(&mut pack_code, 197, &[u32_ty, packed, p01, p23]);
    emit(&mut pack_code, 62, &[out_var, packed]); // OpStore

    let mut out = w[..5].to_vec();
    let mut inserted_types = false;
    let mut inserted_code = false;
    for &(op, pos, wc) in &ops {
        if drop_pos.contains(&pos) { continue; }
        if !inserted_types && op == 59 && wc >= 4 && w[pos + 2] == out_var {
            out.extend_from_slice(&new_types);
            inserted_types = true;
            let mut var = w[pos..pos + wc].to_vec();
            var[1] = out_ptr_u32;
            out.extend_from_slice(&var);
            continue;
        }
        if !inserted_code && op == 253 {
            out.extend_from_slice(&pack_code);
            inserted_code = true;
        }
        out.extend_from_slice(&w[pos..pos + wc]);
    }
    if !inserted_types || !inserted_code { return; }
    out[3] = bound;
    *w = out;
}

/// Zeroes traced fog light RGB and its paired depth `.y` when any RGB channel
/// fetched from descriptor offset `0x180` is NaN/Inf (`shader-fog04` fix on
/// `982f3ccc` and `d9978c76`).
pub fn fog_nan(w: &mut Vec<u32>) {
    let mut ops = Vec::new();
    let mut p = 5usize;
    while p < w.len() {
        let wc = (w[p] >> 16) as usize;
        if wc == 0 || p + wc > w.len() { return; }
        ops.push(((w[p] & 0xffff) as u16, p, wc));
        p += wc;
    }
    let (mut u32_ty, mut bool_ty) = (0u32, 0u32);
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut val_of_const: HashMap<u32, u32> = HashMap::new();
    for &(op, pos, wc) in &ops {
        if op == 20 && wc == 2 { bool_ty = w[pos + 1]; }
        if op == 21 && wc == 4 && w[pos + 2] == 32 && w[pos + 3] == 0 { u32_ty = w[pos + 1]; }
        if op == 43 && wc == 4 && w[pos + 1] == u32_ty {
            const_u32.entry(w[pos + 3]).or_insert(w[pos + 2]);
            val_of_const.insert(w[pos + 2], w[pos + 3]);
        }
    }
    if u32_ty == 0 || bool_ty == 0 { return; }
    let Some(&zero_id) = const_u32.get(&0) else { return };

    // Find the paired 0x180 (light RGB) and 0x140 (depth .y) OpImageFetch blocks.
    let mut light_fetch: Option<(usize, [u32; 3])> = None;
    let mut depth_fetch: Option<(usize, u32)> = None;
    for (idx, &(op, pos, _)) in ops.iter().enumerate() {
        if op != 95 || idx < 5 { continue; }
        // Look back up to 6 insns for ShiftRightLogical by 5 of 0x180 or 0x140.
        let mut slot_off = None;
        for back in 1..=6 {
            let (bop, bpos, bwc) = ops[idx - back];
            if bop == 194 && bwc == 5 && val_of_const.get(&w[bpos + 4]) == Some(&5) {
                slot_off = val_of_const.get(&w[bpos + 3]).copied();
                break;
            }
        }
        let Some(off) = slot_off else { continue };
        let fetch_id = w[pos + 2];
        // Collect CompositeExtract -> Bitcast u32 immediately after the fetch.
        let mut ext_ch: HashMap<u32, u32> = HashMap::new();
        let mut ch_u32 = [0u32; 4];
        let mut last = idx;
        for j in (idx + 1)..ops.len().min(idx + 10) {
            let (jop, jpos, jwc) = ops[j];
            if jop == 81 && jwc == 5 && w[jpos + 3] == fetch_id {
                ext_ch.insert(w[jpos + 2], w[jpos + 4]);
                last = j;
            } else if jop == 124 && jwc == 4 && w[jpos + 1] == u32_ty
                && let Some(&ch) = ext_ch.get(&w[jpos + 3])
            {
                if (ch as usize) < 4 { ch_u32[ch as usize] = w[jpos + 2]; }
                last = j;
            } else {
                break;
            }
        }
        if off == 0x180 && ch_u32[0] != 0 && ch_u32[1] != 0 && ch_u32[2] != 0 && light_fetch.is_none() {
            light_fetch = Some((last, [ch_u32[0], ch_u32[1], ch_u32[2]]));
        } else if off == 0x140 && ch_u32[1] != 0 && depth_fetch.is_none() {
            depth_fetch = Some((last, ch_u32[1]));
        }
        if light_fetch.is_some() && depth_fetch.is_some() { break; }
    }
    let (Some((l_end, rgb)), Some((d_end, depth_y))) = (light_fetch, depth_fetch) else { return };
    let insert_after = l_end.max(d_end);

    let mut bound = w[3];
    let mut new_consts = Vec::new();
    let exp_mask = *const_u32.entry(0x7f80_0000).or_insert_with(|| {
        let id = fresh(&mut bound);
        emit(&mut new_consts, 43, &[u32_ty, id, 0x7f80_0000]);
        id
    });
    let mut guard_code = Vec::new();
    let mut is_bad = [0u32; 3];
    for i in 0..3 {
        let m = fresh(&mut bound);
        emit(&mut guard_code, 199, &[u32_ty, m, rgb[i], exp_mask]);
        let eq = fresh(&mut bound);
        emit(&mut guard_code, 170, &[bool_ty, eq, m, exp_mask]);
        is_bad[i] = eq;
    }
    let or01 = fresh(&mut bound);
    emit(&mut guard_code, 166, &[bool_ty, or01, is_bad[0], is_bad[1]]);
    let bad = fresh(&mut bound);
    emit(&mut guard_code, 166, &[bool_ty, bad, or01, is_bad[2]]);
    let orig = [rgb[0], rgb[1], rgb[2], depth_y];
    let mut repl = [0u32; 4];
    for i in 0..4 {
        let s = fresh(&mut bound);
        emit(&mut guard_code, 169, &[u32_ty, s, bad, zero_id, orig[i]]);
        repl[i] = s;
    }
    let remap: HashMap<u32, u32> = orig.into_iter().zip(repl).collect();

    let mut out = w[..5].to_vec();
    let mut added_const = false;
    for (idx, &(op, pos, wc)) in ops.iter().enumerate() {
        if !added_const && op == 54 {
            out.extend_from_slice(&new_consts);
            added_const = true;
        }
        if idx > insert_after {
            let mut insn = w[pos..pos + wc].to_vec();
            // Rewrite operand IDs (skip result-type/result-id slots depending on op).
            let start = match op {
                62 | 249 | 250 | 247 | 246 | 254 | 224 | 225 | 253 => 1,
                _ if wc >= 3 => 3,
                _ => wc,
            };
            for slot in &mut insn[start..] {
                if let Some(&n) = remap.get(slot) { *slot = n; }
            }
            out.extend_from_slice(&insn);
        } else {
            out.extend_from_slice(&w[pos..pos + wc]);
            if idx == insert_after {
                out.extend_from_slice(&guard_code);
            }
        }
    }
    out[3] = bound;
    *w = out;
}
