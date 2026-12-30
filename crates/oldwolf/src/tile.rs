//! TAA2 shared-tile lowering, equivalent to tools/taa_tile.py. The id map is
//! valid only for the audited FAST graph. Clone expressions from local input,
//! and keep the ordinary FAST graph if either fingerprint changes.
use std::collections::HashMap;
use crate::picture::{instructions,emit};

const FETCH:[u32;9]=[328,556,743,916,1087,1286,1463,1642,1820];
const PORTS:[[u32;5];9]=[
[370,574,579,580,581],[597,731,758,759,757],[776,928,936,937,938],
[954,1106,1114,1115,1116],[1132,1273,1276,1274,1275],[1310,1440,1472,1452,1453],
[1488,1619,1632,1630,1631],[1666,1797,1810,1808,1809],[1843,1997,2026,2024,2025]];
const SOURCE:&str="2dfea9a280be0de97b6388232de8c14bf7d998f5cc04a62bad5c373682e8024f";
const TARGET:&str="3139d30a29a90e154ca9d61dde544a0383c0ac9c1b75223cc6b4b2b77a95f794";

fn fingerprint(words:&[u32])->blake3::Hash {
    let mut hash=blake3::Hasher::new();
    for w in words { hash.update(&w.to_le_bytes()); }
    hash.finalize()
}

struct Builder {
    bound:u32,
    code:Vec<u32>,
    constants:Vec<(u32,u32)>,
}
impl Builder {
    fn id(&mut self)->u32 {let r=self.bound;self.bound+=1;r}
    fn uint(&mut self,v:u32)->u32{
        if let Some((_,id))=self.constants.iter().find(|(n,_)|*n==v){return *id}
        let id=self.id();
        self.constants.push((v,id));id
    }
    fn r(&mut self,op:u32,ty:u32,args:&[u32])->u32{
        let id=self.id();
        self.code.extend([((args.len() as u32+3)<<16)|op,ty,id]);
        self.code.extend_from_slice(args);
        id
    }
    fn axis(&mut self,start:u32,local:u32,step:u32,size:u32,limit:u32,coords:[u32;3])->(u32,u32,[u32;3]){
        let centre=|g:&mut Self,pos|{
            let mut v=g.r(112,5,&[pos]);
            for (op,x) in [(129,205),(133,step),(133,size)] {v=g.r(op,5,&[x,v]);}
            v=g.r(12,5,&[272,8,v]);
            let safe=g.r(12,5,&[272,43,v,270,271]);
            let nan=g.r(156,3,&[v]);
            let value=g.r(169,5,&[nan,260,safe]);
            g.r(110,1,&[value])
        };
        let first=centre(self,start);
        let end=self.r(128,1,&[start,323]);
        let last=centre(self,end);
        let mut clamp=|op,x|{
            let v=self.r(op,1,&[x,290]);
            let v=self.r(12,1,&[272,42,v,112]);
            self.r(12,1,&[272,39,v,limit])
        };
        let lo=clamp(130,first);
        let hi=clamp(128,last);
        let scale=self.r(133,5,&[size,step]);
        let mut ok=self.r(188,3,&[260,scale]);
        let a=self.r(188,3,&[scale,448]);
        let b=self.r(188,3,&[448,size]);
        let max=self.uint(16383);
        let c=self.r(178,3,&[limit,max]);
        let max=self.uint(65528);
        let d=self.r(178,3,&[start,max]);
        let width=self.r(130,1,&[hi,lo]);
        let e=self.r(178,3,&[width,323]);
        for cond in [a,b,c,d,e] {ok=self.r(167,3,&[ok,cond]);}
        let pos=self.r(128,1,&[lo,local]);
        let producer=self.r(12,1,&[272,38,pos,hi]);
        (ok,producer,coords.map(|v|self.r(130,1,&[v,lo])))
    }
    fn ptr(&mut self,mut index:u32,plane:usize)->u32{
        if plane!=0{
            let offset=self.uint(64*plane as u32);
            index=self.r(128,1,&[index,offset]);
        }
        self.r(65,201,&[200,index])
    }
    fn remap(&mut self,a:&[u32],rename:&HashMap<u32,u32>){
        let op=a[0] as u16;
        for (i,v) in a.iter().enumerate(){
            let target= i==2 || match op {12=>i>=5,81=>i==3,95=>matches!(i,3|4|6),_=>i>=3};
            self.code.push(if target {*rename.get(v).unwrap_or(v)} else {*v});
        }
    }
}

pub fn apply(w:&mut Vec<u32>)->bool {
    if fingerprint(w).to_hex().as_str()!=SOURCE {return false}
    let inst:Vec<_>=instructions(w).collect();
    let mut g=Builder{bound:w[3],code:Vec::new(),constants:Vec::new()};
    let mut owners=HashMap::new();
    let mut colour=Vec::new();
    let mut rest=Vec::new();
    for &a in &inst[464..2067] {
        let op=a[0] as u16;
        let r=a[2];
        let owner=FETCH.iter().position(|&id|id==r).or_else(||a[3..].iter().find_map(|k|owners.get(k).copied()));
        if let Some(lane)=owner && r!=760 {
            owners.insert(r,lane);
            colour.push((lane,a));
        } else if (337..=353).contains(&r) || (op==180 && a[3..]==[353,260])
            || matches!(r,402|437|476|520|534|569)
            || (matches!(op,65|61|80) && FETCH.contains(&(r+match op {65=>3,61=>2,_=>1}))){
            g.code.extend_from_slice(a);
        } else {rest.extend_from_slice(a)}
    }
    let (ok_x,x,xs)=g.axis(167,109,258,267,296,[309,321,313]);
    let (ok_y,y,ys)=g.axis(170,111,261,263,276,[305,301,317]);
    let ok=g.r(167,3,&[ok_x,ok_y]);
    let (fast,slow,merge)=(g.id(),g.id(),g.id());
    emit(&mut g.code,247,&[merge,0]);
    emit(&mut g.code,250,&[ok,fast,slow]);
    emit(&mut g.code,248,&[fast]);
    let mut rename=HashMap::from([(327,g.r(80,6,&[x,y]))]);
    for &(lane,a) in &colour {
        if lane==0 {rename.insert(a[2],g.id());g.remap(a,&rename);}
    }
    let row=g.r(196,1,&[111,165]);
    let index=g.r(128,1,&[109,row]);
    for (plane,value) in PORTS[0].iter().enumerate(){
        let ptr=g.ptr(index,plane);
        emit(&mut g.code,62,&[ptr,rename[value]]);
    }
    let semantics=g.uint(0x108);
    emit(&mut g.code,224,&[175,175,semantics]);
    let rows=ys.map(|v|g.r(196,1,&[v,165]));
    let mut shared=Vec::new();
    for (i,ports) in PORTS.iter().enumerate(){
        let index=g.r(128,1,&[xs[i/3],rows[i%3]]);
        for (plane,&value) in ports.iter().enumerate(){
            let ptr=g.ptr(index,plane);
            shared.push((value,g.r(61,5,&[ptr])));
        }
    }
    emit(&mut g.code,249,&[merge]);
    emit(&mut g.code,248,&[slow]);
    let original=shared.iter().map(|&(id,_)|(id,g.id())).collect();
    for (_,a) in colour {g.remap(a,&original);}
    emit(&mut g.code,249,&[merge]);
    emit(&mut g.code,248,&[merge]);
    for (id,v) in shared {emit(&mut g.code,245,&[5,id,v,fast,original[&id],slow]);}
    let count=g.uint(320);
    let mut out=w[..5].to_vec();
    out[3]=g.bound;
    for a in &inst[..94]{out.extend_from_slice(a)}
    for (v,id) in g.constants{emit(&mut out,43,&[1,id,v])}
    emit(&mut out,28,&[198,5,count]);
    for a in &inst[95..97]{out.extend_from_slice(a)}
    emit(&mut out,32,&[201,4,5]);
    for a in inst[98..363].iter().chain(&inst[365..464]) {out.extend_from_slice(a)}
    out.extend(g.code);
    out.extend(rest);
    for a in &inst[2067..]{out.extend_from_slice(a)}
    if fingerprint(&out).to_hex().as_str()!=TARGET {return false}
    *w=out;
    true
}
