//! Synthetic JS runtime helper names and [`LinkItem`] emitters for 64-bit scalar-pair lowering.

use std::collections::BTreeSet;

use mires_object::item::{ItemMap, JsName, LinkItem, Linkage};
use mires_object::object::ItemKind;

pub const HELPER_HI: &str = "$__mires_i64_hi";
pub const HELPER_OVF: &str = "$__mires_i64_ovf";
pub const HELPER_RL: &str = "$__mires_i64_rl";
pub const HELPER_RH: &str = "$__mires_i64_rh";
pub const HELPER_MUL: &str = "$__mires_i64_mul";
pub const HELPER_MUL_OVF: &str = "$__mires_i64_mul_ovf";
pub const HELPER_DIV: &str = "$__mires_i64_div";
pub const HELPER_DIVREM: &str = "$__mires_i64_divrem";
pub const HELPER_SDIV: &str = "$__mires_i64_sdiv";
pub const HELPER_UDIV: &str = "$__mires_i64_udiv";
pub const HELPER_SREM: &str = "$__mires_i64_srem";
pub const HELPER_UREM: &str = "$__mires_i64_urem";
pub const HELPER_SDIVREM: &str = "$__mires_i64_sdivrem";
pub const HELPER_UDIVREM: &str = "$__mires_i64_udivrem";
pub const HELPER_F2I: &str = "$__mires_i64_f2i";
pub const HELPER_F64_VIEW: &str = "$__mires_i64_f64_view";
pub const HELPER_I32_VIEW: &str = "$__mires_i64_i32_view";
pub const HELPER_F64_TO_BITS: &str = "$__mires_i64_f64_to_bits";
pub const HELPER_BITS_TO_F64: &str = "$__mires_i64_bits_to_f64";
pub const HELPER_U64_F32: &str = "$__mires_u64_f32";
pub const HELPER_I64_F32: &str = "$__mires_i64_f32";

/// All linker helper names that `i64_pair` lowering may reference.
pub const HELPER_NAMES: &[&str] = &[
    HELPER_HI,
    HELPER_OVF,
    HELPER_RL,
    HELPER_RH,
    HELPER_MUL,
    HELPER_MUL_OVF,
    HELPER_DIV,
    HELPER_DIVREM,
    HELPER_SDIV,
    HELPER_UDIV,
    HELPER_SREM,
    HELPER_UREM,
    HELPER_SDIVREM,
    HELPER_UDIVREM,
    HELPER_F2I,
    HELPER_F64_VIEW,
    HELPER_I32_VIEW,
    HELPER_F64_TO_BITS,
    HELPER_BITS_TO_F64,
    HELPER_U64_F32,
    HELPER_I64_F32,
];

/// Returns all helper [`LinkItem`]s needed to satisfy `referenced` (including transitive deps).
pub fn needed_helper_items(
    referenced: &BTreeSet<JsName>,
    existing: &BTreeSet<JsName>,
) -> Vec<LinkItem> {
    let need = expand_needed_helpers(referenced);
    let mut out = Vec::new();
    for &name in HELPER_NAMES {
        if !need.contains(name) || existing.contains(&JsName::new(name.to_owned())) {
            continue;
        }
        let item = static_helper(name, &need, existing)
            .or_else(|| mul_helpers(name))
            .or_else(|| div_rem_helpers(name))
            .or_else(|| float_conv_helpers(name))
            .unwrap_or_else(|| unreachable!("unhandled i64 helper `{name}`"));
        out.push(item);
    }
    out
}

fn expand_needed_helpers(referenced: &BTreeSet<JsName>) -> BTreeSet<&'static str> {
    let mut need: BTreeSet<&'static str> = BTreeSet::new();
    for name in HELPER_NAMES {
        if referenced.contains(&JsName::new((*name).to_owned())) {
            need.insert(*name);
        }
    }
    if need.contains(HELPER_SDIV)
        || need.contains(HELPER_UDIV)
        || need.contains(HELPER_SREM)
        || need.contains(HELPER_UREM)
    {
        need.insert(HELPER_DIV);
    }
    if need.contains(HELPER_SDIVREM) || need.contains(HELPER_UDIVREM) {
        need.insert(HELPER_DIVREM);
    }
    if need.contains(HELPER_MUL)
        || need.contains(HELPER_MUL_OVF)
        || need.contains(HELPER_DIV)
        || need.contains(HELPER_DIVREM)
        || need.contains(HELPER_F2I)
        || need.contains(HELPER_F64_TO_BITS)
    {
        need.insert(HELPER_HI);
    }
    if need.contains(HELPER_DIVREM) {
        need.insert(HELPER_RL);
        need.insert(HELPER_RH);
    }
    if need.contains(HELPER_MUL_OVF) {
        need.insert(HELPER_OVF);
    }
    if need.contains(HELPER_F64_TO_BITS) || need.contains(HELPER_BITS_TO_F64) {
        need.insert(HELPER_F64_VIEW);
        need.insert(HELPER_I32_VIEW);
    }
    if need.contains(HELPER_I32_VIEW) {
        need.insert(HELPER_F64_VIEW);
    }
    need
}

fn synth_i64_item(
    name: &'static str,
    kind: ItemKind,
    refs: &[&'static str],
    js: String,
) -> LinkItem {
    LinkItem {
        js,
        name: JsName::new(name.to_owned()),
        kind,
        refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: "i64 scalar-pair runtime helper".to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn synth_i64_helper(
    name: &'static str,
    refs: &[&'static str],
    params: &str,
    body_js: String,
) -> LinkItem {
    synth_i64_item(
        name,
        ItemKind::Fn,
        refs,
        format!("function {name}({params}){{{body_js}}}\n"),
    )
}

fn active_writers(
    writers: &[&'static str],
    need: &BTreeSet<&'static str>,
    existing: &BTreeSet<JsName>,
) -> Vec<&'static str> {
    writers
        .iter()
        .copied()
        .filter(|w| need.contains(w) && !existing.contains(&JsName::new((*w).to_owned())))
        .collect()
}

fn static_helper(
    name: &'static str,
    need: &BTreeSet<&'static str>,
    existing: &BTreeSet<JsName>,
) -> Option<LinkItem> {
    // Co-locate shared mutable static registers with every active writer function so ESM chunk
    // splitting never separates a writer from its `let` binding (ESM imports are read-only).
    match name {
        HELPER_HI => {
            let writers = active_writers(
                &[
                    HELPER_MUL,
                    HELPER_MUL_OVF,
                    HELPER_DIV,
                    HELPER_DIVREM,
                    HELPER_SDIV,
                    HELPER_UDIV,
                    HELPER_SREM,
                    HELPER_UREM,
                    HELPER_SDIVREM,
                    HELPER_UDIVREM,
                    HELPER_F2I,
                    HELPER_F64_TO_BITS,
                ],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("let {HELPER_HI}=0;\n"),
            ))
        }
        HELPER_OVF => {
            let writers = active_writers(&[HELPER_MUL_OVF], need, existing);
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("let {HELPER_OVF}=false;\n"),
            ))
        }
        HELPER_RL => {
            let writers = active_writers(
                &[HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("let {HELPER_RL}=0;\n"),
            ))
        }
        HELPER_RH => {
            let writers = active_writers(
                &[HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM],
                need,
                existing,
            );
            Some(synth_i64_item(
                name,
                ItemKind::Static,
                &writers,
                format!("let {HELPER_RH}=0;\n"),
            ))
        }
        HELPER_F64_VIEW => Some(synth_i64_item(
            name,
            ItemKind::Static,
            &[],
            format!("const {HELPER_F64_VIEW}=new Float64Array(new ArrayBuffer(8));\n"),
        )),
        HELPER_I32_VIEW => Some(synth_i64_item(
            name,
            ItemKind::Static,
            &[HELPER_F64_VIEW],
            format!("const {HELPER_I32_VIEW}=new Int32Array({HELPER_F64_VIEW}.buffer);\n"),
        )),
        _ => None,
    }
}

fn mul_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_MUL => Some(synth_i64_helper(
            name,
            &[HELPER_HI],
            "a,b,c,d",
            format!(
                "const e=a&65535,f=a>>>16|0,g=c&65535,h=c>>>16|0,i=Math.imul(e,g),\
                 j=(i>>>16|0)+Math.imul(f,g)|0,k=(j&65535)+Math.imul(e,h)|0;\
                 {HELPER_HI}=(Math.imul(b,c)+Math.imul(f,h)|0)+Math.imul(a,d)+(j>>>16)+(k>>>16)|0;\
                 return i&65535|k<<16;"
            ),
        )),
        HELPER_MUL_OVF => Some(synth_i64_helper(
            name,
            &[HELPER_HI, HELPER_OVF],
            "a,b,c,d,e",
            format!(
                "let f=false,g=false,h=a,i=b,j=c,k=d;\
                 if(e){{if(b<0){{f=true;h=-a|0;i=~b+(h===0|0)|0}}if(d<0){{g=true;j=-c|0;k=~d+(j===0|0)|0}}}}\
                 const l=h&65535,m=h>>>16|0,n=j&65535,o=j>>>16|0,p=Math.imul(l,n),\
                 q=(p>>>16|0)+Math.imul(m,n)|0,r=(q&65535)+Math.imul(l,o)|0;\
                 let s=p&65535|r<<16;\
                 const t=(i>>>0)*(j>>>0)+(h>>>0)*(k>>>0)+m*o+(q>>>16)+(r>>>16);\
                 let u=(Math.imul(i,j)+Math.imul(m,o)|0)+Math.imul(h,k)+(q>>>16)+(r>>>16)|0;\
                 const v=i!==0&&k!==0||t>4294967295;\
                 if(e){{const w=f!==g;{HELPER_OVF}=v||(w?u<0&&(s!==0||u!==-2147483648):u<0);\
                 if(w){{s=-s|0;u=~u+(s===0|0)|0}}}}else{{{HELPER_OVF}=v}}\
                 {HELPER_HI}=u;return s;"
            ),
        )),
        _ => None,
    }
}

fn div_rem_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_DIV => Some(div_generic_helper()),
        HELPER_DIVREM => Some(divrem_generic_helper()),
        HELPER_SDIV | HELPER_UDIV | HELPER_SREM | HELPER_UREM => div_specialized_helpers(name),
        HELPER_SDIVREM | HELPER_UDIVREM => divrem_specialized_helpers(name),
        _ => None,
    }
}

fn div_generic_helper() -> LinkItem {
    synth_i64_helper(
        HELPER_DIV,
        &[HELPER_HI],
        "a,b,c,d,e,f",
        format!(
            "if(!e&&(b|d)===0&&c!==0){{const u=a>>>0,v=c>>>0;{HELPER_HI}=0;return f?(u%v)|0:((u/v)>>>0)|0}}\
             if(e&&b===(a>>31)&&d===(c>>31)&&(a!==-2147483648||c!==-1)){{const r=f?(a%c)|0:(a/c)|0;{HELPER_HI}=r>>31;return r}}\
             if(e&&((b+2097152)>>>0)<4194304&&((d+2097152)>>>0)<4194304){{const g=b*4294967296+(a>>>0),h=d*4294967296+(c>>>0),q=Math.trunc(g/h),v=f?g-q*h:q;{HELPER_HI}=Math.floor(v/4294967296)|0;return v|0}}\
             if(!e&&(b>>>0)<2097152&&(d>>>0)<2097152){{const g=(b>>>0)*4294967296+(a>>>0),h=(d>>>0)*4294967296+(c>>>0),q=Math.floor(g/h),v=f?g-q*h:q;{HELPER_HI}=Math.floor(v/4294967296)|0;return v|0}}\
             let g=false,h=false;\
             if(e){{if(b<0){{g=true;a=-a|0;b=~b+(a===0|0)|0}}if(d<0){{h=true;c=-c|0;d=~d+(c===0|0)|0}}}}\
             const i=a>>>0,j=b>>>0,k=c>>>0,l=d>>>0;\
             let m=0,n=0,o=0,p=0;\
             if(l===0){{\
               if(j===0){{if(f)o=i%k;else m=(i/k)>>>0}}\
               else if(k<=2097152){{n=(j/k)>>>0;const q=(j-n*k)*4294967296+i;m=(q/k)>>>0;if(f)o=(q-m*k)>>>0}}\
               else{{n=(j/k)>>>0;const r=j-n*k;let s=Math.floor((r*4294967296+i)/k);if(s>4294967295)s=4294967295;\
                 const t=s*(k&65535),u=s*(k>>>16)+Math.floor(t/65536);let v=((u&65535)*65536+(t&65535))>>>0,w=Math.floor(u/65536);\
                 while(w>r||w===r&&v>i){{s--;if(v<k)w--;v=(v-k)>>>0}}\
                 let x=(i-v)>>>0,y=r-w-(i<v|0);\
                 while(y>0||x>=k){{s++;if(x<k)y--;x=(x-k)>>>0}}\
                 m=s>>>0;o=x}}\
             }}else if(l>j||l===j&&k>i){{o=i;p=j}}\
             else if(j<2097152&&l<2097152){{const q=j*4294967296+i,r=l*4294967296+k,s=Math.floor(q/r);\
               if(f){{const t=q-s*r;p=Math.floor(t/4294967296)>>>0;o=(t-p*4294967296)>>>0}}else m=s>>>0}}\
             else{{const q=j*4294967296+i,r=l*4294967296+k;let s=Math.floor(q/r);if(s>4294967295)s=4294967295;\
               const t=s*(k&65535),u=s*(k>>>16)+Math.floor(t/65536);let v=((u&65535)*65536+(t&65535))>>>0,w=s*l+Math.floor(u/65536);\
               while(w>j||w===j&&v>i){{s--;const z=v<k|0;v=(v-k)>>>0;w-=l+z}}\
               let x=(i-v)>>>0,y=j-w-(i<v|0);\
               while(y>l||y===l&&x>=k){{s++;const z=x<k|0;x=(x-k)>>>0;y-=l+z}}\
               m=s>>>0;o=x;p=y>>>0}}\
             let q=(f?o:m)|0,r=(f?p:n)|0;\
             if(e&&(f?g:g!==h)){{q=-q|0;r=~r+(q===0|0)|0}}\
             {HELPER_HI}=r;return q;"
        ),
    )
}

fn divrem_generic_helper() -> LinkItem {
    synth_i64_helper(
        HELPER_DIVREM,
        &[HELPER_HI, HELPER_RL, HELPER_RH],
        "a,b,c,d,e",
        format!(
            "if(!e&&(b|d)===0&&c!==0){{const u=a>>>0,v=c>>>0,q=(u/v)>>>0;{HELPER_HI}=0;{HELPER_RL}=(u-q*v)|0;{HELPER_RH}=0;return q|0}}\
             if(e&&b===(a>>31)&&d===(c>>31)&&(a!==-2147483648||c!==-1)){{const q=(a/c)|0,r=(a-Math.imul(q,c))|0;{HELPER_HI}=q>>31;{HELPER_RL}=r;{HELPER_RH}=r>>31;return q}}\
             if(e&&((b+2097152)>>>0)<4194304&&((d+2097152)>>>0)<4194304){{const g=b*4294967296+(a>>>0),h=d*4294967296+(c>>>0),q=Math.trunc(g/h),r=g-q*h;{HELPER_HI}=Math.floor(q/4294967296)|0;{HELPER_RL}=r|0;{HELPER_RH}=Math.floor(r/4294967296)|0;return q|0}}\
             if(!e&&(b>>>0)<2097152&&(d>>>0)<2097152){{const g=(b>>>0)*4294967296+(a>>>0),h=(d>>>0)*4294967296+(c>>>0),q=Math.floor(g/h),r=g-q*h;{HELPER_HI}=Math.floor(q/4294967296)|0;{HELPER_RL}=r|0;{HELPER_RH}=Math.floor(r/4294967296)|0;return q|0}}\
             let f=false,g=false;\
             if(e){{if(b<0){{f=true;a=-a|0;b=~b+(a===0|0)|0}}if(d<0){{g=true;c=-c|0;d=~d+(c===0|0)|0}}}}\
             const h=a>>>0,i=b>>>0,j=c>>>0,k=d>>>0;\
             let l=0,m=0,n=0,o=0;\
             if(k===0){{\
               if(i===0){{l=(h/j)>>>0;n=(h-l*j)>>>0}}\
               else if(j<=2097152){{m=(i/j)>>>0;const p=(i-m*j)*4294967296+h;l=(p/j)>>>0;n=(p-l*j)>>>0}}\
               else{{m=(i/j)>>>0;const q=i-m*j;let r=Math.floor((q*4294967296+h)/j);if(r>4294967295)r=4294967295;\
                 const s=r*(j&65535),t=r*(j>>>16)+Math.floor(s/65536);let u=((t&65535)*65536+(s&65535))>>>0,v=Math.floor(t/65536);\
                 while(v>q||v===q&&u>h){{r--;if(u<j)v--;u=(u-j)>>>0}}\
                 let w=(h-u)>>>0,x=q-v-(h<u|0);\
                 while(x>0||w>=j){{r++;if(w<j)x--;w=(w-j)>>>0}}\
                 l=r>>>0;n=w}}\
             }}else if(k>i||k===i&&j>h){{n=h;o=i}}\
             else if(i<2097152&&k<2097152){{const p=i*4294967296+h,q=k*4294967296+j,r=Math.floor(p/q);l=r>>>0;const s=p-r*q;o=Math.floor(s/4294967296)>>>0;n=(s-o*4294967296)>>>0}}\
             else{{const p=i*4294967296+h,q=k*4294967296+j;let r=Math.floor(p/q);if(r>4294967295)r=4294967295;\
               const s=r*(j&65535),t=r*(j>>>16)+Math.floor(s/65536);let u=((t&65535)*65536+(s&65535))>>>0,v=r*k+Math.floor(t/65536);\
               while(v>i||v===i&&u>h){{r--;const y=u<j|0;u=(u-j)>>>0;v-=k+y}}\
               let w=(h-u)>>>0,x=i-v-(h<u|0);\
               while(x>k||x===k&&w>=j){{r++;const y=w<j|0;w=(w-j)>>>0;x-=k+y}}\
               l=r>>>0;n=w;o=x>>>0}}\
             let p=l|0,q=m|0,r=n|0,s=o|0;\
             if(e){{if(f!==g){{p=-p|0;q=~q+(p===0|0)|0}}if(f){{r=-r|0;s=~s+(r===0|0)|0}}}}\
             {HELPER_HI}=q;{HELPER_RL}=r;{HELPER_RH}=s;return p;"
        ),
    )
}

fn div_specialized_helpers(name: &'static str) -> Option<LinkItem> {
    let body = match name {
        HELPER_SDIV => format!(
            "if(d===0&&c>0&&c<=2097152){{const m=b>>31,e=(a^m)-m|0,f=((b^m)+((e===0|0)&m))>>>0,g=1/c;let h=f*g|0,i=f-Math.imul(h,c)|0;if(i<0){{h=h-1|0;i=i+c|0}}else if(i>=c){{h=h+1|0;i=i-c|0}}const j=i*4294967296+(e>>>0);let k=j*g|0;const l=e-Math.imul(k,c)|0;if(l<0)k=k-1|0;else if(l>=c)k=k+1|0;const n=(k^m)-m|0;{HELPER_HI}=(h^m)+((n===0|0)&m)|0;return n}}\
             if(b===(a>>31)&&d===(c>>31)&&(a!==-2147483648||c!==-1)){{const q=(a/c)|0;{HELPER_HI}=q>>31;return q}}\
             return {HELPER_DIV}(a,b,c,d,true,false);"
        ),
        HELPER_UDIV => format!(
            "if(d===0&&c!==0){{const v=c>>>0;if(b===0){{{HELPER_HI}=0;return((a>>>0)/v)|0}}if(v<=2097152){{const g=1/v,h=b>>>0;let i=h*g|0,j=h-Math.imul(i,v)|0;if(j<0){{i=i-1|0;j=j+v|0}}else if(j>=v){{i=i+1|0;j=j-v|0}}const k=j*4294967296+(a>>>0);let l=k*g|0;const m=a-Math.imul(l,v)|0;if(m<0)l=l-1|0;else if(m>=v)l=l+1|0;{HELPER_HI}=i;return l}}}}\
             return {HELPER_DIV}(a,b,c,d,false,false);"
        ),
        HELPER_SREM => format!(
            "if(d===0&&c>0&&c<=2097152){{const m=b>>31,e=(a^m)-m|0,f=((b^m)+((e===0|0)&m))>>>0,g=1/c,h=f*g|0;let i=f-Math.imul(h,c)|0;if(i<0)i=i+c|0;else if(i>=c)i=i-c|0;const j=i*4294967296+(e>>>0),k=j*g|0;let l=e-Math.imul(k,c)|0;if(l<0)l=l+c|0;else if(l>=c)l=l-c|0;const n=(l^m)-m|0;{HELPER_HI}=n>>31;return n}}\
             if(b===(a>>31)&&d===(c>>31)&&(a!==-2147483648||c!==-1)){{const r=(a%c)|0;{HELPER_HI}=r>>31;return r}}\
             return {HELPER_DIV}(a,b,c,d,true,true);"
        ),
        HELPER_UREM => format!(
            "if(d===0&&c!==0){{const v=c>>>0;if(b===0){{{HELPER_HI}=0;return((a>>>0)%v)|0}}if(v<=2097152){{const g=1/v,h=b>>>0,i=h*g|0;let j=h-Math.imul(i,v)|0;if(j<0)j=j+v|0;else if(j>=v)j=j-v|0;const k=j*4294967296+(a>>>0),l=k*g|0;let m=a-Math.imul(l,v)|0;if(m<0)m=m+v|0;else if(m>=v)m=m-v|0;{HELPER_HI}=0;return m}}}}\
             return {HELPER_DIV}(a,b,c,d,false,true);"
        ),
        _ => return None,
    };
    Some(synth_i64_helper(
        name,
        &[HELPER_HI, HELPER_DIV],
        "a,b,c,d",
        body,
    ))
}

fn divrem_specialized_helpers(name: &'static str) -> Option<LinkItem> {
    let body = match name {
        HELPER_SDIVREM => format!(
            "if(d===0&&c>0&&c<=2097152){{const m=b>>31,e=(a^m)-m|0,f=((b^m)+((e===0|0)&m))>>>0,g=1/c;let h=f*g|0,i=f-Math.imul(h,c)|0;if(i<0){{h=h-1|0;i=i+c|0}}else if(i>=c){{h=h+1|0;i=i-c|0}}const j=i*4294967296+(e>>>0);let k=j*g|0,l=e-Math.imul(k,c)|0;if(l<0){{k=k-1|0;l=l+c|0}}else if(l>=c){{k=k+1|0;l=l-c|0}}const n=(l^m)-m|0,o=(k^m)-m|0;{HELPER_HI}=(h^m)+((o===0|0)&m)|0;{HELPER_RL}=n;{HELPER_RH}=n>>31;return o}}\
             if(b===(a>>31)&&d===(c>>31)&&(a!==-2147483648||c!==-1)){{const q=(a/c)|0,r=(a-Math.imul(q,c))|0;{HELPER_HI}=q>>31;{HELPER_RL}=r;{HELPER_RH}=r>>31;return q}}\
             return {HELPER_DIVREM}(a,b,c,d,true);"
        ),
        HELPER_UDIVREM => format!(
            "if(d===0&&c!==0){{const v=c>>>0;if((v&(v-1))===0){{const s=31-Math.clz32(v);{HELPER_RL}=a&(v-1);{HELPER_RH}=0;{HELPER_HI}=(b>>>s)|0;return s===0?a|0:(a>>>s)|(b<<(32-s))}}if(b===0){{const u=a>>>0,q=(u/v)>>>0;{HELPER_HI}=0;{HELPER_RL}=(u-q*v)|0;{HELPER_RH}=0;return q|0}}if(v<=2097152){{const g=1/v,h=b>>>0;let i=h*g|0,j=h-Math.imul(i,v)|0;if(j<0){{i=i-1|0;j=j+v|0}}else if(j>=v){{i=i+1|0;j=j-v|0}}const k=j*4294967296+(a>>>0);let l=k*g|0,m=a-Math.imul(l,v)|0;if(m<0){{l=l-1|0;m=m+v|0}}else if(m>=v){{l=l+1|0;m=m-v|0}}{HELPER_HI}=i;{HELPER_RL}=m;{HELPER_RH}=0;return l}}}}\
             return {HELPER_DIVREM}(a,b,c,d,false);"
        ),
        _ => return None,
    };
    Some(synth_i64_helper(
        name,
        &[HELPER_HI, HELPER_RL, HELPER_RH, HELPER_DIVREM],
        "a,b,c,d",
        body,
    ))
}

fn float_conv_helpers(name: &'static str) -> Option<LinkItem> {
    match name {
        HELPER_F2I => Some(synth_i64_helper(
            name,
            &[HELPER_HI],
            "a,b",
            format!(
                "if(Number.isNaN(a)){{{HELPER_HI}=0;return 0}}\
                 if(b){{if(a<=-9223372036854775808){{{HELPER_HI}=-2147483648;return 0}}if(a>=9223372036854775808){{{HELPER_HI}=2147483647;return -1}}}}\
                 else{{if(a<=0){{{HELPER_HI}=0;return 0}}if(a>=18446744073709551616){{{HELPER_HI}=-1;return -1}}}}\
                 const t=Math.trunc(a),h=Math.floor(t/4294967296)|0;{HELPER_HI}=h;return(t-(b?h:h>>>0)*4294967296)|0;"
            ),
        )),
        HELPER_F64_TO_BITS => Some(synth_i64_helper(
            name,
            &[HELPER_HI, HELPER_F64_VIEW, HELPER_I32_VIEW],
            "a",
            format!(
                "{HELPER_F64_VIEW}[0]=a;{HELPER_HI}={HELPER_I32_VIEW}[1];return {HELPER_I32_VIEW}[0];"
            ),
        )),
        HELPER_BITS_TO_F64 => Some(synth_i64_helper(
            name,
            &[HELPER_F64_VIEW, HELPER_I32_VIEW],
            "a,b",
            format!(
                "{HELPER_I32_VIEW}[0]=a;{HELPER_I32_VIEW}[1]=b;return {HELPER_F64_VIEW}[0];"
            ),
        )),
        HELPER_U64_F32 => Some(synth_i64_helper(
            name,
            &[],
            "a,b",
            "const h=b>>>0,l=h>=2097152?((a&-4096)|((a&4095)!==0?2048:0))>>>0:a>>>0;return Math.fround(h*4294967296+l);"
                .to_owned(),
        )),
        HELPER_I64_F32 => Some(synth_i64_helper(
            name,
            &[],
            "a,b",
            "const h=b|0,l=(((h+2097152)|0)>>>0)>=4194304?((a&-4096)|((a&4095)!==0?2048:0))>>>0:a>>>0;return Math.fround(h*4294967296+l);"
                .to_owned(),
        )),
        _ => None,
    }
}

/// Concatenated JS text of all helper items, for standalone unit-test harnesses.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "standalone helper preamble used by unit-test harnesses"
    )
)]
pub fn helper_preamble_js() -> String {
    let all: BTreeSet<JsName> = HELPER_NAMES
        .iter()
        .map(|n| JsName::new((*n).to_owned()))
        .collect();
    let mut out = String::new();
    for item in needed_helper_items(&all, &BTreeSet::new()) {
        out.push_str(&item.js);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesized_i64_helpers_are_compact_single_line_es2018() {
        let all: BTreeSet<JsName> = HELPER_NAMES
            .iter()
            .map(|n| JsName::new((*n).to_owned()))
            .collect();
        let items = needed_helper_items(&all, &BTreeSet::new());
        assert_eq!(items.len(), HELPER_NAMES.len());
        for item in &items {
            assert!(
                !item.js.starts_with('\n'),
                "{} must not have leading blank line: {:?}",
                item.name.as_str(),
                item.js
            );
            assert_eq!(
                item.js.lines().count(),
                1,
                "{} must emit as a single compact line: {:?}",
                item.name.as_str(),
                item.js
            );
            assert!(
                !item.js.contains("BigInt") && !item.js.contains("??") && !item.js.contains("?."),
                "{} must stay ES2018-compatible without BigInt: {:?}",
                item.name.as_str(),
                item.js
            );
        }
    }
}
