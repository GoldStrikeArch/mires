//! Direct-DOM island runtime for release `mires-react` builds.
//!
//! Eligible components mount a React 19 shell element once and perform subsequent updates directly
//! on real DOM nodes via a fixed-layout controller array (`DomCtrl`), batched island-hosted
//! `use_state`, dirty-checked React-parity patchers, and an LIS-backed keyed list reconciler
//! (`DomKeyedList`).

use alloc::string::String;
use core::marker::PhantomData;
use core::ops::Deref;

#[cfg(mires)]
use mires::js_bindings;
#[cfg(not(mires))]
use mires::HostHandle;
use mires::{HostBox, JsFn, JsString, JsValue};

use crate::element::{Element, NumOrStr};
use crate::hooks::{State, StateSetter};
use crate::memo_cache::MemoCache;

#[cfg(not(mires))]
#[inline(always)]
fn host_stub_value() -> JsValue {
    HostHandle::__host_stub(0).as_value()
}

// ---------------------------------------------------------------------------------------------
// 1. Compile-time text eligibility probe (2-tier Deref chain)
// ---------------------------------------------------------------------------------------------

/// Compile-time boolean carrier used by Direct-DOM eligibility probes.
pub trait DomTextBool {
    const VALUE: bool;
}

/// Compile-time `true` marker for Direct-DOM eligibility probes.
pub struct DomTrue;

impl DomTextBool for DomTrue {
    const VALUE: bool = true;
}

/// Compile-time `false` marker for Direct-DOM eligibility probes.
pub struct DomFalse;

impl DomTextBool for DomFalse {
    const VALUE: bool = false;
}

/// Conjunction of two [`DomTextBool`] markers (`A::VALUE && B::VALUE`).
pub struct DomPair<A, B>(pub A, pub B);

impl<A: DomTextBool, B: DomTextBool> DomTextBool for DomPair<A, B> {
    const VALUE: bool = A::VALUE && B::VALUE;
}

/// Rust child types that always render as plain DOM text nodes (never React elements or arrays).
pub trait DomTextValue: Sized {
    /// Converts `self` into the JS primitive passed to [`dom_patch_text`].
    fn into_dom_text(self) -> JsValue;
}

impl DomTextValue for &str {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        JsValue::erase(self)
    }
}

impl DomTextValue for String {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl DomTextValue for &String {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        JsValue::erase(self.as_str())
    }
}

impl DomTextValue for JsString {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        self.as_value()
    }
}

impl DomTextValue for NumOrStr {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        self.as_value()
    }
}

impl DomTextValue for bool {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        JsValue::erase("")
    }
}

impl DomTextValue for () {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        JsValue::erase("")
    }
}

macro_rules! impl_dom_text_number {
    ($($ty:ty),* $(,)?) => {
        $(
            impl DomTextValue for $ty {
                #[inline(always)]
                fn into_dom_text(self) -> JsValue {
                    JsValue::erase(self)
                }
            }
        )*
    };
}

impl_dom_text_number!(i8, i16, i32, isize, u8, u16, u32, usize, f32, f64);

macro_rules! impl_dom_text_bigint {
    ($($ty:ty),* $(,)?) => {
        $(
            impl DomTextValue for $ty {
                #[inline(always)]
                fn into_dom_text(self) -> JsValue {
                    JsString::from_host(self).as_value()
                }
            }
        )*
    };
}

impl_dom_text_bigint!(i64, u64);

impl<T: DomTextValue> DomTextValue for Option<T> {
    #[inline(always)]
    fn into_dom_text(self) -> JsValue {
        match self {
            Some(v) => v.into_dom_text(),
            None => JsValue::erase(""),
        }
    }
}

/// Fallback tier of [`DomTextProbe`] selected via `Deref` when `T: !DomTextValue`.
#[repr(transparent)]
pub struct DomTextFallback<T>(PhantomData<fn() -> T>);

impl<T> DomTextFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn marker(&self) -> DomFalse {
        DomFalse
    }

    #[inline(always)]
    #[must_use]
    pub fn to_dom_text(&self, _val: T) -> JsValue {
        unreachable!("invariant: non-text child reached Direct-DOM text patch")
    }
}

/// 2-tier Deref-chain probe determining at compile time whether a child expression of type `T`
/// renders purely as DOM text.
#[repr(transparent)]
pub struct DomTextProbe<T>(DomTextFallback<T>);

impl<T> Deref for DomTextProbe<T> {
    type Target = DomTextFallback<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: DomTextValue> DomTextProbe<T> {
    #[inline(always)]
    #[must_use]
    pub fn marker(&self) -> DomTrue {
        DomTrue
    }

    #[inline(always)]
    #[must_use]
    pub fn to_dom_text(&self, val: T) -> JsValue {
        val.into_dom_text()
    }
}

/// Constructs a [`DomTextProbe`] inferred from a reference to a child expression without moving it.
#[inline(always)]
#[must_use]
pub fn dom_text_probe<T>(_: &T) -> DomTextProbe<T> {
    DomTextProbe(DomTextFallback(PhantomData))
}

/// Evaluates the compile-time [`DomTextBool`] produced by a dead probe closure without running it.
#[inline(always)]
#[must_use]
pub fn eval_dom_probe<B: DomTextBool, F: FnOnce() -> B>(_f: F) -> bool {
    B::VALUE
}

// ---------------------------------------------------------------------------------------------
// 2. Stateful child props storage probe (2-tier Deref chain)
// ---------------------------------------------------------------------------------------------

/// Fallback tier of [`DomPropsProbe`] selected via `Deref` when `T` is not `Clone + 'static`.
#[repr(transparent)]
pub struct DomPropsFallback<T>(PhantomData<fn() -> T>);

impl<T> DomPropsFallback<T> {
    #[inline(always)]
    #[must_use]
    pub fn marker(&self) -> DomFalse {
        DomFalse
    }

    #[inline(always)]
    pub fn store(&self, _ctrl: DomCtrl, _props: T) {
        unreachable!("invariant: non-Clone props on stateful Direct-DOM child")
    }

    #[inline(always)]
    #[must_use]
    pub fn load(&self, _ctrl: DomCtrl) -> T {
        unreachable!("invariant: non-Clone props on stateful Direct-DOM child")
    }
}

/// 2-tier Deref-chain probe checking at compile time whether child props `T` can be stored in
/// [`DomCtrl`] via [`HostBox`] (`T: Clone + 'static`).
#[repr(transparent)]
pub struct DomPropsProbe<T>(DomPropsFallback<T>);

impl<T> Deref for DomPropsProbe<T> {
    type Target = DomPropsFallback<T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: Clone + 'static> DomPropsProbe<T> {
    #[inline(always)]
    #[must_use]
    pub fn marker(&self) -> DomTrue {
        DomTrue
    }

    #[inline(always)]
    pub fn store(&self, ctrl: DomCtrl, props: T) {
        #[cfg(mires)]
        {
            ctrl.set_props(HostBox::new(props).as_value());
        }
        #[cfg(not(mires))]
        {
            let _ = (ctrl, props);
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn load(&self, ctrl: DomCtrl) -> T {
        #[cfg(mires)]
        {
            HostBox::<T>::from_value_unchecked(ctrl.props()).get_cloned()
        }
        #[cfg(not(mires))]
        {
            let _ = ctrl;
            panic!("DomPropsProbe::load is only available on the mires JS target")
        }
    }
}

/// Constructs a [`DomPropsProbe`] inferred from a reference to `props`.
#[inline(always)]
#[must_use]
pub fn dom_props_probe<T>(_: &T) -> DomPropsProbe<T> {
    DomPropsProbe(DomPropsFallback(PhantomData))
}

/// Constructs a [`DomPropsProbe`] for an explicit props type `T`.
#[inline(always)]
#[must_use]
pub const fn dom_props_probe_ty<T>() -> DomPropsProbe<T> {
    DomPropsProbe(DomPropsFallback(PhantomData))
}

// ---------------------------------------------------------------------------------------------
// 3. Capability detection
// ---------------------------------------------------------------------------------------------

/// Returns `true` in release `mires` browser/DOM environments where Direct-DOM islands can mount
/// using `<template>` cloning, and `false` in debug builds, SSR passes, native tests, or non-DOM
/// runtimes.
///
/// Enabling the opt-in `browser-dom-only` Cargo feature asserts a browser DOM environment without
/// SSR so release `mires` builds fold this check to `true` at compile time and dead-code-eliminate
/// VDOM fallbacks.
#[inline(always)]
#[must_use]
pub fn dom_island_available() -> bool {
    #[cfg(all(mires, not(debug_assertions), feature = "browser-dom-only"))]
    {
        true
    }
    #[cfg(all(mires, not(debug_assertions), not(feature = "browser-dom-only")))]
    {
        if crate::ssr::is_ssr_active() {
            return false;
        }
        mires::js_once(|| -> bool {
            mires::js!(
                r#"(function(){var o="object",f="function",d=typeof document===o?document:null;if(!d||typeof d.createElement!==f||typeof d.createTextNode!==f||typeof d.createElementNS!==f)return false;try{var t=d.createElement("template"),c=t&&t.content;return typeof t===o&&typeof c===o&&c!==null&&typeof c.cloneNode===f}catch(e){return false}})()"#
            )
            .is_truthy()
        })
    }
    #[cfg(not(all(mires, not(debug_assertions))))]
    {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// Low-level JS bindings & pure JS runtime helpers (`cfg(mires)` only)
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
js_bindings! {
    #[js(method = "call")]
    fn js_call1(func: JsValue, this_arg: JsValue, a0: JsValue) -> JsValue;

    #[js(method = "call")]
    fn js_call3(
        func: JsValue,
        this_arg: JsValue,
        a0: JsValue,
        a1: JsValue,
        a2: JsValue,
    ) -> JsValue;

    #[js(method = "call")]
    fn js_call5(
        func: JsValue,
        this_arg: JsValue,
        a0: JsValue,
        a1: JsValue,
        a2: JsValue,
        a3: JsValue,
        a4: JsValue,
    ) -> JsValue;

    #[js(method = "b")]
    fn rt_batch_begin(rt: JsValue);

    #[js(method = "e")]
    fn rt_batch_end(rt: JsValue);

    #[js(method = "s")]
    fn rt_batch_make_state(rt: JsValue, ctrl: JsValue, init_box: JsValue) -> JsValue;

    #[js(method = "v")]
    fn rt_batch_bind_event(
        rt: JsValue,
        ctrl: JsValue,
        el: JsValue,
        react_name: &str,
        slot_idx: u32,
    );

    #[js(method = "r")]
    fn rt_batch_bind_row_event(
        rt: JsValue,
        el: JsValue,
        react_name: &str,
        entry: JsValue,
        handler_slot: u32,
        cleanups: JsValue,
    );

    #[js(method = "l")]
    fn rt_batch_cleanup_list(rt: JsValue, cleanups: JsValue);

    #[js(method = "u")]
    fn rt_batch_unmount_finish(rt: JsValue, ctrl: JsValue);

    #[js(method = "k")]
    fn rt_ctrl_new(rt: JsValue, cache_size: u32, sentinel: JsValue) -> JsValue;

    #[js(method = "w")]
    fn rt_list_make(rt: JsValue, parent: JsValue, anchor: JsValue) -> JsValue;

    #[js(method = "b")]
    fn rt_list_begin(rt: JsValue, list: JsValue);

    #[js(method = "g")]
    fn rt_list_get(rt: JsValue, list: JsValue, key: JsValue) -> JsValue;

    #[js(method = "h")]
    fn rt_list_hit(rt: JsValue, list: JsValue, key: JsValue, entry: JsValue);

    #[js(method = "n")]
    fn rt_list_new(rt: JsValue, list: JsValue, key: JsValue, entry: JsValue);

    #[js(method = "c")]
    fn rt_list_commit(rt: JsValue, list: JsValue, unmount_fn: JsValue);

    #[js(method = "x")]
    fn rt_list_clear(rt: JsValue, list: JsValue, unmount_fn: JsValue);

    #[js(method = "u")]
    fn rt_list_unmount(rt: JsValue, list: JsValue, unmount_fn: JsValue);

    #[js(method = "n")]
    fn rt_if_new(rt: JsValue, parent: JsValue, end_anchor: JsValue) -> JsValue;

    #[js(method = "s")]
    fn rt_if_set(rt: JsValue, slot: JsValue, branch_idx: i32, state: JsValue, nodes: JsValue);

    #[js(method = "c")]
    fn rt_if_clear(rt: JsValue, slot: JsValue, unmount_fn: JsValue);

    #[js(method = "u")]
    fn rt_if_unmount(rt: JsValue, slot: JsValue, unmount_fn: JsValue);

    #[js(call = "document.createElement", global)]
    fn raw_create_element(tag: &str) -> JsValue;

    #[js(call = "document.createElementNS", global)]
    fn raw_create_element_ns(ns: &str, tag: &str) -> JsValue;

    #[js(call = "document.createTextNode", global)]
    fn raw_create_text_node(text: &str) -> JsValue;

    #[js(get = "content")]
    fn raw_template_content(tmpl: JsValue) -> JsValue;

    #[js(method = "cloneNode")]
    fn raw_clone_node(node: JsValue, deep: bool) -> JsValue;

    #[js(get = "firstChild")]
    fn raw_first_child(node: JsValue) -> JsValue;

    #[js(get = "nextSibling")]
    fn raw_next_sibling(node: JsValue) -> JsValue;

    #[js(method = "appendChild")]
    fn raw_append_child(parent: JsValue, child: JsValue) -> JsValue;

    #[js(method = "insertBefore")]
    fn raw_insert_before(parent: JsValue, new_node: JsValue, ref_node: JsValue) -> JsValue;

    #[js(method = "replaceChild")]
    fn raw_replace_child(parent: JsValue, new_node: JsValue, old_node: JsValue) -> JsValue;

    #[js(method = "setAttribute")]
    fn raw_set_attribute(el: JsValue, name: &str, val: JsValue);

    #[js(method = "removeAttribute")]
    fn raw_remove_attribute(el: JsValue, name: &str);
}

/// Pure JS batching, island `use_state`, and event-binding singleton (does not touch `document`).
///
/// Method table: `b` begin, `e` end, `s` makeStateEntry, `v` bindEvent, `r` bindRowEvent,
/// `l` cleanupList, `u` unmountFinish, `k` makeCtrl.
#[cfg(mires)]
#[inline(always)]
fn batch_rt() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var d=0,f=0,q=[],w=[],m=Object.create(null);
m.onDoubleClick="dblclick";
function dr(){if(f)return;f=1;var a=null,i=0;try{while(q.length>0){a=q;q=w;w=a;for(i=0;i<a.length;i++){var c=a[i];c[2]=0;if(c[1]&&c[10])c[10]()}a.length=0;a=null}}finally{if(a!==null){for(var k=i;k<a.length;k++)a[k][2]=0;a.length=0}for(var j=0;j<q.length;j++)q[j][2]=0;q.length=0;f=0}}
function b(){d++}
function e(){if(--d===0)dr()}
function s(c,v){var p=[v,null];p[1]=function(a){var n=typeof a==="function"?a(p[0]):a;if(!Object.is(n,p[0])){p[0]=n;if(!c[2]){c[2]=1;q.push(c);if(d===0&&!f)dr()}}};return p}
function ev(el,n){if(n==="onChange"){var t=el.tagName;return t==="SELECT"||(t==="INPUT"&&(el.type==="checkbox"||el.type==="radio"))?"change":"input"}var k=m[n];return k!==undefined?k:(m[n]=n.slice(2).toLowerCase())}
function r(el,n,en,i,cl){var t=ev(el,n),fn=function(x){var h=en[i];if(typeof h==="function"){b();try{h(x)}finally{e()}}};el.addEventListener(t,fn);cl.push([el,t,fn])}
function v(c,el,n,i){r(el,n,c[7],i,c[8])}
function l(cl){if(!cl)return;for(var i=0,n=cl.length;i<n;i++){var x=cl[i];x[0].removeEventListener(x[1],x[2])}cl.length=0}
function u(c){c[1]=0;l(c[8])}
function k(n,s){return [null,1,0,1,n?new Array(n).fill(s):null,[],[],[],[],void 0,null,null,null,null]}
return {b,e,s,v,r,l,u,k}
})()"#
        )
    })
}

/// Pure JS helper creating cached React `useLayoutEffect` callbacks for a root island controller.
#[cfg(mires)]
#[inline(always)]
fn shell_effects_fn() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(c,r,m,p,u){c[12]=function(){var h=r.current;if(h&&h.nodeType===1&&typeof h.appendChild==="function"){c[0]=h;c[1]=1;c[3]=0;m(h);p();return function(){c[1]=0;try{u()}finally{c[0]=null}}}};c[13]=function(){if(c[1]&&c[3]){c[3]=0;p()}}})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn empty_deps_arr() -> JsValue {
    mires::js_init(|| mires::js_arr0())
}

#[cfg(mires)]
#[inline(always)]
fn template_html_fn() -> JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(function(h){var t=document.createElement("template");t.innerHTML=h;return t})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn template_svg_fn() -> JsValue {
    mires::js_once(|| {
        mires::js!(
            r#"(function(s){var t=document.createElement("template");t.innerHTML="<svg>"+s+"</svg>";return t.content.firstChild.firstChild})"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn patch_bool_attr_fn() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var m=Object.create(null),a="disabled checked selected readOnly required multiple hidden open autofocus muted loop controls autoplay noValidate reversed inert default defer async".split(" ");
for(var i=0;i<a.length;i++)m[a[i]]=a[i];
m.readonly="readOnly";m.autoFocus="autofocus";m.autoPlay="autoplay";m.novalidate="noValidate";m.ismap="isMap";m.allowfullscreen="allowFullscreen";
return function(e,n,x){var b=!!x;if(b)e.setAttribute(n,"");else e.removeAttribute(n);var k=m[n];if(k!==undefined&&typeof e[k]==="boolean"&&e[k]!==b)e[k]=b}
})()"#
        )
    })
}

#[cfg(mires)]
#[inline(always)]
fn patch_style_fn() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
var u=Object.create(null),a="animationIterationCount aspectRatio borderImageOutset borderImageSlice borderImageWidth boxFlex boxFlexGroup boxOrdinalGroup columnCount columns flex flexGrow flexPositive flexShrink flexNegative flexOrder gridArea gridRow gridRowEnd gridRowSpan gridRowStart gridColumn gridColumnEnd gridColumnSpan gridColumnStart fontWeight lineClamp lineHeight opacity order orphans scale tabSize widows zIndex zoom fillOpacity floodOpacity stopOpacity strokeDasharray strokeDashoffset strokeMiterlimit strokeOpacity strokeWidth".split(" ");
for(var i=0;i<a.length;i++)u[a[i]]=1;
var H=Object.prototype.hasOwnProperty;
function clr(s,k){if(k.indexOf("--")===0)s.removeProperty(k);else s[k==="float"?"cssFloat":k]=""}
return function(e,p,n){var s=e.style,hp=p!==null&&typeof p==="object",hn=n!==null&&typeof n==="object",i,ks,k,v,c,w;if(hp){ks=Object.keys(p);for(i=0;i<ks.length;i++){k=ks[i];if(!hn||!H.call(n,k))clr(s,k)}}if(hn){ks=Object.keys(n);for(i=0;i<ks.length;i++){k=ks[i];v=n[k];if(hp&&H.call(p,k)&&p[k]===v)continue;c=k.indexOf("--")===0;if(v===null||v===undefined||typeof v==="boolean"||v==="")clr(s,k);else{w=typeof v==="number"&&!c&&!u[k]?v+"px":""+v;if(c)s.setProperty(k,w);else s[k==="float"?"cssFloat":k]=w}}}}
})()"#
        )
    })
}

/// Pure JS conditional branch (`RsxChild::If`) runtime (does not touch `document` at init time).
///
/// Method table: `n` newSlot, `s` setBranch, `c` clearBranch, `u` unmountBranch.
///
/// Layout of `slot`:
/// - `0`: `parent` (DOM Element)
/// - `1`: `end_anchor` (DOM Node or `null`)
/// - `2`: `branch_idx` (`i32`, `-1` when no branch is mounted)
/// - `3`: `state` (`JsValue`, `null` when no branch is mounted)
/// - `4`: `nodes` (`Array<Node> | null`, `null` when no branch is mounted)
#[cfg(mires)]
#[inline(always)]
fn dom_if_rt() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
function n(p,a){return [p,a,-1,null,null]}
function s(sl,bi,st,nd){var p=sl[0],an=sl[1],len=nd?nd.length:0,i;if(len>8){var f=(p.ownerDocument||document).createDocumentFragment();for(i=0;i<len;i++){var x=nd[i];if(x)f.appendChild(x)}p.insertBefore(f,an)}else if(len>0){for(i=0;i<len;i++){var y=nd[i];if(y)p.insertBefore(y,an)}}sl[2]=bi;sl[3]=st;sl[4]=nd}
function c(sl,uf){if(sl[2]===-1)return;var p=sl[0],st=sl[3],nd=sl[4];if(nd){for(var i=0,len=nd.length;i<len;i++){var x=nd[i];if(x&&x.parentNode===p)p.removeChild(x)}}sl[2]=-1;sl[3]=null;sl[4]=null;if(typeof uf==="function")uf(st)}
function u(sl,uf){if(sl[2]===-1)return;var st=sl[3];sl[2]=-1;sl[3]=null;sl[4]=null;if(typeof uf==="function")uf(st)}
return {n,s,c,u}
})()"#
        )
    })
}

/// Pure JS keyed DOM list reconciler runtime (does not touch `document` at init time).
///
/// Method table: `w` makeList, `b` begin, `g` getExisting, `h` recordHit, `n` recordNew, `c` commit,
/// `x` clearIfNonEmpty, `u` unmountAll.
///
/// Layout of `list`:
/// - `0`: `parent` (DOM Element)
/// - `1`: `anchor` (DOM Node or `null`)
/// - `2`: `denseEntries` (`Array<entry>`)
/// - `3`: `denseGen` (`Array<i32>`, always packed/zero-filled to prevent prototype leakage)
/// - `4`: `map` (`Map<key, [entry, gen]> | null`)
/// - `5`: `gen` (active generation integer)
/// - `6`: `prev` (`Array<entry>`, committed DOM order)
/// - `7`: `cur` (`Array<entry>`, pass-in-progress)
/// - `8`: `prevKeys` (`Array<key>`)
/// - `9`: `curKeys` (`Array<key>`)
/// - `10`: `prevGen` (previous render's generation integer)
#[cfg(mires)]
#[inline(always)]
fn keyed_list_rt() -> JsValue {
    mires::js_init(|| {
        mires::js!(
            r#"(function(){
function dk(k){return typeof k==="number"&&k>=0&&k<4096&&(k|0)===k}
function sw(l,pv,cu,pk,ck){l[6]=cu;l[7]=pv;l[8]=ck;l[9]=pk;pv.length=0;pk.length=0}
function ins(p,cu,a,z,rf){var i;if(z-a>8){var f=(p.ownerDocument||document).createDocumentFragment();for(i=a;i<z;i++)f.appendChild(cu[i][0]);p.insertBefore(f,rf)}else{for(i=a;i<z;i++)p.insertBefore(cu[i][0],rf)}}
function b(l){var pg=l[5],gn=(pg+1)|0;if(gn<=0){var pv=l[6],pk=l[8],dg=l[3],m=l[4],i;for(i=0;i<dg.length;i++)dg[i]=0;for(i=0;i<pv.length;i++){var k=pk[i];if(dk(k))dg[k|0]=1;else if(m!==null){var bx=m.get(k);if(bx!==undefined)bx[1]=1}}pg=1;gn=2}l[10]=pg;l[5]=gn;l[7].length=0;l[9].length=0}
function g(l,k){var pg=l[10];if(pg===0)return undefined;if(dk(k)){var i=k|0,dg=l[3];return i<dg.length&&dg[i]===pg?l[2][i]:undefined}var m=l[4];if(m===null)return undefined;var bx=m.get(k);return bx!==undefined&&bx[1]===pg?bx[0]:undefined}
function r(l,k,e){var gn=l[5];if(dk(k)){var i=k|0,dg=l[3],de=l[2];while(dg.length<=i){dg.push(0);de.push(undefined)}if(dg[i]!==gn){de[i]=e;dg[i]=gn}}else{var m=l[4];if(m===null){m=new Map();l[4]=m}var bx=m.get(k);if(bx===undefined)m.set(k,[e,gn]);else if(bx[1]!==gn){bx[0]=e;bx[1]=gn}}l[7].push(e);l[9].push(k)}
function c(l,uf){
var p=l[0],an=l[1],de=l[2],dg=l[3],m=l[4],gn=l[5],pv=l[6],cu=l[7],pk=l[8],ck=l[9],pL=pv.length,cL=cu.length,hu=typeof uf==="function",i;
if(pL===0){ins(p,cu,0,cL,an);sw(l,pv,cu,pk,ck);return}
if(cL===0){if(an===null&&p.childNodes.length===pL)p.textContent="";else{for(i=0;i<pL;i++){var el=pv[i][0];if(el.parentNode===p)p.removeChild(el)}}if(dg.length>0){for(i=0;i<pL;i++){var k0=pk[i];if(dk(k0)){var ki=k0|0;if(ki<dg.length){de[ki]=undefined;dg[ki]=0}}}}if(m!==null&&m.size>0)m.clear();if(hu){try{for(i=0;i<pL;i++)uf(pv[i])}finally{sw(l,pv,cu,pk,ck)}}else sw(l,pv,cu,pk,ck);return}
if(pL===cL){var sm=1;for(i=0;i<pL;i++){if(pv[i]!==cu[i]){sm=0;break}}if(sm){sw(l,pv,cu,pk,ck);return}}
var sv=[],dd=null;
for(i=0;i<pL;i++){var en=pv[i],ky=pk[i],lv=0;if(dk(ky)){var si=ky|0;if(si<dg.length&&dg[si]===gn&&de[si]===en)lv=1;else if(si<dg.length&&de[si]===en){de[si]=undefined;dg[si]=0}}else if(m!==null){var bx=m.get(ky);if(bx!==undefined&&bx[1]===gn&&bx[0]===en)lv=1;else if(bx!==undefined&&bx[0]===en)m.delete(ky)}if(lv)sv.push(en);else{var re=en[0];if(re.parentNode===p)p.removeChild(re);if(hu){if(dd===null)dd=[en];else dd.push(en)}}}
var st=0,sE=sv.length,cE=cL;
while(st<sE&&st<cE&&sv[st]===cu[st])st++;
while(sE>st&&cE>st&&sv[sE-1]===cu[cE-1]){sE--;cE--}
if(st===sE){if(st<cE)ins(p,cu,st,cE,cE<cL?cu[cE][0]:an)}
else{var mL=cE-st,oi=new Map();for(i=st;i<sE;i++)oi.set(sv[i],i);var op=new Array(mL),mv=0,mx=-1;for(i=0;i<mL;i++){var ps=oi.get(cu[st+i]);if(ps===undefined)op[i]=-1;else{op[i]=ps;if(ps<mx)mv=1;else mx=ps}}if(!mv){for(i=mL-1;i>=0;i--){if(op[i]<0){var j=st+i;p.insertBefore(cu[j][0],j+1<cL?cu[j+1][0]:an)}}}else{var tl=[],pr=new Array(mL);for(i=0;i<mL;i++){var o=op[i];if(o<0)continue;var tL=tl.length;if(tL===0||op[tl[tL-1]]<o){pr[i]=tL>0?tl[tL-1]:-1;tl.push(i)}else{var lo=0,hi=tL-1;while(lo<hi){var md=(lo+hi)>>1;if(op[tl[md]]<o)lo=md+1;else hi=md}if(o<op[tl[lo]]){pr[i]=lo>0?tl[lo-1]:-1;tl[lo]=i}}}var lL=tl.length,ls=new Array(lL);if(lL>0){var ci=tl[lL-1];for(i=lL-1;i>=0;i--){ls[i]=ci;ci=pr[ci]}}var lp=lL-1;for(i=mL-1;i>=0;i--){var wj=st+i;if(lp>=0&&ls[lp]===i)lp--;else p.insertBefore(cu[wj][0],wj+1<cL?cu[wj+1][0]:an)}}}
sw(l,pv,cu,pk,ck);
if(dd!==null){for(i=0;i<dd.length;i++)uf(dd[i])}
}
function x(l,uf){if(l[6].length===0)return;b(l);c(l,uf)}
function u(l,uf){var pv=l[6],pL=pv.length,i;if(pL===0)return;l[2].length=0;l[3].length=0;if(l[4]!==null)l[4].clear();l[6]=[];l[8]=[];if(typeof uf==="function"){for(i=0;i<pL;i++)uf(pv[i])}}
function w(p,a){return [p,a,[],[],null,0,[],[],[],[],0]}
return {b,g,h:r,n:r,c,x,u,w}
})()"#
        )
    })
}

// ---------------------------------------------------------------------------------------------
// 4. Fixed-layout array controller (`DomCtrl`)
// ---------------------------------------------------------------------------------------------

/// `ctrl[0]` — root DOM `Element` (`null` before mount / after unmount).
///
/// Always sits at index `0` to match inline keyed row arrays `[el, ...]`, allowing
/// [`DomKeyedList::commit`] to read `entry[0]` monomorphically.
#[cfg(mires)]
const CTRL_EL: u32 = 0;
/// `ctrl[1]` — mounted flag (`0 | 1`).
#[cfg(mires)]
const CTRL_MOUNTED: u32 = 1;
/// `ctrl[2]` — batch queue dedup flag (`0 | 1`).
#[cfg(mires)]
const CTRL_QUEUED: u32 = 2;
/// `ctrl[3]` — dirty flag (`0 | 1`) read by the React shell update effect.
#[cfg(mires)]
const CTRL_DIRTY: u32 = 3;
/// `ctrl[4]` — detached [`MemoCache`] backing array.
#[cfg(mires)]
const CTRL_CACHE: u32 = 4;
/// `ctrl[5]` — island-hosted `use_state` array (`Array<[HostBox, setterFn]>`).
#[cfg(mires)]
const CTRL_STATES: u32 = 5;
/// `ctrl[6]` — extracted DOM node handle array.
#[cfg(mires)]
const CTRL_NODES: u32 = 6;
/// `ctrl[7]` — dynamic slot array (prev values, event handlers, child `DomCtrl`s, `DomKeyedList`s).
#[cfg(mires)]
const CTRL_SLOTS: u32 = 7;
/// `ctrl[8]` — active DOM event listener records (`Array<[el, type, fn]>`).
#[cfg(mires)]
const CTRL_LISTENERS: u32 = 8;
/// `ctrl[9]` — latest props (raw props array for root island, `HostBox<Props>` for stateful child).
#[cfg(mires)]
const CTRL_PROPS: u32 = 9;
/// `ctrl[10]` — flush/patch callback invoked on island-hosted state updates.
#[cfg(mires)]
const CTRL_FLUSH: u32 = 10;
/// `ctrl[11]` — cached React shell [`Element`] (root islands only; `null` for children).
#[cfg(mires)]
const CTRL_ROOT_EL: u32 = 11;
/// `ctrl[12]` — cached React `useLayoutEffect` mount/unmount callback (root islands only).
#[cfg(mires)]
const CTRL_MOUNT_EFF: u32 = 12;
/// `ctrl[13]` — cached React `useLayoutEffect` patch-if-dirty callback (root islands only).
#[cfg(mires)]
const CTRL_PATCH_EFF: u32 = 13;

#[cfg(mires)]
const _: () = {
    assert!(CTRL_EL == 0);
    assert!(CTRL_MOUNTED == 1);
    assert!(CTRL_QUEUED == 2);
    assert!(CTRL_DIRTY == 3);
    assert!(CTRL_CACHE == 4);
    assert!(CTRL_STATES == 5);
    assert!(CTRL_NODES == 6);
    assert!(CTRL_SLOTS == 7);
    assert!(CTRL_LISTENERS == 8);
    assert!(CTRL_PROPS == 9);
    assert!(CTRL_FLUSH == 10);
    assert!(CTRL_ROOT_EL == 11);
    assert!(CTRL_MOUNT_EFF == 12);
    assert!(CTRL_PATCH_EFF == 13);
};

/// Fixed-layout 14-slot JS array controller for a mounted Direct-DOM island or child component.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct DomCtrl(JsValue);

impl DomCtrl {
    /// Allocates a new controller array with a detached `cache_size`-slot [`MemoCache`] (or `null`
    /// when `cache_size == 0`).
    #[inline(always)]
    #[must_use]
    pub fn new(cache_size: u32) -> Self {
        #[cfg(mires)]
        {
            Self(rt_ctrl_new(
                batch_rt(),
                cache_size,
                crate::memo_cache::memo_sentinel(),
            ))
        }
        #[cfg(not(mires))]
        {
            let _ = cache_size;
            Self(host_stub_value())
        }
    }

    /// Wraps a raw JS controller array value as a [`DomCtrl`].
    #[inline(always)]
    #[must_use]
    pub fn from_raw(raw: JsValue) -> Self {
        Self(raw)
    }

    /// Returns the underlying JS controller array value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.0
    }

    /// Reads the root DOM element (`ctrl[0]`).
    #[inline(always)]
    #[must_use]
    pub fn el(self) -> JsValue {
        #[cfg(mires)]
        {
            mires::js_slot_get(self.0, CTRL_EL)
        }
        #[cfg(not(mires))]
        {
            let _ = self;
            host_stub_value()
        }
    }

    /// Stores the root DOM element (`ctrl[0] = el`).
    #[inline(always)]
    pub fn set_el(self, el: JsValue) {
        #[cfg(mires)]
        {
            mires::js_slot_set(self.0, CTRL_EL, el);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, el);
        }
    }

    /// Returns the detached [`MemoCache`] stored at `ctrl[4]`.
    #[inline(always)]
    #[must_use]
    pub fn cache(self) -> MemoCache {
        #[cfg(mires)]
        {
            MemoCache::from_raw(mires::js_slot_get(self.0, CTRL_CACHE))
        }
        #[cfg(not(mires))]
        {
            let _ = self;
            MemoCache::from_raw(host_stub_value())
        }
    }

    /// Reads an extracted DOM node handle at `ctrl[6][idx]`.
    #[inline(always)]
    #[must_use]
    pub fn get_node(self, idx: u32) -> JsValue {
        #[cfg(mires)]
        {
            mires::js_slot_get(mires::js_slot_get(self.0, CTRL_NODES), idx)
        }
        #[cfg(not(mires))]
        {
            let _ = (self, idx);
            host_stub_value()
        }
    }

    /// Stores an extracted DOM node handle at `ctrl[6][idx]`.
    #[inline(always)]
    pub fn set_node(self, idx: u32, node: JsValue) {
        #[cfg(mires)]
        {
            mires::js_slot_set(mires::js_slot_get(self.0, CTRL_NODES), idx, node);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, idx, node);
        }
    }

    /// Reads a dynamic state/patch slot at `ctrl[7][idx]`.
    #[inline(always)]
    #[must_use]
    pub fn get_slot(self, idx: u32) -> JsValue {
        #[cfg(mires)]
        {
            mires::js_slot_get(mires::js_slot_get(self.0, CTRL_SLOTS), idx)
        }
        #[cfg(not(mires))]
        {
            let _ = (self, idx);
            host_stub_value()
        }
    }

    /// Writes a dynamic state/patch slot at `ctrl[7][idx]`.
    #[inline(always)]
    pub fn set_slot(self, idx: u32, val: JsValue) {
        #[cfg(mires)]
        {
            mires::js_slot_set(mires::js_slot_get(self.0, CTRL_SLOTS), idx, val);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, idx, val);
        }
    }

    /// Reads the stored props payload at `ctrl[9]`.
    #[inline(always)]
    #[must_use]
    pub fn props(self) -> JsValue {
        #[cfg(mires)]
        {
            mires::js_slot_get(self.0, CTRL_PROPS)
        }
        #[cfg(not(mires))]
        {
            let _ = self;
            host_stub_value()
        }
    }

    /// Stores the props payload at `ctrl[9]`.
    #[inline(always)]
    pub fn set_props(self, p: JsValue) {
        #[cfg(mires)]
        {
            mires::js_slot_set(self.0, CTRL_PROPS, p);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, p);
        }
    }

    /// Stores the flush callback invoked on local island state updates (`ctrl[10] = f`).
    #[inline(always)]
    pub fn set_flush(self, f: JsFn<(), ()>) {
        #[cfg(mires)]
        {
            mires::js_slot_set(self.0, CTRL_FLUSH, f.as_value());
        }
        #[cfg(not(mires))]
        {
            let _ = (self, f);
        }
    }

    /// Marks the controller dirty (`ctrl[3] = 1`) so the shell update effect runs on commit.
    #[inline(always)]
    pub fn mark_dirty(self) {
        #[cfg(mires)]
        {
            mires::js_slot_set(self.0, CTRL_DIRTY, JsValue::erase(1_u32));
        }
        #[cfg(not(mires))]
        {
            let _ = self;
        }
    }

    /// Detaches all recorded DOM event listeners (`ctrl[8]`) and clears the mounted flag
    /// (`ctrl[1] = 0`).
    #[inline(always)]
    pub fn unmount_finish(self) {
        #[cfg(mires)]
        {
            rt_batch_unmount_finish(batch_rt(), self.0);
        }
        #[cfg(not(mires))]
        {
            let _ = self;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Event batching & island-hosted `dom_use_state`
// ---------------------------------------------------------------------------------------------

/// Enters a Direct-DOM state-update batch scope. Pair with [`dom_batch_end`].
#[inline(always)]
pub fn dom_batch_begin() {
    #[cfg(mires)]
    {
        rt_batch_begin(batch_rt());
    }
}

/// Exits a Direct-DOM state-update batch scope, flushing all queued islands once depth reaches `0`.
#[inline(always)]
pub fn dom_batch_end() {
    #[cfg(mires)]
    {
        rt_batch_end(batch_rt());
    }
}

/// Island-hosted replacement for `use_state` backed directly by `ctrl[5][state_slot]`.
///
/// Updates mutate `entry[0]` and enqueue `ctrl` into the Direct-DOM batch queue without entering
/// React's reconciler.
#[must_use]
pub fn dom_use_state<T: 'static>(
    ctrl: DomCtrl,
    state_slot: u32,
    init: impl FnOnce() -> T,
) -> (State<T>, StateSetter<T>) {
    #[cfg(mires)]
    {
        let states = mires::js_slot_get(ctrl.0, CTRL_STATES);
        let mut entry = mires::js_slot_get(states, state_slot);
        if entry.is_undefined() {
            let initial_box = HostBox::new(init()).as_value();
            entry = rt_batch_make_state(batch_rt(), ctrl.0, initial_box);
            mires::js_slot_set(states, state_slot, entry);
        }
        let raw_box = mires::js_slot_get(entry, 0);
        let raw_setter = mires::js_slot_get(entry, 1);
        (
            State::from_raw_value(raw_box),
            StateSetter::from_raw_fn(raw_setter.read()),
        )
    }
    #[cfg(not(mires))]
    {
        let _ = (ctrl, state_slot);
        (
            State::from_box_inner(HostBox::new(init())),
            StateSetter::noop_host(),
        )
    }
}

// ---------------------------------------------------------------------------------------------
// 6. React 19 shell hooks (zero per-render allocations after mount)
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
#[inline(never)]
fn dom_island_init_shell(
    ctrl: DomCtrl,
    root_tag: &str,
    ref_obj: JsValue,
    on_mount: JsFn<(JsValue,), ()>,
    on_patch: JsFn<(), ()>,
    on_unmount: JsFn<(), ()>,
) -> DomCtrl {
    mires::js_slot_set(ctrl.0, CTRL_MOUNTED, JsValue::erase(0_u32));
    let host_ref = mires::js_obj1("current", JsValue::null());
    let root_el = crate::__private::jsx_tag_with_ref_unkeyed(
        root_tag,
        mires::js_obj1("ref", host_ref.as_value()),
    );
    mires::js_slot_set(ctrl.0, CTRL_FLUSH, on_patch.as_value());
    mires::js_slot_set(ctrl.0, CTRL_ROOT_EL, root_el.as_value());
    let _ = js_call5(
        shell_effects_fn(),
        JsValue::undefined(),
        ctrl.0,
        host_ref.as_value(),
        on_mount.as_value(),
        on_patch.as_value(),
        on_unmount.as_value(),
    );
    mires::js_prop_set(ref_obj, "current", ctrl.0);
    ctrl
}

/// Initializes (once per mounted React component instance) or retrieves the [`DomCtrl`] stored in a
/// single React `useRef`, caching the shell [`Element`] and both `useLayoutEffect` closures inside
/// the controller so subsequent React re-renders allocate nothing.
#[must_use]
pub fn dom_island_ensure_ctrl(
    root_tag: &str,
    cache_size: u32,
    init_fns: impl FnOnce(DomCtrl) -> (JsFn<(JsValue,), ()>, JsFn<(), ()>, JsFn<(), ()>),
) -> DomCtrl {
    #[cfg(mires)]
    {
        let ref_obj = crate::hooks::react_use_ref(JsValue::null());
        let cur = mires::js_prop_get(ref_obj, "current");
        if cur.is_null() || cur.is_undefined() {
            let ctrl = DomCtrl::new(cache_size);
            let (on_mount, on_patch, on_unmount) = init_fns(ctrl);
            dom_island_init_shell(ctrl, root_tag, ref_obj, on_mount, on_patch, on_unmount)
        } else {
            DomCtrl::from_raw(cur)
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (root_tag, init_fns);
        DomCtrl::new(cache_size)
    }
}

/// Registers the cached mount/unmount and patch-if-dirty `useLayoutEffect` hooks for `ctrl` and
/// returns the cached React shell [`Element`].
#[inline(always)]
#[must_use]
pub fn dom_island_commit(ctrl: DomCtrl) -> Element {
    #[cfg(mires)]
    {
        let mount_eff: JsFn<(), JsValue> = mires::js_slot_get(ctrl.0, CTRL_MOUNT_EFF).read();
        let patch_eff: JsFn<(), JsValue> = mires::js_slot_get(ctrl.0, CTRL_PATCH_EFF).read();
        crate::hooks::react_use_layout_effect(mount_eff, empty_deps_arr());
        crate::hooks::react_use_layout_effect(patch_eff, JsValue::undefined());
        Element::from_value_unchecked(mires::js_slot_get(ctrl.0, CTRL_ROOT_EL))
    }
    #[cfg(not(mires))]
    {
        let _ = ctrl;
        Element::from_value_unchecked(host_stub_value())
    }
}

// ---------------------------------------------------------------------------------------------
// 7. Template, element & DOM tree navigation helpers
// ---------------------------------------------------------------------------------------------

/// Parses static HTML into a reusable `<template>` element (lazy DOM access via `js_once`).
#[inline]
#[must_use]
pub fn dom_template_html(html: &str) -> JsValue {
    #[cfg(mires)]
    {
        js_call1(
            template_html_fn(),
            JsValue::undefined(),
            JsValue::erase(html),
        )
    }
    #[cfg(not(mires))]
    {
        let _ = html;
        host_stub_value()
    }
}

/// Parses an SVG element fragment inside `<svg>...</svg>` and returns its root SVG prototype node.
#[inline]
#[must_use]
pub fn dom_template_svg(svg_inner: &str) -> JsValue {
    #[cfg(mires)]
    {
        js_call1(
            template_svg_fn(),
            JsValue::undefined(),
            JsValue::erase(svg_inner),
        )
    }
    #[cfg(not(mires))]
    {
        let _ = svg_inner;
        host_stub_value()
    }
}

/// Deep-clones the single root element of an HTML `<template>` (`tmpl.content.firstChild.cloneNode(true)`).
#[inline(always)]
#[must_use]
pub fn dom_clone_root(tmpl: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_clone_node(raw_first_child(raw_template_content(tmpl)), true)
    }
    #[cfg(not(mires))]
    {
        let _ = tmpl;
        host_stub_value()
    }
}

/// Deep-clones a prototype SVG node returned by [`dom_template_svg`].
#[inline(always)]
#[must_use]
pub fn dom_clone_svg_root(proto: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_clone_node(proto, true)
    }
    #[cfg(not(mires))]
    {
        let _ = proto;
        host_stub_value()
    }
}

/// Replaces any existing children of `host_el` with a deep clone of `tmpl.content`.
#[inline(always)]
pub fn dom_mount_fragment(host_el: JsValue, tmpl: JsValue) {
    #[cfg(mires)]
    {
        if !raw_first_child(host_el).is_null() {
            mires::js_prop_set(host_el, "textContent", JsValue::erase(""));
        }
        let _ = raw_append_child(host_el, raw_clone_node(raw_template_content(tmpl), true));
    }
    #[cfg(not(mires))]
    {
        let _ = (host_el, tmpl);
    }
}

/// Clears all child nodes of `el` when non-empty.
#[inline(always)]
pub fn dom_clear_el(el: JsValue) {
    #[cfg(mires)]
    {
        if el.is_truthy() && !raw_first_child(el).is_null() {
            mires::js_prop_set(el, "textContent", JsValue::erase(""));
        }
    }
    #[cfg(not(mires))]
    {
        let _ = el;
    }
}

/// Creates an HTML DOM element (`document.createElement(tag)`).
#[inline(always)]
#[must_use]
pub fn dom_create_el(tag: &str) -> JsValue {
    #[cfg(mires)]
    {
        raw_create_element(tag)
    }
    #[cfg(not(mires))]
    {
        let _ = tag;
        host_stub_value()
    }
}

/// Creates an SVG DOM element (`document.createElementNS("http://www.w3.org/2000/svg", tag)`).
#[inline(always)]
#[must_use]
pub fn dom_create_svg_el(tag: &str) -> JsValue {
    #[cfg(mires)]
    {
        raw_create_element_ns("http://www.w3.org/2000/svg", tag)
    }
    #[cfg(not(mires))]
    {
        let _ = tag;
        host_stub_value()
    }
}

/// Creates a DOM `Text` node (`document.createTextNode(text)`).
#[inline(always)]
#[must_use]
pub fn dom_create_text(text: &str) -> JsValue {
    #[cfg(mires)]
    {
        raw_create_text_node(text)
    }
    #[cfg(not(mires))]
    {
        let _ = text;
        host_stub_value()
    }
}

/// Reads `node.firstChild`.
#[inline(always)]
#[must_use]
pub fn dom_first_child(node: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_first_child(node)
    }
    #[cfg(not(mires))]
    {
        let _ = node;
        host_stub_value()
    }
}

/// Reads `node.nextSibling`.
#[inline(always)]
#[must_use]
pub fn dom_next_sibling(node: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_next_sibling(node)
    }
    #[cfg(not(mires))]
    {
        let _ = node;
        host_stub_value()
    }
}

/// Appends `child` to `parent` (`parent.appendChild(child)`).
#[inline(always)]
pub fn dom_append_child(parent: JsValue, child: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_append_child(parent, child)
    }
    #[cfg(not(mires))]
    {
        let _ = (parent, child);
        host_stub_value()
    }
}

/// Inserts `new_node` immediately after `ref_node` inside `parent`.
#[inline(always)]
pub fn dom_insert_after(parent: JsValue, new_node: JsValue, ref_node: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        raw_insert_before(parent, new_node, raw_next_sibling(ref_node))
    }
    #[cfg(not(mires))]
    {
        let _ = (parent, new_node, ref_node);
        host_stub_value()
    }
}

/// Replaces `old_node` with `new_node` inside `parent` (`parent.replaceChild(new_node, old_node)`).
#[inline(always)]
pub fn dom_replace_child(parent: JsValue, new_node: JsValue, old_node: JsValue) {
    #[cfg(mires)]
    {
        let _ = raw_replace_child(parent, new_node, old_node);
    }
    #[cfg(not(mires))]
    {
        let _ = (parent, new_node, old_node);
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Dirty-checked DOM patchers & event binding (React 19 parity)
// ---------------------------------------------------------------------------------------------

#[cfg(mires)]
#[inline(never)]
fn dom_patch_text_slow(node: JsValue, next: JsValue) {
    let s = if next.is_null() || next.is_undefined() || next.is_boolean() {
        JsValue::erase("")
    } else if next.is_string() {
        next
    } else {
        JsValue::erase("") + next
    };
    if !mires::js_prop_get(node, "data").strictly_equals(s) {
        mires::js_prop_set(node, "data", s);
    }
}

/// Updates a DOM `Text` node's `.data` when `prev !== next` and the stringified text changed.
#[inline(always)]
#[must_use]
pub fn dom_patch_text(node: JsValue, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_text_slow(node, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (node, prev);
    }
    next
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_class_slow(el: JsValue, next: JsValue, is_svg: bool) {
    if next.is_undefined() || next.is_null() || next.strictly_equals(JsValue::erase(false)) {
        raw_remove_attribute(el, "class");
    } else {
        let s = if next.is_string() {
            next
        } else {
            JsValue::erase("") + next
        };
        if is_svg {
            raw_set_attribute(el, "class", s);
        } else {
            mires::js_prop_set(el, "className", s);
        }
    }
}

/// Updates an element's `class` attribute (`className` for HTML, `setAttribute("class", ...)` for
/// SVG) with React 19 semantics (`""` sets `class=""`, `null`/`undefined`/`false` removes `class`).
#[inline(always)]
#[must_use]
pub fn dom_patch_class(el: JsValue, prev: JsValue, next: JsValue, is_svg: bool) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_class_slow(el, next, is_svg);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, prev, is_svg);
    }
    next
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_title_slow(el: JsValue, next: JsValue) {
    if next.is_undefined() || next.is_null() || next.strictly_equals(JsValue::erase(false)) {
        raw_remove_attribute(el, "title");
    } else {
        let s = if next.is_string() {
            next
        } else {
            JsValue::erase("") + next
        };
        mires::js_prop_set(el, "title", s);
    }
}

/// Updates an element's `title` property/attribute with React 19 removal semantics.
#[inline(always)]
#[must_use]
pub fn dom_patch_title(el: JsValue, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_title_slow(el, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, prev);
    }
    next
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_attr_slow(el: JsValue, name: &str, next: JsValue) {
    if next.is_undefined() || next.is_null() || next.strictly_equals(JsValue::erase(false)) {
        raw_remove_attribute(el, name);
    } else {
        let s = if next.strictly_equals(JsValue::erase(true)) {
            JsValue::erase("")
        } else if next.is_string() {
            next
        } else {
            JsValue::erase("") + next
        };
        raw_set_attribute(el, name, s);
    }
}

/// Updates a standard HTML/SVG attribute with React 19 semantics (`false`/`null`/`undefined`
/// removes; `true` sets `""`).
#[inline(always)]
#[must_use]
pub fn dom_patch_attr(el: JsValue, name: &str, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_attr_slow(el, name, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, name, prev);
    }
    next
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_bool_attr_slow(el: JsValue, name: &str, next: JsValue) {
    let _ = js_call3(
        patch_bool_attr_fn(),
        JsValue::undefined(),
        el,
        JsValue::erase(name),
        next,
    );
}

/// Updates an HTML boolean attribute (e.g. `disabled`, `readonly`, `hidden`) and keeps any
/// reflected boolean IDL property in sync.
#[inline(always)]
#[must_use]
pub fn dom_patch_bool_attr(el: JsValue, name: &str, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_bool_attr_slow(el, name, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, name, prev);
    }
    next
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_data_aria_attr_slow(el: JsValue, name: &str, next: JsValue) {
    if next.is_undefined() || next.is_null() {
        raw_remove_attribute(el, name);
    } else {
        let s = if next.is_string() {
            next
        } else {
            JsValue::erase("") + next
        };
        raw_set_attribute(el, name, s);
    }
}

/// Updates a `data-*` or `aria-*` attribute (`true` -> `"true"`, `false` -> `"false"`,
/// `null`/`undefined` removes).
#[inline(always)]
#[must_use]
pub fn dom_patch_data_aria_attr(el: JsValue, name: &str, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_data_aria_attr_slow(el, name, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, name, prev);
    }
    next
}

/// Synchronizes a controlled form element's `value` and `defaultValue` only when changed.
#[inline(never)]
pub fn dom_patch_input_value(el: JsValue, next: JsValue) {
    #[cfg(mires)]
    {
        let s = if next.is_undefined() || next.is_null() {
            JsValue::erase("")
        } else if next.is_string() {
            next
        } else {
            JsValue::erase("") + next
        };
        if !mires::js_prop_get(el, "value").strictly_equals(s) {
            mires::js_prop_set(el, "value", s);
        }
        if !mires::js_prop_get(el, "defaultValue").strictly_equals(s) {
            mires::js_prop_set(el, "defaultValue", s);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, next);
    }
}

/// Synchronizes a controlled checkbox/radio's `checked` and `defaultChecked` only when changed.
#[inline(never)]
pub fn dom_patch_input_checked(el: JsValue, next: JsValue) {
    #[cfg(mires)]
    {
        let b = JsValue::erase(next.is_truthy());
        if !mires::js_prop_get(el, "checked").strictly_equals(b) {
            mires::js_prop_set(el, "checked", b);
        }
        if !mires::js_prop_get(el, "defaultChecked").strictly_equals(b) {
            mires::js_prop_set(el, "defaultChecked", b);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, next);
    }
}

#[cfg(mires)]
#[inline(never)]
fn dom_patch_style_slow(el: JsValue, prev: JsValue, next: JsValue) {
    let _ = js_call3(patch_style_fn(), JsValue::undefined(), el, prev, next);
}

/// Diffs inline CSS style objects onto `el.style` with React 19 unitless-property rules, custom
/// property (`--*`) support, and `Object.prototype`-pollution safety.
#[inline(always)]
#[must_use]
pub fn dom_patch_style(el: JsValue, prev: JsValue, next: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        if !prev.strictly_equals(next) {
            dom_patch_style_slow(el, prev, next);
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (el, prev);
    }
    next
}

/// Attaches one stable batched DOM listener to `el` dispatching to `ctrl[7][slot_idx]` and records
/// it in `ctrl[8]` for deterministic unmount cleanup.
#[inline]
pub fn dom_bind_event(ctrl: DomCtrl, el: JsValue, react_event_name: &str, slot_idx: u32) {
    #[cfg(mires)]
    {
        rt_batch_bind_event(batch_rt(), ctrl.0, el, react_event_name, slot_idx);
    }
    #[cfg(not(mires))]
    {
        let _ = (ctrl, el, react_event_name, slot_idx);
    }
}

/// Updates the active handler function stored at `ctrl[7][slot_idx]`.
#[inline(always)]
pub fn dom_set_event_handler(ctrl: DomCtrl, slot_idx: u32, handler_fn: JsValue) {
    #[cfg(mires)]
    {
        mires::js_slot_set(mires::js_slot_get(ctrl.0, CTRL_SLOTS), slot_idx, handler_fn);
    }
    #[cfg(not(mires))]
    {
        let _ = (ctrl, slot_idx, handler_fn);
    }
}

/// Attaches one stable batched DOM listener for an inline keyed row array dispatching to
/// `entry[handler_slot]` and appends `[el, type, fn]` onto `cleanups`.
#[inline]
pub fn dom_bind_row_event(
    el: JsValue,
    react_event_name: &str,
    entry: JsValue,
    handler_slot: u32,
    cleanups: JsValue,
) {
    #[cfg(mires)]
    {
        rt_batch_bind_row_event(
            batch_rt(),
            el,
            react_event_name,
            entry,
            handler_slot,
            cleanups,
        );
    }
    #[cfg(not(mires))]
    {
        let _ = (el, react_event_name, entry, handler_slot, cleanups);
    }
}

/// Removes all `[el, type, fn]` listeners recorded in `cleanups` and clears the array.
#[inline]
pub fn dom_cleanup_list(cleanups: JsValue) {
    #[cfg(mires)]
    {
        rt_batch_cleanup_list(batch_rt(), cleanups);
    }
    #[cfg(not(mires))]
    {
        let _ = cleanups;
    }
}

// ---------------------------------------------------------------------------------------------
// 9. Keyed DOM list reconciler (`DomKeyedList`)
// ---------------------------------------------------------------------------------------------

/// Generation-tagged, LIS-backed keyed DOM list reconciler.
///
/// Every entry stored in the list MUST place its root DOM node at index `0` (`entry[0]`), matching
/// both [`DomCtrl`] and lightweight inline row arrays `[el, ...]`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct DomKeyedList(JsValue);

impl DomKeyedList {
    /// Creates a new keyed list reconciling children inside `parent` before `anchor` (or at the
    /// end of `parent` when `anchor` is `null`).
    #[inline(always)]
    #[must_use]
    pub fn new(parent: JsValue, anchor: JsValue) -> Self {
        #[cfg(mires)]
        {
            Self(rt_list_make(keyed_list_rt(), parent, anchor))
        }
        #[cfg(not(mires))]
        {
            let _ = (parent, anchor);
            Self(host_stub_value())
        }
    }

    /// Re-wraps a raw JS list array as a [`DomKeyedList`].
    #[inline(always)]
    #[must_use]
    pub fn from_raw(raw: JsValue) -> Self {
        Self(raw)
    }

    /// Returns the underlying JS list array value.
    #[inline(always)]
    #[must_use]
    pub fn as_value(self) -> JsValue {
        self.0
    }

    /// Starts a new reconciliation pass, advancing the generation counter and resetting `cur`.
    #[inline(always)]
    pub fn begin(self) {
        #[cfg(mires)]
        {
            rt_list_begin(keyed_list_rt(), self.0);
        }
        #[cfg(not(mires))]
        {
            let _ = self;
        }
    }

    /// Looks up the previous pass's entry for `key`, returning `undefined` on miss or duplicate key.
    #[inline(always)]
    #[must_use]
    pub fn get_existing(self, key: JsValue) -> JsValue {
        #[cfg(mires)]
        {
            rt_list_get(keyed_list_rt(), self.0, key)
        }
        #[cfg(not(mires))]
        {
            let _ = (self, key);
            host_stub_value()
        }
    }

    /// Records a reused existing `entry` for `key` in the current pass.
    #[inline(always)]
    pub fn record_hit(self, key: JsValue, entry: JsValue) {
        #[cfg(mires)]
        {
            rt_list_hit(keyed_list_rt(), self.0, key, entry);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, key, entry);
        }
    }

    /// Records a newly mounted `entry` for `key` in the current pass.
    #[inline(always)]
    pub fn record_new(self, key: JsValue, entry: JsValue) {
        #[cfg(mires)]
        {
            rt_list_new(keyed_list_rt(), self.0, key, entry);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, key, entry);
        }
    }

    /// Commits the current pass to the DOM with minimal mutations (fast paths for mount, clear,
    /// and identical order; prefix/suffix trim + O(k log k) LIS for general diffs), invoking
    /// `unmount_fn(entry)` for every removed entry when `unmount_fn` is a function.
    #[inline(always)]
    pub fn commit(self, unmount_fn: JsValue) {
        #[cfg(mires)]
        {
            rt_list_commit(keyed_list_rt(), self.0, unmount_fn);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, unmount_fn);
        }
    }

    /// Unmounts and clears all entries in O(1) when already empty.
    #[inline(always)]
    pub fn clear_if_nonempty(self, unmount_fn: JsValue) {
        #[cfg(mires)]
        {
            rt_list_clear(keyed_list_rt(), self.0, unmount_fn);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, unmount_fn);
        }
    }

    /// Unmounts all live entries and clears internal caches during island teardown without mutating
    /// an already-detaching parent DOM node.
    #[inline(always)]
    pub fn unmount_all(self, unmount_fn: JsValue) {
        #[cfg(mires)]
        {
            rt_list_unmount(keyed_list_rt(), self.0, unmount_fn);
        }
        #[cfg(not(mires))]
        {
            let _ = (self, unmount_fn);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 10. Conditional branch (`RsxChild::If`) runtime primitives
// ---------------------------------------------------------------------------------------------

/// Allocates a conditional branch slot `[parent, end_anchor, -1, null, null]`.
#[inline(always)]
#[must_use]
pub fn dom_if_new(parent: JsValue, end_anchor: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        rt_if_new(dom_if_rt(), parent, end_anchor)
    }
    #[cfg(not(mires))]
    {
        let _ = (parent, end_anchor);
        host_stub_value()
    }
}

/// Returns the active branch index (`slot[2]`), or `-1` when no branch is mounted.
#[inline(always)]
#[must_use]
pub fn dom_if_branch(slot: JsValue) -> i32 {
    #[cfg(mires)]
    {
        core::mem::ManuallyDrop::into_inner(mires::raw_from_js::<i32>(mires::js_slot_get(slot, 2)))
    }
    #[cfg(not(mires))]
    {
        let _ = slot;
        -1
    }
}

/// Returns the active branch state stored at `slot[3]`.
#[inline(always)]
#[must_use]
pub fn dom_if_state(slot: JsValue) -> JsValue {
    #[cfg(mires)]
    {
        mires::js_slot_get(slot, 3)
    }
    #[cfg(not(mires))]
    {
        let _ = slot;
        host_stub_value()
    }
}

/// Mounts `nodes` into `slot`'s parent before `end_anchor` (batching via `DocumentFragment` when
/// `nodes.length > 8`) and records `(branch_idx, state, nodes)` on `slot`.
#[inline(always)]
pub fn dom_if_set(slot: JsValue, branch_idx: i32, state: JsValue, nodes: JsValue) {
    #[cfg(mires)]
    {
        rt_if_set(dom_if_rt(), slot, branch_idx, state, nodes);
    }
    #[cfg(not(mires))]
    {
        let _ = (slot, branch_idx, state, nodes);
    }
}

/// Detaches all mounted nodes in `slot[4]` from `parent` before resetting `slot` and invoking
/// `unmount_fn(state)` when `unmount_fn` is a function.
#[inline(always)]
pub fn dom_if_clear(slot: JsValue, unmount_fn: JsValue) {
    #[cfg(mires)]
    {
        rt_if_clear(dom_if_rt(), slot, unmount_fn);
    }
    #[cfg(not(mires))]
    {
        let _ = (slot, unmount_fn);
    }
}

/// Zero-DOM-mutation teardown used when the enclosing parent is already unmounting: resets `slot`
/// and invokes `unmount_fn(state)` when a branch is mounted and `unmount_fn` is a function.
#[inline(always)]
pub fn dom_if_unmount(slot: JsValue, unmount_fn: JsValue) {
    #[cfg(mires)]
    {
        rt_if_unmount(dom_if_rt(), slot, unmount_fn);
    }
    #[cfg(not(mires))]
    {
        let _ = (slot, unmount_fn);
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec::Vec;

    use mires::{HostHandle, JsFn, JsString, JsValue};

    use super::*;
    use crate::element::{Element, NumOrStr, ReactNode};
    use crate::primitives::{ErrorBoundary, Suspense};

    #[test]
    fn dom_text_probe_classifies_text_and_non_text_types() {
        let s_ref: &str = "hi";
        let s_owned = String::from("owned");
        let s_owned_ref: &String = &s_owned;
        let n_i8: i8 = 1;
        let n_i16: i16 = 2;
        let n_i32: i32 = 3;
        let n_isize: isize = 4;
        let n_u8: u8 = 5;
        let n_u16: u16 = 6;
        let n_u32: u32 = 7;
        let n_usize: usize = 8;
        let n_f32: f32 = 1.5;
        let n_f64: f64 = 2.5;
        let n_i64: i64 = 9;
        let n_u64: u64 = 10;
        let flag = true;
        let unit = ();
        let opt_num: Option<i32> = Some(42);
        let opt_str: Option<&str> = None;

        assert!(eval_dom_probe(|| dom_text_probe(&s_ref).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&s_owned).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&s_owned_ref).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_i8).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_i16).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_i32).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_isize).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_u8).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_u16).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_u32).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_usize).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_f32).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_f64).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_i64).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&n_u64).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&flag).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&unit).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&opt_num).marker()));
        assert!(eval_dom_probe(|| dom_text_probe(&opt_str).marker()));

        fn phantom_val<T>() -> T {
            panic!("eval_dom_probe must never invoke its closure")
        }

        assert!(eval_dom_probe(|| {
            dom_text_probe(&phantom_val::<JsString>()).marker()
        }));
        assert!(eval_dom_probe(|| {
            dom_text_probe(&phantom_val::<NumOrStr>()).marker()
        }));

        // Non-text types MUST resolve to DomFalse via Deref fallback.
        let stub = HostHandle::__host_stub(0).as_value();
        let el = Element::from_value_unchecked(stub);
        let node = ReactNode::from_value(stub);
        let vec_els: Vec<Element> = Vec::new();
        let opt_el: Option<Element> = None;

        assert!(!eval_dom_probe(|| dom_text_probe(&el).marker()));
        assert!(!eval_dom_probe(|| dom_text_probe(&node).marker()));
        assert!(!eval_dom_probe(|| dom_text_probe(&vec_els).marker()));
        assert!(!eval_dom_probe(|| dom_text_probe(&stub).marker()));
        assert!(!eval_dom_probe(|| dom_text_probe(&opt_el).marker()));

        // DomPair conjunction semantics.
        assert!(eval_dom_probe(|| DomPair(
            dom_text_probe(&s_ref).marker(),
            dom_text_probe(&n_i32).marker()
        )));
        assert!(!eval_dom_probe(|| DomPair(
            dom_text_probe(&s_ref).marker(),
            dom_text_probe(&el).marker()
        )));
        assert!(!eval_dom_probe(|| DomPair(
            dom_text_probe(&el).marker(),
            dom_text_probe(&n_i32).marker()
        )));
        assert!(!eval_dom_probe(|| DomPair(
            dom_text_probe(&el).marker(),
            dom_text_probe(&node).marker()
        )));
    }

    #[test]
    fn dom_props_probe_classifies_clone_and_non_clone_props() {
        #[derive(Clone)]
        struct CloneProps {
            _count: i32,
        }

        struct NonCloneProps {
            _count: i32,
        }

        let clone_p = CloneProps { _count: 1 };
        let non_clone_p = NonCloneProps { _count: 2 };

        assert!(eval_dom_probe(|| dom_props_probe(&clone_p).marker()));
        assert!(eval_dom_probe(
            || dom_props_probe_ty::<CloneProps>().marker()
        ));
        assert!(!eval_dom_probe(|| dom_props_probe(&non_clone_p).marker()));
        assert!(!eval_dom_probe(
            || dom_props_probe_ty::<NonCloneProps>().marker()
        ));
    }

    #[test]
    fn capability_detection_and_primitives_fail_closed_on_native_host() {
        assert!(!dom_island_available());
        assert!(!Suspense::__mires_dom_supported());
        assert!(!ErrorBoundary::__mires_dom_supported());
    }

    #[test]
    fn dom_ctrl_and_keyed_list_host_stubs_work_natively() {
        let stub = HostHandle::__host_stub(0).as_value();
        let _empty_cache_ctrl = DomCtrl::new(0);
        let ctrl = DomCtrl::new(4);
        let roundtrip = DomCtrl::from_raw(ctrl.as_value());
        let _ = roundtrip.el();
        roundtrip.set_el(stub);
        let _ = roundtrip.cache();
        let _ = roundtrip.get_node(0);
        roundtrip.set_node(0, stub);
        let _ = roundtrip.get_slot(0);
        roundtrip.set_slot(0, stub);
        let _ = roundtrip.props();
        roundtrip.set_props(stub);
        roundtrip.mark_dirty();
        roundtrip.unmount_finish();

        dom_props_probe_ty::<i32>().store(ctrl, 42);

        let (state, setter) = dom_use_state(ctrl, 0, || 10_i32);
        assert_eq!(state.get(), 10);
        setter.set(20);
        setter.update(|v| *v + 1);

        dom_batch_begin();
        dom_batch_end();

        let _ = dom_template_html("<div></div>");
        let _ = dom_template_svg("<g></g>");
        let _ = dom_clone_root(stub);
        let _ = dom_clone_svg_root(stub);
        dom_mount_fragment(stub, stub);
        dom_clear_el(stub);
        let _ = dom_create_el("div");
        let _ = dom_create_svg_el("path");
        let _ = dom_create_text("hello");
        let _ = dom_first_child(stub);
        let _ = dom_next_sibling(stub);
        let _ = dom_append_child(stub, stub);
        let _ = dom_insert_after(stub, stub, stub);
        dom_replace_child(stub, stub, stub);

        let _ = dom_patch_text(stub, stub, stub);
        let _ = dom_patch_class(stub, stub, stub, false);
        let _ = dom_patch_title(stub, stub, stub);
        let _ = dom_patch_attr(stub, "id", stub, stub);
        let _ = dom_patch_bool_attr(stub, "disabled", stub, stub);
        let _ = dom_patch_data_aria_attr(stub, "aria-label", stub, stub);
        dom_patch_input_value(stub, stub);
        dom_patch_input_checked(stub, stub);
        let _ = dom_patch_style(stub, stub, stub);
        dom_bind_event(ctrl, stub, "onClick", 0);
        dom_set_event_handler(ctrl, 0, stub);
        dom_bind_row_event(stub, "onClick", stub, 1, stub);
        dom_cleanup_list(stub);

        let list = DomKeyedList::new(stub, stub);
        let list2 = DomKeyedList::from_raw(list.as_value());
        list2.begin();
        let _ = list2.get_existing(stub);
        list2.record_hit(stub, stub);
        list2.record_new(stub, stub);
        list2.commit(stub);
        list2.clear_if_nonempty(stub);
        list2.unmount_all(stub);

        let if_slot = dom_if_new(stub, stub);
        assert_eq!(dom_if_branch(if_slot), -1);
        let _ = dom_if_state(if_slot);
        dom_if_set(if_slot, 0, stub, stub);
        dom_if_clear(if_slot, stub);
        dom_if_unmount(if_slot, stub);

        // Type-check shell hooks and `set_flush` signatures without invoking host-only JsFn::new.
        struct ShellArgs {
            ctrl: DomCtrl,
            flush: JsFn<(), ()>,
            on_mount: JsFn<(JsValue,), ()>,
            on_patch: JsFn<(), ()>,
            on_unmount: JsFn<(), ()>,
        }

        fn check_shell_surface(args: ShellArgs) -> Element {
            args.ctrl.set_flush(args.flush);
            let c = dom_island_ensure_ctrl("div", 2, move |_| {
                (args.on_mount, args.on_patch, args.on_unmount)
            });
            dom_island_commit(c)
        }
        let _keep: fn(ShellArgs) -> Element = check_shell_surface;
    }
}
