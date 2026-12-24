//! Direct-DOM island runtime for release `mires-react` builds.
//!
//! Linker-classified islands mount a React 19 shell element once and perform subsequent updates
//! directly on real DOM nodes via the universal ES2018 reconciler, hook dispatcher, batched
//! state flusher, and in-place SSR adopter (`dom_recon_rt`).

#[cfg(mires)]
use mires::js_bindings;
#[cfg(not(mires))]
use mires::HostHandle;
use mires::{JsFn, JsValue};

use crate::element::Element;

#[cfg(not(mires))]
#[inline(always)]
fn host_stub_value() -> JsValue {
    HostHandle::__host_stub(0).as_value()
}

// ---------------------------------------------------------------------------------------------
// Capability detection
// ---------------------------------------------------------------------------------------------

/// Returns `true` in release `mires` browser/DOM environments where Direct-DOM islands can mount,
/// and `false` in debug builds, SSR passes, native tests, or non-DOM runtimes.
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
        #[cfg(feature = "ssr")]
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
    module = "react";

    #[js(call = "useState")]
    fn react_use_state_val(init: JsValue) -> JsValue;
}

#[cfg(mires)]
js_bindings! {
    module = "react-dom";

    #[js(call = "createPortal")]
    fn react_create_portal_raw(children: JsValue, container: JsValue, key: JsValue) -> JsValue;
}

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

    #[js(method = "p")]
    fn rt_recon_prepare(
        rt: JsValue,
        ref_obj: JsValue,
        raw_props: JsValue,
        render_fn: JsValue,
        set_shell: JsValue,
        portal_fn: JsValue,
    ) -> JsValue;

    #[js(method = "o")]
    fn rt_recon_output(rt: JsValue, ctrl: JsValue) -> JsValue;
}

/// Pure JS event-batching and event-name mapping helper (does not touch `document`).
///
/// Method table: `b` begin, `e` end, `en` enqueueReconCtrl, `ev` domEventName.
#[cfg(mires)]
#[inline(always)]
fn batch_rt() -> JsValue {
    mires::js!(
        r#"(function(){var d=0,f=0,q=[],w=[],m=Object.create(null);m.onDoubleClick="dblclick";function dr(){if(f)return;f=1;var a=null,i=0;try{while(q.length>0){a=q;q=w;w=a;for(i=0;i<a.length;i++){var c=a[i];c.q=0;if(c.m&&c.fl)c.fl()}a.length=0;a=null}}finally{if(a!==null){for(var k=i;k<a.length;k++)a[k].q=0;a.length=0}for(var j=0;j<q.length;j++)q[j].q=0;q.length=0;f=0}}function b(){d++}function e(){if(--d===0)dr()}function en(c){if(!c.q){c.q=1;q.push(c);if(d===0&&!f)dr()}}function ev(el,n){if(n==="onChange"){var t=el.tagName;return t==="SELECT"||(t==="INPUT"&&(el.type==="checkbox"||el.type==="radio"||el.type==="file"))?"change":"input"}var k=m[n];return k!==undefined?k:(m[n]=n.slice(2).toLowerCase())}return {b:b,e:e,en:en,ev:ev}})()"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn patch_bool_attr_fn() -> JsValue {
    mires::js!(
        r#"(function(){var bo=Object.create(null),m=Object.create(null),a="disabled selected readOnly required multiple hidden open autoFocus muted loop controls autoPlay noValidate reversed inert default defer async isMap allowFullScreen playsInline formNoValidate itemScope noModule disablePictureInPicture disableRemotePlayback".split(" "),p="disabled checked selected readOnly required multiple hidden open autofocus muted loop controls autoplay noValidate reversed inert default defer async".split(" "),i;for(i=0;i<a.length;i++){var l=a[i].toLowerCase();bo[a[i]]=bo[l]=l}for(i=0;i<p.length;i++)m[p[i]]=p[i];m.readonly="readOnly";m.autoFocus="autofocus";m.autoPlay="autoplay";m.novalidate="noValidate";m.ismap="isMap";m.allowfullscreen="allowFullscreen";return function(e,k,x){var n=bo[k];if(n===undefined)return 0;var b=!!x;if(b)e.setAttribute(n,"");else e.removeAttribute(n);var pm=m[n];if(pm!==undefined&&typeof e[pm]==="boolean"&&e[pm]!==b)e[pm]=b;return 1}})()"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn patch_style_fn() -> JsValue {
    mires::js!(
        r#"(function(){var u=Object.create(null),a="animationIterationCount aspectRatio borderImageOutset borderImageSlice borderImageWidth boxFlex boxFlexGroup boxOrdinalGroup columnCount columns flex flexGrow flexPositive flexShrink flexNegative flexOrder gridArea gridRow gridRowEnd gridRowSpan gridRowStart gridColumn gridColumnEnd gridColumnSpan gridColumnStart fontWeight lineClamp lineHeight opacity order orphans scale tabSize widows zIndex zoom fillOpacity floodOpacity stopOpacity strokeDasharray strokeDashoffset strokeMiterlimit strokeOpacity strokeWidth".split(" ");for(var i=0;i<a.length;i++)u[a[i]]=1;var H=Object.prototype.hasOwnProperty;function clr(s,k){if(k.indexOf("--")===0)s.removeProperty(k);else s[k==="float"?"cssFloat":k]=""}return function(e,p,n){var s=e.style,hp=p!==null&&typeof p==="object",hn=n!==null&&typeof n==="object",i,ks,k,v,c,w;if(hp){ks=Object.keys(p);for(i=0;i<ks.length;i++){k=ks[i];if(!hn||!H.call(n,k))clr(s,k)}}if(hn){ks=Object.keys(n);for(i=0;i<ks.length;i++){k=ks[i];v=n[k];if(hp&&H.call(p,k)&&p[k]===v)continue;c=k.indexOf("--")===0;if(v===null||v===undefined||typeof v==="boolean"||v==="")clr(s,k);else{w=typeof v==="number"&&!c&&!u[k]?v+"px":""+v;if(c)s.setProperty(k,w);else s[k==="float"?"cssFloat":k]=w}}}}})()"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn svg_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(){var SN="http://www.w3.org/2000/svg",XN="http://www.w3.org/1999/xlink",SK=Object.create(null),SC=Object.create(null),a="viewBox preserveAspectRatio gradientUnits gradientTransform patternUnits patternContentUnits patternTransform clipPathUnits maskUnits maskContentUnits filterUnits primitiveUnits markerUnits markerWidth markerHeight refX refY stdDeviation baseFrequency numOctaves seed stitchTiles surfaceScale specularConstant specularExponent diffuseConstant kernelMatrix kernelUnitLength targetX targetY edgeMode tableValues pathLength textLength lengthAdjust startOffset spreadMethod systemLanguage requiredExtensions requiredFeatures calcMode keyTimes keySplines keyPoints repeatCount repeatDur attributeName attributeType zoomAndPan viewTarget xChannelSelector yChannelSelector limitingConeAngle pointsAtX pointsAtY pointsAtZ".split(" "),i;for(i=0;i<a.length;i++)SK[a[i]]=1;SC.tabIndex="tabindex";SC.xmlns="xmlns";function sA(k){var c=SC[k];return c!==undefined?c:(SC[k]=SK[k]?k:k.replace(/([A-Z])/g,"-$1").toLowerCase())}function xH(d,v){if(v===undefined||v===null||v===false)d.removeAttributeNS(XN,"xlink:href");else d.setAttributeNS(XN,"xlink:href",typeof v==="string"?v:""+v)}return {n:SN,a:sA,x:xH}})()"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn ctx_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(K){var H=K.H,gp=K.gp,iE=K.iE,PT=K.sf("provider"),CT=K.sf("context");function iP(t){return t!==null&&typeof t==="object"&&H.call(t,"$$typeof")&&(t.$$typeof===PT||t.$$typeof===CT)}function cX(t){return t!==null&&typeof t==="object"&&H.call(t,"_context")&&t._context?t._context:t}function mkPr(e,cx,u){return {k:5,el:e,ctx:cX(e.type),val:gp(e.props,"value"),subs:new Set(),parent:cx,ch:null,up:u,idx:0}}function uS(c){if(c.sb!==null){c.sb.forEach(function(p){p.subs.delete(c)});c.sb.clear()}}function nS(r){if(r.subs.size>0){var ss=[];r.subs.forEach(function(sb){ss.push(sb)});for(var i=0;i<ss.length;i++)if(ss[i].m&&ss[i].gen!==K.g&&K.ch)K.ch.d(ss[i],0)}}function nL(cg){for(var i=0;i<cg.length;i++)nS(cg[i])}function ux(x){var g=cX(x),c=K.rt.a,p=c.ctx;while(p!==null){if(p.ctx===g){p.subs.add(c);if(c.sb===null)c.sb=new Set();c.sb.add(p);return p.val}p=p.parent}if(g!==null&&typeof g==="object"){if(H.call(g,"_currentValue")&&g._currentValue!==undefined)return g._currentValue;if(H.call(g,"_defaultValue"))return g._defaultValue}return undefined}function uP(e){var c=e;while(iE(c)&&iP(c.type))c=gp(c.props,"children");return c}function bPC(e){var tp=null,pv=null,c=e;while(iE(c)&&iP(c.type)){var pr=mkPr(c,pv,pv);if(pv!==null)pv.ch=pr;else tp=pr;pv=pr;c=gp(c.props,"children")}return {top:tp,leaf:pv,inner:c}}function pPr(p,r,nx,sv,R,af){var cn=cX(nx.type);if(r.k===5&&r.ctx===cn){var nv=gp(nx.props,"value"),cg=!Object.is(r.val,nv);if(cg)r.val=nv;var pp=gp(r.el.props,"children"),pn=gp(nx.props,"children");if(pp!==pn){r.ch=K.pN(p,r.ch,pn,sv,r,R,af);r.ch.up=r}r.el=nx;if(cg)nS(r);return r}return null}function rR(oR,cE){var cg=null;while(oR!==null&&oR.k===5&&iE(cE)&&iP(cE.type)){if(oR.ctx!==cX(cE.type))break;var nv=gp(cE.props,"value");if(!Object.is(oR.val,nv)){oR.val=nv;if(cg===null)cg=[oR];else cg.push(oR)}oR.el=cE;oR=oR.ch;cE=gp(cE.props,"children")}return [oR,cE,cg]}K.rt.ux=ux;return {i:iP,m:mkPr,u:uS,n:nL,up:uP,b:bPC,p:pPr,r:rR}})"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn portal_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(K){var iN=K.iN,iE=K.iE,gp=K.gp,FT=K.FT,inc=K.inc;function hF(v){var st=[v];while(st.length>0){var x=st.pop();if(iN(x))continue;if(Array.isArray(x)){for(var i=0;i<x.length;i++)st.push(x[i]);continue}if(iE(x)){var t=x.type;if(typeof t==="string"||(K.ch&&K.ch.i(t)))continue;if(t===FT||(K.cx&&K.cx.i(t))){st.push(gp(x.props,"children"));continue}return true}}return false}function aP(R,e,h){if(K.tp)e=K.tp.v(e);if(R.pm===null)R.pm=new Map();var id=++R.pseq,sl={id:id,el:e,host:h};R.pm.set(id,sl);R.pd=1;return sl}function dP(R,sl){if(R.pm!==null)R.pm.delete(sl.id);R.pd=1}function rP(c){if(c.pm===null||c.pm.size===0){c.pl=null;return}var a=[];c.pm.forEach(function(sl){var el=K.tp?K.tp.v(sl.el):sl.el;a.push(c.pfn(el,sl.host,"p"+sl.id))});c.pl=a}function clP(c){if(c.pm!==null){c.pm.clear();c.pl=null;c.pd=0}}function fP(R){if(R.pd){R.pd=0;rP(R);R.sp=1;R.setShell(inc)}}return {h:hF,a:aP,d:dP,cl:clP,f:fP}})"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn extra_hooks_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(K){var rt=K.rt,B=K.B,H=K.H,gp=K.gp,iq=0;function dE(a,b){if(a===undefined||b===undefined)return false;if(a===null||b===null)return a===b;var n=a.length;if(n!==b.length)return false;for(var i=0;i<n;i++)if(!Object.is(a[i],b[i]))return false;return true}function ur(r,a,f){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=[typeof f==="function"?f(a):a,null,r];e[1]=function(x){var n=e[2](e[0],x);if(!Object.is(n,e[0])){e[0]=n;if(c.m)B.en(c);else if(c.pe0!==undefined)c.pe0=null}};c.h[i]=e}else e[2]=r;return e}function uf(a){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e={current:a};c.h[i]=e}return e}function um(f,d){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){var v=f();e=[d,v];c.h[i]=e;return v}if(d===undefined||!dE(e[0],d)){e[0]=d;e[1]=f()}return e[1]}function aE(q,f,d){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e={d:d,f:f,c:null,m:0,k:q};c.h[i]=e;c.ef.push(e);(q?c.pe:c.le).push(e)}else{var pd=e.d;e.d=d;e.f=f;if(!e.m||d===undefined||!dE(pd,d))(q?c.pe:c.le).push(e)}}function ue(f,d){aE(1,f,d)}function ul(f,d){aE(0,f,d)}function ui(){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=":md"+(++iq)+":";c.h[i]=e}return e}function rEQ(q){if(q.length===0)return;var l=q.slice();q.length=0;for(var i=0;i<l.length;i++){var e=l[i],cl=e.c;e.c=null;if(typeof cl==="function")cl();e.m=1;var r=e.f();if(typeof r==="function")e.c=r}}function fAE(R,S){B.b();try{while(R.cle.length>0){var cl=R.cle.slice();R.cle.length=0;for(var i=0;i<cl.length;i++)if(cl[i].m)rEQ(cl[i].le)}if(S.m)rEQ(S.le);while(R.cpe.length>0){var cp=R.cpe.slice();R.cpe.length=0;for(var j=0;j<cp.length;j++)if(cp[j].m)rEQ(cp[j].pe)}if(S.m)rEQ(S.pe)}finally{B.e()}}function cEF(c){var ef=c.ef;for(var i=0;i<ef.length;i++){var e=ef[i],cl=e.c;e.c=null;e.m=0;if(typeof cl==="function")cl()}c.le.length=0;c.pe.length=0}function gR(e){var r=gp(e.props,"ref");if(r===undefined&&H.call(e,"ref"))r=e.ref;return r===undefined?null:r}function dR(r){if(r.rc!==null){var cl=r.rc;r.rc=null;r.ref=null;cl()}else if(r.ref!==null){var x=r.ref;r.ref=null;if(typeof x==="function")x(null);else if(typeof x==="object")x.current=null}}function aR(r,x,d){r.ref=x;if(typeof x==="function"){var cl=x(d);if(typeof cl==="function")r.rc=cl}else if(x!==null&&typeof x==="object")x.current=d}function aR2(r,e,d){var rf=gR(e);if(rf!==null)aR(r,rf,d)}function pR(r,nx){var nr=gR(nx);if(r.ref!==nr){dR(r);if(nr!==null)aR(r,nr,r.dom)}}function qE(R,c){if(c.le.length>0)R.cle.push(c);if(c.pe.length>0)R.cpe.push(c)}rt.ur=ur;rt.uf=uf;rt.um=um;rt.ue=ue;rt.ul=ul;rt.ui=ui;return {fa:fAE,ce:cEF,qe:qE,dr:dR,ar:aR2,pr:pR}})"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn child_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(K){var H=K.H,rU=K.rU,mN=K.mN,pN=K.pN,umR=K.umR,nDL=K.nDL,bG=K.bG,bTP=K.bTP,FB=K.FB;function iC(t){return typeof t==="function"&&H.call(t,"__mires_dom")&&t.__mires_dom===1}function mkC(cx,R,fn,p,pd,sv){var cc={h:[],i:0,le:[],pe:[],ef:[],ctx:cx,sb:null,root:R,fn:fn,props:p,pass:0,m:1,q:0,pd:pd,svg:sv,rec:null,ownRec:null,gen:K.g,fl:null};cc.fl=function(){dFC(cc,1)};return cc}function aDO(r){var c=r;while(c!==null){var u=c.up;if(u===null||u.k===2)return null;if(u.k===3){var d=nDL(u.items,c.idx+1,null);if(d!==null)return d}c=u}return null}function dFC(c,so){if(!c.m)return;if(so)bG();c.gen=K.g;var nx=rU(c,c.fn,c.props),af=aDO(c.ownRec),R=c.root;try{c.rec=pN(c.pd,c.rec,nx,c.svg,c.ctx,R,af);c.rec.up=c.ownRec}catch(er){if(er===FB){bTP(R,rU(R,R.fn,R.props),1);return}throw er}if(so){if(K.eh)K.eh.fa(R,c);if(K.pt)K.pt.f(R)}else if(K.eh)K.eh.qe(R,c)}function mC(rp,v,sv,cx,R,bf,fg){var et=v.type,cc=mkC(cx,R,et,v.props,rp,sv),cr={k:6,el:v,fn:et,ctrl:cc,up:null,idx:0};cc.ownRec=cr;cc.rec=mN(rp,rU(cc,et,v.props),sv,cx,R,bf,fg);cc.rec.up=cr;if(K.eh)K.eh.qe(R,cc);return cr}function pC(p,r,nx,sv,cx,R,af){var et=nx.type;if(r.k===6&&r.fn===et){var cc=r.ctrl;cc.props=nx.props;cc.ctx=cx;cc.gen=K.g;cc.rec=pN(p,cc.rec,rU(cc,et,nx.props),sv,cx,R,af);cc.rec.up=r;if(K.eh)K.eh.qe(R,cc);r.el=nx;return r}return null}function uC(p,r,rm,R){var cc=r.ctrl;cc.m=0;cc.q=0;if(K.cx)K.cx.u(cc);if(cc.rec!==null){umR(p,cc.rec,rm,R);cc.rec=null}if(K.eh)K.eh.ce(cc)}function aC(pd,v,cu,sv,cx,R,pl,aN){var t=v.type,cc=mkC(cx,R,t,v.props,pd,sv);pl.cc.push(cc);var cr2={k:6,el:v,fn:t,ctrl:cc,up:null,idx:0};cc.ownRec=cr2;var cR2=aN(pd,rU(cc,t,v.props),cu,sv,cx,R,pl);if(cR2===null)return null;cR2.up=cr2;cc.rec=cR2;return cr2}return {i:iC,m:mC,p:pC,u:uC,a:aC,d:dFC}})"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn tpl_plugin_factory() -> JsValue {
    mires::js!(
        r#"(function(K,T){var H=K.H,TT=K.TT,ET=K.ET,rt=K.rt,sAt=K.sAt,sV=K.sV,dO=K.dO,iE=K.iE,HA=K.HA,SV=K.sv,ST=[];
function hS(d){if(typeof d==="number")return 1;if(typeof d==="string")return 0;if(d[2]!==null)return 1;var c=d[3];if(c!==null){for(var i=0;i<c.length;i++)if(hS(c[i]))return 1}return 0}
function bTp(d,tp){var sb=d[2],i;if(sb!==null)for(i=0;i<sb.length;i+=2)tp.push(sb[i]);var c=d[3];if(c===null)return;var ls=-1;for(i=c.length-1;i>=0;i--)if(hS(c[i])){ls=i;break}if(ls<0)return;tp.push(-1);for(i=0;i<=ls;i++){if(i>0)tp.push(-2);var ci=c[i];if(typeof ci==="number")tp.push(ci);else if(typeof ci!=="string"&&hS(ci))bTp(ci,tp)}tp.push(-3)}
function cT(sp,dc){var t=dc.createElement("template");t.innerHTML=sp[1];var r0=t.content.firstChild,st=[r0];while(st.length>0){var x=st.pop(),c=x.firstChild;while(c!==null){var nx=c.nextSibling;if(c.nodeType===8){if(c.data==="")x.replaceChild(dc.createTextNode(""),c);else if(c.data==="|")x.removeChild(c)}else if(c.nodeType===1)st.push(c);c=nx}}var tp=[];bTp(sp[4],tp);sp[5]=r0;sp[6]=tp;return r0}
function cap(dm,tp,nd){var cur=dm,sp0=0;for(var i=0,n=tp.length;i<n;i++){var c=tp[i];if(c>=0)nd[c]=cur;else if(c===-1){ST[sp0++]=cur;cur=cur.firstChild}else if(c===-2)cur=cur.nextSibling;else{cur=ST[--sp0];ST[sp0]=null}}}
function sCl(d,v){if(v===undefined||v===null||v===false){if(d.hasAttribute("class"))d.removeAttribute("class")}else{var cs=typeof v==="string"?v:""+v;if(d.className!==cs||(cs===""&&!d.hasAttribute("class")))d.className=cs}}
function aSt(d,stp){for(var i=0;i<stp.length;i+=2){var k=stp[i],v=stp[i+1];if(k==="className")sCl(d,v);else if(k==="htmlFor")sAt(d,"for",v,0);else if(k.indexOf("data-")===0||k.indexOf("aria-")===0)sAt(d,k,v,1);else sAt(d,HA[k]||k,v,0)}}
function aSl(sp,nd,sv,skT){var ops=sp[2],at=sp[3];for(var i=0,n=ops.length;i<n;i++){var o=ops[i];if(o===0){if(!skT)nd[i].data=sV(sv[i])}else if(o===1)sCl(nd[i],sv[i]);else sAt(nd[i],at[i],sv[i],o===3?1:0)}}
function mT(rp,v,bf,fg){var sp=T[v.t],dc=dO(rp),r0=sp.length>5?sp[5]:cT(sp,dc),dm=r0.cloneNode(true),nd=new Array(sp[2].length);if(sp[6].length>0)cap(dm,sp[6],nd);aSl(sp,nd,v.s,0);(fg!==null?fg:rp).insertBefore(dm,fg!==null?null:bf);return {k:8,el:v,t:v.t,dom:dm,n:nd,s:v.s,up:null,idx:0}}
function mTR(h,v,lf){var sp=T[v.t],dc=dO(h),r0=sp.length>5?sp[5]:cT(sp,dc),cl=r0.cloneNode(true),ra=r0.attributes,i;for(i=0;i<ra.length;i++){var a=ra[i];if(h.getAttribute(a.name)!==a.value)h.setAttribute(a.name,a.value)}while(cl.firstChild!==null)h.appendChild(cl.firstChild);var nd=new Array(sp[2].length);if(sp[6].length>0)cap(h,sp[6],nd);aSl(sp,nd,v.s,0);return {k:8,el:v,t:v.t,dom:h,n:nd,s:v.s,up:lf,idx:0}}
function pT(r,nx){if(r.el===nx)return;var sp=T[r.t],ops=sp[2],at=sp[3],nd=r.n,ov=r.s,nv=nx.s;for(var i=0,n=ops.length;i<n;i++){var v=nv[i];if(ov[i]===v)continue;var o=ops[i];if(o===0)nd[i].data=typeof v==="string"?v:""+v;else if(o===1)sCl(nd[i],v);else sAt(nd[i],at[i],v,o===3?1:0)}r.s=nv;r.el=nx}
function mkN(d,k,s){var pr={},stp=d[1],sb=d[2],ch=d[3],i;if(stp!==null)for(i=0;i<stp.length;i+=2)pr[stp[i]]=stp[i+1];if(sb!==null)for(i=0;i<sb.length;i+=2)pr[sb[i+1]]=s[sb[i]];if(ch!==null){var n=ch.length;if(n===1){var c0=ch[0];pr.children=typeof c0==="number"?s[c0]:typeof c0==="string"?c0:mkN(c0,null,s)}else if(n>1){var a=new Array(n);for(i=0;i<n;i++){var ci=ch[i];a[i]=typeof ci==="number"?s[ci]:typeof ci==="string"?ci:mkN(ci,null,s)}pr.children=a}}return {$$typeof:ET,type:d[0],key:k,ref:null,props:pr}}
function mkV(id,k,s){return mkN(T[id][4],k,s)}
function mk(v){return mkV(v.t,v.key,v.s)}
function tag(v){return T[v.t][0]}
function san(x){if(x===null||typeof x!=="object")return x;if(x.$$typeof===TT)return mkV(x.t,x.key,x.s);if(Array.isArray(x)){var ch=null;for(var i=0,n=x.length;i<n;i++){var xi=x[i],si=san(xi);if(si!==xi){if(ch===null)ch=x.slice(0,i);ch.push(si)}else if(ch!==null)ch.push(xi)}return ch!==null?ch:x}if(iE(x)){var pr=x.props;if(pr!==null&&pr!==undefined&&typeof pr==="object"&&H.call(pr,"children")){var pc=pr.children,sc=san(pc);if(sc!==pc){var np={},pk;for(pk in pr)if(H.call(pr,pk))np[pk]=pr[pk];np.children=sc;return {$$typeof:x.$$typeof,type:x.type,key:x.key,ref:H.call(x,"ref")?x.ref:null,props:np}}}}return x}
function aEl(dm,desc,nd,sv,pl,sC){if(SV&&dm.namespaceURI!==undefined&&dm.namespaceURI===SV.n)return 0;if(desc[1]!==null)pl.ts.push([dm,desc[1]]);var sb=desc[2],i;if(sb!==null)for(i=0;i<sb.length;i+=2)nd[sb[i]]=dm;var ch=desc[3],c2={n:dm.firstChild};if(ch!==null){for(i=0;i<ch.length;i++){var ci=ch[i];if(typeof ci==="number"){var s=sV(sv[ci]);sC(c2,pl);if(c2.n!==null&&c2.n.nodeType===3&&(s!==""||c2.n.data==="")){var tn=c2.n;c2.n=tn.nextSibling;nd[ci]=tn;if(tn.data!==s)pl.tx.push([{dom:tn,txt:tn.data},s])}else if(s===""){var et=dO(dm).createTextNode("");pl.in0.push([dm,et,c2.n]);nd[ci]=et}else return 0}else if(typeof ci==="string"){sC(c2,pl);if(c2.n!==null&&c2.n.nodeType===3&&(ci!==""||c2.n.data==="")){var tn2=c2.n;c2.n=tn2.nextSibling;if(tn2.data!==ci)pl.tx.push([{dom:tn2,txt:tn2.data},ci])}else if(ci!=="")return 0}else{sC(c2,pl);var cd=c2.n;if(cd===null||cd.nodeType!==1||cd.tagName.toUpperCase()!==ci[0].toUpperCase())return 0;c2.n=cd.nextSibling;if(!aEl(cd,ci,nd,sv,pl,sC))return 0}}}sC(c2,pl);if(c2.n!==null)return 0;return 1}
function aT(pd,v,cu,pl,sC){var sp=T[v.t];sC(cu,pl);var dm=cu.n;if(dm===null||dm.nodeType!==1||dm.tagName.toUpperCase()!==sp[0].toUpperCase())return null;cu.n=dm.nextSibling;var nd=new Array(sp[2].length);if(!aEl(dm,sp[4],nd,v.s,pl,sC))return null;pl.tp.push([sp,nd,v.s]);return {k:8,el:v,t:v.t,dom:dm,n:nd,s:v.s,up:null,idx:0}}
function aTR(h,v,lf,pl,sC){var sp=T[v.t];if(h.tagName.toUpperCase()!==sp[0].toUpperCase())return null;var nd=new Array(sp[2].length);if(!aEl(h,sp[4],nd,v.s,pl,sC))return null;pl.tp.push([sp,nd,v.s]);return {k:8,el:v,t:v.t,dom:h,n:nd,s:v.s,up:lf,idx:0}}
function mkT(id,k,s){return rt.m?{$$typeof:TT,t:id,key:k,s:s}:mkV(id,k,s)}
function mkD(id,k,s){return {$$typeof:TT,t:id,key:k,s:s}}
rt.t=mkT;rt.d=mkD;
return {m:mT,mr:mTR,p:pT,mk:mk,v:san,tag:tag,a:aT,ar:aTR,al:aSl,as:aSt}})"#
    )
}

#[cfg(all(mires, not(feature = "browser-dom-only")))]
#[inline(never)]
fn ssr_adopt_factory() -> JsValue {
    mires::js!(
        r#"(function(K){var TT=K.TT,FT=K.FT,FB=K.FB,iN=K.iN,iT=K.iT,dO=K.dO,gp=K.gp,iE=K.iE,iK=K.iK,kA=K.kA,pP=K.pP,mkE=K.mkE,mkH=K.mkH,CX=K.cx,PT=K.pt,EH=K.eh,CH=K.ch,SV=K.sv,TP=K.tp;
function sC(cu,pl){while(cu.n!==null&&cu.n.nodeType===8){pl.cm.push(cu.n);cu.n=cu.n.nextSibling}}
function aA(pl){for(var i=0;i<pl.cc.length;i++){var cc=pl.cc[i];cc.m=0;if(CX)CX.u(cc)}}
function aH(dm,v,t,eS,cx,u,R,pl){var cS=t==="foreignObject"?0:eS,pr=v.props||null,dh=gp(pr,"dangerouslySetInnerHTML");if(dh!==undefined&&dh!==null)return null;if(!EH)K.cr(v,pr);var hr=mkH(v,t,dm,eS,cS,u),ch=gp(pr,"children");if(!iN(ch)){if(PT&&PT.h(ch)){if(R.pfn===null)throw FB;return null}var c2={n:dm.firstChild},cR=aN(dm,ch,c2,cS,cx,R,pl);if(cR===null)return null;sC(c2,pl);if(c2.n!==null)return null;cR.up=hr;hr.ch=cR}else if(t!=="textarea"){var e2={n:dm.firstChild};sC(e2,pl);if(e2.n!==null)return null}pl.hs.push(hr);return hr}
function aN(pd,v,cu,sv,cx,R,pl){if(iN(v))return mkE(v);var tv=typeof v;if(iT(tv)){var s=tv==="string"?v:""+v;sC(cu,pl);if(cu.n!==null&&cu.n.nodeType===3&&(s!==""||cu.n.data==="")){var tn=cu.n;cu.n=tn.nextSibling;var tr={k:1,el:v,dom:tn,txt:tn.data,up:null,idx:0};if(tn.data!==s)pl.tx.push([tr,s]);return tr}if(s===""){var et=dO(pd).createTextNode("");pl.in0.push([pd,et,cu.n]);return {k:1,el:v,dom:et,txt:"",up:null,idx:0}}return null}if(Array.isArray(v)){var ky=kA(v)?1:0,nL=v.length,it=new Array(nL),ks=ky?new Array(nL):null,lr={k:3,el:v,keyed:ky,items:it,keys:ks,up:null,idx:0};for(var i=0;i<nL;i++){var cr=aN(pd,v[i],cu,sv,cx,R,pl);if(cr===null)return null;cr.up=lr;cr.idx=i;it[i]=cr;if(ky)ks[i]=iK(v[i],i)}return lr}if(TP!==null&&v!==null&&typeof v==="object"&&v.$$typeof===TT){if(sv)return aN(pd,TP.mk(v),cu,sv,cx,R,pl);return TP.a(pd,v,cu,pl,sC)}if(iE(v)){var t=v.type;if(typeof t==="string"){if(t==="svg"&&SV===null)throw FB;sC(cu,pl);var dm=cu.n;if(dm===null||dm.nodeType!==1||dm.tagName.toUpperCase()!==t.toUpperCase())return null;var eS=SV&&(sv||t==="svg")?1:0;if(SV&&dm.namespaceURI!==undefined&&((eS===1)!==(dm.namespaceURI===SV.n)))return null;cu.n=dm.nextSibling;return aH(dm,v,t,eS,cx,null,R,pl)}if(t===FT){var fr={k:4,el:v,ch:null,up:null,idx:0},fc=aN(pd,gp(v.props,"children"),cu,sv,cx,R,pl);if(fc===null)return null;fc.up=fr;fr.ch=fc;return fr}if(CX&&CX.i(t)){var pr2=CX.m(v,cx,null),pc=aN(pd,gp(v.props,"children"),cu,sv,pr2,R,pl);if(pc===null)return null;pc.up=pr2;pr2.ch=pc;return pr2}if(CH&&CH.i(t))return CH.a(pd,v,cu,sv,cx,R,pl,aN);if(R.pfn===null)throw FB;return null}return null}
return function aHR(h,e,c){var ch=CX?CX.b(e):null,in0=ch?ch.inner:e,lf=ch?ch.leaf:null,pl={hs:[],cm:[],in0:[],tx:[],cc:[],tp:[],ts:[]},hr;if(TP!==null&&in0!==null&&typeof in0==="object"&&in0.$$typeof===TT){hr=TP.ar(h,in0,lf,pl,sC)}else{var et=in0.type;if(et==="svg"&&SV===null)throw FB;var eS=SV&&et==="svg"?1:0;hr=aH(h,in0,et,eS,lf,lf,c,pl)}if(hr===null){aA(pl);return false}var i;for(i=0;i<pl.cm.length;i++){var cm=pl.cm[i];if(cm.parentNode)cm.parentNode.removeChild(cm)}for(i=0;i<pl.in0.length;i++){var ix=pl.in0[i];ix[0].insertBefore(ix[1],ix[2])}for(i=0;i<pl.tx.length;i++){var tx=pl.tx[i];tx[0].dom.data=tx[1];tx[0].txt=tx[1]}for(i=0;i<pl.hs.length;i++){var x=pl.hs[i],xp=x.el.props||null;pP(x.dom,null,xp,x.svg,x,1);x.props=xp;if(EH)EH.ar(x,x.el,x.dom)}if(TP){for(i=0;i<pl.ts.length;i++)TP.as(pl.ts[i][0],pl.ts[i][1]);for(i=0;i<pl.tp.length;i++)TP.al(pl.tp[i][0],pl.tp[i][1],pl.tp[i][2],1)}for(i=0;i<pl.cc.length;i++)if(EH)EH.qe(c,pl.cc[i]);if(lf!==null){lf.ch=hr;c.recon=ch.top}else c.recon=hr;return true}})"#
    )
}

#[cfg(mires)]
#[inline(never)]
fn dom_island_plugins() -> JsValue {
    #[cfg(not(feature = "browser-dom-only"))]
    let adopt = ssr_adopt_factory();
    #[cfg(feature = "browser-dom-only")]
    let adopt = JsValue::null();
    mires::js_arr11(
        JsValue::erase("__mires_dom_plugins_v1"),
        adopt,
        ctx_plugin_factory(),
        portal_plugin_factory(),
        extra_hooks_plugin_factory(),
        child_plugin_factory(),
        svg_plugin_factory(),
        patch_style_fn(),
        patch_bool_attr_fn(),
        tpl_plugin_factory(),
        JsValue::null(),
    )
}

/// Universal Direct-DOM hook dispatcher and reconciler singleton (pure ES2018, zero `document`
/// access at module load time, `Object.prototype`-pollution safe).
///
/// Exposed surface:
/// - `a`: active island/child controller (`null` outside an island render)
/// - `us`, `c` (core) and `ur`, `uf`, `um`, `ue`, `ul`, `ux`, `ui` (via optional plugins)
/// - `p`: shell prepare (`rt_recon_prepare`), `o`: shell output (`rt_recon_output`)
#[cfg(mires)]
#[inline(always)]
fn dom_recon_rt() -> JsValue {
    mires::js_once(|| {
        let jsx_keyed = JsFn::<(JsValue, JsValue, JsValue), JsValue>::new(
            |tag: JsValue, props: JsValue, key: JsValue| {
                crate::element::raw_jsx_type_keyed(
                    tag,
                    mires::JsObject::from_value_unchecked(props),
                    key,
                )
                .as_value()
            },
        )
        .as_value();
        let factory = mires::js!(
            r#"(function(B,JX,P){function sf(s){return Symbol.for("react."+s)}function mS(s){var o=Object.create(null),a=s.split(" "),i=0;for(;i<a.length;i++)o[a[i]]=1;return o}var H=Object.prototype.hasOwnProperty,TT=Symbol(),ET=sf("transitional.element"),E2=sf("element"),FT=sf("fragment"),MS=sf("memo_cache_sentinel"),EH0={__html:""},ED=[],FB={},SV=P[6],PS=P[7],PB=P[8],VD=mS("area base br col embed hr img input link meta param source track wbr"),EN=mS("draggable spellCheck contentEditable autoCorrect translate"),HA=Object.create(null);
(function(){var i,b="tabIndex colSpan rowSpan maxLength minLength autoComplete spellCheck contentEditable crossOrigin noValidate encType formAction formEncType formMethod formTarget inputMode enterKeyHint srcSet srcDoc srcLang useMap dateTime accessKey referrerPolicy fetchPriority charSet autoCapitalize autoCorrect cellPadding cellSpacing frameBorder marginHeight marginWidth mediaGroup".split(" ");for(i=0;i<b.length;i++)HA[b[i]]=b[i].toLowerCase();HA.httpEquiv="http-equiv";HA.acceptCharset="accept-charset"})();
function inc(v){return v+1}function bG(){K.g=(K.g+1)|0;if(K.g===0)K.g=1}function iN(v){return v===null||v===undefined||typeof v==="boolean"}function iT(t){return t==="string"||t==="number"||t==="bigint"}function sV(v){return typeof v==="string"?v:""+v}function dO(n){return (n&&n.ownerDocument)||document}function gp(o,k){return o!==null&&o!==undefined&&H.call(o,k)?o[k]:undefined}function iE(v){return v!==null&&typeof v==="object"&&H.call(v,"$$typeof")&&(v.$$typeof===ET||v.$$typeof===E2)}function iTPL(v){return TP!==null&&v!==null&&typeof v==="object"&&v.$$typeof===TT}function rTag(e){if(iTPL(e))return TP.tag(e);if(iE(e)&&typeof e.type==="string")return e.type;return null}function gK(v){if((iTPL(v)||iE(v))&&H.call(v,"key")){var k=v.key;if(k!==null&&k!==undefined)return k}return null}function iK(v,i){var k=gK(v);return k!==null?k:i}function kA(a){for(var i=0,n=a.length;i<n;i++){var v=a[i];if(iN(v))continue;return gK(v)!==null}return false}function sK(k){return k==="children"||k==="key"||k==="ref"||k==="suppressHydrationWarning"}function mkE(v){return {k:0,el:v,up:null,idx:0}}function mkH(e,t,d,s,c,u){return {k:2,el:e,tag:t,fk:t==="input"?1:t==="textarea"?2:t==="select"?3:0,pk:0,dh:0,dom:d,svg:s,csvg:c,props:null,ref:null,rc:null,ev:null,ch:null,pt:null,up:u,idx:0}}function cr(v,pr){var r0=gp(pr,"ref");if(r0===undefined&&H.call(v,"ref"))r0=v.ref;if(r0!==null&&r0!==undefined)throw FB}
var rt={a:null,m:0,us:us,c:rc,p:prep,o:out};
function rU(c,fn,p){var pv=rt.a,pm=rt.m;rt.a=c;rt.m=c.pass?0:1;c.i=0;if(EH){c.le.length=0;c.pe.length=0}if(CX)CX.u(c);try{return fn(p)}finally{rt.a=pv;rt.m=pm}}function us(a){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=[typeof a==="function"?a():a,null];e[1]=function(x){var n=typeof x==="function"?x(e[0]):x;if(!Object.is(n,e[0])){e[0]=n;if(c.m)B.en(c);else if(c.pe0!==undefined)c.pe0=null}};c.h[i]=e}return e}function rc(n){var c=rt.a,i=c.i++,e=c.h[i];if(e===undefined){e=new Array(n).fill(MS);c.h[i]=e}return e}function sS(d,p,m){if(p===null)return;var v=gp(p,"value");if(v!==undefined){var s=v===null?"":sV(v);if(d.value!==s)d.value=s}else if(m){var dv=gp(p,"defaultValue");if(dv!==undefined&&dv!==null){var ds=sV(dv);if(d.value!==ds)d.value=ds}}}
function sAt(d,a,v,e){if(v===undefined||v===null||(!e&&v===false)){if(d.hasAttribute(a))d.removeAttribute(a)}else{var s=!e&&v===true?"":sV(v);if(d.getAttribute(a)!==s)d.setAttribute(a,s)}}
function p1(d,k,pv,nv,sv,r,m,np,ad){if(k==="className"||k==="class"){if(nv===undefined||nv===null||nv===false){if(d.hasAttribute("class"))d.removeAttribute("class")}else{var cs=sV(nv);if(sv){if(d.getAttribute("class")!==cs)d.setAttribute("class",cs)}else if(d.className!==cs||(cs===""&&!d.hasAttribute("class")))d.className=cs}return}if(k==="htmlFor"){sAt(d,"for",nv,0);return}if(k==="style"){if(PS!==null)PS(d,pv,nv);else if(nv!==undefined&&nv!==null)throw FB;return}if(k==="dangerouslySetInnerHTML"){var ih=(nv!==null&&nv!==undefined&&typeof nv==="object"&&H.call(nv,"__html")&&nv.__html!==null&&nv.__html!==undefined)?""+nv.__html:"";if(d.innerHTML!==ih)d.innerHTML=ih;return}if(k==="value"||k==="defaultValue"){if(r.fk>0){if(ad)return;if(k==="value"){if(nv!==undefined){var vs=nv===null?"":sV(nv);if(d.value!==vs)d.value=vs;if(r.fk!==3&&d.defaultValue!==vs)d.defaultValue=vs}}else if(nv!==undefined&&nv!==null){var dvs=sV(nv);if(r.fk!==3&&d.defaultValue!==dvs)d.defaultValue=dvs;if(m&&gp(np,"value")===undefined&&d.value!==dvs)d.value=dvs}return}}if((k==="checked"||k==="defaultChecked")&&r.fk===1){if(ad)return;var cb=!!nv;if(k==="checked"){if(d.checked!==cb)d.checked=cb;if(d.defaultChecked!==cb)d.defaultChecked=cb}else{if(d.defaultChecked!==cb)d.defaultChecked=cb;if(m&&gp(np,"checked")===undefined&&d.checked!==cb)d.checked=cb}return}if(k.length>2&&k.charCodeAt(0)===111&&k.charCodeAt(1)===110&&k.charCodeAt(2)>=65&&k.charCodeAt(2)<=90){if(typeof nv==="function"){if(r.ev===null)r.ev=Object.create(null);var sl=r.ev[k];if(sl!==undefined)sl.fn=nv;else{var cp=k.length>9&&k.slice(-7)==="Capture",et=B.ev(d,cp?k.slice(0,-7):k),ns={t:et,c:cp,fn:nv,w:null};ns.w=function(ev){var h=ns.fn;if(typeof h==="function"){B.b();try{h(ev)}finally{B.e()}}};d.addEventListener(et,ns.w,cp);r.ev[k]=ns}}else if(r.ev!==null&&r.ev[k]!==undefined){var ol=r.ev[k];d.removeEventListener(ol.t,ol.w,ol.c);delete r.ev[k]}return}if(k.indexOf("data-")===0||k.indexOf("aria-")===0){sAt(d,k,nv,1);return}if(!sv&&PB!==null&&PB(d,k,nv))return;if(sv&&SV!==null&&k==="xlinkHref"){SV.x(d,nv);return}if(!sv&&EN[k]){sAt(d,HA[k]||k,nv,1);return}sAt(d,sv&&SV!==null?SV.a(k):(HA[k]||k),nv,0)}
function pP(d,pv,nx,sv,r,ad){if(pv===nx)return;var m=pv===null,iI=r.fk===1,k,a,b,pk=0;if(iI){a=gp(pv,"type");b=gp(nx,"type");if(a!==b){p1(d,"type",a,b,sv,r,m,nx,ad);if(r.ev!==null&&r.ev.onChange!==undefined){var nt=B.ev(d,"onChange"),oc=r.ev.onChange;if(nt!==oc.t){d.removeEventListener(oc.t,oc.w,oc.c);oc.t=nt;d.addEventListener(nt,oc.w,oc.c)}}}}if(!m&&r.pk>0){for(k in pv){if(k==="children"||!H.call(pv,k)||sK(k)||(iI&&k==="type"))continue;if(nx===null||!H.call(nx,k)||nx[k]===undefined)p1(d,k,pv[k],undefined,sv,r,false,nx,ad)}}if(nx!==null){for(k in nx){if(k==="children"||!H.call(nx,k)||sK(k)||(iI&&k==="type"))continue;pk++;b=nx[k];a=m?undefined:(H.call(pv,k)?pv[k]:undefined);if(!m&&a===b&&k!=="value"&&k!=="checked")continue;if(k==="className"&&!sv){if(b===undefined||b===null||b===false){if(d.hasAttribute("class"))d.removeAttribute("class")}else{var cs=typeof b==="string"?b:""+b;if(d.className!==cs||(cs===""&&!d.hasAttribute("class")))d.className=cs}}else p1(d,k,a,b,sv,r,m,nx,ad)}}r.pk=pk}
function fD(r){while(r!==null){var k=r.k;if(k===1||k===2||k===8)return r.dom;if(k===0||k===7)return null;if(k===4||k===5){r=r.ch;continue}if(k===6){r=r.ctrl.rec;continue}if(k===3){var it=r.items;for(var i=0,n=it.length;i<n;i++){var d=fD(it[i]);if(d!==null)return d}return null}return null}return null}function nDL(it,fr,af){for(var i=fr,n=it.length;i<n;i++){var d=fD(it[i]);if(d!==null)return d}return af}function mvR(p,r,bf){if(r===null)return;var k=r.k;if(k===1||k===2||k===8)p.insertBefore(r.dom,bf);else if(k===4||k===5)mvR(p,r.ch,bf);else if(k===6)mvR(p,r.ctrl.rec,bf);else if(k===3){var it=r.items;for(var i=0,n=it.length;i<n;i++)mvR(p,it[i],bf)}}
function umR(p,r,rm,R){if(r===null)return;var k=r.k;if(k===0)return;if(k===1||k===8){if(rm&&r.dom.parentNode===p)p.removeChild(r.dom);return}if(k===2){if(PT&&r.pt!==null){PT.d(R,r.pt);r.pt=null}if(r.ch!==null){umR(r.dom,r.ch,0,R);r.ch=null}if(r.ev!==null){var ks=Object.keys(r.ev);for(var i=0;i<ks.length;i++){var sl=r.ev[ks[i]];r.dom.removeEventListener(sl.t,sl.w,sl.c)}r.ev=null}if(EH)EH.dr(r);if(rm&&r.dom.parentNode===p)p.removeChild(r.dom);return}if(k===3){var it=r.items;for(var j=0,n=it.length;j<n;j++)umR(p,it[j],rm,R);r.items=[];if(r.keys!==null)r.keys=[];return}if(k===4){umR(p,r.ch,rm,R);r.ch=null;return}if(k===5){r.subs.clear();umR(p,r.ch,rm,R);r.ch=null;return}if(k===6&&CH){CH.u(p,r,rm,R);return}if(k===7&&PT&&r.pt!==null){PT.d(R,r.pt);r.pt=null}}
function mN(rp,v,sv,cx,R,bf,fg){if(iN(v))return mkE(v);var tv=typeof v,tg=fg!==null?fg:rp,ins=fg!==null?null:bf;if(iT(tv)){var s=tv==="string"?v:""+v,tn=dO(rp).createTextNode(s);tg.insertBefore(tn,ins);return {k:1,el:v,dom:tn,txt:s,up:null,idx:0}}if(Array.isArray(v)){var ky=kA(v)?1:0,rc={k:3,el:null,keyed:ky,items:[],keys:ky?[]:null,up:null,idx:0};if(ky)pKL(rp,rc,v,sv,cx,R,bf,fg);else pPL(rp,rc,v,sv,cx,R,bf,fg);return rc}if(iTPL(v)){if(sv)return mN(rp,TP.mk(v),sv,cx,R,bf,fg);return TP.m(rp,v,bf,fg)}if(iE(v)){var et=v.type;if(typeof et==="string"){if(et==="svg"&&SV===null)throw FB;var eS=SV&&(sv||et==="svg")?1:0,cS=et==="foreignObject"?0:eS,dc=dO(rp),dm=eS?dc.createElementNS(SV.n,et):dc.createElement(et),pr=v.props||null,hr=mkH(v,et,dm,eS,cS,null);pP(dm,null,pr,eS,hr);hr.props=pr;var dh=gp(pr,"dangerouslySetInnerHTML");if(dh===undefined||dh===null){var ch=gp(pr,"children");if(!iN(ch)){if(PT&&R.pfn!==null&&PT.h(ch))hr.pt=PT.a(R,ch,dm);else{hr.ch=mN(dm,ch,cS,cx,R,null,null);hr.ch.up=hr}}}else hr.dh=1;if(hr.fk===3)sS(dm,pr,true);tg.insertBefore(dm,ins);if(EH)EH.ar(hr,v,dm);else if(v.ref!==null||(pr!==null&&H.call(pr,"ref")))cr(v,pr);return hr}if(et===FT){var fr={k:4,el:v,ch:null,up:null,idx:0};fr.ch=mN(rp,gp(v.props,"children"),sv,cx,R,bf,fg);fr.ch.up=fr;return fr}if(CX&&CX.i(et)){var pr2=CX.m(v,cx,null);pr2.ch=mN(rp,gp(v.props,"children"),sv,pr2,R,bf,fg);pr2.ch.up=pr2;return pr2}if(CH&&CH.i(et))return CH.m(rp,v,sv,cx,R,bf,fg);if(!PT||R.pfn===null)throw FB;return {k:7,el:v,pt:PT.a(R,v,rp),up:null,idx:0}}return mkE(v)}
function pHI(r,nx,cx,R){if(r.el===nx)return;var pp=r.props,np=nx.props||null;pP(r.dom,pp,np,r.svg,r);if(EH)EH.pr(r,nx);else if(nx.ref!==null||(np!==null&&H.call(np,"ref")))cr(nx,np);var nd=np!==null&&H.call(np,"dangerouslySetInnerHTML")?np.dangerouslySetInnerHTML:undefined;if(nd!==undefined&&nd!==null){r.dh=1;if(PT&&r.pt!==null){PT.d(R,r.pt);r.pt=null}if(r.ch!==null){umR(r.dom,r.ch,0,R);r.ch=null}}else{var hadDh=r.dh;r.dh=0;var pc=pp!==null&&H.call(pp,"children")?pp.children:undefined,nc=np!==null&&H.call(np,"children")?np.children:undefined;if(pc!==nc||hadDh){var rc=r.ch,tnc=typeof nc;if(rc!==null&&rc.k===1&&!hadDh&&iT(tnc)&&(!PT||r.pt===null)){var ts=tnc==="string"?nc:""+nc;if(rc.txt!==ts){rc.txt=ts;rc.dom.data=ts}rc.el=nc}else{var nf=PT&&R.pfn!==null&&!iN(nc)&&PT.h(nc);if(nf){if(rc!==null){umR(r.dom,rc,1,R);r.ch=null}if(r.pt!==null){if(r.pt.el!==nc){r.pt.el=nc;R.pd=1}}else r.pt=PT.a(R,nc,r.dom)}else{if(PT&&r.pt!==null){PT.d(R,r.pt);r.pt=null}if(iN(nc)){if(rc!==null){umR(r.dom,rc,1,R);r.ch=null}}else if(rc!==null){r.ch=pN(r.dom,rc,nc,r.csvg,cx,R,null);r.ch.up=r}else{r.ch=mN(r.dom,nc,r.csvg,cx,R,null,null);r.ch.up=r}}}}}if(r.fk===3)sS(r.dom,np,false);r.props=np;r.el=nx}
function clL(p,r,oi,oL,af,R){var fc=af===null&&r.up!==null&&r.up.k===2&&p.childNodes.length===oL;for(var i=0;i<oL;i++)umR(p,oi[i],fc?0:1,R);if(fc)p.textContent=""}
function pPL(p,r,na,sv,cx,R,af,ef){if(r.el===na)return;r.el=na;var oi=r.items,oL=oi.length,nL=na.length,i;if(oL===0){if(nL===0)return;var uF=ef===null&&nL>8,fr=uF?dO(p).createDocumentFragment():ef,ni=new Array(nL);for(i=0;i<nL;i++){var r0=mN(p,na[i],sv,cx,R,af,fr);r0.up=r;r0.idx=i;ni[i]=r0}if(uF)p.insertBefore(fr,af);r.items=ni;return}if(nL===0){clL(p,r,oi,oL,af,R);r.items=[];return}var mL=oL<nL?oL:nL;for(i=0;i<mL;i++){var x=oi[i],nv=na[i];if(x.el!==nv){if(x.k===8&&!sv&&TP!==null&&nv!==null&&typeof nv==="object"&&nv.$$typeof===TT&&nv.t===x.t)TP.p(x,nv);else if(x.k===2&&iE(nv)&&nv.type===x.tag)pHI(x,nv,cx,R);else{var nr=pN(p,x,nv,sv,cx,R,nDL(oi,i+1,af));nr.up=r;nr.idx=i;oi[i]=nr}}}if(nL>oL){var u2=nL-oL>8,f2=u2?dO(p).createDocumentFragment():null;for(i=oL;i<nL;i++){var r1=mN(p,na[i],sv,cx,R,af,f2);r1.up=r;r1.idx=i;oi.push(r1)}if(u2)p.insertBefore(f2,af)}else if(oL>nL){for(i=nL;i<oL;i++)umR(p,oi[i],1,R);oi.length=nL}}
function pKL(p,r,na,sv,cx,R,af,ef){if(r.el===na)return;r.el=na;var oi=r.items,ok=r.keys,oL=oi.length,nL=na.length,i;if(oL===0){if(nL===0)return;var uF=ef===null&&nL>8,fr=uF?dO(p).createDocumentFragment():ef,ni=new Array(nL),nk=new Array(nL);for(i=0;i<nL;i++){var r0=mN(p,na[i],sv,cx,R,af,fr);r0.up=r;r0.idx=i;ni[i]=r0;nk[i]=iK(na[i],i)}if(uF)p.insertBefore(fr,af);r.items=ni;r.keys=nk;return}if(nL===0){clL(p,r,oi,oL,af,R);r.items=[];r.keys=[];return}var s=0,oE=oL-1,nE=nL-1;while(s<=oE&&s<=nE){var nv=na[s],fo=oi[s];if(fo.el===nv){s++;continue}if(ok[s]!==iK(nv,s))break;if(fo.k===8&&!sv&&TP!==null&&nv!==null&&typeof nv==="object"&&nv.$$typeof===TT&&nv.t===fo.t)TP.p(fo,nv);else if(fo.k===2&&iE(nv)&&nv.type===fo.tag)pHI(fo,nv,cx,R);else{fo=pN(p,fo,nv,sv,cx,R,nDL(oi,s+1,af));fo.up=r;fo.idx=s;oi[s]=fo}s++}if(s===oL&&s===nL)return;while(oE>=s&&nE>=s){var nv2=na[nE],bo=oi[oE];if(oE===nE&&bo.el===nv2){oE--;nE--;continue}if(ok[oE]!==iK(nv2,nE))break;if(bo.el!==nv2){if(bo.k===8&&!sv&&TP!==null&&nv2!==null&&typeof nv2==="object"&&nv2.$$typeof===TT&&nv2.t===bo.t)TP.p(bo,nv2);else if(bo.k===2&&iE(nv2)&&nv2.type===bo.tag)pHI(bo,nv2,cx,R);else{bo=pN(p,bo,nv2,sv,cx,R,nDL(oi,oE+1,af));bo.up=r;oi[oE]=bo}}oE--;nE--}var oI=new Array(nL),oK=new Array(nL);for(i=0;i<s;i++){oI[i]=oi[i];oK[i]=ok[i]}var sS0=nE+1,sO=oE+1;for(i=sS0;i<nL;i++){var si=sO+(i-sS0),sr=oi[si];sr.up=r;sr.idx=i;oI[i]=sr;oK[i]=ok[si]}var sA0=nDL(oI,sS0,af);if(s>oE){var u2=nE-s+1>8,f2=u2?dO(p).createDocumentFragment():null;for(i=s;i<=nE;i++){var mr=mN(p,na[i],sv,cx,R,sA0,f2);mr.up=r;mr.idx=i;oI[i]=mr;oK[i]=iK(na[i],i)}if(u2)p.insertBefore(f2,sA0);r.items=oI;r.keys=oK;return}if(s>nE){for(i=s;i<=oE;i++)umR(p,oi[i],1,R);r.items=oI;r.keys=oK;return}var mL=nE-s+1,km=new Map(),op=new Array(mL),mv=0,mx=-1;for(i=0;i<mL;i++){op[i]=-1;var mk=iK(na[s+i],s+i);oK[s+i]=mk;if(!km.has(mk))km.set(mk,s+i)}for(i=s;i<=oE;i++){var ky=ok[i],ix=km.get(ky);if(ix===undefined)umR(p,oi[i],1,R);else{km.delete(ky);op[ix-s]=i;if(ix<mx)mv=1;else mx=ix;var mo=oi[i],nxm=na[ix];if(mo.el!==nxm){if(mo.k===8&&!sv&&TP!==null&&nxm!==null&&typeof nxm==="object"&&nxm.$$typeof===TT&&nxm.t===mo.t)TP.p(mo,nxm);else if(mo.k===2&&iE(nxm)&&nxm.type===mo.tag)pHI(mo,nxm,cx,R);else mo=pN(p,mo,nxm,sv,cx,R,nDL(oi,i+1,af))}mo.up=r;mo.idx=ix;oI[ix]=mo}}var ls=null,lp=-1;if(mv){var tl=[],pr=new Array(mL);for(i=0;i<mL;i++){var o=op[i];if(o<0)continue;var tL=tl.length;if(tL===0||op[tl[tL-1]]<o){pr[i]=tL>0?tl[tL-1]:-1;tl.push(i)}else{var lo=0,hi=tL-1;while(lo<hi){var md=(lo+hi)>>1;if(op[tl[md]]<o)lo=md+1;else hi=md}if(o<op[tl[lo]]){pr[i]=lo>0?tl[lo-1]:-1;tl[lo]=i}}}var lL=tl.length;ls=new Array(lL);if(lL>0){var ci=tl[lL-1];for(i=lL-1;i>=0;i--){ls[i]=ci;ci=pr[ci]}}lp=lL-1}var an=sA0;for(i=mL-1;i>=0;i--){var wj=s+i;if(op[i]<0){var n2=mN(p,na[wj],sv,cx,R,an,null);n2.up=r;n2.idx=wj;oI[wj]=n2;var f0=fD(n2);if(f0!==null)an=f0}else{if(mv){if(lp>=0&&ls[lp]===i)lp--;else mvR(p,oI[wj],an)}var f1=fD(oI[wj]);if(f1!==null)an=f1}}r.items=oI;r.keys=oK}
function pN(p,r,nx,sv,cx,R,af){if(r.el===nx)return r;var k=r.k;if(iN(nx)){if(k===0){r.el=nx;return r}umR(p,r,1,R);return mkE(nx)}var tv=typeof nx;if(iT(tv)){if(k===1){var s=tv==="string"?nx:""+nx;if(r.txt!==s){r.txt=s;r.dom.data=s}r.el=nx;return r}}else if(Array.isArray(nx)){if(k===3){if(nx.length===0){if(r.keyed)pKL(p,r,nx,sv,cx,R,af,null);else pPL(p,r,nx,sv,cx,R,af,null);return r}var nk=kA(nx)?1:0;if(r.items.length===0){r.keyed=nk;if(nk&&r.keys===null)r.keys=[]}if(r.keyed===nk){if(nk)pKL(p,r,nx,sv,cx,R,af,null);else pPL(p,r,nx,sv,cx,R,af,null);return r}}}else if(iTPL(nx)){if(sv)return pN(p,r,TP.mk(nx),sv,cx,R,af);if(k===8&&r.t===nx.t){TP.p(r,nx);return r}}else if(iE(nx)){var et=nx.type;if(typeof et==="string"){if(k===2&&r.tag===et){pHI(r,nx,cx,R);return r}}else if(et===FT){if(k===4){var pc=gp(r.el.props,"children"),nc=gp(nx.props,"children");if(pc!==nc){r.ch=pN(p,r.ch,nc,sv,cx,R,af);r.ch.up=r}r.el=nx;return r}}else if(CX&&CX.i(et)){var r5=CX.p(p,r,nx,sv,R,af);if(r5!==null)return r5}else if(CH&&CH.i(et)){var r6=CH.p(p,r,nx,sv,cx,R,af);if(r6!==null)return r6}else{if(!PT||R.pfn===null)throw FB;if(k===7){if(r.pt.el!==nx){r.pt.el=nx;R.pd=1}r.el=nx;return r}}}umR(p,r,1,R);return mN(p,nx,sv,cx,R,af,null)}
function mHR(h,e,c){var ch=CX?CX.b(e):null,in0=ch?ch.inner:e,lf=ch?ch.leaf:null;if(iTPL(in0)){var tr=TP.mr(h,in0,lf);if(lf!==null){lf.ch=tr;c.recon=ch.top}else c.recon=tr;return}var et=in0.type;if(et==="svg"&&SV===null)throw FB;var eS=SV&&et==="svg"?1:0,cS=et==="foreignObject"?0:eS,pr=in0.props||null,hr=mkH(in0,et,h,eS,cS,lf);pP(h,null,pr,eS,hr);hr.props=pr;var dh=gp(pr,"dangerouslySetInnerHTML");if(dh===undefined||dh===null){var k=gp(pr,"children");if(!iN(k)){if(PT&&c.pfn!==null&&PT.h(k))hr.pt=PT.a(c,k,h);else{hr.ch=mN(h,k,cS,lf,c,null,null);hr.ch.up=hr}}}else hr.dh=1;if(hr.fk===3)sS(h,pr,true);if(EH)EH.ar(hr,in0,h);else if(in0.ref!==null||(pr!==null&&H.call(pr,"ref")))cr(in0,pr);if(lf!==null){lf.ch=hr;c.recon=ch.top}else c.recon=hr}
function pRt(c,nx){var oR=c.recon,cE=nx,cg=null;if(CX){var w=CX.r(oR,cE);oR=w[0];cE=w[1];cg=w[2]}if(oR!==null&&oR.k===2&&iE(cE)&&cE.type===oR.tag){pHI(oR,cE,oR.up,c);if(cg!==null)CX.n(cg)}else if(oR!==null&&oR.k===8&&iTPL(cE)&&cE.t===oR.t){TP.p(oR,cE);if(cg!==null)CX.n(cg)}else{if(c.recon!==null){umR(c.el,c.recon,0,c);c.recon=null}var ha=c.el.attributes;while(ha.length>0)c.el.removeAttribute(ha[0].name);if(c.el.firstChild!==null)c.el.textContent="";mHR(c.el,nx,c)}}
function mkSh(t,hr){return JX(t,VD[t]?{ref:hr,suppressHydrationWarning:true}:{ref:hr,suppressHydrationWarning:true,dangerouslySetInnerHTML:EH0},"__m")}function bTP(c,e,hc){if(c.recon!==null){umR(c.el,c.recon,0,c);c.recon=null}if(PT)PT.cl(c);if(c.el!==null&&c.el.firstChild!==null)c.el.textContent="";if(EH){c.cle.length=0;c.cpe.length=0}c.sw=hc?1:0;c.pass=1;c.passEl=TP?TP.v(e):e;c.passFresh=1;c.tag=null;c.md=[null];c.sp=0;c.setShell(inc)}function flC(c){if(c.pass){c.setShell(inc);return}if(!c.m||c.el===null)return;bG();var nx=rU(c,c.fn,c.props),ni=CX?CX.up(nx):nx,nt=rTag(ni);if(nt===null||(nt==="svg"&&SV===null)){bTP(c,nx,1);return}if(nt!==c.tag){c.pe0=nx;c.tag=nt;c.rootEl=mkSh(c.tag,c.hr);c.md=[c.tag];c.sw=1;c.sp=0;c.setShell(inc);return}try{pRt(c,nx)}catch(er){if(er===FB){bTP(c,nx,1);return}throw er}if(EH)EH.fa(c,c);if(PT)PT.f(c)}
function mkRC(rp,fn,ss,pf){var c={h:[],i:0,le:[],pe:[],ef:[],cle:[],cpe:[],ctx:null,sb:null,props:rp,fn:fn,setShell:ss,pfn:pf,hr:{current:null},el:null,recon:null,tag:null,rootEl:null,pe0:null,pass:0,passEl:null,passFresh:0,pm:null,pseq:0,pd:0,pl:null,init:0,m:0,q:0,dirty:0,sw:0,sp:0,me:null,md:ED,pef:null,fl:null};c.fl=function(){flC(c)};c.me=function(){if(c.pass){c.m=1;c.dirty=0;if(EH)EH.fa(c,c);return function(){c.m=0;c.q=0;if(EH)EH.ce(c)}}var h=c.hr.current;if(!h||h.nodeType!==1)return;c.el=h;c.m=1;c.dirty=0;bG();var el=c.pe0!==null?c.pe0:rU(c,c.fn,c.props);c.pe0=null;try{if(h.firstChild!==null){if(!aHR||!aHR(h,el,c)){h.textContent="";mHR(h,el,c)}}else mHR(h,el,c)}catch(er){if(er===FB){bTP(c,el,0);return}throw er}if(EH)EH.fa(c,c);if(PT)PT.f(c);return function(){c.m=0;c.q=0;if(c.recon!==null){umR(h,c.recon,0,c);c.recon=null}if(PT)PT.cl(c);if(EH){c.cle.length=0;c.cpe.length=0}if(h.firstChild!==null)h.textContent="";c.el=null;if(c.sw)c.sw=0;else if(EH)EH.ce(c)}};c.pef=function(){c.sp=0;if(c.pass){if(c.m&&EH)EH.fa(c,c);return}if(c.m&&c.dirty){c.dirty=0;flC(c)}};return c}
function prep(ro,rp,fn,ss,pf){var c=ro.current;if(c===null||c===undefined){c=mkRC(rp,fn,ss,pf);ro.current=c;var el=rU(c,fn,rp),in0=CX?CX.up(el):el,tg=rTag(in0);if(tg===null||(tg==="svg"&&SV===null)){c.pass=1;c.passEl=TP?TP.v(el):el;c.md=ED}else{c.tag=tg;c.pe0=el;c.rootEl=mkSh(c.tag,c.hr);c.md=[c.tag]}c.init=1;return c}var pp=c.props;c.props=rp;c.fn=fn;c.setShell=ss;c.pfn=pf;if(c.pass){if(c.passFresh)c.passFresh=0;else{var pe=rU(c,fn,rp);c.passEl=TP?TP.v(pe):pe}}else if(c.m){if(c.sw){if(rp!==pp)c.pe0=null}else if(c.sp&&rp===pp){}else c.dirty=1}else if(rp!==pp)c.pe0=null;return c}
function out(c){if(c.pass)return c.passEl;if(c.pl!==null&&c.pl.length>0)return [c.rootEl].concat(c.pl);return c.rootEl}
var K={g:0,rt:rt,B:B,H:H,TT:TT,ET:ET,FT:FT,FB:FB,HA:HA,sf:sf,iN:iN,iT:iT,sV:sV,dO:dO,gp:gp,iE:iE,iK:iK,kA:kA,rU:rU,sAt:sAt,pP:pP,mkE:mkE,mkH:mkH,mN:mN,pN:pN,umR:umR,nDL:nDL,bG:bG,bTP:bTP,inc:inc,cr:cr,cx:null,pt:null,eh:null,ch:null,sv:SV,tp:null},TP=P[9]&&P[10]?P[9](K,P[10]):null;K.tp=TP;var CX=P[2]?P[2](K):null;K.cx=CX;var PT=P[3]?P[3](K):null;K.pt=PT;var EH=P[4]?P[4](K):null;K.eh=EH;var CH=P[5]?P[5](K):null;K.ch=CH;var aHR=P[1]?P[1](K):null;
return rt})"#
        );
        js_call3(
            factory,
            JsValue::undefined(),
            batch_rt(),
            jsx_keyed,
            dom_island_plugins(),
        )
    })
}

#[cfg(mires)]
#[inline(never)]
fn dom_island_shell_render(
    rt: JsValue,
    raw_props: JsValue,
    render_fn: JsFn<(JsValue,), Element>,
    portal_fn: JsValue,
) -> Element {
    let ref_obj = crate::hooks::react_use_ref(JsValue::null());
    let state_pair = react_use_state_val(JsValue::erase(0_u32));
    let set_shell = mires::js_slot_get(state_pair, 1);
    let ctrl = rt_recon_prepare(
        rt,
        ref_obj,
        raw_props,
        render_fn.as_value(),
        set_shell,
        portal_fn,
    );
    let mount_eff: JsFn<(), JsValue> = mires::js_prop_get(ctrl, "me").read();
    let mount_deps = mires::js_prop_get(ctrl, "md");
    let patch_eff: JsFn<(), JsValue> = mires::js_prop_get(ctrl, "pef").read();
    crate::hooks::react_use_layout_effect(mount_eff, mount_deps);
    crate::hooks::react_use_layout_effect(patch_eff, JsValue::undefined());
    Element::from_value_unchecked(rt_recon_output(rt, ctrl))
}

/// Returns the universal Direct-DOM reconciler and hook-dispatcher singleton.
#[inline(never)]
#[must_use]
pub fn dom_island_rt() -> JsValue {
    #[cfg(mires)]
    {
        dom_recon_rt()
    }
    #[cfg(not(mires))]
    {
        host_stub_value()
    }
}

/// Executes a pure Direct-DOM island component (no foreign React portals) or forwards directly
/// when already nested inside an active island or non-DOM environment (SSR).
#[inline(never)]
#[must_use]
pub fn dom_island_run_pure(raw_props: JsValue, render_fn: JsFn<(JsValue,), Element>) -> Element {
    #[cfg(mires)]
    {
        let rt = dom_island_rt();
        if !mires::js_prop_get(rt, "a").is_null() || !dom_island_available() {
            return Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            ));
        }
        dom_island_shell_render(rt, raw_props, render_fn, JsValue::null())
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn);
        Element::from_value_unchecked(host_stub_value())
    }
}

/// Executes a hybrid Direct-DOM island component with React `createPortal` support for nested
/// foreign React components, or forwards directly when nested inside an active island or SSR.
#[inline(never)]
#[must_use]
pub fn dom_island_run_hybrid(raw_props: JsValue, render_fn: JsFn<(JsValue,), Element>) -> Element {
    #[cfg(mires)]
    {
        let rt = dom_island_rt();
        if !mires::js_prop_get(rt, "a").is_null() || !dom_island_available() {
            return Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            ));
        }
        let portal_fn = mires::js_once(|| {
            JsFn::<(JsValue, JsValue, JsValue), JsValue>::new(|c, d, k| {
                react_create_portal_raw(c, d, k)
            })
            .as_value()
        });
        dom_island_shell_render(rt, raw_props, render_fn, portal_fn)
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn);
        Element::from_value_unchecked(host_stub_value())
    }
}

/// Linker-rewritable Direct-DOM island dispatch entry point for `#[component(export)]` components.
///
/// Mode `0` executes `render_fn` directly (VDOM fallback); modes `1` and `2` are selected by the
/// linker's whole-program Direct-DOM island pass; mode `3` carries the structural discovery marker;
/// mode `4` (`browser-dom-only` release builds) marks browser-DOM-only elision; mode `5` is the
/// `#[component(render = "react")]` VDOM-only fallback (handled by `_ => js_call1(...)`).
#[inline(never)]
#[must_use]
pub fn dom_island_dispatch(
    raw_props: JsValue,
    render_fn: JsFn<(JsValue,), Element>,
    mode: u32,
) -> Element {
    #[cfg(mires)]
    {
        match mode {
            1 => dom_island_run_pure(raw_props, render_fn),
            2 => dom_island_run_hybrid(raw_props, render_fn),
            3 => Element::from_value_unchecked(mires::js_prop_get(
                dom_island_rt(),
                "__mires_dom_island_dispatch_v1",
            )),
            #[cfg(all(not(debug_assertions), feature = "browser-dom-only"))]
            4 => Element::from_value_unchecked(mires::js_prop_get(
                dom_island_rt(),
                "__mires_dom_browser_only_v1",
            )),
            _ => Element::from_value_unchecked(js_call1(
                render_fn.as_value(),
                JsValue::undefined(),
                raw_props,
            )),
        }
    }
    #[cfg(not(mires))]
    {
        let _ = (raw_props, render_fn, mode);
        Element::from_value_unchecked(host_stub_value())
    }
}

#[cfg(test)]
mod tests {
    use mires::{JsFn, JsValue};

    use super::*;
    use crate::element::Element;

    #[test]
    fn capability_detection_fails_closed_on_native_host() {
        assert!(!dom_island_available());
        assert!(!crate::__private::dom_island_available());
    }

    #[test]
    fn linker_island_dispatch_surface_works_natively() {
        let _rt: JsValue = crate::__private::dom_island_rt();
        let _rt_local: JsValue = dom_island_rt();

        fn check_dispatch_surface(
            raw_props: JsValue,
            render_fn: JsFn<(JsValue,), Element>,
        ) -> [Element; 6] {
            [
                dom_island_run_pure(raw_props, render_fn),
                dom_island_run_hybrid(raw_props, render_fn),
                crate::__private::dom_island_run_pure(raw_props, render_fn),
                crate::__private::dom_island_run_hybrid(raw_props, render_fn),
                crate::__private::dom_island_dispatch(raw_props, render_fn, 0),
                crate::__private::dom_island_dispatch(raw_props, render_fn, 3),
            ]
        }
        let _keep_dispatch: fn(JsValue, JsFn<(JsValue,), Element>) -> [Element; 6] =
            check_dispatch_surface;
    }
}
