#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use dioxus_core::{
    generation, DynamicNode, Element, Mutation, ScopeId, Template, TemplateNode, VNode, VText,
    VirtualDom,
};
use std::hint::black_box;

fn app() -> Element {
    Ok(VNode::new(
        None,
        Template {
            roots: &[TemplateNode::Dynamic { id: 0 }],
            node_paths: &[&[0]],
            attr_paths: &[],
        },
        Box::new([DynamicNode::Text(VText::new(generation()))]),
        Box::new([]),
    ))
}

pub fn run_once() -> u32 {
    let mut dom = VirtualDom::new(app);
    let mut acc = 0u32;
    let updates = black_box(50u32);
    for i in 0..=updates {
        let edits = if i == 0 {
            dom.rebuild_to_vec()
        } else {
            dom.mark_dirty(ScopeId::APP);
            dom.render_immediate_to_vec()
        };
        for change in edits.edits {
            match change {
                Mutation::CreateTextNode { value, .. } | Mutation::SetText { value, .. } => {
                    for b in value.bytes() {
                        acc = acc.wrapping_mul(31).wrapping_add(u32::from(b));
                    }
                }
                _ => acc = acc.wrapping_add(1),
            }
        }
    }
    acc
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc = 0u32;
    for i in 0..iters {
        acc = acc.wrapping_add(run_once() ^ i);
    }
    black_box(acc)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}
