//! The compiler-facing half of `item.rs`.
//!
//! Everything an item *is* — [`JsItem`], [`LinkItem`], the object reader and writer, the name and
//! linkage types — lives in [`mires_object::item`], because `mires-link` reads and writes the very
//! same objects without rustc. What is left here is reading this session's object identity off
//! the `Session`.

use std::collections::BTreeMap;

use rustc_session::Session;

use mires_object::jir::codec::Codec;
use mires_object::jir::hash::HashAlgorithm;

pub(crate) use mires_object::item::*;

/// The identity of the objects this session writes.
pub(crate) fn object_identity(sess: &Session) -> ObjectIdentity {
    ObjectIdentity {
        rustc_version_hash: Hash128::of(sess.cfg_version.as_bytes()).fold(),
        data_layout: sess.target.data_layout.to_string(),
    }
}

/// Serializes a codegen unit's items as a pure binary JIR object file using `codec`.
pub(crate) fn write_object_with_codec(
    items: &[JsItem],
    crate_name: &str,
    identity: &ObjectIdentity,
    interns: Interns,
    sources: &BTreeMap<String, String>,
    codec: Codec,
) -> Vec<u8> {
    let header = Header {
        jir_schema: mires_object::jir::JIR_SCHEMA,
        rustc_version_hash: identity.rustc_version_hash,
        data_layout: identity.data_layout.clone(),
        crate_name: crate_name.to_owned(),
        codec,
        hash: HashAlgorithm::SipHash13x128,
    };
    let mut writer = Writer::new(header, interns);
    for item in items {
        let deps: Vec<JsName> = item.refs.iter().cloned().collect();
        debug_assert!(deps.windows(2).all(|pair| pair[0] < pair[1]));
        writer.push_item(ItemInput {
            key: SemanticKey {
                link_name: item.name.clone(),
                item: item.payload.item_id(),
            },
            body: item.payload.to_input_body(),
            deps,
            kind: item.kind,
            linkage: item.linkage.clone(),
            meta: ItemMeta {
                zombies: item.zombies.clone(),
                debug_path: item.debug_path.clone(),
                dts: item.dts.clone(),
                allocator_provider: item.allocator_provider,
            },
        });
    }
    writer.finish(sources)
}
