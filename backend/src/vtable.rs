//! Vtables: the `meta` half of a `&dyn Trait` fat pointer.
//!
//! A vtable is lowered by `jsc-link` from its JIR-S [`BodyKind::Vtable`] body into a module-level
//! JavaScript **array**, one element per entry of `tcx.vtable_entries`, in exactly that order:
//!
//! ```js
//! const vtable$Square$Shape$h... = [null, 4, 4, Square$area$h..., Shape$sides$h..., ...];
//! //                                 ^drop ^size ^align ^ methods, in vtable order
//! ```
//!
//! Keeping rustc's own slot numbering is what makes a virtual call a single index:
//! `InstanceKind::Virtual(_, idx)` carries an **absolute** slot index — `first_method_vtable_slot`
//! starts its running offset at `TyCtxt::COMMON_VTABLE_ENTRIES.len()`, so `idx` already counts the
//! three header slots (drop glue or `null`, size in bytes, alignment). The same holds for the
//! upcast slot `tcx.supertrait_vtable_slot` returns.
//!
//! Vtables are interned per `(ty, trait_ref)` through [`CguCx::intern`], so two coercions of the
//! same type to the same trait share one item. Link-level outgoing `refs` (drop glue, methods, and
//! supertrait vtables) are populated directly from the encoded JIR vtable's
//! [`Body::link_dependencies`](rcgjs_object::jir::semantic::Body::link_dependencies), matching
//! `driver.rs::codegen_jir_fn`, while the JS AST carries only a minimal placeholder until Stage 3
//! removes placeholder stubs from `.o` files.

use std::collections::BTreeSet;

use rcgjs_object::jir::semantic::{BodyKind, VtableEntry};
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{self, ExistentialTraitRef, Ty, VtblEntry};
use rustc_span::DUMMY_SP;

use crate::cgu::CguCx;
use crate::item::{Decline, ItemKind, JsItem, JsItemJir, JsName, Linkage, Zombie, ZombieKind};
use crate::jsast::{self, Expr};

/// The vtable for `ty as dyn Trait`, as the expression that names it.
///
/// Interns the item on first use; later calls only produce the identifier.
pub(crate) fn vtable_expr<'tcx>(
    cgu: &CguCx<'tcx>,
    ty: Ty<'tcx>,
    trait_ref: Option<ExistentialTraitRef<'tcx>>,
) -> Expr {
    let name = cgu.namer.vtable_name(ty, trait_ref);
    cgu.intern(name.clone(), || build(cgu, ty, trait_ref, name.clone()));
    jsast::id(name.into_string())
}

/// Builds the JIR-only vtable item and populates its link-level `refs` from the JIR body.
fn build<'tcx>(
    cgu: &CguCx<'tcx>,
    ty: Ty<'tcx>,
    trait_ref: Option<ExistentialTraitRef<'tcx>>,
    name: JsName,
) -> JsItem {
    let debug_path = with_no_trimmed_paths!(match trait_ref {
        Some(trait_ref) => format!("<{ty} as {trait_ref}> vtable"),
        None => format!("<{ty}> vtable"),
    });

    let (jir, refs, zombies) = match crate::jir::encode::vtable(cgu, ty, trait_ref) {
        Ok(item) => {
            let mut refs = BTreeSet::new();
            {
                let interns = cgu.interns();
                for dep in item.body.link_dependencies() {
                    if let Some(dep_name) = interns.str(dep) {
                        refs.insert(JsName::new(dep_name.to_owned()));
                    }
                }
            }
            refs.remove(&name);

            // Intern any supertrait vtables referenced by `VtableEntry::TraitVPtr` so their items
            // are emitted into the codegen unit alongside this vtable.
            let has_supertrait = matches!(
                &item.body.kind,
                BodyKind::Vtable { entries, .. }
                    if entries.iter().any(|entry| matches!(entry, VtableEntry::TraitVPtr(_)))
            );
            if has_supertrait {
                if let Some(trait_ref) = trait_ref {
                    let tcx = cgu.tcx;
                    let trait_ref = trait_ref.with_self_ty(tcx, ty);
                    for entry in tcx.vtable_entries(tcx.erase_and_anonymize_regions(trait_ref)) {
                        if let VtblEntry::TraitVPtr(super_trait_ref) = *entry {
                            let principal =
                                ty::ExistentialTraitRef::erase_self_ty(tcx, super_trait_ref);
                            let _ = vtable_expr(cgu, ty, Some(principal));
                        }
                    }
                }
            }

            (JsItemJir::from(item), refs, Vec::new())
        }
        Err(decline) => {
            let span = trait_ref.map_or(DUMMY_SP, |trait_ref| cgu.tcx.def_span(trait_ref.def_id));
            let loc = cgu.tcx.sess.source_map().span_to_diagnostic_string(span);
            let zombies = vec![Zombie {
                loc,
                message: format!("JIR encoding declined: {decline}"),
                span: None,
                kind: ZombieKind::Unsupported,
            }];
            (
                JsItemJir::Declined {
                    item: None,
                    decline: Decline::Encode(decline),
                },
                BTreeSet::new(),
                zombies,
            )
        }
    };

    let decl = jsast::const_(name.as_str(), jsast::array(Vec::new()));
    JsItem::new(
        name,
        ItemKind::Vtable,
        decl,
        zombies,
        Linkage::internal(),
        debug_path,
    )
    .with_extra_refs(refs)
    .with_jir(jir)
}
