//! Preserve rustc's slot numbering. Both `InstanceKind::Virtual` and
//! `supertrait_vtable_slot` give absolute indices that already include the common
//! header. Counting it twice would dispatch to the wrong method or supertrait.

use std::collections::BTreeSet;

use mires_object::jir::semantic::VtableMethod;
use rustc_middle::ty::print::with_no_trimmed_paths;
use rustc_middle::ty::{self, ExistentialTraitRef, Ty, VtblEntry};
use rustc_span::DUMMY_SP;

use crate::cgu::CguCx;
use crate::item::{ItemKind, JsItem, JsItemPayload, JsName, Linkage, Zombie};

/// Interns the JIR vtable item for `ty as dyn Trait` into `cgu` on first use.
pub(crate) fn intern_vtable<'tcx>(
    cgu: &mut CguCx<'tcx>,
    ty: Ty<'tcx>,
    trait_ref: Option<ExistentialTraitRef<'tcx>>,
) {
    let name = cgu.namer.vtable_name(ty, trait_ref);
    if cgu.claim(&name) {
        let item = build(cgu, ty, trait_ref, name);
        cgu.push_extra(item);
    }
}

/// Builds the JIR-only vtable item and populates its link-level `refs` from the JIR body.
fn build<'tcx>(
    cgu: &mut CguCx<'tcx>,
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

            // Intern any supertrait vtables referenced by `VtableMethod::TraitVPtr` so their items
            // are emitted into the codegen unit alongside this vtable.
            let has_supertrait = item.body.as_vtable().is_some_and(|vtable| {
                vtable
                    .methods
                    .iter()
                    .any(|method| matches!(method, VtableMethod::TraitVPtr(_)))
            });
            if has_supertrait {
                if let Some(trait_ref) = trait_ref {
                    let tcx = cgu.tcx;
                    let trait_ref = trait_ref.with_self_ty(tcx, ty);
                    for entry in tcx.vtable_entries(tcx.erase_and_anonymize_regions(trait_ref)) {
                        if let VtblEntry::TraitVPtr(super_trait_ref) = *entry {
                            let principal =
                                ty::ExistentialTraitRef::erase_self_ty(tcx, super_trait_ref);
                            intern_vtable(cgu, ty, Some(principal));
                        }
                    }
                }
            }

            (JsItemPayload::encoded(item), refs, Vec::new())
        }
        Err(decline) => {
            let span = trait_ref.map_or(DUMMY_SP, |trait_ref| cgu.tcx.def_span(trait_ref.def_id));
            let loc = cgu.tcx.sess.source_map().span_to_diagnostic_string(span);
            let zombies = vec![Zombie {
                loc,
                message: format!("JIR encoding declined: {decline}"),
            }];
            (
                JsItemPayload::declined(None, decline),
                BTreeSet::new(),
                zombies,
            )
        }
    };

    JsItem::new_jir(
        name,
        ItemKind::Vtable,
        refs,
        zombies,
        Linkage::internal(),
        debug_path,
        jir,
    )
}
