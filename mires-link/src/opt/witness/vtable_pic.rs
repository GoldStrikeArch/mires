//! Program-level devirtualization and PIC guard witness verification ([`VtablePicGuard`]).

use std::collections::BTreeMap;

use crate::item::{JsName, LinkItem};
use crate::jir::semantic::{Body, VtableMethod};

use super::{current_witness_fault, RecordedWitnessError, Witness, WitnessFailure};

/// Program-level devirtualization/PIC guard witness verifying that `vtable`'s `slot` (`0` for
/// `drop_in_place`, `>= 3` for trait method slots) dispatches directly to `target` (`None` =
/// no-op drop) against the item table's `Body::Vtable`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VtablePicGuard {
    pub vtable: JsName,
    pub slot: u32,
    pub target: Option<JsName>,
}

impl VtablePicGuard {
    /// Verifies this single vtable/PIC guard claim against `items`'s `Body::Vtable`.
    pub fn check(&self, items: &BTreeMap<JsName, LinkItem>) -> Result<(), WitnessFailure> {
        check_vtable_pic_guard(&self.vtable, self.slot, self.target.as_ref(), items)
    }
}

/// Verifies a single [`VtablePicGuard`] claim directly against `items`'s `Body::Vtable`.
pub fn check_vtable_pic_guard(
    vtable: &JsName,
    slot: u32,
    target: Option<&JsName>,
    items: &BTreeMap<JsName, LinkItem>,
) -> Result<(), WitnessFailure> {
    let Some(item) = items.get(vtable) else {
        return Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` is missing from item table"
        )));
    };
    let (Some(Body::Vtable(vb)), Some(vt_interns)) = (item.jir.body(), item.jir.interns()) else {
        return Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` has no decoded Body::Vtable"
        )));
    };
    if slot == 0 {
        match (&vb.drop_in_place, target) {
            (None, None) => Ok(()),
            (Some(drop_ref), Some(expected)) => {
                let actual = vt_interns.str(drop_ref.link_name);
                if actual == Some(expected.as_str()) {
                    Ok(())
                } else {
                    Err(WitnessFailure::VtablePicGuard(format!(
                        "vtable `{vtable}` drop_in_place is {:?}, not `{expected}`",
                        actual
                    )))
                }
            }
            (None, Some(expected)) => Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` has no drop_in_place, cannot target `{expected}`"
            ))),
            (Some(drop_ref), None) => Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` has non-empty drop_in_place {:?}, cannot claim no-op drop",
                vt_interns.str(drop_ref.link_name)
            ))),
        }
    } else if slot >= 3 {
        let Some(expected) = target else {
            return Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` method slot {slot} cannot target None"
            )));
        };
        let Some(VtableMethod::Method(method)) = vb.method_at_slot(slot) else {
            return Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` slot {slot} is not a concrete VtableMethod::Method"
            )));
        };
        let actual = vt_interns.str(method.link_name);
        if actual == Some(expected.as_str()) {
            Ok(())
        } else {
            Err(WitnessFailure::VtablePicGuard(format!(
                "vtable `{vtable}` slot {slot} resolves to {:?}, not `{expected}`",
                actual
            )))
        }
    } else {
        Err(WitnessFailure::VtablePicGuard(format!(
            "vtable `{vtable}` slot {slot} is not a dispatchable slot"
        )))
    }
}

/// Verifies a batch of [`VtablePicGuard`] claims against `items`.
pub fn check_vtable_pic_witnesses(
    witnesses: &[VtablePicGuard],
    items: &BTreeMap<JsName, LinkItem>,
) -> Result<(), RecordedWitnessError> {
    if current_witness_fault().is_some_and(|f| f.general) {
        if let Some(first) = witnesses.first() {
            return Err(RecordedWitnessError {
                witness: Box::new(Witness::VtablePic(first.clone())),
                cause: WitnessFailure::VtablePicGuard("injected general witness fault".to_owned()),
            });
        }
    }
    for guard in witnesses {
        guard.check(items).map_err(|cause| RecordedWitnessError {
            witness: Box::new(Witness::VtablePic(guard.clone())),
            cause,
        })?;
    }
    Ok(())
}
