//! One side of a delta: some properties of an element, and how they compare with other ones. The
//! package loops over the keys of an object.

use std::rc::Rc;

use crate::element::{Element, Update};

/// All properties of an element.
pub fn everything(element: &Element) -> Update {
    Update {
        x: Some(element.x.get()),
        y: Some(element.y.get()),
        width: Some(element.width.get()),
        height: Some(element.height.get()),
        angle: Some(element.angle.get()),
        points: Some(element.points()),
        background_color: Some(element.background_color.clone()),
        stroke_width: Some(element.stroke_width),
        roundness: Some(element.roundness),
        group_ids: Some(Rc::clone(&element.group_ids)),
        index: element.index().as_deref().map(str::to_owned),
        is_deleted: Some(element.is_deleted),
        version: Some(element.version.get()),
        version_nonce: Some(element.version_nonce.get()),
    }
}

fn unless_same<T: PartialEq>(value: T, other: &T) -> Option<T> {
    (value != *other).then_some(value)
}

/// The properties of `element` that are different in `other`.
pub fn differences(element: &Element, other: &Element) -> Update {
    Update {
        x: unless_same(element.x.get(), &other.x.get()),
        y: unless_same(element.y.get(), &other.y.get()),
        width: unless_same(element.width.get(), &other.width.get()),
        height: unless_same(element.height.get(), &other.height.get()),
        angle: unless_same(element.angle.get(), &other.angle.get()),
        points: unless_same(element.points(), &other.points()),
        background_color: (element.background_color != other.background_color)
            .then(|| element.background_color.clone()),
        stroke_width: unless_same(element.stroke_width, &other.stroke_width),
        roundness: unless_same(element.roundness, &other.roundness),
        group_ids: unless_same(Rc::clone(&element.group_ids), &other.group_ids),
        index: match (element.index(), other.index()) {
            (Some(index), Some(other)) if *index == *other => None,
            (index, _) => index.as_deref().map(str::to_owned),
        },
        is_deleted: unless_same(element.is_deleted, &other.is_deleted),
        version: unless_same(element.version.get(), &other.version.get()),
        version_nonce: unless_same(element.version_nonce.get(), &other.version_nonce.get()),
    }
}

/// The same properties as `side` has, with the values of `element`.
pub fn refreshed(side: &Update, element: &Element) -> Update {
    Update {
        x: side.x.map(|_| element.x.get()),
        y: side.y.map(|_| element.y.get()),
        width: side.width.map(|_| element.width.get()),
        height: side.height.map(|_| element.height.get()),
        angle: side.angle.map(|_| element.angle.get()),
        points: side.points.as_ref().map(|_| element.points()),
        background_color: side
            .background_color
            .as_ref()
            .map(|_| element.background_color.clone()),
        stroke_width: side.stroke_width.map(|_| element.stroke_width),
        roundness: side.roundness.map(|_| element.roundness),
        group_ids: side
            .group_ids
            .as_ref()
            .map(|_| Rc::clone(&element.group_ids)),
        index: side
            .index
            .as_ref()
            .and_then(|_| element.index().as_deref().map(str::to_owned)),
        is_deleted: side.is_deleted.map(|_| element.is_deleted),
        version: side.version.map(|_| element.version.get()),
        version_nonce: side.version_nonce.map(|_| element.version_nonce.get()),
    }
}

fn differs<T: PartialEq>(a: &Option<T>, b: &Option<T>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a != b)
}

/// Does any property that both sides have differ?
pub fn is_inner_different(a: &Update, b: &Update) -> bool {
    differs(&a.x, &b.x)
        || differs(&a.y, &b.y)
        || differs(&a.width, &b.width)
        || differs(&a.height, &b.height)
        || differs(&a.angle, &b.angle)
        || differs(&a.points, &b.points)
        || differs(&a.background_color, &b.background_color)
        || differs(&a.stroke_width, &b.stroke_width)
        || differs(&a.roundness, &b.roundness)
        || differs(&a.group_ids, &b.group_ids)
        || differs(&a.index, &b.index)
        || differs(&a.is_deleted, &b.is_deleted)
        || differs(&a.version, &b.version)
        || differs(&a.version_nonce, &b.version_nonce)
}
