/// diff/children.js
library;

import 'dart:math';

import 'context.dart';
import 'diff.dart';
import 'dom.dart';
import 'vnode.dart';

extension DomSibling on VNode {
  /// The first DOM node of the children from `start` on, or of what follows the component.
  DomNode? firstDom(int start) {
    final children = this.children ?? const [];
    for (var index = start; index < children.length; index++) {
      if (children[index]?.dom case final dom?) return dom;
    }
    return isDom ? null : domSibling;
  }

  DomNode? get domSibling => parent?.firstDom(index + 1);
}

DomNode? diffChildren(
  DomNode parentDom,
  Child? rendered,
  VNode parent,
  VNode? oldParent,
  ContextMap context,
  Namespace namespace,
  Commit commit,
  DomNode? startDom,
) {
  final oldChildren = oldParent?.children ?? const <VNode?>[];
  final children = <VNode?>[];
  parent.children = children;
  var oldDom = _constructNewChildren(parent, children, rendered, oldChildren, startDom);
  DomNode? firstDom;
  for (final (index, child) in children.indexed) {
    if (child == null) continue;
    final old = oldChildren.elementAtOrNullIn(child.index);
    child.index = index;
    final result = diff(parentDom, child, old, context, namespace, commit, oldDom);
    final dom = child.dom;
    if (old?.ref != child.ref) {
      if (old?.ref case final ref?) applyRef(ref, null, child, old);
      commit.addRef(child);
    }
    firstDom ??= dom;

    final isInPlace = !child.isDom && child.original != 0 && oldDom != null && oldDom == old?.dom;
    if (child.needsInsertion && !isInPlace) {
      oldDom = _insert(child, oldDom, parentDom, isMounting: old == null || old.original == 0);
    } else {
      oldDom = child.isDom ? dom?.nextSibling : result;
    }
    if (old?.parent != null) {
      old
        ?..parent = null
        ..dom = null;
    }
    child
      ..needsInsertion = false
      ..isLisCandidate = false;
  }
  parent.dom = firstDom;
  return oldDom;
}

extension<T> on List<T?> {
  /// `elementAtOrNull`, which rejects a negative index.
  T? elementAtOrNullIn(int index) => index >= 0 && index < length ? this[index] : null;
}

/// The vnode of a child: a new one for text, a list or a vnode that is already in use.
VNode _toVNode(Child child) => switch (child) {
  VNode() => child.depth > 0 ? child.duplicate() : child,
  Text(:final text) => VNode(TextNode(text)),
  Children() => VNode(FragmentElement(child)),
};

/// Matches the children with the old ones and marks those to insert or move. `skew` follows how far
/// insertions and removals have shifted the old positions.
DomNode? _constructNewChildren(
  VNode parent,
  List<VNode?> children,
  Child? rendered,
  List<VNode?> oldChildren,
  DomNode? startDom,
) {
  final items = rendered is Children ? rendered.items : [rendered];
  var remaining = oldChildren.length;
  var skew = 0;
  var hasMoved = false;

  for (final (index, item) in items.indexed) {
    final child = item == null ? null : _toVNode(item);
    children.add(child);
    if (child == null) continue;
    final skewedIndex = index + skew;
    child
      ..parent = parent
      ..depth = parent.depth + 1;
    final matchingIndex = _findMatchingIndex(child, oldChildren, skewedIndex, remaining);
    child.index = matchingIndex;
    if (matchingIndex != -1) remaining--;
    final old = oldChildren.elementAtOrNullIn(matchingIndex);
    old?.isMatched = true;

    if (old == null || old.original == 0) {
      if (matchingIndex == -1) skew += (oldChildren.length - items.length).sign;
      child.needsInsertion = child.isDom;
      continue;
    }
    child.isLisCandidate = true;
    final distance = matchingIndex - skewedIndex;
    if (distance.abs() <= 1) {
      skew += distance;
    } else {
      skew -= distance.sign;
      hasMoved = true;
    }
  }
  if (hasMoved) _markMoves(children);

  var oldDom = startDom;
  if (remaining > 0) {
    for (final old in oldChildren) {
      if (old == null || old.isMatched) continue;
      if (old.dom == oldDom) oldDom = old.domSibling;
      unmount(old, old);
    }
  }
  return oldDom;
}

/// Keeps a longest increasing run of old positions in place; the other matched children move.
void _markMoves(List<VNode?> children) {
  final tails = <int>[];
  final lengths = List.filled(children.length, 0);
  for (final (index, child) in children.indexed) {
    if (child == null || !child.isLisCandidate) continue;
    var low = 0, high = tails.length;
    while (low < high) {
      final middle = (low + high) >> 1;
      if (tails[middle] < child.index) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    if (low == tails.length) {
      tails.add(child.index);
    } else {
      tails[low] = child.index;
    }
    lengths[index] = low + 1;
  }
  var length = tails.length;
  for (var index = children.length - 1; index >= 0; index--) {
    if (lengths[index] == 0) continue;
    if (lengths[index] == length) {
      length--;
    } else {
      children[index]?.needsInsertion = true;
    }
  }
}

int _findMatchingIndex(VNode child, List<VNode?> oldChildren, int skewedIndex, int remaining) {
  final candidate = oldChildren.elementAtOrNullIn(skewedIndex);
  final isInRange = skewedIndex >= 0 && skewedIndex < oldChildren.length;
  if (candidate == null && isInRange && child.key == null) return skewedIndex;
  if (_matches(child, candidate)) return skewedIndex;
  final isCandidateFree = candidate != null && !candidate.isMatched;
  if (remaining > (isCandidateFree ? 1 : 0)) {
    for (var index = min(skewedIndex, oldChildren.length) - 1; index >= 0; index--) {
      if (_matches(child, oldChildren[index])) return index;
    }
    for (var index = max(skewedIndex + 1, 0); index < oldChildren.length; index++) {
      if (_matches(child, oldChildren[index])) return index;
    }
  }
  return -1;
}

bool _matches(VNode child, VNode? old) =>
    old != null && !old.isMatched && old.key == child.key && _haveSameType(old.kind, child.kind);

bool _haveSameType(Kind a, Kind b) => switch ((a, b)) {
  (TextNode(), TextNode()) => true,
  (final Element a, final Element b) => a.tag == b.tag,
  (final ComponentElement<Object?> a, final ComponentElement<Object?> b) => identical(a.type, b.type),
  _ => false,
};

/// Puts the DOM of the vnode before `before` and returns the node that follows it.
DomNode? _insert(VNode vnode, DomNode? before, DomNode parentDom, {required bool isMounting}) {
  var oldDom = before;
  if (!vnode.isDom) {
    for (final child in vnode.children ?? const <VNode?>[]) {
      if (child == null) continue;
      child.parent = vnode;
      oldDom = _insert(child, oldDom, parentDom, isMounting: false);
    }
    return oldDom;
  }
  if (oldDom != null && oldDom.parentNode == null) {
    oldDom = vnode.domSibling;
    if (oldDom?.parentNode == null) oldDom = null;
  }
  final dom = vnode.dom;
  if (dom == null) return oldDom;
  var next = oldDom;
  while (next != null && next.isComment) {
    next = next.nextSibling;
  }
  if (dom != next) {
    if (!isMounting && parentDom.canMove && dom.parentNode != null) {
      parentDom.moveBefore(dom, oldDom);
    } else {
      parentDom.insertBefore(dom, oldDom);
    }
  }
  // Comments belong to the server's markup, except those that open a streamed part.
  var following = dom.nextSibling;
  while (following != null && following.isComment && !following.data.startsWith(r'$s')) {
    following = following.nextSibling;
  }
  return following;
}
