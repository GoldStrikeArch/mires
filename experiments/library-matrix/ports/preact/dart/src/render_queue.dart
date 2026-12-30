/// The render queue of component.js.
library;

import 'dart:collection';

import 'children.dart';
import 'component.dart';
import 'diff.dart';
import 'dom.dart';
import 'options.dart';
import 'vnode.dart';

Queue<AnyComponent> _queue = Queue();
int _renderCount = 0;

void resetRenderCount() => _renderCount = 0;

void enqueueRender(AnyComponent component) {
  if (component.isDirty) return;
  component.isDirty = true;
  _queue.add(component);
  if (_renderCount++ == 0) Options.debounceRendering(_process);
}

/// Flushes the queue in the order of depth, then of insertion.
void _process() {
  try {
    var length = 1;
    while (_queue.isNotEmpty) {
      Options.flushEffects?.call();
      if (_queue.length > length) _sortQueue();
      final component = _queue.removeFirst();
      length = _queue.length;
      if (!component.isDirty) continue;
      if ((component.vnode, component.parentDom) case (final old?, final parentDom?)) {
        _render(component, old, parentDom);
      }
    }
  } finally {
    _renderCount = _queue.length;
    if (_renderCount > 0) Options.debounceRendering(_process);
  }
}

/// `List.sort` is not stable, so the position decides between equal depths.
void _sortQueue() {
  int depth(AnyComponent component) => component.vnode?.depth ?? 0;
  final entries = _queue.indexed.toList()
    ..sort(
      (a, b) => switch (depth(a.$2).compareTo(depth(b.$2))) {
        0 => a.$1.compareTo(b.$1),
        final order => order,
      },
    );
  _queue = Queue.of(entries.map((entry) => entry.$2));
}

void _render(AnyComponent component, VNode old, DomNode parentDom) {
  final oldDom = old.dom;
  final commit = Commit();
  final vnode = old.next();
  Options.vnode?.call(vnode);
  diff(parentDom, vnode, old, component.globalContext, parentDom.namespace, commit, oldDom ?? old.domSibling);
  vnode.original = old.original;
  vnode.parent?.children?[vnode.index] = vnode;
  commit.run(vnode);
  old
    ..parent = null
    ..dom = null;
  if (vnode.dom != oldDom) _updateParentDom(vnode);
}

/// The first DOM node of a component is also that of the components around it.
void _updateParentDom(VNode vnode) {
  for (var parent = vnode.parent; parent != null && parent.component != null; parent = parent.parent) {
    parent.dom = parent.children?.map((child) => child?.dom).nonNulls.firstOrNull;
  }
}
