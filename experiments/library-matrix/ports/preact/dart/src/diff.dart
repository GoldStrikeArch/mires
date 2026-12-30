/// diff/index.js
library;

import 'children.dart';
import 'component.dart';
import 'context.dart';
import 'dom.dart';
import 'options.dart';
import 'props.dart';
import 'vnode.dart';

/// What is left to do once the whole tree is in place.
final class Commit {
  final List<AnyComponent> _components = [];
  final List<(Ref, DomNode?, VNode)> _refs = [];

  int get length => _components.length;
  void truncate(int length) => _components.length = length;

  void add(AnyComponent component) {
    if (component.renderCallbacks.isNotEmpty) _components.add(component);
  }

  void addRef(VNode vnode) {
    if (vnode.ref case final ref?) _refs.add((ref, vnode.dom, vnode));
  }

  void run(VNode root) {
    for (final (ref, dom, vnode) in _refs) {
      applyRef(ref, dom, vnode);
    }
    Options.commit?.call(root, _components);
    for (final component in _components) {
      try {
        final callbacks = component.renderCallbacks;
        component.renderCallbacks = [];
        for (final call in callbacks.whereType<Call>()) {
          call.run();
        }
      } catch (error) {
        Options.catchError(error, component.vnode?.parent);
      }
    }
  }
}

/// Returns the DOM node after those of the vnode, where its next sibling belongs.
DomNode? diff(
  DomNode parentDom,
  VNode vnode,
  VNode? old,
  ContextMap context,
  Namespace namespace,
  Commit commit,
  DomNode? oldDom,
) {
  Options.diff?.call(vnode);
  DomNode? next;
  switch (vnode.kind) {
    case final ComponentElement<Object?> kind:
      final commitLength = commit.length;
      try {
        next = _diffComponent(kind, parentDom, vnode, old, context, namespace, commit, oldDom);
      } catch (error) {
        commit.truncate(commitLength);
        _recover(vnode, old);
        Options.catchError(error, vnode.parent);
        next = oldDom;
      }
    case final TextNode kind:
      next = vnode.dom = _diffText(kind, parentDom, old);
    case final Element kind:
      next = vnode.dom = _diffElement(kind, parentDom, vnode, old, context, namespace, commit);
  }
  Options.diffed?.call(vnode);
  return next;
}

DomNode? _diffComponent(
  ComponentElement<Object?> kind,
  DomNode parentDom,
  VNode vnode,
  VNode? old,
  ContextMap context,
  Namespace namespace,
  Commit commit,
  DomNode? oldDom,
) {
  final oldComponent = old?.component;
  final component = oldComponent ?? (kind.create()..globalContext = context);
  vnode.component = component;
  if (component.hasPendingError) component.isProcessingException = true;
  component.vnode = vnode;

  if (old == null || oldComponent == null) {
    component.queueDidMount();
  } else {
    final isSame = vnode.original == old.original;
    bool allowsUpdate() => component.allowsUpdate(kind.props, isNewElement: !identical(kind, old.kind));
    if (isSame && !component.isDirty || !component.isForced && !allowsUpdate()) {
      if (!isSame) {
        component
          ..props = kind.props
          ..applyState()
          ..isDirty = false;
      }
      vnode
        ..dom = old.dom
        ..adoptChildren(old.children);
      component.flushStateCallbacks();
      commit.add(component);
      return old.domSibling;
    }
    component.queueDidUpdate();
  }

  component
    ..context = context
    ..props = kind.props
    ..parentDom = parentDom
    ..isForced = false;
  var remaining = component.maxRenders;
  Child? rendered;
  do {
    component.isDirty = false;
    Options.render?.call(vnode);
    component.applyState();
    rendered = component.render();
  } while (component.isDirty && --remaining > 0);
  component
    ..flushStateCallbacks()
    ..applyState();

  final childContext = component is ContextProvider ? {...context, component.source: component} : context;
  final next = diffChildren(
    parentDom,
    _unwrapped(rendered),
    vnode,
    old,
    childContext,
    namespace,
    commit,
    oldDom,
  );
  commit.add(component);
  if (component.isProcessingException) {
    component
      ..isProcessingException = false
      ..hasPendingError = false;
  }
  return next;
}

/// The children of an unkeyed fragment at the root of a component.
Child? _unwrapped(Child? rendered) => switch (rendered) {
  VNode(key: null, kind: FragmentElement(:final props)) => props,
  _ => rendered,
};

/// After an error the vnode keeps the old DOM and children, and renders in full the next time.
void _recover(VNode vnode, VNode? old) {
  vnode
    ..original = 0
    ..dom = old?.dom
    ..adoptChildren(vnode.children ?? old?.children ?? []);
  _markAsForced(vnode);
  if (old?.component case final component? when !identical(component.vnode, vnode)) {
    vnode.component = component;
    component.vnode = vnode;
  }
}

void _markAsForced(VNode vnode) {
  vnode.component?.isForced = true;
  vnode.children?.nonNulls.forEach(_markAsForced);
}

DomNode _diffText(TextNode kind, DomNode parentDom, VNode? old) {
  final dom = old?.dom;
  if (dom == null) return parentDom.createText(kind.text);
  // Preact takes an empty old text for a missing one and writes the new text again.
  final isUnchanged = switch (old?.kind) {
    TextNode(:final text) => text == kind.text && text.isNotEmpty,
    _ => false,
  };
  if (!isUnchanged) dom.data = kind.text;
  return dom;
}

DomNode _diffElement(
  Element kind,
  DomNode parentDom,
  VNode vnode,
  VNode? old,
  ContextMap context,
  Namespace parentNamespace,
  Commit commit,
) {
  final Namespace namespace = kind.tag == 'svg' ? .svg : parentNamespace;
  final dom = old?.dom ?? parentDom.createElement(namespace, kind.tag);
  final oldAttributes = switch (old?.kind) {
    Element(:final attributes) => attributes,
    _ => const <Attribute>[],
  };
  for (final Attribute(:name, :value) in oldAttributes) {
    if (kind.attributes.named(name) == null) setProperty(dom, name, null, value, namespace);
  }

  Value? inputValue, checked;
  for (final Attribute(:name, :value) in kind.attributes) {
    switch (name) {
      case 'value':
        inputValue = value;
      case 'checked':
        checked = value;
      default:
        final oldAttribute = oldAttributes.named(name);
        if (oldAttribute == null || oldAttribute.value != value) {
          setProperty(dom, name, value, oldAttribute?.value, namespace);
        }
    }
  }

  final firstOldDom = old?.children == null ? null : old?.firstDom(0);
  diffChildren(dom, kind.children, vnode, old, context, namespace, commit, firstOldDom);

  // The user may have changed these since the last render.
  if (inputValue case TextValue(:final text) when text != dom.value) {
    setProperty(dom, 'value', inputValue, null, namespace);
  }
  if (checked case FlagValue(:final flag) when flag != dom.checked) {
    setProperty(dom, 'checked', checked, null, namespace);
  }
  return dom;
}

extension on List<Attribute> {
  Attribute? named(String name) {
    for (final attribute in this) {
      if (attribute.name == name) return attribute;
    }
    return null;
  }
}

/// Attaches a ref to `dom`, or detaches it from the element of its old `owner`.
void applyRef(Ref ref, DomNode? dom, VNode vnode, [VNode? owner]) {
  try {
    switch (ref) {
      case ObjectRef(:final target):
        target.current = dom;
      case CallbackRef(:final attach) when dom != null:
        dom.stateOrNew.attachment = Attachment(attach(dom));
      case CallbackRef(:final attach):
        final state = owner?.dom?.state;
        if (state?.attachment case final attachment?) {
          state?.attachment = null;
          if (attachment.cleanup case final cleanup?) {
            cleanup();
          } else {
            attach(null);
          }
        }
    }
  } catch (error) {
    Options.catchError(error, vnode.parent);
  }
}

/// Errors go to the components above `parent`; the DOM stays where an ancestor has removed its own.
void unmount(VNode vnode, VNode parent, {bool skipRemove = false}) {
  Options.unmount?.call(vnode);
  switch (vnode.ref) {
    case ObjectRef(target: RefObject(:final current?)) when current != vnode.dom:
    case null:
      break;
    case final ref:
      applyRef(ref, null, parent, vnode);
  }
  if (vnode.component case final component?) {
    try {
      component.willUnmount?.call();
    } catch (error) {
      Options.catchError(error, parent.parent);
    }
    component.parentDom = null;
  }
  for (final child in vnode.children ?? const <VNode?>[]) {
    if (child != null) unmount(child, parent, skipRemove: vnode.isDom || skipRemove);
  }
  if (!skipRemove && vnode.dom?.parentNode != null) vnode.dom?.remove();
  vnode
    ..dom = null
    ..component = null
    ..parent = null;
}
