/// create-element.js and the types of internal.d.ts.
library;

import 'component.dart';
import 'dom.dart';
import 'options.dart';

typedef Handler = void Function(DomEvent event);
typedef Cleanup = void Function();
typedef RefCallback = Cleanup? Function(DomNode? node);

sealed class Key {
  const Key();
}

final class IdKey extends Key {
  const IdKey(this.id);
  final int id;

  @override
  bool operator ==(Object other) => other is IdKey && id == other.id;
  @override
  int get hashCode => id;
}

final class NameKey extends Key {
  const NameKey(this.name);
  final String name;

  @override
  bool operator ==(Object other) => other is NameKey && name == other.name;
  @override
  int get hashCode => name.hashCode;
}

/// The value of an attribute.
sealed class Value {
  const Value();
}

final class TextValue extends Value {
  const TextValue(this.text);
  final String text;

  @override
  bool operator ==(Object other) => other is TextValue && text == other.text;
  @override
  int get hashCode => text.hashCode;
}

final class NumberValue extends Value {
  const NumberValue(this.number);
  final int number;

  @override
  bool operator ==(Object other) => other is NumberValue && number == other.number;
  @override
  int get hashCode => number;
}

final class FlagValue extends Value {
  const FlagValue(this.flag);
  final bool flag;

  @override
  bool operator ==(Object other) => other is FlagValue && flag == other.flag;
  @override
  int get hashCode => flag.hashCode;
}

/// Compared by identity, as Preact compares objects.
final class StyleValue extends Value {
  StyleValue(this.properties);
  final Map<String, String?> properties;
}

final class ListenerValue extends Value {
  const ListenerValue(this.handler);
  final Handler handler;

  @override
  bool operator ==(Object other) => other is ListenerValue && handler == other.handler;
  @override
  int get hashCode => handler.hashCode;
}

final class Attribute {
  const Attribute(this.name, this.value);
  Attribute.text(this.name, String text) : value = TextValue(text);
  Attribute.number(this.name, int number) : value = NumberValue(number);
  Attribute.flag(this.name, bool flag) : value = FlagValue(flag);
  Attribute.style(this.name, Map<String, String?> properties) : value = StyleValue(properties);
  Attribute.on(this.name, Handler handler) : value = ListenerValue(handler);

  final String name;
  final Value? value;
}

final class RefObject<T> {
  RefObject(this.current);
  T current;
}

sealed class Ref {
  const Ref();
  const factory Ref.object(RefObject<DomNode?> target) = ObjectRef;
  const factory Ref.callback(RefCallback attach) = CallbackRef;
}

final class ObjectRef extends Ref {
  const ObjectRef(this.target);
  final RefObject<DomNode?> target;

  @override
  bool operator ==(Object other) => other is ObjectRef && identical(target, other.target);
  @override
  int get hashCode => target.hashCode;
}

final class CallbackRef extends Ref {
  const CallbackRef(this.attach);
  final RefCallback attach;

  @override
  bool operator ==(Object other) => other is CallbackRef && attach == other.attach;
  @override
  int get hashCode => attach.hashCode;
}

/// What components render; `null` is a hole.
sealed class Child {}

final class Text extends Child {
  Text(this.text);
  final String text;
}

final class Children extends Child {
  Children(this.items);
  final List<Child?> items;
}

sealed class Kind {}

final class TextNode extends Kind {
  TextNode(this.text);
  final String text;
}

final class Element extends Kind {
  Element(this.tag, this.attributes, this.children);
  final String tag;
  final List<Attribute> attributes;
  final Child? children;
}

base class ComponentElement<P> extends Kind {
  ComponentElement(this.type, this.props);
  final ComponentType<P> type;
  final P props;

  Component<P, Object?> create() => type.create(props);
}

final class FragmentElement extends ComponentElement<Child?> {
  FragmentElement(Child? children) : super(fragmentType, children);
}

int _lastId = 0;

/// Copies of one vnode share its `original`, which is 0 after a failed diff.
final class VNode extends Child {
  VNode._(this.kind, this.key, this.ref, this.original);

  factory VNode(Kind kind, {Key? key, Ref? ref}) {
    final vnode = VNode._(kind, key, ref, ++_lastId);
    Options.vnode?.call(vnode);
    return vnode;
  }

  final Kind kind;
  final Key? key;
  final Ref? ref;
  int original;
  List<VNode?>? children;
  VNode? parent;
  int depth = 0;
  DomNode? dom;
  AnyComponent? component;

  /// The position among the siblings; while they are being matched, that of the old vnode.
  int index = -1;
  bool needsInsertion = false;
  bool isMatched = false;
  bool isLisCandidate = false;

  bool get isDom => kind is! ComponentElement;

  /// The next version of the vnode, for a component that renders on its own.
  VNode next() => VNode._(kind, key, ref, original + 1)
    ..children = children
    ..parent = parent
    ..depth = depth
    ..dom = dom
    ..component = component
    ..index = index
    ..isMatched = isMatched;

  /// A copy for a vnode that is already in use, with its own DOM and component.
  VNode duplicate() => original == 0 ? VNode(kind, key: key, ref: ref) : VNode._(kind, key, ref, original);

  void adoptChildren(List<VNode?>? adopted) {
    children = adopted;
    for (final child in adopted ?? const <VNode?>[]) {
      child?.parent = this;
    }
  }
}

/// createElement for an element, which has its key and ref apart from the attributes.
VNode h(String tag, List<Attribute> attributes, List<Child?> children, {Key? key, Ref? ref}) =>
    VNode(Element(tag, attributes, _only(children)), key: key, ref: ref);

VNode fragment(List<Child?> children, {Key? key}) => VNode(FragmentElement(_only(children)), key: key);

/// A single child stands for itself, as in Preact's `props.children`.
Child? _only(List<Child?> children) => switch (children) {
  [] => null,
  [final child] => child,
  _ => Children(children),
};
