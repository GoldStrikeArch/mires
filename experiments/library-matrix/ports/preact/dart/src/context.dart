/// create-context.js
library;

import 'component.dart';
import 'render_queue.dart';
import 'vnode.dart';

typedef ContextMap = Map<Context<Object?>, ContextProvider<Object?>>;

final class ProviderProps<T> {
  ProviderProps(this.value, this.child);
  final T value;
  final Child? child;
}

final class Context<T> {
  Context(this.defaultValue);
  final T defaultValue;
  late final ComponentType<ProviderProps<T>> _provider = ComponentType(
    (props) => ContextProvider(props, this),
  );

  VNode provide(T value, Child? child) => _provider(ProviderProps(value, child));

  /// The provider that a component's context holds for this context has its type.
  ContextProvider<T>? providerIn(ContextMap context) => context[this] as ContextProvider<T>?;
}

/// Hands itself to the subtree and forces its subscribers when `value` changes.
final class ContextProvider<T> extends Component<ProviderProps<T>, void>
    implements ShouldUpdate<ProviderProps<T>, void> {
  ContextProvider(ProviderProps<T> props, this.source) : super(props, null);
  final Context<T> source;
  final Set<AnyComponent> _subscribers = {};

  @override
  Child? render() => props.child;

  @override
  bool shouldComponentUpdate(ProviderProps<T> nextProps, void nextState) {
    if (!identical(props.value, nextProps.value)) {
      for (final subscriber in _subscribers) {
        subscriber.isForced = true;
        enqueueRender(subscriber);
      }
    }
    return true;
  }

  void subscribe(AnyComponent component) {
    _subscribers.add(component);
    final old = component.willUnmount;
    component.willUnmount = () {
      _subscribers.remove(component);
      old?.call();
    };
  }
}
