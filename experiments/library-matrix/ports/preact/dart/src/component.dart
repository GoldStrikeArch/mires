/// component.js and diff/catch-error.js
library;

import 'context.dart';
import 'dom.dart';
import 'hooks.dart';
import 'render_queue.dart';
import 'vnode.dart';

/// The constructor of a component, whose identity is its type.
final class ComponentType<P> {
  const ComponentType(this.create);

  /// A function component.
  ComponentType.function(Child? Function(P props) render)
    : create = ((props) => FunctionComponent(props, render));

  final Component<P, Object?> Function(P props) create;

  VNode call(P props, {Key? key}) => VNode(ComponentElement(this, props), key: key);
}

final fragmentType = ComponentType<Child?>.function((children) => children);

/// The lifecycle methods that a component may define.
abstract interface class ShouldUpdate<P, S> {
  bool shouldComponentUpdate(P nextProps, S nextState);
}

abstract interface class DidMount {
  void componentDidMount();
}

abstract interface class DidUpdate<P, S> {
  void componentDidUpdate(P oldProps, S oldState);
}

abstract interface class WillUnmount {
  void componentWillUnmount();
}

abstract interface class DerivesStateFromError<S> {
  S getDerivedStateFromError(S state, Object error);
}

abstract interface class DidCatch {
  void componentDidCatch(Object error);
}

/// Runs after the commit; `EffectHook` is the other kind.
abstract interface class RenderCallback {}

final class Call implements RenderCallback {
  Call(this.run);
  final void Function() run;
}

typedef AnyComponent = Component<Object?, Object?>;

abstract class Component<P, S> {
  Component(this.props, S initialState) : _state = initialState, _nextState = initialState;

  P props;
  S _state;
  S _nextState;
  List<void Function()> _stateCallbacks = [];
  ContextMap context = const {};

  /// The context of the first render, from which the component renders on its own.
  ContextMap globalContext = const {};
  VNode? vnode;
  DomNode? parentDom;
  bool isProcessingException = false;
  bool hasPendingError = false;
  bool isForced = false;
  bool isDirty = true;
  List<RenderCallback> renderCallbacks = [];
  Hooks? hooks;

  /// `componentWillUnmount`, which contexts wrap.
  late void Function()? willUnmount = switch (this) {
    final WillUnmount self => self.componentWillUnmount,
    _ => null,
  };

  /// How often a render may repeat because it set the state.
  int get maxRenders => 1;

  S get state => _state;
  Child? render();

  void setState(S Function(S state) update, [void Function()? callback]) {
    _nextState = update(_nextState);
    if (vnode == null) return;
    if (callback != null) _stateCallbacks.add(callback);
    enqueueRender(this);
  }

  /// `setState({})`
  void touch() => setState((state) => state);

  void forceUpdate(void Function() callback) {
    if (vnode == null) return;
    isForced = true;
    renderCallbacks.add(Call(callback));
    enqueueRender(this);
  }

  void applyState() => _state = _nextState;

  void flushStateCallbacks() {
    renderCallbacks.addAll(_stateCallbacks.map(Call.new));
    _stateCallbacks = [];
  }

  bool allowsUpdate(P nextProps, {required bool isNewElement}) {
    if (hooks case final hooks? when hooks.hasState) return hooks.allowsUpdate(isNewElement: isNewElement);
    return switch (this) {
      final ShouldUpdate<P, S> self => self.shouldComponentUpdate(nextProps, _nextState),
      _ => true,
    };
  }

  void queueDidMount() {
    if (this case final DidMount self) renderCallbacks.add(Call(self.componentDidMount));
  }

  void queueDidUpdate() {
    if (this case final DidUpdate<P, S> self) {
      final oldProps = props, oldState = _state;
      renderCallbacks.add(Call(() => self.componentDidUpdate(oldProps, oldState)));
    }
  }

  /// Offers the error to the component; true when it took it and is going to render again.
  bool handleError(Object error) {
    isForced = true;
    var isHandled = false;
    if (this case final DerivesStateFromError<S> self) {
      setState((state) => self.getDerivedStateFromError(state, error));
      isHandled = true;
    }
    if (this case final DidCatch self) {
      self.componentDidCatch(error);
      isHandled = true;
    }
    return isHandled && isDirty;
  }
}

final class FunctionComponent<P> extends Component<P, void> {
  FunctionComponent(P props, this._render) : super(props, null);
  final Child? Function(P props) _render;

  @override
  int get maxRenders => 25;

  @override
  Child? render() => _render(props);
}

/// Offers the error to the components above; without a taker it goes on to whoever caused the render.
void defaultCatchError(Object error, VNode? parent) {
  var current = error;
  for (var vnode = parent; vnode != null; vnode = vnode.parent) {
    final component = vnode.component;
    if (component == null) continue;
    vnode = component.vnode ?? vnode;
    if (component.isProcessingException) continue;
    try {
      if (component.handleError(current)) {
        component.hasPendingError = true;
        return;
      }
    } catch (next) {
      current = next;
    }
  }
  resetRenderCount();
  throw current;
}
