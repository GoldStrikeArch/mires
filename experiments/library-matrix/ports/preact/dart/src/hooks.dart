/// The state of preact/hooks, and its side of the renderer's options.
library;

import 'dart:collection';

import 'component.dart';
import 'options.dart';
import 'vnode.dart';

typedef Deps = List<Object?>;

bool sameDeps(Deps? a, Deps b) =>
    a != null && a.length == b.length && a.indexed.every((entry) => entry.$2 == b[entry.$1]);

sealed class Hook {}

final class ReducerHook<S, A> extends Hook {
  ReducerHook(this._component, this.reduce, this._value);
  final AnyComponent _component;
  S Function(S state, A action) reduce;
  S _value;
  ({S value})? _next;

  S get value => _value;
  bool get isUpdated => _next != null;

  bool get isChanged => switch (_next) {
    (:final value) => !identical(value, _value),
    null => false,
  };

  late final void Function(A action) dispatch = (action) {
    final current = switch (_next) {
      (:final value) => value,
      null => _value,
    };
    final result = reduce(current, action);
    if (identical(current, result)) return;
    _next = (value: result);
    _component.touch();
  };

  void applyNext() {
    if (_next case (:final value)) _value = value;
    _next = null;
  }
}

final class EffectHook extends Hook implements RenderCallback {
  EffectHook({required this.isPassive});
  final bool isPassive;
  Cleanup? Function()? run;
  Cleanup? cleanup;
  Deps? deps;
  Deps? pendingDeps;

  /// The mounted component that gets the errors of a passive cleanup after the unmount.
  AnyComponent? survivor;

  void cleanUp() {
    final old = cleanup;
    cleanup = null;
    old?.call();
  }

  void invoke() => cleanup = run?.call();
}

final class MemoHook<T> extends Hook {
  (Deps, T)? memo;
}

final class ContextHook extends Hook {
  bool isSubscribed = false;
}

final class Hooks {
  final List<Hook> list = [];
  List<EffectHook> pendingEffects = [];
  bool hasState = false;

  /// Batched updates can restore the original value, and then need no render.
  bool allowsUpdate({required bool isNewElement}) {
    final updated = list.whereType<ReducerHook<Object?, Never>>().where((hook) => hook.isUpdated).toList();
    return updated.isEmpty || isNewElement || updated.any((hook) => hook.isChanged);
  }
}

extension on Iterable<EffectHook> {
  void runAll() {
    for (final effect in this) {
      effect.cleanUp();
    }
    for (final effect in this) {
      effect.invoke();
    }
  }
}

abstract final class CurrentHooks {
  static int _index = 0;
  static AnyComponent? _component;
  static final Queue<AnyComponent> _afterPaintEffects = Queue();
  static Queue<EffectHook> _unmountCleanups = Queue();

  static void install() {
    Options.flushEffects = () => _flushUnmountCleanups(isPaint: false);
    Options.render = _beforeRender;
    Options.diffed = _afterDiff;
    Options.commit = (_, components) => components.forEach(_runLayoutEffects);
    Options.unmount = _beforeUnmount;
  }

  static AnyComponent get component => _component ?? (throw StateError('Hooks are called while rendering'));
  static Hooks get hooks => component.hooks ??= Hooks();

  /// The next hook of the component; the first render creates it. Hooks are called in the same order in
  /// every render, so each finds the state it created.
  static H next<H extends Hook>(H Function() create) {
    final list = hooks.list;
    if (_index == list.length) list.add(create());
    return list[_index++] as H;
  }

  static void _beforeRender(VNode vnode) {
    final next = vnode.component;
    if ((next, next?.hooks) case (final next?, final hooks?)) {
      if (identical(next, _component)) {
        next.renderCallbacks = [];
      } else {
        hooks.pendingEffects.runAll();
      }
      hooks.pendingEffects = [];
      for (final hook in hooks.list) {
        switch (hook) {
          case ReducerHook():
            hook.applyNext();
          case EffectHook():
            hook.pendingDeps = null;
          case MemoHook() || ContextHook():
        }
      }
    }
    // Set last: an effect flushed above can render another root.
    _component = next;
    _index = 0;
  }

  static void _afterDiff(VNode vnode) {
    if ((vnode.component, vnode.component?.hooks) case (final current?, final hooks?)) {
      if (hooks.pendingEffects.isNotEmpty) {
        _afterPaintEffects.add(current);
        _afterPaint(_afterPaintEffects.length);
      }
      for (final hook in hooks.list) {
        if (hook is EffectHook) hook.deps = hook.pendingDeps ?? hook.deps;
      }
    }
    _component = null;
  }

  static void _runLayoutEffects(AnyComponent component) {
    final callbacks = component.renderCallbacks;
    final calls = callbacks.whereType<Call>().toList();
    try {
      callbacks.whereType<EffectHook>().toList().runAll();
      component.renderCallbacks = calls;
    } catch (error) {
      // Only this component skips its other effects; the commit rethrows to its boundary.
      component.renderCallbacks = [Call(() => throw error)];
    }
  }

  static void _beforeUnmount(VNode vnode) {
    final component = vnode.component, hooks = component?.hooks;
    if (component == null || hooks == null) return;
    Object? failure;
    for (final hook in hooks.list.whereType<EffectHook>()) {
      if (hook.isPassive && hook.cleanup != null) {
        hook.survivor = _mountedAbove(vnode);
        _unmountCleanups.add(hook);
        _afterPaint(_unmountCleanups.length);
      } else {
        try {
          hook.cleanUp();
        } catch (error) {
          failure = error;
        }
      }
    }
    component.hooks = null;
    if (failure != null) Options.catchError(failure, component.vnode?.parent);
  }

  static AnyComponent? _mountedAbove(VNode vnode) {
    for (var parent = vnode.parent; parent != null; parent = parent.parent) {
      if (parent.component case final component? when component.parentDom != null) return component;
    }
    return null;
  }

  /// The paint flush reports errors to the surviving component above. The render queue keeps them for
  /// that flush.
  static void _flushUnmountCleanups({required bool isPaint}) {
    final deferred = Queue<EffectHook>();
    while (_unmountCleanups.isNotEmpty) {
      final hook = _unmountCleanups.removeFirst();
      try {
        hook.cleanUp();
      } catch (error) {
        if (isPaint) {
          Options.catchError(error, hook.survivor?.vnode);
        } else {
          hook.cleanup = () => throw error;
          deferred.add(hook);
        }
      }
    }
    _unmountCleanups = deferred;
  }

  static void _flushAfterPaintEffects() {
    do {
      _flushUnmountCleanups(isPaint: true);
      while (_afterPaintEffects.isNotEmpty) {
        final component = _afterPaintEffects.removeFirst();
        final hooks = component.hooks;
        if (component.parentDom == null || hooks == null) continue;
        try {
          hooks.pendingEffects.runAll();
          hooks.pendingEffects = [];
        } catch (error) {
          hooks.pendingEffects = [];
          Options.catchError(error, component.vnode?.parent);
        }
      }
    } while (_unmountCleanups.isNotEmpty);
  }

  static void _afterPaint(int queueLength) {
    if (queueLength == 1) Options.requestAnimationFrame(_flushAfterPaintEffects);
  }
}
