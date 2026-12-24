// `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default.
import 'dart:js_interop';

import 'react.dart';
import 'virtualizer.dart';

typedef VirtualizerRef = ExternalDartReference<Virtualizer>;

extension type _Flag._(JSObject _) implements JSObject {
  external factory _Flag({bool enabled});
  external bool get enabled;
  external set enabled(bool value);
}

final _countRenders = ((int renders) => renders + 1).toJS;
final _once = <JSAny?>[].toJS;

void _applyDirectStyles(Ref<_Flag> direct) {
  if (direct.current.enabled) throw UnsupportedError('direct DOM updates are outside this port');
}

Virtualizer useVirtualizer(Config config, {bool useFlushSync = true, bool directDomUpdates = false}) {
  final rerender = react.useRef(react.useReducer(_countRenders, 0).set).current;
  final direct = react.useRef(_Flag(enabled: directDomUpdates));
  direct.current.enabled = directDomUpdates;
  final measuringFromRef = react.useRef(false.toJS);
  final resolved = config.withOnChange((instance, sync) {
    _applyDirectStyles(direct);
    if (useFlushSync && sync && !measuringFromRef.current.toDart) {
      reactDom.flushSync(rerender);
    } else {
      rerender.signal();
    }
    config.onChange?.call(instance, sync);
  });
  final state = react.useState((() => Virtualizer(resolved).toExternalReference).toJS).state;
  final instance = (state as VirtualizerRef).toDartObject;
  instance.setOptions(resolved);
  react.useLayoutEffect((() => instance.didMount().toJS).toJS, _once);
  // React takes anything an effect returns but undefined for its cleanup.
  react.useLayoutEffect((() {
    _applyDirectStyles(direct);
    instance.willUpdate();
  }).toJS);
  react.useLayoutEffect((() {
    _applyDirectStyles(direct);
  }).toJS);
  return instance;
}
