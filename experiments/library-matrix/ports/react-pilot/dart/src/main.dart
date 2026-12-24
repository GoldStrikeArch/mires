// The React pilot (libraries/react-pilot/reference.mjs) in Dart.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'react.dart';

extension type ItemProps._(JSObject _) implements JSObject {
  external factory ItemProps({int id, bool active, JSFunction select});
  external int get id;
  external bool get active;
  external JSFunction get select;
}

extension type AppProps._(JSObject _) implements JSObject {
  external factory AppProps({int count});
  external int get count;
}

extension type Html._(JSObject _) implements JSObject {
  external factory Html.item({String className, JSFunction onClick, JSArray<JSAny?> children});
  external factory Html.button({Ref ref, JSFunction onClick, int children});
  external factory Html.list({JSObject style, JSArray<JSAny?> children});
  external factory Html.box({JSArray<JSAny?> children});
}

extension type Style._(JSObject _) implements JSObject {
  external factory Style({String height});
}

extension type Input._(JSObject _) implements JSObject {
  external int get count;
  external int get clicks;
}

int effects = 0;

late final JSObject item;
late final JSFunction app;

JSObject _item(ItemProps props) {
  final id = props.id, select = props.select;
  return jsxs(
      'li'.toJS,
      Html.item(
        className: props.active ? 'active' : '',
        onClick: (() => select.callAsFunction(null, id.toJS)).toJS,
        children: <JSAny?>['item '.toJS, id.toJS].toJS,
      ));
}

JSObject _app(AppProps props) {
  final count = props.count;
  final clicksState = react.useState(0.toJS), selectedState = react.useState((-1).toJS);
  final clicks = (clicksState[0] as JSNumber).toDartInt, setClicks = clicksState[1] as JSFunction;
  final selected = (selectedState[0] as JSNumber).toDartInt, setSelected = selectedState[1] as JSFunction;
  final select = react.useCallback(((int id) => setSelected.callAsFunction(null, id.toJS)).toJS, <JSAny?>[].toJS);
  final button = react.useRef(null);
  react.useEffect(
      (() {
        effects++;
        button.current!.title = 'clicked $clicks';
      }).toJS,
      <JSAny?>[clicks.toJS].toJS);
  final items = <JSAny?>[
    for (var id = 0; id < count + clicks; id++)
      jsxKeyed(item, ItemProps(id: id, active: id == selected, select: select), id)
  ];
  return jsxs(
      'div'.toJS,
      Html.box(
          children: <JSAny?>[
        jsx(
            'button'.toJS,
            Html.button(
              ref: button,
              onClick: (() => setClicks.callAsFunction(null, ((int n) => n + 1).toJS)).toJS,
              children: clicks,
            )),
        jsx('ul'.toJS, Html.list(style: Style(height: '${count}px'), children: items.toJS)),
      ].toJS));
}

JSArray<JSAny?> run(Input input) {
  effects = 0;
  final host = document.createElement('div');
  document.body.appendChild(host);
  final root = client.createRoot(host);
  try {
    reactDom.flushSync(() => root.render(jsx(app, AppProps(count: input.count))));
    final out = <JSAny?>[host.innerHTML.toJS];
    for (var i = 0; i < input.clicks; i++) {
      reactDom.flushSync(() => host.querySelector('button').click());
      final items = host.querySelectorAll('li');
      reactDom.flushSync(() => items.item(i * 7 % items.length).click());
      out.add(<JSAny?>[items.length.toJS, host.querySelector('.active').textContent.toJS].toJS);
    }
    out
      ..add(host.innerHTML.toJS)
      ..add(effects.toJS);
    return out.toJS;
  } finally {
    reactDom.flushSync(() => root.unmount());
    host.remove();
  }
}

void main() {
  loadReact();
  item = react.memo(_item.toJS);
  app = _app.toJS;
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
