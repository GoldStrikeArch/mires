// The keyed `react-hooks` entry of js-framework-benchmark in Dart: the four components and the
// driver of libraries/js-framework/reference.mjs.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'react.dart';
import 'store.dart';

extension type RowProps._(JSObject _) implements JSObject {
  external factory RowProps({RowRef item, bool selected, Dispatch dispatch});
  external RowRef get item;
  external bool get selected;
  external Dispatch get dispatch;
}

extension type ButtonProps._(JSObject _) implements JSObject {
  external factory ButtonProps({String id, String title, JSFunction cb});
  external String get id;
  external String get title;
  external JSFunction get cb;
}

extension type JumbotronProps._(JSObject _) implements JSObject {
  external factory JumbotronProps({Dispatch dispatch});
  external Dispatch get dispatch;
}

/// Props of HTML elements.
extension type Html._(JSObject _) implements JSObject {
  external factory Html({String className, JSAny? children});
  external factory Html.empty({String className});
  external factory Html.body({JSAny? children});
  external factory Html.link({JSFunction onClick, JSAny? children});
  external factory Html.button({String type, String className, String id, JSFunction onClick, String children});
}

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get rows;
  external int get repeat;
  external JSArray<JSString> get script;
  external bool get detail;
}

late final JSObject row;
late final JSFunction button;
late final JSObject jumbotron;
late final JSFunction store;
late final JSFunction mainView;

final _div = 'div'.toJS, _td = 'td'.toJS, _a = 'a'.toJS;

JSObject _icon(String className) =>
    jsx('span'.toJS, Html.empty(className: className)..['aria-hidden'] = 'true'.toJS);

JSObject _row(RowProps props) {
  final item = props.item.toDartObject, dispatch = props.dispatch;
  return jsxs(
      'tr'.toJS,
      Html(
        className: props.selected ? 'danger' : '',
        children: <JSAny?>[
          jsx(_td, Html(className: 'col-md-1', children: item.id.toJS)),
          jsx(
              _td,
              Html(
                className: 'col-md-4',
                children: jsx(
                    _a, Html.link(onClick: (() => dispatch.send(Select(item.id))).toJS, children: item.label.toJS)),
              )),
          jsx(
              _td,
              Html(
                className: 'col-md-1',
                children: jsx(
                    _a,
                    Html.link(
                      onClick: (() => dispatch.send(Remove(item.id))).toJS,
                      children: _icon('glyphicon glyphicon-remove'),
                    )),
              )),
          jsx(_td, Html.empty(className: 'col-md-6')),
        ].toJS,
      ));
}

bool _sameRow(RowProps prev, RowProps next) =>
    prev.selected == next.selected && identical(prev.item.toDartObject, next.item.toDartObject);

JSObject _button(ButtonProps props) => jsx(
    _div,
    Html(
      className: 'col-sm-6 smallpad',
      children: jsx(
          'button'.toJS,
          Html.button(
            type: 'button',
            className: 'btn btn-primary btn-block',
            id: props.id,
            onClick: props.cb,
            children: props.title,
          )),
    ));

JSObject _jumbotron(JumbotronProps props) {
  final dispatch = props.dispatch;
  JSObject action(String id, String title, TableAction action) =>
      jsx(button, ButtonProps(id: id, title: title, cb: (() => dispatch.send(action)).toJS));
  return jsx(
      _div,
      Html(
        className: 'jumbotron',
        children: jsxs(
            _div,
            Html(
              className: 'row',
              children: <JSAny?>[
                jsx(
                    _div,
                    Html(
                      className: 'col-md-6',
                      children: jsx('h1'.toJS, Html.body(children: 'React Hooks keyed'.toJS)),
                    )),
                jsx(
                    _div,
                    Html(
                      className: 'col-md-6',
                      children: jsxs(
                          _div,
                          Html(
                            className: 'row',
                            children: <JSAny?>[
                              action('run', 'Create 1,000 rows', const Run()),
                              action('runlots', 'Create 10,000 rows', const RunLots()),
                              action('add', 'Append 1,000 rows', const Add()),
                              action('update', 'Update every 10th row', const Update()),
                              action('clear', 'Clear', const Clear()),
                              action('swaprows', 'Swap Rows', const SwapRows()),
                            ].toJS,
                          )),
                    )),
              ].toJS,
            )),
      ));
}

JSObject _main(JSObject _) {
  final hook = react.useReducer(store, initialState.toExternalReference);
  final TableState(:data, :selected) = hook.state.toDartObject;
  final dispatch = hook.dispatch;
  return jsxs(
      _div,
      Html(
        className: 'container',
        children: <JSAny?>[
          jsx(jumbotron, JumbotronProps(dispatch: dispatch)),
          jsx(
              'table'.toJS,
              Html(
                className: 'table table-hover table-striped test-data',
                children: jsx(
                    'tbody'.toJS,
                    Html.body(
                        children: <JSAny?>[
                      for (final item in data)
                        jsxKeyed(
                            row,
                            RowProps(item: item.toExternalReference, selected: selected == item.id, dispatch: dispatch),
                            item.id)
                    ].toJS)),
              )),
          _icon('preloadicon glyphicon glyphicon-remove'),
        ].toJS,
      ));
}

JSArray<JSAny?> run(Input input) {
  reset(seed: input.seed + input.salt, firstId: 1 + input.salt, rows: input.rows);
  final pick = mulberry32(input.seed);
  final host = document.createElement('div');
  document.body.appendChild(host);
  final root = client.createRoot(host);
  void click(Node node) => reactDom.flushSync(() => node.click());
  try {
    reactDom.flushSync(() => root.render(jsx(mainView, JSObject())));
    final out = <JSAny?>[];
    if (input.detail) out.add(host.innerHTML.toJS);
    final body = host.querySelector('tbody');
    JSString text(int index) => body.children.item(index).textContent.toJS;
    final script = [for (final op in input.script.toDart) op.toDart];
    for (var repeat = 0; repeat < input.repeat; repeat++) {
      for (final op in script) {
        if (op == 'select' || op == 'remove') {
          final count = body.childElementCount;
          if (count > 0) {
            final links = body.children.item((pick() * count).floor()).querySelectorAll('a');
            click(links.item(op == 'select' ? 0 : 1));
          }
        } else {
          click(host.querySelector('#$op'));
        }
        final count = body.childElementCount;
        out.add((count == 0
                ? <JSAny?>[0.toJS]
                : <JSAny?>[
                    count.toJS,
                    text(0),
                    text(count ~/ 2),
                    text(count - 1),
                    body.querySelectorAll('.danger').length.toJS,
                  ])
            .toJS);
        if (input.detail) out.add(host.innerHTML.toJS);
      }
    }
    return out.toJS;
  } finally {
    reactDom.flushSync(() => root.unmount());
    host.remove();
  }
}

void main() {
  loadReact();
  row = react.memo(_row.toJS, _sameRow.toJS);
  button = _button.toJS;
  jumbotron = react.memo(_jumbotron.toJS, ((JSAny? _, JSAny? _) => true).toJS);
  store = ((StateRef state, ActionRef action) => reducer(state.toDartObject, action.toDartObject).toExternalReference)
      .toJS;
  mainView = _main.toJS;
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
