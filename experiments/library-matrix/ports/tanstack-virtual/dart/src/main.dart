// The "variable" list of the TanStack Virtual documentation and its seeded user, after
// libraries/tanstack-virtual/reference.mjs.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'page.dart';
import 'react.dart';
import 'use_virtualizer.dart';
import 'virtualizer.dart';

/// `Math.imul` on unsigned 32-bit operands. dart2js ints are doubles, so the product is split.
int _imul(int a, int b) {
  final high = ((a >>> 16) * b) & 0xffff;
  return ((high << 16) + (a & 0xffff) * b) & 0xffffffff;
}

double Function() mulberry32(int seed) {
  var state = seed & 0xffffffff;
  return () {
    state = (state + 0x6d2b79f5) & 0xffffffff;
    final s = state;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = ((t + _imul(t ^ (t >>> 7), 61 | t)) & 0xffffffff) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  };
}

/// The hash is kept unsigned; [_signed] gives the 32-bit integer of the reference.
int _mix(int hash, double value) => (_signed(_imul(hash, 31)) + value).toInt() & 0xffffffff;
int _signed(int hash) => hash >= 0x80000000 ? hash - 0x100000000 : hash;

typedef Handle = ExternalDartReference<_Handle>;

class _Handle {
  Virtualizer? current;
}

extension type ListProps._(JSObject _) implements JSObject {
  external factory ListProps({
    ExternalDartReference<List<double>> sizes,
    int initialCount,
    int chunk,
    double height,
    int overscan,
    Handle handle,
  });
  external ExternalDartReference<List<double>> get sizes;
  external int get initialCount;
  external int get chunk;
  external double get height;
  external int get overscan;
  external Handle get handle;
}

/// Props of HTML elements.
extension type Html._(JSObject _) implements JSObject {
  external factory Html.app({String className, JSAny? children});
  external factory Html.button({String type, JSFunction onClick, String children});
  external factory Html.list({Ref<Node?> ref, String className, Style style, JSAny? children});
  external factory Html.sizer({Style style, JSAny? children});
  external factory Html.row({String className, Style style, String children});
}

extension type Style._(JSObject _) implements JSObject {
  external factory Style.list({String height, String width, String overflow});
  external factory Style.sizer({String height, String width, String position});
  external factory Style.row({String position, int top, int left, String width, String height, String transform});
}

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get count;
  external int get chunk;
  external int get grows;
  external double get height;
  external int get overscan;
  external int get steps;
  external bool get detail;
}

late final JSFunction list;

final _div = 'div'.toJS;

bool _keepScroll(VirtualItem item, double delta, Virtualizer instance) => false;

JSObject _row(VirtualItem item) => jsxKeyed(
    _div,
    Html.row(
      className: item.index.isOdd ? 'odd' : 'even',
      style: Style.row(
        position: 'absolute',
        top: 0,
        left: 0,
        width: '100%',
        height: '${item.size}px',
        transform: 'translateY(${item.start}px)',
      ),
      children: 'Row ${item.index}',
    ),
    item.index);

JSObject _list(ListProps props) {
  final sizes = props.sizes.toDartObject, chunk = props.chunk;
  final parentRef = react.useRef<Node?>(null);
  final counter = react.useState((() => props.initialCount).toJS);
  final setCount = counter.set;
  final virtualizer = useVirtualizer(Config(
    count: (counter.state as JSNumber).toDartInt,
    getScrollElement: () => parentRef.current,
    estimateSize: (index) => sizes[index],
    overscan: props.overscan,
  ));
  virtualizer.shouldAdjustScrollPositionOnItemSizeChange = _keepScroll;
  props.handle.toDartObject.current = virtualizer;
  return jsxs(
      _div,
      Html.app(
        className: 'app',
        children: <JSAny?>[
          jsx(
              'button'.toJS,
              Html.button(
                type: 'button',
                onClick: (() => setCount.update(null, ((int value) => value + chunk).toJS)).toJS,
                children: 'Load more',
              )),
          jsx(
              _div,
              Html.list(
                ref: parentRef,
                className: 'list',
                style: Style.list(height: '${props.height}px', width: '400px', overflow: 'auto'),
                children: jsx(
                    _div,
                    Html.sizer(
                      style: Style.sizer(
                          height: '${virtualizer.getTotalSize()}px', width: '100%', position: 'relative'),
                      children: <JSAny?>[for (final item in virtualizer.getVirtualItems()) _row(item)].toJS,
                    )),
              )),
        ].toJS,
      ));
}

JSArray<JSAny?> run(Input input) {
  final count = input.count, chunk = input.chunk, height = input.height, detail = input.detail;
  final random = mulberry32(input.seed);
  int below(int n) => (random() * n).toInt();
  final content = mulberry32(input.seed + input.salt);
  final sizes =
      List<double>.generate(count + chunk * input.grows, (_) => 24 + (content() * 57).floorToDouble(), growable: false);
  final handle = _Handle();
  final host = document.createElement('div');
  document.body.appendChild(host);
  final root = client.createRoot(host);
  void flushSync(void Function() f) => reactDom.flushSync(f.toJS);
  try {
    flushSync(() => root.render(jsx(
        list,
        ListProps(
          sizes: sizes.toExternalReference,
          initialCount: count,
          chunk: chunk,
          height: height,
          overscan: input.overscan,
          handle: handle.toExternalReference,
        ))));
    final out = <JSAny?>[];
    final button = host.querySelector('button'), scroller = host.querySelector('.list');
    final virtualizer = handle.current!;
    var hash = 0, rendered = 0, rows = count;
    void look() {
      final items = virtualizer.getVirtualItems();
      rendered += items.length;
      for (final item in items) {
        hash = _mix(_mix(_mix(hash, item.index.toDouble()), item.start), item.size);
      }
    }

    void scrollTo(double top) {
      scroller.scrollTop = top;
      scroller.dispatchEvent(Event('scroll'));
      look();
    }

    look();
    if (detail) out.add(host.innerHTML.toJS);
    final steps = input.steps;
    for (var step = 0; step < steps; step++) {
      final op = below(100);
      if (op < 35) {
        final reach = virtualizer.getTotalSize() - height - 8;
        scrollTo(8 + (random() * reach).floorToDouble());
      } else if (op < 65) {
        final direction = below(2) == 0 ? 1 : -1;
        for (var tick = 4 + below(8); tick > 0; tick--) {
          scrollTo(scroller.scrollTop + direction * (8 + below(120)));
        }
      } else if (op < 85) {
        final items = virtualizer.getVirtualItems();
        final changes = 1 + below(6);
        flushSync(() {
          for (var i = 0; i < changes; i++) {
            final index = items[below(items.length)].index;
            virtualizer.resizeItem(index, (24 + below(120)).toDouble());
          }
        });
        look();
      } else if (op < 95) {
        final index = below(rows);
        final (offset, align) = virtualizer.getOffsetForIndex(index, Align.values[below(4)])!;
        hash = _mix(hash, align.name.length.toDouble());
        scrollTo(offset.floorToDouble());
      } else if (op < 98) {
        if (rows < sizes.length) {
          rows += chunk;
          flushSync(() => button.click());
          look();
        }
      } else {
        flushSync(virtualizer.measure);
        look();
      }
      if (detail || step % 50 == 49) {
        final items = virtualizer.getVirtualItems();
        out.add(<JSAny?>[
          op.toJS,
          rows.toJS,
          items.first.index.toJS,
          items.last.index.toJS,
          virtualizer.getTotalSize().toJS,
          virtualizer.scrollOffset?.toJS,
          scroller.scrollTop.toJS,
          _signed(hash).toJS,
        ].toJS);
      }
      if (detail) out.add(host.innerHTML.toJS);
    }
    out.add(<JSAny?>[rendered.toJS, _signed(hash).toJS].toJS);
    return out.toJS;
  } finally {
    flushSync(() => root.unmount());
    host.remove();
  }
}

void main() {
  loadReact();
  list = _list.toJS;
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
