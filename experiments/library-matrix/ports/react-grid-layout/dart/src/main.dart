// The user of program.mjs: random drags, resizes and edits through DOM events.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'compaction.dart';
import 'constraints.dart';
import 'dashboard.dart';
import 'dom.dart';
import 'generator.dart';
import 'grid_layout.dart';
import 'model.dart';
import 'positions.dart';
import 'random.dart';
import 'react.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get tiles;
  external JSArray<JSNumber> get columns;
  external int get width;
  external double get rowHeight;
  external JSArray<JSNumber> get margin;
  external JSArray<JSNumber>? get padding;
  external int? get height;
  external JSArray<JSString> get compactors;
  external String get constraints;
  external double get step;
  external String get strategy;
  external bool get rtl;
  external bool get bounded;
  external bool get scroll;
  external int get handles;
  external int get statics;
  external int get variety;
  external bool get wild;
  external bool get fractions;
  external String get prefix;
  external int get ticks;
  external int get reach;
  external int get steps;
  external JSArray<JSString> get script;
  external int get stride;
  external bool get detail;
}

const _keys = ['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp'];
const _allHandles = [Handle.se, Handle.sw, Handle.ne, Handle.nw, Handle.s, Handle.n, Handle.e, Handle.w];

Compactor? _compactorNamed(String name) {
  if (name == 'default') return null;
  final type = switch (name.split('-').first) {
    'vertical' => CompactType.vertical,
    'horizontal' => CompactType.horizontal,
    _ => CompactType.free,
  };
  return getCompactor(type, allowOverlap: name.endsWith('-overlap'), preventCollision: name.endsWith('-fixed'));
}

List<Constraint> _constraintsNamed(String name, double step) => switch (name) {
      'snap' => [...defaultConstraints, SnapToGrid(step, 1)],
      'aspect' => const [GridBounds(), MinMaxSize(), AspectRatio(4 / 3)],
      'container' => const [ContainerBounds(), MinMaxSize()],
      _ => defaultConstraints,
    };

/// Counts how often an item is styled: once per item render and once per painted pointer move.
PositionStrategy _countingStrategy(String name, Log log) {
  final base = switch (name) {
    'absolute' => absoluteStrategy,
    'scaled' => scaledStrategy(0.5),
    _ => transformStrategy,
  };
  Style calcStyle(Rect rect) {
    log.styled++;
    return base.calcStyle(rect);
  }

  return PositionStrategy(base.type, calcStyle, scale: base.scale, calcDragPosition: base.calcDragPosition);
}

Spacing _spacing(JSArray<JSNumber> values) => Spacing(values[0].toDartDouble, values[1].toDartDouble);

final class _Session {
  final Input input;
  final Mulberry32 random;
  final Generator generator;
  final Hash hash = Hash();
  final Log log = Log();
  final Holder<AppState> app = Holder();
  final Holder<void Function()> pulse = Holder();
  final Node host = document.createElement('div');
  final List<JSAny?> out = [];
  final List<int> columns;
  final List<String> compactors;
  int nextTile, cols, mode = 0;

  _Session(this.input)
      : random = Mulberry32(input.seed),
        generator = Generator(input),
        columns = [for (final cols in input.columns.toDart) cols.toDartInt],
        compactors = [for (final name in input.compactors.toDart) name.toDart],
        nextTile = input.tiles,
        cols = input.columns[0].toDartInt;

  GridGestureHandler _listen(int kind) => (layout, before, after, placeholder, _) {
        log.events++;
        hash
          ..add(kind)
          ..add(layout.length)
          ..addItem(before)
          ..addItem(after)
          ..addPlaceholder(placeholder);
      };

  Setup _setup(List<Constraint> constraints) {
    final tiles = List.generate(input.tiles, generator.tile);
    final padding = input.padding;
    final height = input.height;
    return Setup(
      tiles: tiles,
      layout: generator.layout(tiles, cols),
      cols: cols,
      width: input.width.toDouble(),
      compactor: _compactorNamed(compactors.first),
      constraints: constraints,
      log: log,
      autoSize: height == null,
      style: height == null
          ? Style.container(position: 'relative')
          : Style.container(position: 'relative', height: '${height}px'),
      grid: GridConfig(
        rowHeight: input.rowHeight,
        margin: _spacing(input.margin),
        containerPadding: padding == null ? null : _spacing(padding),
        direction: input.rtl ? Direction.rtl : Direction.ltr,
      ),
      drag: DragConfig(bounded: input.bounded),
      resize: ResizeConfig(handles: _allHandles.sublist(0, input.handles)),
      strategy: _countingStrategy(input.strategy, log),
      handlers: GridHandlers(
        onDragStart: _listen(1),
        onDrag: _listen(2),
        onDragStop: _listen(3),
        onResizeStart: _listen(4),
        onResize: _listen(5),
        onResizeStop: _listen(6),
      ),
    );
  }

  List<JSAny?> run(List<Constraint> constraints) {
    final setup = _setup(constraints);
    final overflow = input.scroll ? 'auto' : 'visible';
    final scale = input.strategy == 'scaled' ? '; transform: scale(0.5); transform-origin: 0px 0px' : '';
    host.style.cssText = 'position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: $overflow$scale';
    document.body.appendChild(host);
    final root = createRoot(host);
    try {
      flushSync(() => root.render(fragment([
            jsx(dashboard, Boxed((setup: setup, app: app))),
            jsx(pulseComponent, Boxed(pulse)),
          ])));
      _settle();
      _look('mount');
      final script = input.script.toDart;
      for (var n = 0; n < input.steps; n++) {
        final op = script[n % script.length].toDart;
        _step(op);
        _look(op);
      }
    } finally {
      flushSync(() => root.unmount());
      host.remove();
    }
    return out;
  }

  Node get _grid => host.firstElementChild;

  void _settle() {
    for (var n = 0; n < 2; n++) {
      flushSync(pulse.current);
    }
  }

  void _edit(void Function() change) {
    flushSync(change);
    _settle();
  }

  void _look(String op) {
    final (:tiles, :layout, setTiles: _, setLayout: _, setCols: _, setWidth: _, setCompactor: _) = app.current;
    hash.addLayout(layout);
    final items = _grid.children;
    for (var n = 0; n < items.length; n += input.stride) {
      hash.addText(items.item(n).style.cssText);
    }
    out.add(<JSAny?>[
      op.toJS,
      tiles.length.toJS,
      layout.length.toJS,
      items.length.toJS,
      _grid.style.height.toJS,
      log.tiles.toJS,
      log.styled.toJS,
      log.changes.toJS,
      log.events.toJS,
      hash.value.toJS,
    ].toJS);
    if (input.detail) out.add(host.innerHTML.toJS);
  }

  void _send(Node target, String type, double x, double y) {
    final init = EventInit.mouse(bubbles: true, cancelable: true, button: 0, clientX: x, clientY: y);
    flushSync(() => target.dispatchEvent(MouseEvent(type, init)));
  }

  /// Presses at a point of [target], moves the pointer in one general direction and releases it.
  void _gesture(Node tile, Node target, double across, double down) {
    final rect = target.getBoundingClientRect();
    var x = round(rect.left + rect.width * across);
    var y = round(rect.top + rect.height * down);
    final velocityX = random.below(2 * input.reach + 1) - input.reach;
    final velocityY = random.below(2 * input.reach + 1) - input.reach;
    _send(target, 'mousedown', x, y);
    for (var n = 0; n < input.ticks; n++) {
      x += velocityX + random.below(9) - 4;
      y += velocityY + random.below(9) - 4;
      _send(target, 'mousemove', x, y);
      hash
        ..addText(tile.style.cssText)
        ..addText(_grid.lastElementChild.style.cssText);
    }
    _send(target, 'mouseup', x, y);
    _settle();
  }

  T _randomOf<T>(List<T> values) => values[random.below(values.length)];
  Node _randomNode(NodeList nodes) => nodes.item(random.below(nodes.length));

  Node? _randomHandle(Node tile) {
    final handles = tile.querySelectorAll('.react-resizable-handle');
    return handles.length == 0 ? null : _randomNode(handles);
  }

  void _step(String op) {
    final AppState(:tiles, :layout, :setTiles, :setLayout, :setCols, :setWidth, :setCompactor) = app.current;
    switch (op) {
      case 'drag' when tiles.isNotEmpty:
        final tile = _randomNode(_grid.children);
        _gesture(tile, tile.firstElementChild, random.next(), random.next());
      case 'resize' when tiles.isNotEmpty:
        final tile = _randomNode(_grid.children);
        final handle = _randomHandle(tile);
        if (handle != null) _gesture(tile, handle, 0.5, 0.5);
      case 'key' when tiles.isNotEmpty:
        final handle = _randomHandle(_randomNode(_grid.children));
        if (handle == null) return;
        final init = EventInit.key(bubbles: true, cancelable: true, key: _randomOf(_keys));
        _edit(() => handle.dispatchEvent(KeyboardEvent('keydown', init)));
      case 'add':
        _add(app.current);
      case 'remove' when tiles.isNotEmpty:
        final TileData(:id) = _randomOf(tiles);
        _edit(() => setTiles((tiles) => [
              for (final tile in tiles)
                if (tile.id != id) tile
            ]));
      case 'rename' when tiles.isNotEmpty:
        final TileData(:id) = _randomOf(tiles);
        final text = generator.value();
        _edit(() =>
            setTiles((tiles) => [for (final tile in tiles) tile.id == id ? tile.copyWith(text: text) : tile]));
      case 'static' when layout.isNotEmpty:
        final LayoutItem(:i) = _randomOf(layout);
        _edit(() => setLayout(
            (layout) => [for (final item in layout) item.i == i ? item.copyWith(isStatic: !item.isStatic) : item]));
      case 'load':
        _edit(() {
          final layout = generator.layout(tiles, cols);
          setLayout((_) => layout);
        });
      case 'cols':
        cols = _randomOf(columns);
        _edit(() => setCols((_) => cols));
      case 'width':
        final width = input.width - 40.0 * random.below(6);
        _edit(() => setWidth((_) => width));
      case 'compactor':
        mode = (mode + 1) % compactors.length;
        final compactor = _compactorNamed(compactors[mode]);
        _edit(() => setCompactor((_) => compactor));
    }
  }

  void _add(AppState state) {
    var tile = generator.tile(nextTile++);
    final kind = random.below(3);
    if (kind == 1) {
      final LayoutItem(:x, :y, :w, :h) = generator.item(tile.id, cols, rowsFor(state.tiles.length, cols));
      tile = tile.copyWith(grid: DataGrid(x: x, y: y, w: w, h: h, minW: 1, maxW: 6, maxH: 4));
    }
    final added = tile;
    _edit(() {
      state.setTiles((tiles) => [...tiles, added]);
      if (kind != 2) return;
      state.setLayout(
          (layout) => [...layout, generator.item(added.id, cols, 1).copyWith(x: 0, y: double.infinity)]);
    });
  }
}

JSArray<JSAny?> run(Input input) {
  final List<Constraint> constraints;
  try {
    constraints = _constraintsNamed(input.constraints, input.step);
  } on FormatException catch (error) {
    return <JSAny?>[
      <JSAny?>['error'.toJS, error.message.toJS].toJS
    ].toJS;
  }
  return _Session(input).run(constraints).toJS;
}

void main() {
  loadReact();
  final exports = JSObject();
  exports['run'] = run.toJS;
  globalContext['__matrixExports'] = exports;
}
