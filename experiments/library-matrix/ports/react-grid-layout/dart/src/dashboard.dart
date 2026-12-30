// The application of program.mjs: random tiles in a controlled GridLayout.
import 'dart:js_interop';

import 'constraints.dart';
import 'dom.dart';
import 'grid_layout.dart';
import 'model.dart';
import 'positions.dart';
import 'react.dart';

final class TileData {
  final String id, title, text, color;
  final DataGrid? grid;

  const TileData({required this.id, required this.title, required this.text, required this.color, this.grid});

  TileData copyWith({String? text, DataGrid? grid}) =>
      TileData(id: id, title: title, text: text ?? this.text, color: color, grid: grid ?? this.grid);
}

typedef Tiles = List<TileData>;

/// What the rows report: tile renders, styled items, layout changes and gesture events.
final class Log {
  int tiles = 0, styled = 0, changes = 0, events = 0;
}

final class Setup {
  final Tiles tiles;
  final Layout layout;
  final int cols;
  final double width;
  final Compactor? compactor;
  final List<Constraint> constraints;
  final Log log;
  final bool autoSize;
  final Style style;
  final GridConfig grid;
  final DragConfig drag;
  final ResizeConfig resize;
  final PositionStrategy strategy;
  final GridHandlers handlers;

  const Setup({
    required this.tiles,
    required this.layout,
    required this.cols,
    required this.width,
    required this.compactor,
    required this.constraints,
    required this.log,
    required this.autoSize,
    required this.style,
    required this.grid,
    required this.drag,
    required this.resize,
    required this.strategy,
    required this.handlers,
  });
}

/// The state of the latest render, for the user that the program plays.
typedef AppState = ({
  Tiles tiles,
  Layout layout,
  SetState<Tiles> setTiles,
  SetState<Layout> setLayout,
  SetState<int> setCols,
  SetState<double> setWidth,
  SetState<Compactor?> setCompactor,
});

final class Holder<T> {
  late T current;
}

final _tile = component((({TileData tile, Log log}) props) {
  final (:tile, :log) = props;
  log.tiles++;
  return fragment([
    jsx('h3'.toJS, Html(children: tile.title.toJS)),
    jsx('p'.toJS, Html(children: tile.text.toJS)),
  ]);
});

final dashboard = component((({Setup setup, Holder<AppState> app}) props) {
  final (:setup, :app) = props;
  final log = setup.log;
  final (tiles, setTiles) = useState(() => setup.tiles);
  final (layout, setLayout) = useState(() => setup.layout);
  final (cols, setCols) = useState(() => setup.cols);
  final (width, setWidth) = useState(() => setup.width);
  final (compactor, setCompactor) = useState(() => setup.compactor);
  app.current = (
    tiles: tiles,
    layout: layout,
    setTiles: setTiles,
    setLayout: setLayout,
    setCols: setCols,
    setWidth: setWidth,
    setCompactor: setCompactor,
  );
  final gridConfig = useMemo(() => setup.grid.withCols(cols.toDouble()), [setup, cols]);
  final onLayoutChange = useCallback((Layout next) {
    log.changes++;
    setLayout((_) => next);
  }, [log]);
  final children = useMemo(
      () => [
            for (final tile in tiles)
              jsx(
                  'div'.toJS,
                  Html(
                    className: 'tile',
                    style: Style.tile(backgroundColor: tile.color),
                    dataGrid: tile.grid,
                    children: jsx(_tile, Boxed((tile: tile, log: log))),
                  ),
                  key: tile.id)
          ].toJS,
      [tiles, log]);
  return jsx(
      gridLayout,
      Boxed(GridLayoutProps(
        className: 'dashboard',
        style: setup.style,
        width: width,
        autoSize: setup.autoSize,
        layout: layout,
        gridConfig: gridConfig,
        compactor: compactor,
        dragConfig: setup.drag,
        resizeConfig: setup.resize,
        strategy: setup.strategy,
        constraints: setup.constraints,
        onLayoutChange: onLayoutChange,
        handlers: setup.handlers,
        children: children,
      )));
});

/// An update that takes the ones waiting from passive effects along.
final pulseComponent = component((Holder<void Function()> pulse) {
  final (_, setCount) = useState(() => 0);
  pulse.current = () => setCount((count) => count + 1);
  return null;
});
