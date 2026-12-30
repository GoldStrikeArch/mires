// react/components/GridLayout.
import 'dart:js_interop';

import 'collision.dart';
import 'compaction.dart';
import 'constraints.dart';
import 'dom.dart';
import 'drag.dart';
import 'grid_item.dart';
import 'model.dart';
import 'positions.dart';
import 'react.dart';
import 'sync.dart';

const double _defaultCols = 12;
const double _defaultMaxRows = double.infinity;

// What the application sets. The grid completes it with the defaults.
final class GridConfig {
  final double? cols, rowHeight, maxRows;
  final Spacing? margin, containerPadding;
  final Direction? direction;

  const GridConfig({this.cols, this.rowHeight, this.margin, this.containerPadding, this.maxRows, this.direction});

  GridConfig withCols(double cols) => GridConfig(
      cols: cols,
      rowHeight: rowHeight,
      margin: margin,
      containerPadding: containerPadding,
      maxRows: maxRows,
      direction: direction);
}

final class DragConfig {
  final bool? enabled, bounded;
  final double? threshold;
  const DragConfig({this.enabled, this.bounded, this.threshold});
}

final class ResizeConfig {
  final bool? enabled;
  final List<Handle>? handles;
  const ResizeConfig({this.enabled, this.handles});
}

final class _GridSettings {
  final double cols, rowHeight, maxRows;
  final Spacing margin, containerPadding;
  final Direction direction;

  factory _GridSettings(GridConfig config) {
    final margin = config.margin ?? const Spacing(10, 10);
    return _GridSettings._(config, margin, config.containerPadding ?? margin);
  }
  _GridSettings._(GridConfig config, this.margin, this.containerPadding)
      : cols = config.cols ?? _defaultCols,
        rowHeight = config.rowHeight ?? 150,
        maxRows = config.maxRows ?? _defaultMaxRows,
        direction = config.direction ?? Direction.ltr;
}

final class _DragSettings {
  final bool enabled, bounded;
  final double threshold;

  _DragSettings(DragConfig config)
      : enabled = config.enabled ?? true,
        bounded = config.bounded ?? false,
        threshold = config.threshold ?? 3;
}

final class _ResizeSettings {
  final bool enabled;
  final List<Handle> handles;

  _ResizeSettings(ResizeConfig config)
      : enabled = config.enabled ?? true,
        handles = config.handles ?? const [Handle.se];
}

/// Gets the layout, the item before and after the step, and the placeholder.
typedef GridGestureHandler = void Function(
    Layout layout, LayoutItem? before, LayoutItem? after, Placeholder? placeholder, Gesture gesture);

/// The application's gesture callbacks.
final class GridHandlers {
  final GridGestureHandler onDragStart, onDrag, onDragStop, onResizeStart, onResize, onResizeStop;

  const GridHandlers({
    required this.onDragStart,
    required this.onDrag,
    required this.onDragStop,
    required this.onResizeStart,
    required this.onResize,
    required this.onResizeStop,
  });
}

final class GridLayoutProps {
  final double width;
  final Layout layout;
  final GridConfig gridConfig;
  final DragConfig dragConfig;
  final ResizeConfig resizeConfig;
  final PositionStrategy strategy;
  final List<Constraint> constraints;
  final Compactor compactor;
  final bool autoSize;
  final String className;
  final Style style;
  final void Function(Layout layout) onLayoutChange;
  final GridHandlers handlers;
  final JSAny? children;

  const GridLayoutProps({
    required this.width,
    required this.layout,
    this.gridConfig = const GridConfig(),
    this.dragConfig = const DragConfig(),
    this.resizeConfig = const ResizeConfig(),
    this.strategy = transformStrategy,
    this.constraints = defaultConstraints,
    Compactor? compactor,
    this.autoSize = true,
    required this.className,
    required this.style,
    required this.onLayoutChange,
    required this.handlers,
    required this.children,
  }) : compactor = compactor ?? defaultCompactor;
}

/// The last step of a gesture that left the layout as it was, for pointer moves within one cell.
/// Its `newLayout` and `moved` are those of the step.
typedef _SettledStep = ({String key, Layout layout, ResolvedDrag step, Placeholder placeholder});

/// What the layout was last synchronised with.
typedef _Synced = ({Layout authored, JSAny? children, double cols, double maxRows, Compactor compactor});

LayoutItem _movedItem(Layout before, Layout after, LayoutItem item) {
  final index = before.indexOf(item);
  return index < 0 ? item : after[index];
}

// Handlers that stay the same function and run the one of the latest render.
ItemDragHandler _useDragEvent(ItemDragHandler handler) {
  final latest = useLatest(handler);
  return useCallback((i, cell, gesture) => latest.current(i, cell, gesture), const []);
}

ItemResizeHandler _useResizeEvent(ItemResizeHandler handler) {
  final latest = useLatest(handler);
  return useCallback((i, size, gesture, handle) => latest.current(i, size, gesture, handle), const []);
}

/// `layout` is the application's layout within the bounds of the grid; `grid.layout` is the one it
/// passed.
typedef _CoreProps = ({GridLayoutProps grid, Layout layout});

final _gridLayoutCore = component((_CoreProps props) {
  final (:grid, layout: propsLayout) = props;
  final GridLayoutProps(layout: authored, :children, :compactor, :handlers, :onLayoutChange, :strategy) = grid;
  final _GridSettings(:cols, :rowHeight, :margin, :containerPadding, :maxRows, :direction) =
      useMemo(() => _GridSettings(grid.gridConfig), [grid.gridConfig]);
  final drag = useMemo(() => _DragSettings(grid.dragConfig), [grid.dragConfig]);
  final resize = useMemo(() => _ResizeSettings(grid.resizeConfig), [grid.resizeConfig]);
  final usesTransforms = strategy.type == PositionType.transform;
  final geometry = Geometry(
    cols: cols,
    maxRows: maxRows,
    rowHeight: rowHeight,
    containerWidth: grid.width,
    margin: margin,
    containerPadding: containerPadding,
    direction: direction,
  );

  final (mounted, setMounted) = useState(() => false);
  final (layout, setLayout) = useState(() => synchronize(propsLayout, children, cols, maxRows, compactor));
  final (activeDrag, setActiveDrag) = useState<Placeholder?>(() => null);
  final (resizing, setResizing) = useState(() => false);
  final oldDragItem = useRef<LayoutItem?>(null);
  final horizontalBase = useRef<HorizontalDragBase?>(null);
  final oldResizeItem = useRef<LayoutItem?>(null);
  final settled = useRef<_SettledStep?>(null);
  final previousLayout = useRef(layout);
  final synced = useRef<_Synced>(
      (authored: authored, children: children, cols: cols, maxRows: maxRows, compactor: compactor));
  final layoutMap = useMemo(() => indexById(layout), [layout]);
  final latestLayout = useLatest(layout);
  final horizontalConfig = useLatest((compactor, cols));
  final previousHorizontalConfig = useRef((compactor, cols));
  final latestActiveDrag = useLatest(activeDrag);
  final latestMap = useLatest(layoutMap);

  final rules = useMemo(
      () => MoveRules(compactor.type,
          preventCollision: compactor.preventCollision, allowOverlap: compactor.allowOverlap),
      [compactor.type, compactor.preventCollision, compactor.allowOverlap]);
  useEffect(() {
    settled.current = null;
    final (previous, previousCols) = previousHorizontalConfig.current;
    if (cols != previousCols || !compactor.isSame(previous)) {
      horizontalBase.current = null;
      previousHorizontalConfig.current = (compactor, cols);
    }
  }, [compactor, cols, compactor.preventCollision, rules]);
  useEffect(() {
    setMounted((_) => true);
    if (!isEqualLayout(layout, propsLayout)) onLayoutChange(layout);
  }, const []);
  useEffect(() {
    if (activeDrag != null) return;
    final previous = synced.current;
    final layoutChanged = !isEqualLayout(authored, previous.authored);
    final boundsChanged = cols != previous.cols || maxRows != previous.maxRows;
    final childrenChanged = !isSameChildren(children, previous.children);
    if (layoutChanged || boundsChanged || childrenChanged || !compactor.isSame(previous.compactor)) {
      final base = layoutChanged
          ? propsLayout
          : (boundsChanged ? rebound(layout, propsLayout, children, cols, maxRows) : layout);
      final next = synchronize(base, children, cols, maxRows, compactor);
      if (!isEqualLayout(next, layout)) setLayout((_) => next);
    }
    synced.current = (authored: authored, children: children, cols: cols, maxRows: maxRows, compactor: compactor);
  }, [propsLayout, children, cols, maxRows, compactor, activeDrag, layout]);
  final notifyLayoutChange = useCallback((Layout next) {
    if (isSameLayout(next, previousLayout.current)) return;
    previousLayout.current = next;
    onLayoutChange(next);
  }, [onLayoutChange]);
  useEffect(() {
    if (activeDrag == null) notifyLayoutChange(layout);
  }, [layout, activeDrag, notifyLayoutChange]);
  final containerHeight = useMemo(() {
    final rows = bottom(layout);
    return px(rows * rowHeight + (rows - 1) * margin.y + containerPadding.y * 2);
  }, [layout, rowHeight, margin, containerPadding]);

  void commitGesture(String key, Layout currentLayout, ResolvedDrag step, Placeholder placeholder) {
    settled.current = null;
    if (isSamePositions(step.compacted, currentLayout)) {
      final isUnchanged = latestActiveDrag.current?.isSame(placeholder) ?? false;
      final layout = isUnchanged ? currentLayout : step.compacted;
      settled.current = (key: key, layout: layout, step: step, placeholder: placeholder);
      if (isUnchanged) return;
    }
    latestActiveDrag.current = placeholder;
    latestLayout.current = step.compacted;
    setLayout((_) => step.compacted);
    setActiveDrag((_) => placeholder);
  }

  LayoutItem? itemOf(Layout currentLayout, String i) =>
      identical(currentLayout, layout) ? latestMap.current[i] : currentLayout.byId(i);
  _SettledStep? settledStep(String key, Layout currentLayout) {
    final hit = settled.current;
    return hit != null && hit.key == key && identical(hit.layout, currentLayout) ? hit : null;
  }

  void finishGesture(Layout compacted) {
    settled.current = null;
    latestActiveDrag.current = null;
    setActiveDrag((_) => null);
    setLayout((_) => compacted);
    notifyLayoutChange(compacted);
  }

  final GridHandlers(onDragStart: onGridDragStart, onResizeStart: onGridResizeStart) = handlers;
  final onDragStart = useCallback<ItemDragHandler>((i, _, gesture) {
    final item = latestMap.current[i];
    if (item == null) return;
    final (compactor, cols) = horizontalConfig.current;
    final base = HorizontalDragBase.of(latestLayout.current, item, compactor, cols);
    settled.current = null;
    oldDragItem.current = item.copyWith();
    horizontalBase.current = base;
    final placeholder = Placeholder.of(item);
    latestActiveDrag.current = placeholder;
    setActiveDrag((_) => placeholder);
    onGridDragStart(latestLayout.current, item, item, null, gesture);
  }, [onGridDragStart]);

  ResolvedDrag resolveDragStep(Layout currentLayout, LayoutItem item, Cell cell) {
    final base = horizontalBase.current;
    if (base != null && base.covers(currentLayout, item, compactor, cols)) {
      return base.resolve(cell.x, cell.y, compactor, cols);
    }
    final newLayout = moveWithoutMutation(currentLayout, item, cell.x, cell.y, rules);
    return (
      newLayout: newLayout,
      compacted: compactor.compact(newLayout, cols),
      moved: _movedItem(currentLayout, newLayout, item),
    );
  }

  final onDrag = _useDragEvent((i, cell, gesture) {
    final currentLayout = latestLayout.current;
    final oldItem = oldDragItem.current;
    final item = itemOf(currentLayout, i);
    if (oldItem == null || oldItem.i != i || item == null) return;
    final key = '$i,${cell.x},${cell.y}';
    if (settledStep(key, currentLayout) case (:final step, :final placeholder, key: _, layout: _)) {
      return handlers.onDrag(step.newLayout, oldItem, step.moved, placeholder, gesture);
    }
    final step = resolveDragStep(currentLayout, item, cell);
    final placeholder = Placeholder.of(step.compacted.byId(i) ?? item);
    handlers.onDrag(step.newLayout, oldItem, step.moved, placeholder, gesture);
    commitGesture(key, currentLayout, step, placeholder);
  });
  final onDragStop = _useDragEvent((i, cell, gesture) {
    final currentLayout = latestLayout.current;
    final oldItem = oldDragItem.current;
    final item = itemOf(currentLayout, i);
    if (oldItem == null || oldItem.i != i || item == null) return;
    final step = resolveDragStep(currentLayout, item, cell);
    handlers.onDragStop(step.compacted, oldItem, step.moved, null, gesture);
    oldDragItem.current = null;
    horizontalBase.current = null;
    finishGesture(step.compacted);
  });
  final onResizeStart = useCallback<ItemResizeHandler>((i, _, gesture, __) {
    final isGesturing = oldDragItem.current != null || oldResizeItem.current != null;
    if (gesture.event.type == 'keydown' && isGesturing) return;
    final item = latestMap.current[i];
    if (item == null) return;
    settled.current = null;
    oldResizeItem.current = item.copyWith();
    setResizing((_) => true);
    onGridResizeStart(latestLayout.current, item, item, null, gesture);
  }, [onGridResizeStart]);

  (ResolvedDrag, Placeholder)? resolveResizeStep(Layout currentLayout, LayoutItem item, GridSize size, Handle handle,
      void Function(Layout newLayout, LayoutItem moved, Placeholder placeholder) onMoved) {
    var LayoutItem(:x, :y) = item;
    var (:w, :h) = size;
    // A west or north handle moves the item, but not out of the grid.
    if (handle.isWest) {
      x += item.w - w;
      if (x < 0) {
        x = 0;
        w = item.w;
      }
    }
    if (handle.isNorth) {
      y += item.h - h;
      if (y < 0) {
        y = 0;
        h = item.h;
      }
    }
    var isBlocked = false;
    if (compactor.preventCollision && !compactor.allowOverlap) {
      final resized = item.copyWith(x: x, y: y, w: w, h: h);
      isBlocked = allCollisions(currentLayout, resized).any((other) => other.i != item.i);
    }
    if (isBlocked) LayoutItem(:x, :y, :w, :h) = item;
    final changed = withLayoutItem(
        currentLayout, item.i, (found) => found.copyWith(w: w, h: h, y: handle.isNorth ? y : found.y));
    if (changed == null) return null;
    final (resizedLayout, copy) = changed;
    final shouldMove = (handle.isWest || handle.isNorth) && !isBlocked;
    final newLayout = shouldMove ? moveWithoutMutation(resizedLayout, copy, x, y, rules) : resizedLayout;
    final moved = _movedItem(resizedLayout, newLayout, copy);
    // Read the moved item now: compaction moves the items of its input.
    final placeholder = Placeholder.of(moved);
    onMoved(newLayout, moved, placeholder);
    final compacted = compactor.compact(newLayout, cols);
    final resized = compacted.byId(item.i);
    if (resized != null && handle.isNorth) resized.y = placeholder.y;
    return ((newLayout: newLayout, compacted: compacted, moved: moved), placeholder);
  }

  final onResize = _useResizeEvent((i, size, gesture, handle) {
    final currentLayout = latestLayout.current;
    final oldItem = oldResizeItem.current;
    if (oldItem == null || oldItem.i != i) return;
    final key = '$i,${size.w},${size.h},${handle.name}';
    if (settledStep(key, currentLayout) case (:final step, :final placeholder, key: _, layout: _)) {
      return handlers.onResize(step.newLayout, oldItem, step.moved, placeholder, gesture);
    }
    final item = itemOf(currentLayout, i);
    if (item == null) return;
    final resolved = resolveResizeStep(currentLayout, item, size, handle,
        (newLayout, moved, placeholder) => handlers.onResize(newLayout, oldItem, moved, placeholder, gesture));
    if (resolved == null) return;
    final (step, placeholder) = resolved;
    commitGesture(key, currentLayout, step, placeholder);
  });
  final onResizeStop = _useResizeEvent((i, _, gesture, __) {
    final oldItem = oldResizeItem.current;
    if (oldItem == null || oldItem.i != i) return;
    final currentLayout = latestLayout.current;
    final compacted = compactor.compact(currentLayout, cols);
    final item = identical(currentLayout, layout) ? latestMap.current[i] : compacted.byId(i);
    handlers.onResizeStop(compacted, oldItem, item, null, gesture);
    oldResizeItem.current = null;
    setResizing((_) => false);
    finishGesture(compacted);
  });

  final itemHandlers = ItemHandlers(
    onDragStart: onDragStart,
    onDrag: onDrag,
    onDragStop: onDragStop,
    onResizeStart: onResizeStart,
    onResize: onResize,
    onResizeStop: onResizeStop,
  );
  Element? itemElement(Element child) {
    final item = layoutMap[child.key];
    if (item == null) return null;
    final isDraggable = item.isDraggable ?? (!item.isStatic && drag.enabled);
    return jsx(
        gridItem,
        Boxed(GridItemProps(
          geometry: geometry,
          item: item,
          handlers: itemHandlers,
          isDraggable: isDraggable,
          isResizable: item.isResizable ?? (!item.isStatic && resize.enabled),
          isBounded: isDraggable && drag.bounded && (item.isBounded ?? true),
          cssTransforms: usesTransforms && mounted,
          strategy: strategy,
          dragThreshold: drag.threshold,
          resizeHandles: item.resizeHandles ?? resize.handles,
          constraints: grid.constraints,
          child: child,
        )),
        key: item.i);
  }

  Element placeholderElement(Placeholder at) => jsx(
      gridItem,
      Boxed(GridItemProps(
        geometry: geometry,
        item: LayoutItem(at.i, at.x, at.y, at.w, at.h),
        className: classes(['react-grid-placeholder', if (resizing) 'placeholder-resizing']),
        cssTransforms: usesTransforms,
        strategy: strategy,
        constraints: grid.constraints,
        child: jsx('div'.toJS, Html()),
      )));
  final style = Style.merged([Style.height(height: grid.autoSize ? containerHeight : ''), grid.style]);
  final className = classes(['react-grid-layout', grid.className]);
  final content = <JSAny?>[
    mapElements(children, itemElement),
    activeDrag == null ? null : placeholderElement(activeDrag),
  ].toJS;
  return jsxs(
      'div'.toJS,
      direction == Direction.rtl
          ? Html(dir: 'rtl', className: className, style: style, children: content)
          : Html(className: className, style: style, children: content));
});

final gridLayout = component((GridLayoutProps props) {
  final GridLayoutProps(layout: authored, :gridConfig) = props;
  final cols = gridConfig.cols ?? _defaultCols;
  final maxRows = gridConfig.maxRows ?? _defaultMaxRows;
  final layout = useMemo(() => boundLayout(authored, cols, maxRows), [authored, cols, maxRows]);
  return jsx(_gridLayoutCore, Boxed((grid: props, layout: layout)));
});
