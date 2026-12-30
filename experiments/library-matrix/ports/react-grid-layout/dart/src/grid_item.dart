// react/components/GridItem.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math';

import 'constraints.dart';
import 'dom.dart';
import 'draggable_core.dart';
import 'edge_scroll.dart';
import 'model.dart';
import 'positions.dart';
import 'react.dart';
import 'resizable.dart';

typedef Gesture = ({DomEvent event, Node node});
typedef ItemDragHandler = void Function(String i, Cell cell, Gesture gesture);
typedef ItemResizeHandler = void Function(String i, GridSize size, Gesture gesture, Handle handle);

/// What the grid does with the gestures on its items.
final class ItemHandlers {
  final ItemDragHandler onDragStart, onDrag, onDragStop;
  final ItemResizeHandler onResizeStart, onResize, onResizeStop;

  const ItemHandlers({
    required this.onDragStart,
    required this.onDrag,
    required this.onDragStop,
    required this.onResizeStart,
    required this.onResize,
    required this.onResizeStop,
  });

  bool isSame(ItemHandlers other) =>
      identical(onDrag, other.onDrag) &&
      identical(onDragStop, other.onDragStop) &&
      identical(onResize, other.onResize) &&
      identical(onResizeStop, other.onResizeStop);
}

final class GridItemProps {
  final Geometry geometry;

  /// What the constraints see. It may move after the render, unlike [at] and [size].
  final LayoutItem item;
  final Cell at;
  final GridSize size;
  final String? className;

  /// The placeholder has none.
  final ItemHandlers? handlers;
  final bool isDraggable, isResizable, isBounded, cssTransforms;
  final PositionStrategy strategy;
  final double dragThreshold;
  final List<Handle> resizeHandles;
  final List<Constraint> constraints;
  final Element child;

  GridItemProps({
    required this.geometry,
    required this.item,
    this.className,
    this.handlers,
    this.isDraggable = false,
    this.isResizable = false,
    this.isBounded = false,
    required this.cssTransforms,
    required this.strategy,
    this.dragThreshold = 0,
    this.resizeHandles = const [Handle.se],
    required this.constraints,
    required this.child,
  })  : at = (x: item.x, y: item.y),
        size = (w: item.w, h: item.h);

  bool isSame(GridItemProps other) =>
      at == other.at &&
      size == other.size &&
      item.limits == other.item.limits &&
      geometry.isSame(other.geometry) &&
      child == other.child &&
      strategy.scale == other.strategy.scale &&
      isDraggable == other.isDraggable &&
      isResizable == other.isResizable &&
      isBounded == other.isBounded &&
      cssTransforms == other.cssTransforms &&
      switch ((handlers, other.handlers)) {
        (null, null) => true,
        (final a?, final b?) => a.isSame(b),
        _ => false,
      };
}

/// A press that has not moved far enough to be a drag.
final class _PendingDrag {
  final double x, y;
  double deltaX = 0, deltaY = 0;
  _PendingDrag(this.x, this.y);
}

/// Writes styles to an element outside React, and clears the properties that earlier ones set.
final class _StylePainter {
  final Set<String> _painted = {};

  void paint(Node element, Style style) {
    final target = element.style;
    for (final name in _painted) {
      if (!style.has(name)) target[name] = ''.toJS;
    }
    for (final (name, value) in style.entries) {
      _painted.add(name);
      target[name] = value;
    }
  }
}

const _noRect = (left: 0.0, top: 0.0, width: 0.0, height: 0.0);
const _origin = (left: 0.0, top: 0.0);

GridSize _keyDelta(String key, Handle handle) {
  final across = handle.isEast ? 1.0 : (handle.isWest ? -1.0 : 0.0);
  final down = handle.isSouth ? 1.0 : (handle.isNorth ? -1.0 : 0.0);
  return switch (key) {
    'ArrowRight' => (w: across, h: 0),
    'ArrowLeft' => (w: -across, h: 0),
    'ArrowDown' => (w: 0, h: down),
    'ArrowUp' => (w: 0, h: -down),
    _ => (w: 0, h: 0),
  };
}

Element _handleElement(Handle handle, NodeRef ref, GridItemProps props, Listener onKeyDown) {
  final (:w, :h) = props.size;
  final Limits(:minW, :maxW, :minH, :maxH) = props.item.limits;
  final isVertical = handle == Handle.n || handle == Handle.s;
  final isHorizontal = handle == Handle.e || handle == Handle.w;
  final maximum = isVertical ? maxH : maxW;
  return jsx(
      'span'.toJS,
      Html.slider(
        ref: ref,
        className: 'react-resizable-handle react-resizable-handle-${handle.name}',
        tabIndex: 0,
        role: 'slider',
        ariaLabel: handle.label,
        ariaOrientation: isVertical ? 'vertical' : (isHorizontal ? 'horizontal' : null),
        ariaValueMin: (isVertical ? minH : minW) ?? 1,
        ariaValueMax: maximum != null && maximum.isFinite ? maximum : null,
        ariaValueNow: isVertical ? h : w,
        ariaValueText: '$w by $h',
        onKeyDown: onKeyDown.toJS,
      ));
}

Element _renderGridItem(GridItemProps props) {
  final GridItemProps(:geometry, :item, :at, :size, :handlers, :isDraggable, :isResizable, :strategy) = props;
  final i = item.i;
  final (:w, :h) = size;
  final GridSize least = (w: item.limits.minW ?? 1, h: item.limits.minH ?? 1);
  final GridSize most = (w: item.limits.maxW ?? double.infinity, h: item.limits.maxH ?? double.infinity);

  final (dragging, setDragging) = useState(() => false);
  final (resizing, setResizing) = useState(() => false);
  final elementRef = useNodeRef();
  final dragPosition = useRef<Point>(_origin);
  final resizePosition = useRef<Rect>(_noRect);
  final painter = useRef<_StylePainter?>(null);
  final pending = useRef<_PendingDrag?>(null);
  final edgeScroll = useRef<EdgeScroll?>(null);
  void stopEdgeScroll() {
    edgeScroll.current?.stop();
    edgeScroll.current = null;
  }

  useCleanup(stopEdgeScroll);

  ConstraintContext contextOf(Node? node) =>
      ConstraintContext(geometry, () => node?.offsetParent?.clientHeight ?? 0);
  Cell constrainedCell(Point at) => props.constraints.applyPosition(item, geometry.cellAt(at, w), contextOf(null));
  GridSize constrainedSize(GridSize size, Handle handle, Node node) =>
      props.constraints.applySize(item, size, handle, contextOf(node));
  void paint(Rect rect) {
    final element = elementRef.current;
    if (element == null) return;
    final style = strategy.calcStyle(rect);
    (painter.current ??= _StylePainter()).paint(element, style);
  }

  void onDragStart(DomEvent event, DragData data) {
    final parentNode = data.node.offsetParent;
    if (handlers == null || parentNode == null) return;
    final PositionStrategy(:scale, :calcDragPosition) = strategy;
    final parent = parentNode.getBoundingClientRect();
    final rect = data.node.getBoundingClientRect();
    final from = calcDragPosition == null
        ? (left: rect.left / scale, top: rect.top / scale)
        : calcDragPosition((left: event.clientX, top: event.clientY),
            (left: event.clientX - rect.left, top: event.clientY - rect.top));
    final position = (
      left: from.left - parent.left / scale + parentNode.scrollLeft - parentNode.clientLeft,
      top: from.top - parent.top / scale + parentNode.scrollTop - parentNode.clientTop,
    );
    dragPosition.current = position;
    stopEdgeScroll();
    edgeScroll.current = EdgeScroll(data.node);
    setDragging((_) => true);
    if (props.dragThreshold > 0) {
      pending.current = _PendingDrag(event.clientX, event.clientY);
    } else {
      handlers.onDragStart(i, constrainedCell(position), (event: event, node: data.node));
    }
  }

  /// Follows the pointer by a distance, once the press has become a drag.
  void follow(ItemHandlers handlers, DomEvent event, DragData data) {
    edgeScroll.current?.feed(event.clientX, event.clientY);
    final (:left, :top) = dragPosition.current;
    var position = (left: left + data.deltaX, top: top + data.deltaY);
    final parent = data.node.offsetParent;
    if (props.isBounded && parent != null) {
      final (:width, :height) = geometry.extentOf(size);
      position = (
        left: clampTo(position.left, 0, geometry.containerWidth - width),
        top: clampTo(position.top, 0, parent.clientHeight - height),
      );
    }
    dragPosition.current = position;
    paint(geometry.draggedRect(position, size));
    handlers.onDrag(i, constrainedCell(position), (event: event, node: data.node));
  }

  void onDrag(DomEvent event, DragData data) {
    if (handlers == null || !dragging) return;
    final press = pending.current;
    if (press == null) return follow(handlers, event, data);
    press.deltaX += data.deltaX;
    press.deltaY += data.deltaY;
    if (_hypot(event.clientX - press.x, event.clientY - press.y) < props.dragThreshold) return;
    pending.current = null;
    final (:left, :top, width: _, height: _) = geometry.restingRect(at, size);
    final position = (left: left, top: top);
    dragPosition.current = position;
    handlers.onDragStart(i, constrainedCell(position), (event: event, node: data.node));
    follow(handlers, event, (node: data.node, deltaX: press.deltaX, deltaY: press.deltaY));
  }

  void onDragStop(DomEvent event, DragData data) {
    stopEdgeScroll();
    if (handlers == null || !dragging) return;
    final wasPending = pending.current != null;
    pending.current = null;
    final position = dragPosition.current;
    setDragging((_) => false);
    dragPosition.current = _origin;
    if (!wasPending) handlers.onDragStop(i, constrainedCell(position), (event: event, node: data.node));
  }

  final isRtl = geometry.direction == Direction.rtl;
  Handle logical(Handle handle) => isRtl ? handle.mirrored : handle;

  ResizeHandler resizeHandler(Phase phase, ItemResizeHandler? handler) => (event, data) {
        switch (phase) {
          case Phase.start:
            setResizing((_) => true);
          case Phase.resize:
            break;
          case Phase.stop:
            setResizing((_) => false);
            resizePosition.current = _noRect;
        }
        if (handler == null) return;
        final resting = geometry.restingRect(at, size);
        final rect = resizeInDirection(data.handle, resting, data.size, geometry.containerWidth);
        resizePosition.current = rect;
        if (phase == Phase.resize && resizing) paint(roundedRect(rect));
        final handle = logical(data.handle);
        handler(i, constrainedSize(geometry.sizeOf(rect), handle, data.node),
            (event: event.nativeEvent ?? event, node: data.node), handle);
      };

  final rect = dragging && pending.current == null
      ? geometry.draggedRect(dragPosition.current, size)
      : resizing
          ? roundedRect(resizePosition.current)
          : geometry.restingRect(at, size);
  useLayoutEffect(() {
    final element = elementRef.current;
    if (dragging && edgeScroll.current == null && element != null) edgeScroll.current = EdgeScroll(element);
  }, [dragging]);
  useLayoutEffect(() {
    final used = painter.current;
    final element = elementRef.current;
    if (used == null || element == null) return;
    // Rendering has caught up with the painted style.
    painter.current = null;
    used.paint(element, strategy.calcStyle(rect));
  });
  final Geometry(:colWidth, :rowHeight, :margin) = geometry;
  final minConstraints = useMemo(() => geometry.extentOf(least), [least.w, least.h, colWidth, rowHeight, margin]);
  final maxConstraints = useMemo(() => geometry.extentOf(most), [most.w, most.h, colWidth, rowHeight, margin]);

  final draggableOpts = useMemo<DraggableOpts>(() => (disabled: !isResizable), [isResizable]);

  void resizeByKey(DomEvent event, Handle side) {
    if (handlers == null || !isResizable || resizing || dragging) return;
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
    final delta = _keyDelta(event.key, side);
    if (delta.w == 0 && delta.h == 0) return;
    event
      ..preventDefault()
      ..stopPropagation();
    final node = event.currentTarget;
    final handle = logical(side);
    final wanted = (w: clampTo(w + delta.w, least.w, most.w), h: clampTo(h + delta.h, least.h, most.h));
    final next = constrainedSize(wanted, handle, elementRef.current ?? node);
    if (next == size) return;
    final gesture = (event: event.nativeEvent ?? event, node: node);
    handlers
      ..onResizeStart(i, size, gesture, handle)
      ..onResize(i, next, gesture, handle)
      ..onResizeStop(i, next, gesture, handle);
  }

  final child = onlyChild(props.child);
  final content = cloneElement(
      child,
      Html(
        ref: elementRef,
        className: classes([
          'react-grid-item',
          child.props.className,
          props.className,
          if (item.isStatic) 'static',
          if (resizing) 'resizing',
          if (isDraggable) 'react-draggable',
          if (dragging) 'react-draggable-dragging',
          if (props.cssTransforms) 'cssTransforms',
        ]),
        style: Style.merged([child.props.style, strategy.calcStyle(rect)]),
      ));
  final resizableContent = ResizableProps(
    draggableOpts: draggableOpts,
    className: isResizable ? null : 'react-resizable-hide',
    width: rect.width,
    height: rect.height,
    minConstraints: minConstraints,
    maxConstraints: maxConstraints,
    onResizeStart: resizeHandler(Phase.start, handlers?.onResizeStart),
    onResize: resizeHandler(Phase.resize, handlers?.onResize),
    onResizeStop: resizeHandler(Phase.stop, handlers?.onResizeStop),
    transformScale: strategy.scale,
    resizeHandles: isRtl ? [for (final handle in props.resizeHandles) handle.mirrored] : props.resizeHandles,
    renderHandle: isResizable
        ? (handle, ref) => _handleElement(handle, ref, props, (event) => resizeByKey(event, handle))
        : null,
    child: content,
  );
  return jsx(
      draggableCore,
      Boxed(DraggableCoreProps(
        disabled: !isDraggable,
        onStart: onDragStart,
        onDrag: onDrag,
        onStop: onDragStop,
        cancel: '.react-resizable-handle',
        scale: strategy.scale,
        nodeRef: elementRef,
        child: jsx(resizable, Boxed(resizableContent)),
      )));
}

double _hypot(double x, double y) => sqrt(x * x + y * y);

final gridItem = memo(_renderGridItem, (GridItemProps a, GridItemProps b) => a.isSame(b));
