// react-resizable's Resizable: handles on a child, each one a DraggableCore.
import 'dart:js_interop';
import 'dart:math';

import 'dom.dart';
import 'draggable_core.dart';
import 'model.dart';
import 'react.dart';

enum Phase { start, resize, stop }

typedef ResizeData = ({Node node, Extent size, Handle handle});
typedef ResizeHandler = void Function(DomEvent event, ResizeData data);

/// What every handle's DraggableCore gets.
typedef DraggableOpts = ({bool disabled});

final class ResizableProps {
  final DraggableOpts draggableOpts;
  final String? className;
  final double width, height, transformScale;
  final Extent minConstraints, maxConstraints;
  final ResizeHandler onResizeStart, onResize, onResizeStop;
  final List<Handle> resizeHandles;
  final Element Function(Handle handle, NodeRef ref)? renderHandle;
  final Element child;

  const ResizableProps({
    required this.draggableOpts,
    required this.className,
    required this.width,
    required this.height,
    required this.minConstraints,
    required this.maxConstraints,
    required this.onResizeStart,
    required this.onResize,
    required this.onResizeStop,
    required this.transformScale,
    required this.resizeHandles,
    required this.renderHandle,
    required this.child,
  });
}

final class _Resizing {
  ResizableProps props;
  final Map<Handle, NodeRef> _refs = {};
  final Map<(Phase, Handle), DragHandler> _handlers = {};
  DomRect? _handleRect;
  Extent? _size;

  /// What the constraints have held back so far.
  double _slackW = 0, _slackH = 0;

  _Resizing(this.props);

  void reset() {
    _handleRect = null;
    _size = null;
    _slackW = 0;
    _slackH = 0;
  }

  Extent _constrained(double width, double height) {
    final ResizableProps(minConstraints: least, maxConstraints: most) = props;
    final fitW = min(most.width, max(least.width, width + _slackW));
    final fitH = min(most.height, max(least.height, height + _slackH));
    _slackW += width - fitW;
    _slackH += height - fitH;
    return (width: fitW, height: fitH);
  }

  void _resize(Phase phase, Handle handle, DomEvent event, DragData data) {
    if (phase == Phase.start) reset();
    var (:node, :deltaX, :deltaY) = data;
    if (handle.isWest || handle.isNorth) {
      // These handles move with the item's edge.
      final rect = node.getBoundingClientRect();
      if (_handleRect case final last?) {
        if (handle.isWest) deltaX += rect.left - last.left;
        if (handle.isNorth) deltaY += rect.top - last.top;
      }
      _handleRect = rect;
    }
    if (handle.isWest) deltaX = -deltaX;
    if (handle.isNorth) deltaY = -deltaY;
    final changesWidth = handle != Handle.n && handle != Handle.s;
    final changesHeight = handle != Handle.e && handle != Handle.w;
    final base = _size ?? (width: props.width, height: props.height);
    final next = _constrained(
      base.width + (changesWidth ? deltaX / props.transformScale : 0),
      base.height + (changesHeight ? deltaY / props.transformScale : 0),
    );
    switch (phase) {
      case Phase.start:
        _size = next;
        props.onResizeStart(event, (node: node, size: next, handle: handle));
      case Phase.resize:
        _size = next;
        if (next.width == base.width && next.height == base.height) return;
        props.onResize(event, (node: node, size: next, handle: handle));
      case Phase.stop:
        props.onResizeStop(event, (node: node, size: _size ?? next, handle: handle));
        reset();
    }
  }

  DragHandler _handlerOf(Phase phase, Handle handle) =>
      _handlers[(phase, handle)] ??= (event, data) => _resize(phase, handle, event, data);

  Element handleElement(Handle handle) {
    final ref = _refs[handle] ??= createRef();
    return jsx(
      draggableCore,
      Boxed(DraggableCoreProps(
        disabled: props.draggableOpts.disabled,
        onStart: _handlerOf(Phase.start, handle),
        onDrag: _handlerOf(Phase.resize, handle),
        onStop: _handlerOf(Phase.stop, handle),
        nodeRef: ref,
        child: props.renderHandle?.call(handle, ref) ??
            jsx('span'.toJS, Html(ref: ref, className: 'react-resizable-handle react-resizable-handle-${handle.name}')),
      )),
      key: 'resizableHandle-${handle.name}',
    );
  }
}

void _nothing() {}

final resizable = ((Boxed<ResizableProps> box) {
  final props = box.value;
  final (self, _) = useState(() => _Resizing(props));
  self.props = props;
  useMount(_nothing, self.reset);
  final child = props.child.props;
  return cloneElement(
      props.child,
      Html(
        className: classes([child.className, props.className, 'react-resizable']),
        onMouseDown: box.onMouseDown,
        onMouseUp: box.onMouseUp,
        children: <JSAny?>[...childList(child.children), ...props.resizeHandles.map(self.handleElement)].toJS,
      ));
}).toJS;
