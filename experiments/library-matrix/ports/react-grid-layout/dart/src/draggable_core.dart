// react-draggable's DraggableCore, for the mouse.
import 'dart:js_interop';

import 'dom.dart';
import 'model.dart';
import 'react.dart';

typedef DragData = ({Node node, double deltaX, double deltaY});
typedef DragHandler = void Function(DomEvent event, DragData data);

/// The handlers of an enclosing DraggableCore are not passed on.
final class DraggableCoreProps {
  final bool disabled;
  final DragHandler onStart, onDrag, onStop;
  final String? cancel;
  final double scale;
  final NodeRef nodeRef;
  final Element child;

  const DraggableCoreProps({
    required this.disabled,
    required this.onStart,
    required this.onDrag,
    required this.onStop,
    this.cancel,
    this.scale = 1,
    required this.nodeRef,
    required this.child,
  });
}

bool _matchesUpTo(Node start, String selector, Node base) {
  for (Node? element = start; element != null; element = element.parentElement) {
    if (element.matches(selector)) return true;
    if (element == base) return false;
  }
  return false;
}

/// The class component's instance: it lives as long as the component and sees the latest props.
final class _Dragging {
  DraggableCoreProps props;
  bool _isMounted = false, _isDragging = false;
  Point? _last;
  late final JSFunction onMouseDown = _press.toJS, onMouseUp = _release.toJS;
  late final JSFunction _onMouseMove = _move.toJS;

  _Dragging(this.props);

  void mount() => _isMounted = true;

  void unmount() {
    _isMounted = false;
    _unbind();
  }

  void _press(DomEvent event) {
    if (event.button != 0 || event.ctrlKey) return;
    final node = _node;
    final cancel = props.cancel;
    if (props.disabled || (cancel != null && _matchesUpTo(event.target, cancel, node))) return;
    final point = _pointOf(event, node);
    props.onStart(event, _dataAt(point, node));
    if (!_isMounted) return;
    _isDragging = true;
    _last = point;
    document
      ..addEventListener('mousemove', _onMouseMove, true)
      ..addEventListener('mouseup', onMouseUp, true);
  }

  void _move(DomEvent event) {
    final node = _node;
    final point = _pointOf(event, node);
    props.onDrag(event, _dataAt(point, node));
    if (_isMounted) {
      _last = point;
    } else {
      _release(event);
    }
  }

  void _release(DomEvent event) {
    if (!_isDragging) return;
    final node = _node;
    props.onStop(event, _dataAt(_pointOf(event, node), node));
    if (!_isMounted) return;
    _unbind();
    _isDragging = false;
    _last = null;
  }

  void _unbind() => document
    ..removeEventListener('mousemove', _onMouseMove, true)
    ..removeEventListener('mouseup', onMouseUp, true);

  Node get _node => props.nodeRef.current!;

  DragData _dataAt(Point point, Node node) {
    final from = _last ?? point;
    return (node: node, deltaX: point.left - from.left, deltaY: point.top - from.top);
  }

  Point _pointOf(DomEvent event, Node node) {
    final body = document.body;
    final parent = node.offsetParent ?? body;
    final rect = parent == body ? null : parent.getBoundingClientRect();
    return (
      left: (event.clientX + parent.scrollLeft - (rect?.left ?? 0)) / props.scale,
      top: (event.clientY + parent.scrollTop - (rect?.top ?? 0)) / props.scale,
    );
  }
}

final draggableCore = component((DraggableCoreProps props) {
  final (self, _) = useState(() => _Dragging(props));
  self.props = props;
  useMount(self.mount, self.unmount);
  return cloneElement(onlyChild(props.child), Html(onMouseDown: self.onMouseDown, onMouseUp: self.onMouseUp));
});
