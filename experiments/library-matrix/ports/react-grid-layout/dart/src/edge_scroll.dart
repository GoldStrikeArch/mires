// react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges.
import 'dart:js_interop';

import 'dom.dart';

typedef _Sideways = ({Node element, bool isRtl});

final class EdgeScroll {
  static const _threshold = 50, _step = 12.0;

  final List<_Sideways> _sideways = [];
  final List<Node> _upright = [];
  int? _frame;
  double _lastX = 0, _lastY = 0;
  bool _isRunning = false;
  late final JSFunction _onFrame = _scroll.toJS;

  EdgeScroll(Node node) {
    for (Node? element = node; element != null; element = element.parentElement) {
      final style = getComputedStyle(element);
      if (_scrolls(style.overflowX)) _sideways.add((element: element, isRtl: style.direction == 'rtl'));
      if (_scrolls(style.overflowY)) _upright.add(element);
    }
  }

  static bool _scrolls(String overflow) => overflow == 'auto' || overflow == 'scroll';

  static double _axisStep(double pointer, double start, double end, double scroll, double min, double max) {
    if (pointer < start + _threshold && scroll > min) return -_step;
    if (pointer > end - _threshold && scroll < max) return _step;
    return 0;
  }

  void _scroll() {
    final x = _sideways.where((it) => it.element.scrollWidth > it.element.clientWidth).firstOrNull;
    final y = _upright.where((element) => element.scrollHeight > element.clientHeight).firstOrNull;
    if (y != null) {
      final rect = y.getBoundingClientRect();
      final dy = _axisStep(_lastY, rect.top, rect.bottom, y.scrollTop, 0, y.scrollHeight - y.clientHeight);
      if (dy != 0) y.scrollTop += dy;
    }
    if (x case (:final element, :final isRtl)) {
      final rect = element.getBoundingClientRect();
      final range = element.scrollWidth - element.clientWidth;
      final dx =
          _axisStep(_lastX, rect.left, rect.right, element.scrollLeft, isRtl ? -range : 0, isRtl ? 0 : range);
      if (dx != 0) element.scrollLeft += dx;
    }
    if (_isRunning) _frame = requestAnimationFrame(_onFrame);
  }

  void feed(double x, double y) {
    _lastX = x;
    _lastY = y;
    if (_isRunning || (_sideways.isEmpty && _upright.isEmpty)) return;
    _isRunning = true;
    _frame = requestAnimationFrame(_onFrame);
  }

  void stop() {
    _isRunning = false;
    if (_frame case final frame?) cancelAnimationFrame(frame);
    _frame = null;
  }
}
