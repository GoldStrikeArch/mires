// The Virtualizer of @tanstack/virtual-core for one vertical lane anchored at the start.
import 'dart:js_interop';
import 'dart:math' as math;
import 'dart:typed_data';

import 'memo.dart';
import 'page.dart';

class VirtualItem {
  VirtualItem(this.index, this.key, this.start, this.size, this.end, this.lane);

  final int index;
  final int key;
  final double start;
  final double size;
  final double end;
  final int lane;
}

class Range {
  Range(this.startIndex, this.endIndex);

  final int startIndex;
  final int endIndex;
}

class Extent {
  Extent(this.startIndex, this.endIndex, this.overscan, this.count, this.lanes);

  final int startIndex;
  final int endIndex;
  final int overscan;
  final int count;
  final int lanes;
}

class Rect {
  Rect(this.width, this.height);

  final double width;
  final double height;
}

class Resize {
  Resize(this.index, this.delta, this.lane);

  final int index;
  final double delta;
  final int lane;
}

class PendingWrite {
  PendingWrite(this.target);

  double target;
}

enum Direction { idle, forward, backward }

enum LaneAssignmentMode { estimate, measured }

enum Align { start, center, end, auto }

enum _ScrollEventKind { spurious, readBack, external }

typedef KeyExtractor = int Function(int index);
typedef RangeExtractor = List<int> Function(Extent range);
typedef OnChange = void Function(Virtualizer instance, bool sync);
typedef ShouldAdjust = bool Function(VirtualItem item, double delta, Virtualizer instance);

/// What the caller passes on every render.
class Config {
  Config({
    required this.count,
    required this.getScrollElement,
    required this.estimateSize,
    this.overscan,
    this.initialOffset,
    this.onChange,
  });

  final int count;
  final Node? Function() getScrollElement;
  final double Function(int index) estimateSize;
  final int? overscan;
  final double? initialOffset;
  final OnChange? onChange;

  Config withOnChange(OnChange onChange) => Config(
        count: count,
        getScrollElement: getScrollElement,
        estimateSize: estimateSize,
        overscan: overscan,
        initialOffset: initialOffset,
        onChange: onChange,
      );
}

/// The defaults of virtual-core with the caller's options.
class Options {
  Options(Config config)
      : count = config.count,
        getScrollElement = config.getScrollElement,
        estimateSize = config.estimateSize,
        initialOffset = config.initialOffset ?? 0,
        overscan = config.overscan ?? 1,
        onChange = config.onChange ?? _ignoreChange;

  final int count;
  final Node? Function() getScrollElement;
  final double Function(int index) estimateSize;
  final double initialOffset;
  final int overscan;
  final OnChange onChange;
  final double paddingStart = 0;
  final double paddingEnd = 0;
  final double scrollPaddingStart = 0;
  final double scrollPaddingEnd = 0;
  final KeyExtractor getItemKey = defaultKeyExtractor;
  final RangeExtractor rangeExtractor = defaultRangeExtractor;
  final Rect initialRect = Rect(0, 0);
  final double scrollMargin = 0;
  final double gap = 0;
  final int lanes = 1;
  final int isScrollingResetDelay = 150;
  final bool enabled = true;
  final LaneAssignmentMode laneAssignmentMode = LaneAssignmentMode.estimate;
}

void _ignoreChange(Virtualizer instance, bool sync) {}

int defaultKeyExtractor(int index) => index;

List<int> defaultRangeExtractor(Extent range) {
  final overscan = range.overscan * math.max<int>(range.lanes, 1);
  final start = math.max<int>(range.startIndex - overscan, 0);
  final end = math.min<int>(range.endIndex + overscan, range.count - 1);
  return [for (var index = start; index <= end; index++) index];
}

class MeasurementOptions {
  MeasurementOptions(this.count, this.paddingStart, this.scrollMargin, this.getItemKey, this.enabled, this.lanes,
      this.laneAssignmentMode, this.gap);

  final int count;
  final double paddingStart;
  final double scrollMargin;
  final KeyExtractor getItemKey;
  final bool enabled;
  final int lanes;
  final LaneAssignmentMode laneAssignmentMode;
  final double gap;

  static bool same(MeasurementOptions a, MeasurementOptions b) =>
      a.count == b.count &&
      a.paddingStart == b.paddingStart &&
      a.scrollMargin == b.scrollMargin &&
      identical(a.getItemKey, b.getItemKey) &&
      a.enabled == b.enabled &&
      a.lanes == b.lanes &&
      identical(a.laneAssignmentMode, b.laneAssignmentMode) &&
      a.gap == b.gap;
}

class _MeasurementDeps {
  _MeasurementDeps(this.options, this.version);

  final MeasurementOptions options;
  final int version;

  static bool same(_MeasurementDeps a, _MeasurementDeps b) =>
      identical(a.options, b.options) && a.version == b.version;
}

class _RangeDeps {
  _RangeDeps(this.measurements, this.outerSize, this.scrollOffset, this.lanes, this.listEnd, this.trailing);

  final Measurements measurements;
  final double outerSize;
  final double scrollOffset;
  final int lanes;
  final double listEnd;
  final double trailing;

  static bool same(_RangeDeps a, _RangeDeps b) =>
      identical(a.measurements, b.measurements) &&
      a.outerSize == b.outerSize &&
      a.scrollOffset == b.scrollOffset &&
      a.lanes == b.lanes &&
      a.listEnd == b.listEnd &&
      a.trailing == b.trailing;
}

class _NotifyDeps {
  _NotifyDeps(this.isScrolling, Range? range)
      : startIndex = range?.startIndex,
        endIndex = range?.endIndex;

  final bool isScrolling;
  final int? startIndex;
  final int? endIndex;

  static bool same(_NotifyDeps a, _NotifyDeps b) =>
      a.isScrolling == b.isScrolling && a.startIndex == b.startIndex && a.endIndex == b.endIndex;
}

class _IndexDeps {
  _IndexDeps(this.rangeExtractor, this.overscan, this.count, this.startIndex, this.endIndex, this.lanes);

  final RangeExtractor rangeExtractor;
  final int overscan;
  final int count;
  final int? startIndex;
  final int? endIndex;
  final int lanes;

  static bool same(_IndexDeps a, _IndexDeps b) =>
      identical(a.rangeExtractor, b.rangeExtractor) &&
      a.overscan == b.overscan &&
      a.count == b.count &&
      a.startIndex == b.startIndex &&
      a.endIndex == b.endIndex &&
      a.lanes == b.lanes;
}

class _ItemDeps {
  _ItemDeps(this.indexes, this.measurements, this.hold);

  final List<int> indexes;
  final Measurements measurements;
  final double hold;

  static bool same(_ItemDeps a, _ItemDeps b) =>
      identical(a.indexes, b.indexes) && identical(a.measurements, b.measurements) && a.hold == b.hold;
}

class Measurements {
  Measurements(this.flat, this.items, this.built);
  Measurements.empty() : this(Float64List(0), [], []);

  /// Start and size of every row.
  final Float64List flat;

  /// The key of a row, or its [VirtualItem] once it was read.
  final List<Object> items;

  /// The indices of the rows with an item.
  final List<int> built;

  int get length => items.length;

  /// Reads the item of a row and builds it on the first read.
  VirtualItem itemAt(int index) {
    final slot = items[index];
    if (slot is VirtualItem) return slot;
    final start = flat[index * 2], size = flat[index * 2 + 1];
    final item = VirtualItem(index, slot as int, start, size, start + size, 0);
    items[index] = item;
    built.add(index);
    return item;
  }

  int keyAt(int index) {
    final slot = items[index];
    return slot is VirtualItem ? slot.key : slot as int;
  }
}

class Virtualizer {
  Virtualizer(Config config)
      : options = Options(config),
        _ownInitialOffset = config.initialOffset != null;

  Options options;
  bool _ownInitialOffset;
  Node? _detachedFrom;
  double? _lastSeenOffset;
  Node? scrollElement;
  Window? targetWindow;
  List<void Function()> _unsubs = [];
  bool isScrolling = false;
  Direction scrollDirection = Direction.idle;
  Rect? scrollRect;
  double? scrollOffset;
  Measurements measurementsCache = Measurements.empty();
  final Map<int, double> _itemSizeCache = {};
  int _itemSizeCacheVersion = 0;
  MeasurementOptions? _builtMeasurementOptions;
  int _builtItemSizeCacheVersion = -1;
  List<Resize> _pendingResizes = [];
  int? _pendingMin;
  double _holdOffset = 0;
  bool _reportedOverscroll = false;
  double _trailing = 0;
  double _drawnListEnd = double.infinity;
  PendingWrite? _pendingWrite;
  bool isTouching = false;
  Range? range;
  ShouldAdjust? shouldAdjustScrollPositionOnItemSizeChange;

  final _maybeNotify = Memo<_NotifyDeps, void>(_NotifyDeps.same, null, _NotifyDeps(false, null));
  final _measurementOptions = Memo<MeasurementOptions, MeasurementOptions?>(MeasurementOptions.same, null);
  final _measurements = Memo<_MeasurementDeps, Measurements>(_MeasurementDeps.same, Measurements.empty());
  final _range = Memo<_RangeDeps, Range?>(_RangeDeps.same, null);
  final _virtualIndexes = Memo<_IndexDeps, List<int>>(_IndexDeps.same, []);
  final _virtualItems = Memo<_ItemDeps, List<VirtualItem>>(_ItemDeps.same, []);

  void setOptions(Config config) {
    _ownInitialOffset = config.initialOffset != null;
    options = Options(config);
  }

  void _notify(bool sync) => options.onChange(this, sync);

  void maybeNotify() {
    calculateRange();
    final deps = _NotifyDeps(isScrolling, range);
    if (_maybeNotify.changed(deps)) _notify(deps.isScrolling);
  }

  bool _isIndexInRange(int index) => index >= 0 && index < options.count;

  double getSize() {
    if (!options.enabled) {
      scrollRect = null;
      return 0;
    }
    final rect = scrollRect ??= options.initialRect;
    return rect.height;
  }

  double getScrollOffset() {
    if (!options.enabled) {
      scrollOffset = null;
      return 0;
    }
    return scrollOffset ??= options.initialOffset;
  }

  MeasurementOptions _getMeasurementOptions() {
    final options = this.options;
    final deps = MeasurementOptions(options.count, options.paddingStart, options.scrollMargin, options.getItemKey,
        options.enabled, options.lanes, options.laneAssignmentMode, options.gap);
    if (_measurementOptions.changed(deps)) {
      _pendingMin = null;
      _measurementOptions.result = MeasurementOptions(deps.count, deps.paddingStart, deps.scrollMargin,
          deps.getItemKey, deps.enabled, deps.lanes, deps.laneAssignmentMode, deps.gap);
    }
    return _measurementOptions.result!;
  }

  bool _onlyPendingResizesSinceBuild() =>
      _itemSizeCacheVersion == _builtItemSizeCacheVersion + _pendingResizes.length;

  bool _isBuiltWithCurrentOptions() => identical(_getMeasurementOptions(), _builtMeasurementOptions);

  bool _canShiftFromPendingResizes() =>
      options.lanes == 1 && _isBuiltWithCurrentOptions() && _onlyPendingResizesSinceBuild();

  Measurements getMeasurements() {
    final deps = _MeasurementDeps(_getMeasurementOptions(), _itemSizeCacheVersion);
    if (!_measurements.changed(deps)) return _measurements.result;
    final options = deps.options, resizes = _pendingResizes;
    final shift = resizes.isNotEmpty &&
        _canShiftFromPendingResizes() &&
        resizes.every((resize) => measurementsCache.keyAt(resize.index) == options.getItemKey(resize.index));
    _builtMeasurementOptions = options;
    _builtItemSizeCacheVersion = deps.version;
    _pendingResizes = [];
    if (options.enabled) {
      final min = _pendingMin ?? 0;
      _pendingMin = null;
      measurementsCache = shift ? _shift(resizes, options.count) : _rebuild(options, min);
    } else {
      measurementsCache = Measurements.empty();
      _itemSizeCache.clear();
    }
    return _measurements.result = measurementsCache;
  }

  /// Only sizes changed: every later row moves by the resizes before it.
  Measurements _shift(List<Resize> resizes, int count) {
    final measurements = measurementsCache;
    final flat = measurements.flat, items = measurements.items, built = measurements.built;
    final indices = {for (final resize in resizes) resize.index}.toList()..sort();
    final deltas = [
      for (final index in indices) _resized(flat, index, measurements.keyAt(index)),
    ];
    var shift = 0.0;
    for (var k = 0; k < indices.length; k++) {
      shift += deltas[k];
      if (shift == 0) continue;
      final end = k + 1 < indices.length ? indices[k + 1] + 1 : count;
      for (var i = indices[k] + 1; i < end; i++) {
        flat[i * 2] += shift;
      }
    }
    final first = indices[0];
    var kept = 0;
    for (final index in built) {
      if (index < first) {
        built[kept++] = index;
      } else {
        items[index] = measurements.keyAt(index);
      }
    }
    built.length = kept;
    return Measurements(flat, items, built);
  }

  /// Writes the new size of a row and returns the change.
  double _resized(Float64List flat, int index, int key) {
    final size = _itemSizeCache[key] ?? options.estimateSize(index);
    final delta = size - flat[index * 2 + 1];
    flat[index * 2 + 1] = size;
    return delta;
  }

  Measurements _rebuild(MeasurementOptions measured, int min) {
    final count = measured.count, gap = measured.gap, getItemKey = measured.getItemKey;
    final previous = measurementsCache, itemSizeCache = _itemSizeCache;
    var flat = previous.flat;
    if (flat.length < count * 2) {
      final next = Float64List(count * 2);
      if (min > 0) next.setRange(0, min * 2, flat);
      flat = next;
    }
    final items = min == 0 ? List<Object>.filled(count, 0) : previous.items.toList(growable: false);
    var runningStart = min == 0
        ? measured.paddingStart + measured.scrollMargin
        : flat[(min - 1) * 2] + flat[(min - 1) * 2 + 1] + gap;
    for (var i = min; i < count; i++) {
      final key = getItemKey(i);
      items[i] = key;
      final size = itemSizeCache[key] ?? options.estimateSize(i);
      flat[i * 2] = runningStart;
      flat[i * 2 + 1] = size;
      runningStart += size + gap;
    }
    final built = min == 0
        ? <int>[]
        : [
            for (final index in previous.built)
              if (index < min) index
          ];
    return Measurements(flat, items, built);
  }

  Range? calculateRange() {
    final measurements = getMeasurements();
    final outerSize = getSize();
    final offset = getScrollOffset();
    final lanes = options.lanes;
    final listEnd = _getLayoutTotalSize() + options.scrollMargin;
    final trailing = _trailing;
    if (!_range.changed(_RangeDeps(measurements, outerSize, offset, lanes, listEnd, trailing))) {
      return _range.result;
    }
    if (measurements.length == 0 || outerSize == 0) {
      range = null;
    } else {
      final maxScrollOffset = math.max(listEnd + trailing - outerSize, 0.0);
      range = _findRange(measurements, outerSize, math.min(offset, maxScrollOffset), lanes);
    }
    return _range.result = range;
  }

  List<int> _getVirtualIndexes() {
    final rendered = _NotifyDeps(isScrolling, calculateRange());
    _maybeNotify.deps = rendered;
    final options = this.options, startIndex = rendered.startIndex, endIndex = rendered.endIndex;
    if (_virtualIndexes.changed(_IndexDeps(
        options.rangeExtractor, options.overscan, options.count, startIndex, endIndex, options.lanes))) {
      _virtualIndexes.result = startIndex == null || endIndex == null
          ? []
          : options.rangeExtractor(Extent(startIndex, endIndex, options.overscan, options.count, options.lanes));
    }
    return _virtualIndexes.result;
  }

  List<VirtualItem> getVirtualItems() {
    final indexes = _getVirtualIndexes(), measurements = getMeasurements(), hold = _holdOffset;
    if (_virtualItems.changed(_ItemDeps(indexes, measurements, hold))) {
      final virtualItems = <VirtualItem>[];
      for (var k = 0; k < indexes.length; k++) {
        final item = measurements.itemAt(indexes[k]);
        virtualItems.add(hold == 0
            ? item
            : VirtualItem(item.index, item.key, item.start - hold, item.size, item.end - hold, item.lane));
      }
      _virtualItems.result = virtualItems;
    }
    return _virtualItems.result;
  }

  double _getLayoutTotalSize() {
    final measurements = getMeasurements(), options = this.options, flat = measurements.flat;
    final last = measurements.length - 1;
    final end = last < 0 ? options.scrollMargin + options.paddingStart : flat[last * 2] + flat[last * 2 + 1];
    return math.max(end - options.scrollMargin + options.paddingEnd, 0.0);
  }

  double getTotalSize() {
    final total = math.max(_getLayoutTotalSize() - _holdOffset, 0.0);
    _drawnListEnd = total + options.scrollMargin;
    return total;
  }

  double? _elementMaxScrollOffset() {
    final element = scrollElement;
    return element == null ? null : element.scrollHeight - element.clientHeight;
  }

  double getMaxScrollOffset() => (_elementMaxScrollOffset() ?? 0) + _holdOffset;

  /// Space the element scrolls past the drawn list, such as its padding.
  void _readTrailing(double? elementMax) {
    if (elementMax == null) return;
    final trailing = elementMax + getSize() - _drawnListEnd;
    _trailing = trailing > 0 ? trailing : 0;
  }

  void _scrollToOffset(double offset) {
    _pendingWrite = PendingWrite(offset);
    final element = scrollElement;
    if (element == null) return;
    element.scrollTo(ScrollOptions(top: offset - _holdOffset));
    _lastSeenOffset = element.scrollTop;
  }

  bool _isUnscrollable() {
    if (_getLayoutTotalSize() + options.scrollMargin - getSize() > 0) return false;
    if (_drawnListEnd != math.max(_getLayoutTotalSize() - _holdOffset, 0.0) + options.scrollMargin) return false;
    final elementMax = _elementMaxScrollOffset();
    return elementMax != null && elementMax <= 0.5;
  }

  /// A list that no longer fills its element is back at the top, without a scroll event.
  void _resetUnscrollableOffset() {
    if (scrollElement == null || !options.enabled || _reportedOverscroll) return;
    final target = scrollOffset;
    if (target == null || target <= 0 || _holdOffset != 0 || !_isUnscrollable()) return;
    scrollOffset = 0;
    final write = _pendingWrite;
    if (write != null && (write.target - target).abs() < 1.01) write.target = 0;
    _notify(false);
  }

  _ScrollEventKind _classifyScrollEvent(double offset, bool isScrolling) {
    final write = _pendingWrite;
    if (write == null) {
      return isScrolling && offset == scrollOffset ? _ScrollEventKind.spurious : _ScrollEventKind.external;
    }
    return (offset - write.target).abs() < 1.5 ? _ScrollEventKind.readBack : _ScrollEventKind.external;
  }

  void _onElementOffset(double elementOffset, bool isScrolling) {
    final elementMax = isScrolling ? _elementMaxScrollOffset() : null;
    _readTrailing(elementMax);
    _reportedOverscroll = elementOffset < 0 || elementMax != null && elementOffset > elementMax + 1;
    _lastSeenOffset = elementOffset;
    var offset = elementOffset + _holdOffset;
    switch (_classifyScrollEvent(offset, isScrolling)) {
      case _ScrollEventKind.spurious:
        return;
      case _ScrollEventKind.readBack:
        offset = _pendingWrite!.target;
      case _ScrollEventKind.external:
        break;
    }
    _pendingWrite = null;
    final prevOffset = getScrollOffset();
    if (!isScrolling) {
      scrollDirection = Direction.idle;
    } else if (prevOffset != offset) {
      scrollDirection = prevOffset < offset ? Direction.forward : Direction.backward;
    }
    scrollOffset = offset;
    this.isScrolling = isScrolling;
    maybeNotify();
  }

  void Function() _observeTouch(Node element) {
    final onTouchStart = (() {
      isTouching = true;
    }).toJS;
    final onTouchEnd = (() {
      isTouching = false;
    }).toJS;
    element.addEventListener('touchstart', onTouchStart, _touchListener);
    element.addEventListener('touchend', onTouchEnd, _touchListener);
    element.addEventListener('touchcancel', onTouchEnd, _touchListener);
    return () {
      element.removeEventListener('touchstart', onTouchStart, _touchListener);
      element.removeEventListener('touchend', onTouchEnd, _touchListener);
      element.removeEventListener('touchcancel', onTouchEnd, _touchListener);
      isTouching = false;
    };
  }

  void _cleanup() {
    for (final unsubscribe in _unsubs) {
      unsubscribe();
    }
    _unsubs = [];
    isScrolling = false;
    scrollDirection = Direction.idle;
    _holdOffset = 0;
    _reportedOverscroll = false;
    _trailing = 0;
    _pendingWrite = null;
    if (scrollElement != null) _detachedFrom = scrollElement;
    scrollElement = null;
    targetWindow = null;
  }

  void _attach(Node element) {
    final window = element.ownerDocument.defaultView;
    scrollElement = element;
    targetWindow = window;
    if (!_ownInitialOffset) {
      scrollOffset = element.scrollTop;
    } else if (identical(element, _detachedFrom) && scrollOffset != null) {
      final offset = element.scrollTop, seen = _lastSeenOffset;
      if (seen != null && (offset - seen).abs() > 1) scrollOffset = offset;
    }
    _detachedFrom = null;
    _unsubs.add(_observeElementRect(element, (rect) {
      scrollRect = rect;
      maybeNotify();
    }));
    _unsubs.add(_observeElementOffset(element, window, options.isScrollingResetDelay, _onElementOffset));
    _unsubs.add(_observeTouch(element));
    _scrollToOffset(getScrollOffset());
    _readTrailing(_elementMaxScrollOffset());
    maybeNotify();
  }

  void Function() didMount() => _cleanup;

  void willUpdate() {
    final element = options.enabled ? options.getScrollElement() : null;
    if (!identical(scrollElement, element)) {
      _cleanup();
      if (element == null) {
        maybeNotify();
        return;
      }
      _attach(element);
    }
    _resetUnscrollableOffset();
  }

  /// The item as the caller of the predicate may see it: pending resizes make the cached one stale.
  VirtualItem _callbackItem(int index, int key, double start, double size) {
    final cached = measurementsCache.itemAt(index);
    if (cached.start == start && cached.size == size) return cached;
    return VirtualItem(index, key, start, size, start + size, cached.lane);
  }

  void resizeItem(int index, double size) {
    if (!_isIndexInRange(index)) return;
    if (!_isBuiltWithCurrentOptions() || !_onlyPendingResizesSinceBuild()) getMeasurements();
    final flat = measurementsCache.flat;
    final key = options.getItemKey(index);
    final itemStart = flat[index * 2];
    final itemSize = _itemSizeCache[key] ?? flat[index * 2 + 1];
    final delta = size - itemSize;
    if (delta != 0) {
      final offset = getScrollOffset();
      final shouldAdjustByDefault = _itemSizeCache.containsKey(key)
          ? itemStart + itemSize <= offset && scrollDirection != Direction.backward
          : itemStart < offset;
      final predicate = shouldAdjustScrollPositionOnItemSizeChange;
      final shouldAdjust = predicate == null
          ? shouldAdjustByDefault
          : predicate(_callbackItem(index, key, itemStart, itemSize), delta, this);
      final min = _pendingMin;
      if (min == null || index < min) _pendingMin = index;
      _itemSizeCache[key] = size;
      _itemSizeCacheVersion++;
      _pendingResizes.add(Resize(index, delta, 0));
      if (shouldAdjust) {
        throw UnsupportedError('moving the scroll position with a resized row is outside this port');
      }
      _notify(false);
    } else if (!_itemSizeCache.containsKey(key)) {
      _itemSizeCache[key] = size;
    }
  }

  double _getOffsetForAlignment(double toOffset, Align align, double itemSize) {
    if (scrollElement == null) return 0;
    final size = getSize(), offset = getScrollOffset();
    if (align == Align.auto) align = toOffset >= offset + size ? Align.end : Align.start;
    if (align == Align.center) {
      toOffset += (itemSize - size) / 2;
    } else if (align == Align.end) {
      toOffset -= size;
    }
    return math.max(math.min(getMaxScrollOffset(), toOffset), 0.0);
  }

  int _clampIndex(int index) => math.max(0, math.min(index, options.count - 1));

  /// The edge of the viewport an item is past; none for an item in view or one that fills it.
  Align? _getAutoEdge(int index) {
    final measurements = getMeasurements();
    if (measurements.length == 0) return null;
    final item = measurements.itemAt(_clampIndex(index));
    final size = getSize(), offset = getScrollOffset();
    final viewStart = offset + options.scrollPaddingStart;
    final viewEnd = offset + size - options.scrollPaddingEnd;
    final isLarger = size > 0 && item.size > viewEnd - viewStart;
    if (isLarger && item.start <= viewStart && item.end >= viewEnd) return null;
    if (item.end >= viewEnd) return Align.end;
    if (item.start <= viewStart) return Align.start;
    return null;
  }

  (double, Align)? getOffsetForIndex(int index, Align align) {
    final autoEdge = align == Align.auto ? _getAutoEdge(index) : null;
    index = _clampIndex(index);
    final size = getSize(), offset = getScrollOffset(), options = this.options;
    final measurements = getMeasurements();
    if (measurements.length == 0) return null;
    final item = measurements.itemAt(index);
    if (align == Align.auto) {
      if (autoEdge == null) return (offset, align);
      final fits = size <= 0 || item.size <= size - options.scrollPaddingStart - options.scrollPaddingEnd;
      align = autoEdge == Align.end && fits ? Align.end : Align.start;
    }
    if (align == Align.end && index == options.count - 1) {
      final maxOffset = getMaxScrollOffset();
      final ownEnd = item.end + options.scrollPaddingEnd - size;
      var toOffset = math.min(maxOffset - options.paddingEnd + options.scrollPaddingEnd, maxOffset);
      if (toOffset + options.scrollPaddingStart >= item.end) toOffset = ownEnd;
      return (math.max(math.min(toOffset, maxOffset), 0.0), align);
    }
    final toOffset =
        align == Align.end ? item.end + options.scrollPaddingEnd : item.start - options.scrollPaddingStart;
    return (_getOffsetForAlignment(toOffset, align, item.size), align);
  }

  void measure() {
    _pendingMin = null;
    _itemSizeCache.clear();
    _itemSizeCacheVersion++;
    _notify(false);
  }
}

/// The last row that starts at or before [value].
int _findNearestBinarySearch(Float64List flat, int high, double value) {
  var low = 0;
  while (low <= high) {
    final middle = (low + high) >>> 1;
    final current = flat[middle * 2];
    if (current < value) {
      low = middle + 1;
    } else if (current > value) {
      high = middle - 1;
    } else {
      return middle;
    }
  }
  return low > 0 ? low - 1 : 0;
}

Range _findRange(Measurements measurements, double outerSize, double scrollOffset, int lanes) {
  final lastIndex = measurements.length - 1, flat = measurements.flat;
  if (measurements.length <= lanes) return Range(0, lastIndex);
  final startIndex = _findNearestBinarySearch(flat, lastIndex, scrollOffset);
  var endIndex = startIndex;
  final limit = scrollOffset + outerSize;
  while (endIndex < lastIndex && flat[endIndex * 2] + flat[endIndex * 2 + 1] < limit) {
    endIndex++;
  }
  return Range(startIndex, endIndex);
}

void Function() _observeElementRect(Node element, void Function(Rect) onRect) {
  void read() {
    final width = element.clientWidth, height = element.clientHeight;
    onRect(Rect(width.roundToDouble(), height.roundToDouble()));
  }

  read();
  final observer = ResizeObserver(read.toJS);
  observer.observe(element, ObserveOptions(box: 'content-box'));
  return () => observer.unobserve(element);
}

final _passive = ListenerOptions(passive: true);
final _touchListener = ListenerOptions.capture(capture: true, passive: true);

void Function() _observeElementOffset(
    Node element, Window window, int resetDelay, void Function(double, bool) onOffset) {
  int? timer;
  void clear() => timer == null ? window.clearTimeout() : window.clearTimeout(timer!);
  final reset = (() {
    onOffset(element.scrollTop, false);
  }).toJS;
  final handler = (() {
    final offset = element.scrollTop;
    clear();
    timer = window.setTimeout(reset, resetDelay);
    onOffset(offset, true);
  }).toJS;
  element.addEventListener('scroll', handler, _passive);
  return () {
    element.removeEventListener('scroll', handler);
    clear();
  };
}
