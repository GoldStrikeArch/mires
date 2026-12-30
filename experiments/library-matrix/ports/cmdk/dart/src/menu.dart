/// The state of a command menu, its scheduled work and the selection in the DOM.
library;

import 'dart:js_interop';
import 'dart:math';

import 'page.dart';
import 'score.dart';

const _group = '[cmdk-group=""]';
const _groupItems = '[cmdk-group-items=""]';
const _groupHeading = '[cmdk-group-heading=""]';
const _item = '[cmdk-item=""]';
const _selectedItem = '$_item[aria-selected="true"]';
const _validItem = '$_item:not([aria-disabled="true"])';
const selectEvent = 'cmdk-item-select';
const valueAttribute = 'data-value';

/// Rates a value and its keywords for a search. Zero hides the item.
typedef Filter = double Function(String value, String search, List<String> keywords);

class MenuOptions {
  const MenuOptions({
    required this.value,
    required this.onValueChange,
    required this.filter,
    required this.shouldFilter,
    required this.loop,
    required this.disablePointerSelection,
    required this.vimBindings,
  });

  /// The selected value, if the application controls it.
  final String? value;
  final void Function(String) onValueChange;
  final Filter? filter;
  final bool shouldFilter;
  final bool loop;
  final bool disablePointerSelection;
  final bool vimBindings;
}

class MenuState {
  MenuState(this.value);

  String search = '';
  String? value;
  String? selectedItemId;
  int count = 0;

  /// Scores by item.
  final scores = <String, double>{};

  /// The groups with a visible item.
  var groups = <String>{};
}

typedef MenuIds = ({String list, String label, String input});

/// Work for the next layout effect. There is one task of each kind at most.
enum _Task { selectFirst, sortRescored, addItems, removeItem, scrollToSelected, scrollOnMount, reportSelected }

enum _Direction { next, previous }

class Menu {
  Menu(this.options, this.ids, this._reschedule) : state = MenuState(options.value ?? '');

  final MenuState state;
  MenuOptions options;
  final MenuIds ids;
  Element? list;
  final void Function() _reschedule;
  final _items = <String>{};
  final _groups = <String, Set<String>>{};
  final _texts = <String, ({String value, List<String> keywords})>{};

  /// Dart functions, because all JavaScript functions have the hash code 0 and would share a bucket.
  final _listeners = <void Function()>{};
  var _tasks = <_Task, void Function()>{};

  // The store

  /// One function per menu, so that React subscribes once.
  late final JSFunction subscribe = (JSFunction listener) {
    void notify() => listener.callAsFunction();
    _listeners.add(notify);
    return (() {
      _listeners.remove(notify);
    }).toJS;
  }.toJS;

  void emit() {
    for (final notify in _listeners) {
      notify();
    }
  }

  void setSearch(String search) {
    if (state.search == search) return;
    state.search = search;
    _filterItems();
    _sort();
    _schedule(_Task.selectFirst, _selectFirstItem);
    emit();
  }

  void setValue(String? value, {bool scroll = true}) {
    if (state.value == value) return;
    state.value = value;
    _focusInput();
    _schedule(_Task.reportSelected, () {
      state.selectedItemId = _selected?.id;
      emit();
    });
    if (scroll) _schedule(_Task.scrollToSelected, _scrollToSelected);
    if (options.value != null) {
      options.onValueChange(value ?? '');
    } else {
      emit();
    }
  }

  void _focusInput() {
    final active = document.activeElement;
    if (active == null || !(active.hasAttribute('cmdk-input') || active.hasAttribute('cmdk-root'))) return;
    (document.getElementById(ids.input) ?? document.getElementById(ids.list))?.focus();
  }

  // Scheduled work

  void _schedule(_Task task, void Function() run) {
    _tasks[task] = run;
    _reschedule();
  }

  void scheduleFirstScroll() => _schedule(_Task.scrollOnMount, _scrollToSelected);

  /// Also runs the tasks that a task adds, which a Dart iterator does not allow. One that takes the
  /// place of a finished task is lost.
  void runTasks() {
    for (var i = 0; i < _tasks.length; i++) {
      _tasks.values.elementAt(i)();
    }
    _tasks = {};
  }

  // Items and groups

  void setText(String id, String? value, List<String> keywords) {
    if (value == null || value == _texts[id]?.value) return;
    _texts[id] = (value: value, keywords: keywords);
    state.scores[id] = _score(value, keywords);
    _schedule(_Task.sortRescored, () {
      _sort();
      emit();
    });
  }

  /// Returns the function that removes the item.
  void Function() addItem(String id, String? group) {
    _items.add(id);
    if (group != null) (_groups[group] ??= {}).add(id);
    _schedule(_Task.addItems, () {
      _filterItems();
      _sort();
      if (state.value?.isEmpty ?? true) _selectFirstItem();
      emit();
    });
    return () {
      _texts.remove(id);
      _items.remove(id);
      state.scores.remove(id);
      final selected = _selected;
      _schedule(_Task.removeItem, () {
        _filterItems();
        if (selected?.getAttribute('id') == id) _selectFirstItem();
        emit();
      });
    };
  }

  /// Returns the function that removes the group.
  void Function() addGroup(String id) {
    _groups[id] ??= {};
    return () {
      _texts.remove(id);
      _groups.remove(id);
    };
  }

  // Scores, filtering and order

  bool isShown(String id) => (state.scores[id] ?? 0) > 0;

  double _score(String value, List<String> keywords) =>
      value.isEmpty ? 0 : (options.filter ?? commandScore)(value, state.search, keywords);

  bool get _isIdle => state.search.isEmpty || !options.shouldFilter;

  void _filterItems() {
    if (_isIdle) {
      state.count = _items.length;
      return;
    }
    state.groups = {};
    var count = 0;
    for (final id in _items) {
      final value = _texts[id]?.value ?? '';
      final keywords = _texts[id]?.keywords ?? const [];
      final rank = _score(value, keywords);
      state.scores[id] = rank;
      if (rank > 0) count++;
    }
    _groups.forEach((id, items) {
      if (items.any(isShown)) state.groups.add(id);
    });
    state.count = count;
  }

  /// Moves the items into the order of their scores, and the groups into that of their best items.
  void _sort() {
    final list = this.list;
    if (_isIdle || list == null) return;
    final scores = state.scores;
    final groups = [
      for (final id in state.groups)
        (id: id, best: (_groups[id] ?? const {}).fold(0.0, (best, item) => max(scores[item] ?? 0, best))),
    ];

    double scoreOf(Element item) => scores[item.getAttribute('id')] ?? 0;
    for (final item in _sortedDescending(_validItems, scoreOf)) {
      final parent = item.closest(_groupItems) ?? list;
      final child = item.parentElement == parent ? item : item.closest('$_groupItems > *');
      if (child != null) parent.appendChild(child);
    }

    for (final (:id, best: _) in _sortedDescending(groups, (group) => group.best)) {
      final element = list.querySelector('$_group[$valueAttribute="${encodeURIComponent(id)}"]');
      if (element != null) element.parentElement?.appendChild(element);
    }
  }

  // The selection

  Element? get _selected => list?.querySelector(_selectedItem);
  List<Element> get _validItems => list?.queryAll(_validItem) ?? [];

  void _selectFirstItem() {
    final first = _validItems.where((item) => item.getAttribute('aria-disabled') != 'true').firstOrNull;
    final value = first?.getAttribute(valueAttribute) ?? '';
    setValue(value.isEmpty ? null : value);
  }

  void _scrollToSelected() {
    final item = _selected;
    if (item == null) return;
    if (item.parentElement?.firstChild == item) {
      // The first item of a group: the heading should be in view too.
      item.closest(_group)?.querySelector(_groupHeading)?.scrollToNearest();
    }
    item.scrollToNearest();
  }

  void _select(Element? item) {
    if (item != null) setValue(item.getAttribute(valueAttribute));
  }

  /// Counts the items and then queries them again, as cmdk does.
  void _selectEnd(_Direction direction) {
    final index = direction == _Direction.next ? _validItems.length - 1 : 0;
    final items = _validItems;
    _select(index < 0 ? null : items.elementAtOrNull(index));
  }

  void _selectBeside(_Direction direction) {
    final selected = _selected;
    final items = _validItems;
    final index = items.indexWhere((item) => item == selected) + (direction == _Direction.next ? 1 : -1);
    _select(switch (index) {
      < 0 when options.loop => items.lastOrNull,
      _ when options.loop && index == items.length => items.firstOrNull,
      < 0 => null,
      _ => items.elementAtOrNull(index),
    });
  }

  Element? _siblingGroup(Element group, _Direction direction) {
    Element? step(Element element) =>
        direction == _Direction.next ? element.nextElementSibling : element.previousElementSibling;
    var sibling = step(group);
    while (sibling != null && !sibling.matches(_group)) {
      sibling = step(sibling);
    }
    return sibling;
  }

  void _selectInNextGroup(_Direction direction) {
    var group = _selected?.closest(_group);
    Element? item;
    while (group != null && item == null) {
      group = _siblingGroup(group, direction);
      item = group?.querySelector(_validItem);
    }
    if (item != null) {
      _select(item);
    } else {
      _selectBeside(direction);
    }
  }

  void _move(KeyEvent event, _Direction direction) {
    event.preventDefault();
    if (event.metaKey) {
      _selectEnd(direction);
    } else if (event.altKey) {
      _selectInNextGroup(direction);
    } else {
      _selectBeside(direction);
    }
  }

  void onKeyDown(KeyEvent event) {
    if (event.defaultPrevented || event.nativeEvent.isComposing || event.keyCode == 229) return;
    final isVimKey = options.vimBindings && event.ctrlKey;
    switch (event.key) {
      case 'ArrowDown':
      case 'n' || 'j' when isVimKey:
        _move(event, _Direction.next);
      case 'ArrowUp':
      case 'p' || 'k' when isVimKey:
        _move(event, _Direction.previous);
      case 'Home':
        event.preventDefault();
        _selectEnd(_Direction.previous);
      case 'End':
        event.preventDefault();
        _selectEnd(_Direction.next);
      case 'Enter':
        event.preventDefault();
        _selected?.dispatchEvent(Event(selectEvent, EventInit()));
    }
  }
}

/// `List.sort` is not stable, so the place in the list breaks ties.
List<T> _sortedDescending<T>(List<T> values, double Function(T) score) {
  final places = values.indexed.toList()
    ..sort((a, b) {
      final order = score(b.$2).compareTo(score(a.$2));
      return order != 0 ? order : a.$1.compareTo(b.$1);
    });
  return [for (final (_, value) in places) value];
}
