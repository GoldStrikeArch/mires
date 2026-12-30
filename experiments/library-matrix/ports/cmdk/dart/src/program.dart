/// The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events.
library;

import 'dart:math';

import 'catalog.dart';
import 'elements.dart' show fragment;
import 'menu.dart';
import 'page.dart';
import 'palette.dart';
import 'random.dart';
import 'react.dart';

const _hostStyle = 'position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif';
const _typos = 'etaoinshrdlu-_ .é';

class ProgramInput {
  const ProgramInput({
    required this.seed,
    required this.salt,
    required this.commands,
    required this.groups,
    required this.distinct,
    required this.disabled,
    required this.blank,
    required this.pinned,
    required this.filter,
    required this.filtering,
    required this.loop,
    required this.vim,
    required this.keyboardOnly,
    required this.controlled,
    required this.controlledSearch,
    required this.recall,
    required this.length,
    required this.steps,
    required this.script,
    required this.stride,
    required this.detail,
  });

  final int seed;
  final int salt;
  final int commands;
  final int groups;
  final int distinct;
  final int disabled;
  final bool blank;
  final bool pinned;
  final String filter;
  final bool filtering;
  final bool loop;
  final bool vim;
  final bool keyboardOnly;
  final bool controlled;
  final bool controlledSearch;
  final int recall;
  final int length;
  final int steps;
  final List<String> script;
  final int stride;
  final bool detail;
}

sealed class StepOutput {}

class Row implements StepOutput {
  const Row({
    required this.op,
    required this.typed,
    required this.items,
    required this.footer,
    required this.selected,
    required this.isActive,
    required this.isEmpty,
    required this.scrollTop,
    required this.rendered,
    required this.selects,
    required this.changes,
    required this.hash,
  });

  final String op;
  final String typed;
  final int items;
  final String footer;
  final String? selected;
  final bool isActive;
  final bool isEmpty;
  final int scrollTop;
  final int rendered;
  final int selects;
  final int changes;
  final int hash;
}

class Html implements StepOutput {
  const Html(this.html);

  final String html;
}

List<StepOutput> runProgram(ProgramInput input) {
  final user = _User(input);
  try {
    return user.play();
  } finally {
    user.leave();
  }
}

/// React's ids count up for the lifetime of the page: number them by first appearance.
String _normaliseIds(String html) {
  final seen = <String, int>{};
  return html.replaceAllMapped(RegExp('radix-_r_([^_]*)_'), (match) {
    return '#${seen.putIfAbsent(match[1]!, () => seen.length)}';
  });
}

/// The characters, which can be two units long.
List<String> _characters(String text) => [for (final rune in text.runes) String.fromCharCode(rune)];

class _User {
  _User(this._input)
    : _random = mulberry32(_input.seed),
      _filtering = _input.filtering,
      _generator = CatalogGenerator(
        mulberry32(_input.seed + _input.salt),
        distinct: _input.distinct,
        disabledShare: _input.disabled,
        blank: _input.blank,
        pinned: _input.pinned,
      ) {
    _host.style.cssText = _hostStyle;
    document.body.appendChild(_host);
  }

  final ProgramInput _input;
  final Random _random;
  final CatalogGenerator _generator;
  final _app = App();
  final _log = Log();
  final Element _host = document.createElement('div');
  late final Root _root = createRoot(_host);
  late final Element _box = _host.querySelector('[cmdk-input]')!;
  late final Element _list = _host.querySelector('[cmdk-list]')!;
  final _output = <StepOutput>[];
  bool _filtering;

  /// The characters the user is still going to type.
  var _target = <String>[];

  List<StepOutput> play() {
    final setup = Setup(
      catalog: _generator.newCatalog(_input.commands, _input.groups),
      log: _log,
      filter: _input.filter == 'words' ? wordFilter : null,
      filtering: _input.filtering,
      loop: _input.loop,
      vim: _input.vim,
      keyboardOnly: _input.keyboardOnly,
      pinned: _input.pinned,
      controlled: _input.controlled,
      controlledSearch: _input.controlledSearch,
    );
    _act(() => _root.render(fragment([palette((setup: setup, app: _app)), pulse(_app)])));
    _look('mount');
    for (var n = 0; n < _input.steps; n++) {
      final op = _input.script[n % _input.script.length];
      _step(op);
      _look(op);
    }
    return _output;
  }

  void leave() {
    flushSync(() => _root.unmount());
    _host.remove();
  }

  void _act(void Function() action) {
    flushSync(action);
    for (var i = 0; i < 2; i++) {
      flushSync(() => _app.setPulse((count) => count + 1));
    }
  }

  // What the page shows

  List<Element> get _items => _list.queryAll('[cmdk-item]');

  void _look(String op) {
    final items = _items;
    for (var i = 0; i < items.length; i += _input.stride) {
      _log.hash = hashString(mix(_log.hash, i), items[i].getAttribute(valueAttribute) ?? '');
    }
    for (final group in _list.queryAll('[cmdk-group]')) {
      final hash = hashString(_log.hash, group.getAttribute(valueAttribute) ?? '');
      _log.hash = mix(hash, group.hidden ? 1 : 0);
    }
    final selected = _list.querySelector('[cmdk-item][aria-selected="true"]');
    final active = _box.getAttribute('aria-activedescendant');
    _output.add(
      Row(
        op: op,
        typed: _box.value,
        items: items.length,
        footer: _host.querySelector('footer')!.textContent,
        selected: selected?.getAttribute(valueAttribute),
        isActive: active != null && active == selected?.id,
        isEmpty: _list.querySelector('[cmdk-empty]') != null,
        scrollTop: (_list.scrollTop + 0.5).floor(),
        rendered: _log.rendered,
        selects: _log.selects,
        changes: _log.changes,
        hash: _log.hash,
      ),
    );
    if (_input.detail) _output.add(Html(_normaliseIds(_host.innerHTML)));
  }

  // What the user does

  int _int(int count) => (_random() * count).floor();

  /// Replaces the end of the text, as typing, pasting and deleting do, and tells the page.
  void _edit(int start, String text) => _act(() {
    _box
      ..setRangeText(text, start, _box.value.length, 'end')
      ..dispatchEvent(Event('input', EventInit(bubbles: true)));
  });

  void _append(String text) => _edit(_box.value.length, text);

  void _press(String key, {bool ctrl = false, bool alt = false, bool meta = false, bool composing = false}) {
    final init = KeyInit(
      bubbles: true,
      cancelable: true,
      key: key,
      ctrlKey: ctrl,
      altKey: alt,
      metaKey: meta,
      isComposing: composing,
    );
    _act(() => _box.dispatchEvent(KeyboardEvent('keydown', init)));
  }

  void _point(Event Function() event) {
    final items = _items;
    if (items.isEmpty) return;
    final item = items[_int(min(items.length, 40))];
    _act(() => item.dispatchEvent(event()));
  }

  /// Some of the characters of a command's name, in order: what a user remembers of it.
  List<String> _chooseTarget() {
    final commands = _app.catalog.commands;
    if (commands.isEmpty) return ['?'];
    final name = commands[_generator.pick(commands.length)].name;
    final text = _generator.pick(4) == 0 ? name : name.toLowerCase();
    final kept = [
      for (final character in _characters(text))
        if (_generator.pick(100) < _input.recall) character,
    ];
    return kept.isEmpty ? ['e'] : kept.take(_input.length).toList();
  }

  void _change(Catalog Function(Catalog) update) => _act(() => _app.setCatalog(update));

  Command? _randomCommand() {
    final commands = _app.catalog.commands;
    return commands.isEmpty ? null : commands[_int(commands.length)];
  }

  int _randomPlace() => _int(_app.catalog.groups.length + 1);

  void _step(String op) {
    switch (op) {
      case 'type':
        if (_target.isEmpty) _target = _chooseTarget();
        _append(_target.removeAt(0));
      case 'typo':
        _append(_typos[_generator.pick(_typos.length)]);
      case 'back':
        final text = _box.value;
        _edit(text.length - (_characters(text).lastOrNull ?? '').length, '');
      case 'clear':
        _target = [];
        _edit(0, '');
      case 'paste':
        final text = _chooseTarget().join();
        _target = [];
        _edit(0, text);
      case 'down':
        _press('ArrowDown');
      case 'up':
        _press('ArrowUp');
      case 'ctrl-n' || 'ctrl-p' || 'ctrl-j' || 'ctrl-k':
        _press(op.substring('ctrl-'.length), ctrl: true);
      case 'alt-down':
        _press('ArrowDown', alt: true);
      case 'alt-up':
        _press('ArrowUp', alt: true);
      case 'meta-down':
        _press('ArrowDown', meta: true);
      case 'meta-up':
        _press('ArrowUp', meta: true);
      case 'home':
        _press('Home');
      case 'end':
        _press('End');
      case 'enter':
        _press('Enter');
      case 'compose':
        _press('Enter', composing: true);
      case 'letter':
        _press('n');
      case 'hover':
        _point(() => PointerEvent('pointermove', EventInit(bubbles: true)));
      case 'click':
        _point(() => MouseEvent('click', EventInit(bubbles: true, cancelable: true)));
      case 'add':
        final command = _generator.newCommand();
        final place = _randomPlace();
        _change((catalog) => catalog.withCommand(place, command));
      case 'remove':
        if (_randomCommand() case Command(:final id)) _change((catalog) => catalog.withoutCommand(id));
      case 'regroup':
        if (_randomCommand() case final command?) {
          final place = _randomPlace();
          _change((catalog) => catalog.withoutCommand(command.id).withCommand(place, command));
        }
      case 'rename':
        if (_randomCommand() case final command?) {
          final renamed = command.copyWith(name: _generator.newName());
          _change((catalog) => catalog.replaceCommand(renamed));
        }
      case 'disable':
        if (_randomCommand() case final command?) {
          final toggled = command.copyWith(disabled: !command.disabled);
          _change((catalog) => catalog.replaceCommand(toggled));
        }
      case 'add-group':
        final group = _generator.newGroup(2);
        _change((catalog) => catalog.withGroup(group));
      case 'drop-group':
        final groups = _app.catalog.groups;
        if (groups.isEmpty) return;
        final id = groups[_int(groups.length)].id;
        _change((catalog) => catalog.withoutGroup(id));
      case 'filtering':
        final next = _filtering = !_filtering;
        _act(() => _app.setFiltering((_) => next));
      default:
        throw ArgumentError.value(op, 'op', 'unknown operation');
    }
  }
}
