/// The application of program.mjs: a command palette over a catalogue in state.
library;

import 'catalog.dart';
import 'elements.dart';
import 'hooks.dart';
import 'menu.dart';
import 'parts.dart';
import 'random.dart';
import 'react.dart';

/// What the rows report: renders of item contents, selections and value changes.
class Log {
  int rendered = 0;
  int selects = 0;
  int changes = 0;
  int hash = 0;
}

class Setup {
  const Setup({
    required this.catalog,
    required this.log,
    required this.filter,
    required this.filtering,
    required this.loop,
    required this.vim,
    required this.keyboardOnly,
    required this.pinned,
    required this.controlled,
    required this.controlledSearch,
  });

  final Catalog catalog;
  final Log log;
  final Filter? filter;
  final bool filtering;
  final bool loop;
  final bool vim;
  final bool keyboardOnly;
  final bool pinned;
  final bool controlled;
  final bool controlledSearch;
}

/// The state of the latest render, for the user that the program plays.
class App {
  late Catalog catalog;
  late SetState<Catalog> setCatalog;
  late SetState<bool> setFiltering;
  late SetState<int> setPulse;
}

/// A filter an application might pass instead of command-score: every typed word must occur.
double wordFilter(String value, String search, List<String> keywords) {
  final words = search.toLowerCase().split(' ').where((word) => word.isNotEmpty).toList();
  bool matches(String text) => words.every(text.toLowerCase().contains);
  if (matches(value)) return 1;
  return keywords.any(matches) ? 0.5 : 0;
}

final _commandLabel = Component<({Command command, Log log})>((props) {
  props.log.rendered++;
  return fragment([span(props.command.name), kbd(props.command.shortcut)]);
});

final _noResults = Component<()>((_) {
  final search = useCommandState((state) => state.search);
  return text('No command matches “$search”');
});

final _count = Component<()>((_) {
  final count = useCommandState((state) => state.count);
  return footer('$count commands');
});

Node _item(Command command, void Function(String) onSelect, Log log) {
  final Command(:id, :name, :kind, :keywords, :disabled) = command;
  Node label() => _commandLabel((command: command, log: log));
  return commandItem(switch (kind) {
    CommandKind.textChild => (
      value: null,
      keywords: const [],
      disabled: disabled,
      onSelect: onSelect,
      child: text(name),
    ),
    CommandKind.explicitValue => (
      value: '$name ',
      keywords: keywords,
      disabled: disabled,
      onSelect: onSelect,
      child: label(),
    ),
    CommandKind.elementChild => (
      value: null,
      keywords: keywords,
      disabled: disabled,
      onSelect: onSelect,
      child: label(),
    ),
  }, key: id);
}

List<Node> _listChildren(Catalog catalog, void Function(String) onSelect, {required Setup setup}) {
  final Setup(:log, :pinned) = setup;
  return [
    commandEmpty((className: 'empty', child: _noResults(())), key: 'empty'),
    for (final command in catalog.loose) _item(command, onSelect, log),
    commandSeparator((alwaysRender: pinned), key: 'separator'),
    for (final group in catalog.groups)
      commandGroup((
        heading: switch (group.style) {
          HeadingStyle.missing => null,
          HeadingStyle.element => strong(group.title),
          HeadingStyle.title => text(group.title),
        },
        forceMount: group.pinned,
        className: 'group',
        children: [for (final command in group.commands) _item(command, onSelect, log)],
      ), key: group.id),
  ];
}

final palette = Component<({Setup setup, App app})>((props) {
  final (:setup, :app) = props;
  final log = setup.log;
  final (catalog, setCatalog) = useState(() => setup.catalog);
  final (filtering, setFiltering) = useState(() => setup.filtering);
  final (value, setValue) = useState(() => '');
  final (search, setSearch) = useState(() => '');
  app
    ..catalog = catalog
    ..setCatalog = setCatalog
    ..setFiltering = setFiltering;

  final onValueChange = useMemo(
    () => (String next) {
      log.changes++;
      setValue((_) => next);
    },
    [log],
  );
  final onSearchChange = useMemo(() => (String next) => setSearch((_) => next), const []);
  final onSelect = useMemo(
    () => (String selected) {
      log
        ..selects += 1
        ..hash = hashString(log.hash, selected);
    },
    [log],
  );
  final list = useMemo(() => _listChildren(catalog, onSelect, setup: setup), [catalog, setup, onSelect, log]);

  return commandRoot((
    label: 'Command palette',
    className: 'palette',
    options: MenuOptions(
      value: setup.controlled ? value : null,
      onValueChange: onValueChange,
      filter: setup.filter,
      shouldFilter: filtering,
      loop: setup.loop,
      disablePointerSelection: setup.keyboardOnly,
      vimBindings: setup.vim,
    ),
    children: [
      commandInput((
        value: setup.controlledSearch ? search : null,
        onValueChange: onSearchChange,
        placeholder: 'Type a command',
        autoFocus: true,
      ), key: 'input'),
      commandList((maxHeight: '400px', children: list), key: 'list'),
      _count((), key: 'count'),
    ],
  ));
});

/// An update that takes the ones waiting from passive effects along.
final pulse = Component<App>((app) {
  final (_, setCount) = useState(() => 0);
  app.setPulse = setCount;
  return null;
});
