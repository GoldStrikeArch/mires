/// The commands of the palette and their generator.
library;

import 'random.dart';

enum CommandKind { textChild, explicitValue, elementChild }

enum HeadingStyle { missing, element, title }

class Command {
  const Command({
    required this.id,
    required this.name,
    required this.kind,
    required this.keywords,
    required this.shortcut,
    required this.disabled,
  });

  final String id;
  final String name;
  final CommandKind kind;
  final List<String> keywords;
  final String shortcut;
  final bool disabled;

  Command copyWith({String? name, bool? disabled}) => Command(
    id: id,
    name: name ?? this.name,
    kind: kind,
    keywords: keywords,
    shortcut: shortcut,
    disabled: disabled ?? this.disabled,
  );
}

class CommandGroup {
  const CommandGroup({
    required this.id,
    required this.title,
    required this.style,
    required this.pinned,
    required this.commands,
  });

  final String id;
  final String title;
  final HeadingStyle style;
  final bool pinned;
  final List<Command> commands;

  CommandGroup withCommands(List<Command> commands) =>
      CommandGroup(id: id, title: title, style: style, pinned: pinned, commands: commands);
}

class Catalog {
  const Catalog(this.loose, this.groups);

  final List<Command> loose;
  final List<CommandGroup> groups;

  List<Command> get commands => [...loose, for (final group in groups) ...group.commands];

  /// Changes the list that has the command. The other groups stay the same objects.
  Catalog _change(String id, List<Command> Function(List<Command>) change) {
    bool has(List<Command> commands) => commands.any((command) => command.id == id);
    return Catalog(has(loose) ? change(loose) : loose, [
      for (final group in groups) has(group.commands) ? group.withCommands(change(group.commands)) : group,
    ]);
  }

  Catalog withoutCommand(String id) => _change(id, (commands) => [
    for (final command in commands)
      if (command.id != id) command,
  ]);

  Catalog replaceCommand(Command next) =>
      _change(next.id, (commands) => [for (final command in commands) command.id == next.id ? next : command]);

  /// [place] 0 is the list outside the groups, [place] n the n-th group.
  Catalog withCommand(int place, Command command) => place == 0
      ? Catalog([...loose, command], groups)
      : Catalog(loose, [
          for (final (index, group) in groups.indexed)
            index == place - 1 ? group.withCommands([...group.commands, command]) : group,
        ]);

  Catalog withGroup(CommandGroup group) => Catalog(loose, [...groups, group]);

  Catalog withoutGroup(String id) => Catalog(loose, [
    for (final group in groups)
      if (group.id != id) group,
  ]);
}

class CatalogGenerator {
  CatalogGenerator(
    this._random, {
    required this.distinct,
    required this.disabledShare,
    required this.blank,
    required this.pinned,
  });

  final Random _random;
  final int distinct;
  final int disabledShare;
  final bool blank;
  final bool pinned;
  var _nextCommand = 0;
  var _nextGroup = 0;

  int pick(int count) => (_random() * count).floor();
  T _choose<T>(List<T> values) => values[pick(values.length)];

  String _nameFor(int n) {
    final verb = _choose(_verbs);
    final noun = _choose(_nouns);
    return '$verb $noun ${n % distinct}';
  }

  String newName() => _nameFor(_nextCommand++);

  /// The arguments take their random numbers in the order in which they are written.
  Command newCommand() {
    final n = _nextCommand++;
    return Command(
      id: 'c$n',
      kind: _choose(CommandKind.values),
      name: blank && n == 0 ? '' : _nameFor(n),
      keywords: List.generate(pick(4), (_) => _choose(_keywords)),
      shortcut: 'Ctrl+${String.fromCharCode(0x41 + pick(26))}',
      disabled: pick(100) < disabledShare,
    );
  }

  CommandGroup newGroup(int size) {
    final n = _nextGroup++;
    return CommandGroup(
      id: 'g$n',
      title: '${_choose(_headings)} $n',
      style: switch (n % 4) {
        3 => HeadingStyle.missing,
        1 => HeadingStyle.element,
        _ => HeadingStyle.title,
      },
      pinned: pinned && n == 0,
      commands: List.generate(size, (_) => newCommand()),
    );
  }

  Catalog newCatalog(int commands, int groups) {
    final share = commands ~/ (groups + 1);
    final loose = List.generate(commands - share * groups, (_) => newCommand());
    return Catalog(loose, List.generate(groups, (_) => newGroup(share)));
  }
}

const _verbs = [
  'Open', 'Close', 'Toggle', 'New', 'Copy', 'Find in', 'Go to', 'Öffnen', '切り替え', 'Créer', 'Re-run', //
  'Показать',
];

const _nouns = [
  'File', 'Folder', 'Terminal', 'Settings', 'Color Theme', 'Größe', '設定', 'Emoji 😀 Picker', 'Git: Commit', //
  'user_name', 'C++ Snippet', 'İstanbul Office', 'src/lib.rs', 'Keyboard (All)', 'Café "Menu"', 'Split & Join',
];

const _keywords = [
  'edit', 'view', 'window', 'version control', 'New File', 'größe', '設定', 'search_all', 'two-way', //
  ' padded ',
];

const _headings = ['Files', 'Ansicht', 'ヘルプ', 'Git & More', 'Settings'];
