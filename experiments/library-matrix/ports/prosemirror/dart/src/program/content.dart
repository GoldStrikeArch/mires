import '../model/model.dart';
import 'random.dart';

const _letters = 'etaoinshrdlucmfwypvbgkjqxzéßя語';
const _astral = ['😀', '🎉', '𝒳', '🦀'];

Attrs level(int n) => {'level': JsonNumber(n)};

Attrs order(int n) => {'order': JsonNumber(n)};

/// Makes the random content of the program: `_random` shapes it and `_writer`
/// fills in the text.
final class Content {
  final Schema schema;
  final Mulberry32 _random;
  final Mulberry32 _writer;

  final Mark em;
  final Mark strong;
  final Mark code;

  Content(this.schema, this._random, this._writer)
    : em = schema.marks['em']!.create(),
      strong = schema.marks['strong']!.create(),
      code = schema.marks['code']!.create();

  late final paragraph = schema.nodeType('paragraph');
  late final blockquote = schema.nodeType('blockquote');
  late final horizontalRule = schema.nodeType('horizontal_rule');
  late final heading = schema.nodeType('heading');
  late final codeBlock = schema.nodeType('code_block');
  late final image = schema.nodeType('image');
  late final hardBreak = schema.nodeType('hard_break');
  late final orderedList = schema.nodeType('ordered_list');
  late final bulletList = schema.nodeType('bullet_list');
  late final listItem = schema.nodeType('list_item');
  late final table = schema.nodeType('table');
  late final tableRow = schema.nodeType('table_row');
  late final tableCell = schema.nodeType('table_cell');

  Mark link(int n) =>
      schema.marks['link']!.create({'href': JsonString('/${n % 7}')});

  Mark comment(int n) =>
      schema.marks['comment']!.create({'id': JsonNumber(n % 5)});

  String write(int count, {bool lines = false}) {
    final text = StringBuffer();
    for (var i = 0; i < count; i++) {
      if (i % 6 == 5) {
        text.write(lines && i % 4 == 1 ? '\n' : ' ');
      } else if ((i + count) % 17 == 3) {
        text.write(_astral[_writer.below(_astral.length)]);
      } else {
        text.write(_letters[_writer.below(_letters.length)]);
      }
    }
    return text.toString();
  }

  List<Mark> _someMarks(int n) => switch (n) {
    0 => [em],
    1 => [strong],
    2 => [strong, link(n)],
    3 => [link(n)],
    4 => [code],
    5 => [comment(1), comment(2)],
    _ => const [],
  };

  Node randomImage() => image.create(
    attrs: {
      'src': JsonString('/${_random.below(9)}'),
      'alt': _random.below(2) == 1 ? JsonString(write(4)) : const JsonNull(),
    },
  );

  Node _randomInline() {
    switch (_random.below(12)) {
      case 0:
        return randomImage();
      case 1:
        return hardBreak.create();
      default:
        final text = write(2 + _random.below(24));
        return schema.text(text, _someMarks(_random.below(16)));
    }
  }

  Node _randomParagraph() => paragraph._of(
    List.generate(1 + _random.below(4), (_) => _randomInline()),
  );

  Node _randomListItem(int depth) => listItem._of([
    _randomParagraph(),
    if (_random.below(4) == 0) _randomBlock(depth + 1),
  ]);

  Node _randomRow() => tableRow._of([
    tableCell._of([_randomParagraph()]),
    tableCell._of([_randomParagraph()]),
  ]);

  Node _randomBlock(int depth) {
    // Arguments are evaluated in order, so each count is drawn before the
    // content that it is for.
    List<Node> some(int most, Node Function() make) =>
        List.generate(1 + _random.below(most), (_) => make());
    switch (_random.below(depth < 2 ? 12 : 6)) {
      case < 4:
        return _randomParagraph();
      case 4:
        final attrs = level(1 + _random.below(3));
        return heading._of([schema.text(write(3 + _random.below(12)))], attrs);
      case 5:
        final text = write(8 + _random.below(30), lines: true);
        return codeBlock._of([schema.text(text)]);
      case 6:
        return horizontalRule._of(const []);
      case 7:
        return blockquote._of(some(2, () => _randomBlock(depth + 1)));
      case 8 || 9:
        return bulletList._of(some(4, () => _randomListItem(depth)));
      case 10:
        final attrs = order(1 + _random.below(9));
        return orderedList._of(some(4, () => _randomListItem(depth)), attrs);
      default:
        return table._of(some(2, _randomRow));
    }
  }

  Node document(int blocks) => blocks > 0
      ? schema.topNodeType._of(List.generate(blocks, (_) => _randomBlock(0)))
      : schema.topNodeType.createAndFill()!;
}

extension on NodeType {
  Node _of(List<Node> content, [Attrs? attrs]) =>
      createChecked(attrs: attrs, content: Fragment.from(content));
}
