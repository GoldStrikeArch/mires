/// The table of js-framework-benchmark, its toolbar and its statistics.
library;

import 'component.dart';
import 'store.dart';
import 'vnode.dart';

typedef ButtonProps = ({String id, void Function() press});

final button = ComponentType<ButtonProps>.function(
  (props) => h(
    'button',
    [
      .text('type', 'button'),
      .text('className', 'btn'),
      .text('id', props.id),
      .on('onClick', (_) => props.press()),
    ],
    [Text(props.id)],
  ),
);

typedef ToolbarProps = ({int size, void Function(Action) dispatch, void Function() toggleTheme});

final toolbar = ComponentType<ToolbarProps>.function(
  (props) => h(
    'div',
    [.text('className', 'toolbar')],
    [
      Children([
        for (final command in Command.values)
          button((
            id: command.name,
            press: () => props.dispatch(Run(command, props.size)),
          ), key: NameKey(command.name)),
      ]),
      button((id: 'theme', press: props.toggleTheme)),
    ],
  ),
);

typedef RowProps = ({Row item, bool isSelected, void Function(Action) dispatch});

final tableRow = ComponentType<RowProps>(_TableRow.new);

final class _TableRow extends Component<RowProps, void> implements ShouldUpdate<RowProps, void> {
  _TableRow(RowProps props) : super(props, null);

  @override
  bool shouldComponentUpdate(RowProps nextProps, void nextState) =>
      !identical(nextProps.item, props.item) || nextProps.isSelected != props.isSelected;

  @override
  Child render() {
    final (:item, :isSelected, :dispatch) = props;
    return h(
      'tr',
      [.text('className', isSelected ? 'danger' : '')],
      [
        h('td', [.text('className', 'col-md-1')], [Text('${item.id}')]),
        h(
          'td',
          [.text('className', 'col-md-4')],
          [
            h('a', [.on('onClick', (_) => dispatch(Select(item.id)))], [Text(item.label)]),
          ],
        ),
        h(
          'td',
          [.text('className', 'col-md-1')],
          [
            h(
              'a',
              [.on('onClick', (_) => dispatch(Remove(item.id)))],
              [
                h('span', [
                  .text('className', 'glyphicon glyphicon-remove'),
                  .text('aria-hidden', 'true'),
                ], []),
              ],
            ),
          ],
        ),
        h('td', [.text('className', 'col-md-6')], []),
      ],
    );
  }
}

typedef StatsProps = ({int count, int selected});

/// A list with keys, text, holes and an unkeyed nested list whose element types change.
final stats = ComponentType<StatsProps>.function((props) {
  final (:count, :selected) = props;
  return Children([
    h('b', [], [Text('$count')], key: const NameKey('count')),
    Text(' rows'),
    if (selected != 0)
      h(
        'i',
        [selected.isEven ? .text('title', 'even') : const .new('title', null)],
        [Text('row '), Text('$selected')],
        key: const NameKey('selected'),
      )
    else
      null,
    null,
    Children([
      for (final digit in '${count + selected}'.split(''))
        h(int.parse(digit).isEven ? 'u' : 's', [], [Text(digit)]),
    ]),
  ]);
});
