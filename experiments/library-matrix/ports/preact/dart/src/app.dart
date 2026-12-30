import 'component.dart';
import 'store.dart';
import 'table_view.dart';
import 'use_hooks.dart';
import 'vnode.dart';
import 'widgets.dart';

typedef AppProps = ({int size, int depth, int breadth, String hint});

final app = ComponentType<AppProps>.function((props) {
  final (:size, :depth, :breadth, :hint) = props;
  final (className, setTheme) = useState('light');
  final (table, dispatch) = useReducer(reduce, emptyTable);
  final toggleTheme = useCallback(() => setTheme((value) => value == 'light' ? 'dark' : 'light'), []);
  final tools = useMemo(() => toolbar((size: size, dispatch: dispatch, toggleTheme: toggleTheme)), [size]);
  final Table(:rows, :selected) = table;
  return theme.provide(
    className,
    h(
      'div',
      [.text('className', 'container')],
      [
        tools,
        h('p', [], [stats((count: rows.length, selected: selected))]),
        h(
          'table',
          [.text('className', 'table table-hover table-striped test-data')],
          [
            h('tbody', [], [
              Children([
                for (final row in rows)
                  tableRow((
                    item: row,
                    isSelected: row.id == selected,
                    dispatch: dispatch,
                  ), key: IdKey(row.id)),
              ]),
            ]),
          ],
        ),
        h('ul', [.text('className', 'tree')], [branch((path: '0', depth: depth, breadth: breadth))]),
        form((hint: hint)),
        groups(null),
        Children([
          for (final kind in FuseKind.values) boundary((child: fuse((kind: kind))), key: NameKey(kind.name)),
        ]),
      ],
    ),
  );
});
