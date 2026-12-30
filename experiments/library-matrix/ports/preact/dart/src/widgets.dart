/// The stateful tree around the table: hooks, context, a form, reordered fragments and errors.
library;

import 'component.dart';
import 'context.dart';
import 'dom.dart';
import 'journal.dart';
import 'store.dart';
import 'use_hooks.dart';
import 'vnode.dart';

final theme = Context('light');

typedef BranchProps = ({String path, int depth, int breadth});

final ComponentType<BranchProps> branch = .function((props) {
  final (:path, :depth, :breadth) = props;
  final className = useContext(theme);
  final (isOpen, setOpen) = useState(depth > 1);
  final (count, add) = useReducer((int sum, int step) => sum + step, 0);
  final button = useRef<DomNode?>(null);
  final label = useMemo(() => '$path/$count', [path, count]);
  final bump = useCallback((DomEvent _) {
    add(1);
    add(depth);
  }, [depth]);
  useLayoutEffect(() {
    record('${isOpen ? 'open' : 'shut'} $path');
    return () => record('toggle $path');
  }, [path, isOpen]);
  useEffect(() {
    button.current?.title = label;
    record('count $label');
    return () => record('leave $label');
  }, [label]);
  final children = [
    if (isOpen && depth > 0)
      for (var i = 0; i < breadth; i++)
        branch((path: '$path.$i', depth: depth - 1, breadth: breadth), key: IdKey(i)),
  ];
  return h(
    'li',
    [
      .text('className', className),
      .style('style', {
        'paddingLeft': '${depth * 8}px',
        '--level': '$depth',
        'color': isOpen ? 'green' : null,
      }),
    ],
    [
      h(
        'button',
        [.text('type', 'button'), .text('className', 'bump'), .on('onClick', bump)],
        [Text(label)],
        ref: .object(button),
      ),
      h(
        'a',
        [
          .text('className', 'toggle'),
          .flag('aria-expanded', isOpen),
          .on('onClick', (_) => setOpen((value) => !value)),
        ],
        [Text(isOpen ? '-' : '+')],
      ),
      children.isEmpty ? null : h('ul', [], [Children(children)]),
    ],
  );
});

typedef FormProps = ({String hint});
typedef FormState = ({String text, bool isChecked, int edits});

final form = ComponentType<FormProps>(_Form.new);

final class _Form extends Component<FormProps, FormState>
    implements DidMount, DidUpdate<FormProps, FormState>, WillUnmount {
  _Form(FormProps props) : super(props, (text: '', isChecked: false, edits: 0));

  @override
  void componentDidMount() => record('form mounted');

  @override
  void componentDidUpdate(FormProps oldProps, FormState oldState) =>
      record('form ${oldProps.hint} ${oldState.edits} > ${props.hint} ${state.edits}');

  @override
  void componentWillUnmount() => record('form unmounted');

  void _onInput(DomEvent event) {
    setState((state) => (text: '${event.target.value}!', isChecked: state.isChecked, edits: state.edits));
    setState((state) => (text: state.text, isChecked: state.isChecked, edits: state.edits + 1));
  }

  void _onChange(DomEvent _) => setState(
    (state) => (text: state.text, isChecked: !state.isChecked, edits: state.edits),
    () => record('checked'),
  );

  @override
  Child render() {
    final (:text, :isChecked, :edits) = state;
    return fragment([
      h('input', [
        .text('id', 'text'),
        .text('type', 'text'),
        .text('placeholder', props.hint),
        .text('value', text),
        .on('onInput', _onInput),
      ], []),
      h('input', [
        .text('id', 'check'),
        .text('type', 'checkbox'),
        .flag('checked', isChecked),
        .on('onChange', _onChange),
      ], []),
      h(
        'label',
        [
          .text('id', 'force'),
          .number('tabIndex', edits),
          if (isChecked) ...[
            .text('style', 'color: red'),
            const .new('onClick', null),
          ] else ...[
            .style('style', {'color': 'blue', 'fontWeight': 'bold'}),
            .on('onClick', (_) => forceUpdate(() => record('forced'))),
          ],
        ],
        [Text(text)],
      ),
      if (isChecked)
        h(
          'svg',
          [.text('className', 'mark'), .text('viewBox', '0 0 8 8')],
          [
            h('path', [.text('d', 'M1 4l2 2 4-4')], []),
          ],
        )
      else
        null,
    ]);
  }
}

final _ghost = ComponentType<void>.function((_) => null);
final _allGroups = List.generate(7, (group) => group);

Cleanup? _trace(DomNode? list) {
  record(list != null ? 'list attached' : 'list detached');
  return null;
}

/// Keyed fragments of zero to three nodes, sampled and reordered by a click.
final groups = ComponentType<void>.function((_) {
  final (order, setOrder) = useState(_allGroups);
  return h('dl', [], [
    h(
      'button',
      [
        .text('type', 'button'),
        .text('id', 'mix'),
        .on('onClick', (_) => setOrder((_) => sample(_allGroups, 2))),
      ],
      [Text('mix')],
    ),
    Children([
      for (final group in order)
        fragment([
          group % 4 == 1 ? _ghost(null) : h('dt', [], [Text('term $group')]),
          group % 3 == 0 ? null : h('dd', [], [Text('text $group')]),
          group.isEven ? Text('($group)') : null,
        ], key: IdKey(group)),
    ]),
    h(
      'hr',
      [],
      [],
      ref: .callback((_) {
        record('rule after ${order.length}');
        return () => record('no rule after ${order.length}');
      }),
    ),
  ], ref: const .callback(_trace));
});

typedef BoundaryProps = ({Child child});

final boundary = ComponentType<BoundaryProps>(_Boundary.new);

final class _Boundary extends Component<BoundaryProps, String?>
    implements DerivesStateFromError<String?>, DidCatch {
  _Boundary(BoundaryProps props) : super(props, null);

  @override
  String? getDerivedStateFromError(String? state, Object error) => '$error';

  @override
  void componentDidCatch(Object error) => record('caught $error');

  @override
  Child render() => switch (state) {
    null => props.child,
    final error => h(
      'p',
      [.text('role', 'alert')],
      [
        Text(error),
        h(
          'button',
          [
            .text('type', 'button'),
            .text('className', 'retry'),
            .on('onClick', (_) => setState((_) => null)),
          ],
          [Text('retry')],
        ),
      ],
    ),
  };
}

enum FuseKind { render, layout, effect }

final class FuseException implements Exception {
  FuseException(this.kind);
  final FuseKind kind;

  @override
  String toString() => '${kind.name} fuse';
}

typedef FuseProps = ({FuseKind kind});

/// Throws on its third click: in the render, the layout effect or the effect.
final fuse = ComponentType<FuseProps>.function((props) {
  final (:kind) = props;
  final (heat, setHeat) = useState(0);
  void blow(FuseKind at) {
    if (at == kind && heat == 2) throw FuseException(kind);
  }

  blow(.render);
  useLayoutEffect(() {
    blow(.layout);
    return null;
  }, [heat]);
  useEffect(() {
    blow(.effect);
    return null;
  }, [heat]);
  return h(
    'button',
    [
      .text('type', 'button'),
      .text('className', 'fuse'),
      .on('onClick', (_) => setHeat((value) => value + 1)),
    ],
    [Text('${kind.name} $heat')],
  );
});
