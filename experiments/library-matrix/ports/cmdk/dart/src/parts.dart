/// The parts of a command menu: input, list, items, groups, separator and the empty message.
library;

import 'dart:js_interop';

import 'elements.dart';
import 'hooks.dart';
import 'menu.dart';
import 'page.dart';
import 'react.dart';

class _Group {
  const _Group(this.id, {required this.forceMount});

  final String id;
  final bool forceMount;
}

final _groupContext = createContext<_Group>();

/// Whether every item and group shows, whatever its score is.
bool _showsAll(Menu menu, MenuState state, {required bool forceMount}) =>
    forceMount || !menu.options.shouldFilter || state.search.isEmpty;

typedef ItemProps = ({
  String? value,
  List<String> keywords,
  bool disabled,
  void Function(String) onSelect,
  Node child,
});

final commandItem = Component<ItemProps>((props) {
  final (:value, :keywords, :disabled, :onSelect, :child) = props;
  final id = useRadixId();
  final element = useElementRef();
  final group = useContext(_groupContext);
  final menu = useMenu();
  final latestOnSelect = useAsRef(onSelect);
  final forceMount = group?.forceMount ?? false;

  useLayoutEffect(() => forceMount ? null : menu.addItem(id, group?.id), [forceMount]);
  final current = useValue(id, element, text: value ?? textOf(child), source: element, keywords: keywords);

  // Null while nothing is selected, so that every item renders when the selection comes back.
  final selected = useCommandState((state) {
    final selected = state.value;
    return selected == null || selected.isEmpty ? null : selected == current.current;
  });
  final render = useCommandState((state) => _showsAll(menu, state, forceMount: forceMount) || menu.isShown(id));

  void select() => menu.setValue(current.current, scroll: false);
  void choose() {
    select();
    latestOnSelect.current(current.current ?? '');
  }

  useEffect(() {
    final target = element.current;
    if (target == null || disabled) return null;
    final listener = choose.toJS;
    target.addEventListener(selectEvent, listener);
    return () => target.removeEventListener(selectEvent, listener);
  }, [render, onSelect, disabled]);

  if (!render) return null;
  return itemElement(
    ref: element,
    id: id,
    disabled: disabled,
    selected: selected ?? false,
    onPointerMove: disabled || menu.options.disablePointerSelection ? null : select,
    onClick: disabled ? null : choose,
    child: child,
  );
});

typedef GroupProps = ({Node heading, bool forceMount, String className, List<Node> children});

final commandGroup = Component<GroupProps>((props) {
  final (:heading, :forceMount, :className, :children) = props;
  final id = useRadixId();
  final element = useElementRef();
  final headingElement = useElementRef();
  final headingId = useRadixId();
  final menu = useMenu();
  final render = useCommandState(
    (state) => _showsAll(menu, state, forceMount: forceMount) || state.groups.contains(id),
  );

  useLayoutEffect(() => menu.addGroup(id), const []);
  useValue(id, element, text: textOf(heading), source: headingElement);
  final group = useMemo(() => _Group(id, forceMount: forceMount), [forceMount]);

  return groupElement(
    ref: element,
    className: className,
    hidden: !render,
    heading: heading == null ? null : groupHeading(ref: headingElement, id: headingId, child: heading),
    items: groupItems(
      labelledBy: heading == null ? null : headingId,
      child: _groupContext.provide(group, children.toJS),
    ),
  );
});

typedef SeparatorProps = ({bool alwaysRender});

final commandSeparator = Component<SeparatorProps>((props) {
  final render = useCommandState((state) => state.search.isEmpty);
  return props.alwaysRender || render ? separatorElement() : null;
});

typedef InputProps = ({
  String? value,
  void Function(String) onValueChange,
  String placeholder,
  bool autoFocus,
});

final commandInput = Component<InputProps>((props) {
  final (:value, :onValueChange, :placeholder, :autoFocus) = props;
  final menu = useMenu();
  final search = useCommandState((state) => state.search);
  final active = useCommandState((state) => state.selectedItemId);

  useEffect(() {
    if (value != null) menu.setSearch(value);
    return null;
  }, [value]);

  return inputElement(
    autoFocus: autoFocus,
    placeholder: placeholder,
    ids: menu.ids,
    active: active,
    value: value ?? search,
    onChange: (event) {
      if (value == null) menu.setSearch(event.target.value);
      onValueChange(event.target.value);
    },
  );
});

/// Publishes the height of [content] as a style property of [wrapper].
void Function() _observeHeight(Element content, Element wrapper) {
  int? frame;
  void publish() {
    wrapper.style.setProperty('--cmdk-list-height', '${content.offsetHeight.toStringAsFixed(1)}px');
  }

  final observer = ResizeObserver(
    (() {
      frame = requestAnimationFrame(publish.toJS);
    }).toJS,
  )..observe(content);
  return () {
    if (frame case final frame?) cancelAnimationFrame(frame);
    observer.unobserve(content);
  };
}

typedef ListProps = ({String maxHeight, List<Node> children});

final commandList = Component<ListProps>((props) {
  final wrapper = useElementRef();
  final height = useElementRef();
  final active = useCommandState((state) => state.selectedItemId);
  final menu = useMenu();

  useEffect(() {
    if ((height.current, wrapper.current) case (final content?, final wrapper?)) {
      return _observeHeight(content, wrapper);
    }
    return null;
  }, const []);

  return listElement(
    ref: wrapper,
    maxHeight: props.maxHeight,
    active: active,
    id: menu.ids.list,
    child: listSizer(
      onRef: (element) {
        height.current = element;
        menu.list = element;
      },
      child: props.children.toJS,
    ),
  );
});

typedef EmptyProps = ({String className, Node child});

final commandEmpty = Component<EmptyProps>((props) {
  final render = useCommandState((state) => state.count == 0);
  return render ? emptyElement(className: props.className, child: props.child) : null;
});
