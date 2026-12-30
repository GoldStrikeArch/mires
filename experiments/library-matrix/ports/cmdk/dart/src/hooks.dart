/// The hooks and the root component of cmdk around the menu of menu.dart.
library;

import 'dart:js_interop';

import 'elements.dart';
import 'menu.dart';
import 'react.dart';

/// Keeps the value of the latest committed render.
Ref<T> useAsRef<T>(T value) {
  final latest = useRef(value);
  useLayoutEffect(() {
    latest.current = value;
    return null;
  });
  return latest;
}

/// @radix-ui/react-id
String useRadixId() => 'radix-${useId()}';

final menuContext = createContext<Menu>();

Menu useMenu() => useContext(menuContext) ?? (throw StateError('a part of a command menu needs a root'));

/// Runs [select] against the state of the menu. React compares the results, so they are plain values.
T useCommandState<T>(T Function(MenuState) select) {
  final menu = useMenu();
  return useSyncExternalStore(menu.subscribe, () => select(menu.state));
}

/// Tells the menu the value of an item or a group: [text], else the rendered text of [source].
Ref<String?> useValue(
  String id,
  ElementRef element, {
  required String? text,
  required ElementRef source,
  List<String> keywords = const [],
}) {
  final current = useRef<String?>(null);
  final menu = useMenu();
  useLayoutEffect(() {
    final value = text?.trim() ?? source.current?.textContent.trim() ?? current.current;
    menu.setText(id, value, [for (final keyword in keywords) keyword.trim()]);
    // A group without a heading has no value, which upstream writes as "undefined".
    element.current?.setAttribute(valueAttribute, value ?? 'undefined');
    current.current = value;
    return null;
  });
  return current;
}

typedef RootProps = ({String label, String className, MenuOptions options, List<Node> children});

final commandRoot = Component<RootProps>((props) {
  final (:label, :className, :options, :children) = props;
  final ids = (list: useRadixId(), label: useRadixId(), input: useRadixId());
  final (scheduled, reschedule) = useState(Object.new);
  final created = useRef<Menu?>(null);
  final menu = created.current ??= Menu(options, ids, () => reschedule((_) => Object()));

  useLayoutEffect(() {
    menu.options = options;
    return null;
  });
  useLayoutEffect(() {
    menu.runTasks();
    return null;
  }, [scheduled]);
  useLayoutEffect(() {
    if (options.value case final value?) {
      menu.state.value = value.trim();
      menu.emit();
    }
    return null;
  }, [options.value]);
  useLayoutEffect(() {
    menu.scheduleFirstScroll();
    return null;
  }, const []);

  return rootElement(
    className: className,
    onKeyDown: menu.onKeyDown,
    label: label,
    ids: ids,
    child: menuContext.provide(menu, children.toJS),
  );
});
