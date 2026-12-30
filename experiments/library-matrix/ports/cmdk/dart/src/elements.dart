/// The host elements of cmdk and of the application.
library;

import 'dart:js_interop';

import 'menu.dart' show MenuIds;
import 'page.dart';
import 'react.dart';

/// Props of a host element. A call compiles to an object literal with the properties it names, in the
/// order of the declaration, which is the order in which React writes the attributes.
extension type _Html._(JSObject _) implements JSObject {
  external factory _Html({JSAny? children});
  external factory _Html.root({
    int tabIndex,
    String className,
    @JS('cmdk-root') String marker,
    JSFunction onKeyDown,
    JSAny? children,
  });
  external factory _Html.label({
    @JS('cmdk-label') String marker,
    String htmlFor,
    String id,
    _Style style,
    JSAny? children,
  });
  external factory _Html.item({
    ElementRef ref,
    String id,
    @JS('cmdk-item') String marker,
    String role,
    @JS('aria-disabled') bool ariaDisabled,
    @JS('aria-selected') bool ariaSelected,
    @JS('data-disabled') bool dataDisabled,
    @JS('data-selected') bool dataSelected,
    JSFunction? onPointerMove,
    JSFunction? onClick,
    JSAny? children,
  });
  external factory _Html.group({
    ElementRef ref,
    String className,
    @JS('cmdk-group') String marker,
    String role,
    bool? hidden,
    JSAny? children,
  });
  external factory _Html.groupHeading({
    ElementRef ref,
    @JS('cmdk-group-heading') String marker,
    @JS('aria-hidden') bool ariaHidden,
    String id,
    JSAny? children,
  });
  external factory _Html.groupItems({
    @JS('cmdk-group-items') String marker,
    String role,
    @JS('aria-labelledby') String? labelledBy,
    JSAny? children,
  });
  external factory _Html.separator({@JS('cmdk-separator') String marker, String role});
  external factory _Html.input({
    bool autoFocus,
    String placeholder,
    @JS('cmdk-input') String marker,
    String autoComplete,
    String autoCorrect,
    bool spellCheck,
    @JS('aria-autocomplete') String ariaAutocomplete,
    String role,
    @JS('aria-expanded') bool ariaExpanded,
    @JS('aria-controls') String ariaControls,
    @JS('aria-labelledby') String labelledBy,
    @JS('aria-activedescendant') String? active,
    String id,
    String type,
    String value,
    JSFunction onChange,
  });
  external factory _Html.list({
    ElementRef ref,
    _Style style,
    @JS('cmdk-list') String marker,
    String role,
    int tabIndex,
    @JS('aria-activedescendant') String? active,
    @JS('aria-label') String label,
    String id,
    JSAny? children,
  });
  external factory _Html.listSizer({JSFunction ref, @JS('cmdk-list-sizer') String marker, JSAny? children});
  external factory _Html.empty({
    String className,
    @JS('cmdk-empty') String marker,
    String role,
    JSAny? children,
  });
}

extension type _Style._(JSObject _) implements JSObject {
  external factory _Style.scrolling({String maxHeight, String overflow});
  external factory _Style.hidden({
    String position,
    String width,
    String height,
    String padding,
    String margin,
    String overflow,
    String clip,
    String whiteSpace,
    String borderWidth,
  });
}

@JS('Object.assign')
external JSObject _assign(JSObject target, JSObject props);

/// @radix-ui/react-primitive: a component around each element, which copies its props.
JSFunction _primitive(String tag) => ((JSObject props) => jsx(tag.toJS, _assign(JSObject(), props))).toJS;

final _div = _primitive('div');
final _input = _primitive('input');

Node _host(String tag, _Html props) => jsx(tag.toJS, props);

final _hiddenStyle = _Style.hidden(
  position: 'absolute',
  width: '1px',
  height: '1px',
  padding: '0',
  margin: '-1px',
  overflow: 'hidden',
  clip: 'rect(0, 0, 0, 0)',
  whiteSpace: 'nowrap',
  borderWidth: '0',
);

Node rootElement({
  required String className,
  required void Function(KeyEvent) onKeyDown,
  required String label,
  required MenuIds ids,
  required Node child,
}) {
  final labelElement = _Html.label(
    marker: '',
    htmlFor: ids.input,
    id: ids.label,
    style: _hiddenStyle,
    children: label.toJS,
  );
  return jsxs(
    _div,
    _Html.root(
      tabIndex: -1,
      className: className,
      marker: '',
      onKeyDown: onKeyDown.toJS,
      children: [_host('label', labelElement), child].toJS,
    ),
  );
}

Node itemElement({
  required ElementRef ref,
  required String id,
  required bool disabled,
  required bool selected,
  required void Function()? onPointerMove,
  required void Function()? onClick,
  required Node child,
}) => jsx(
  _div,
  _Html.item(
    ref: ref,
    id: id,
    marker: '',
    role: 'option',
    ariaDisabled: disabled,
    ariaSelected: selected,
    dataDisabled: disabled,
    dataSelected: selected,
    onPointerMove: onPointerMove?.toJS,
    onClick: onClick?.toJS,
    children: child,
  ),
);

Node groupElement({
  required ElementRef ref,
  required String className,
  required bool hidden,
  required Node heading,
  required Node items,
}) => jsxs(
  _div,
  _Html.group(
    ref: ref,
    className: className,
    marker: '',
    role: 'presentation',
    hidden: hidden ? true : null,
    children: [heading, items].toJS,
  ),
);

Node groupHeading({required ElementRef ref, required String id, required Node child}) =>
    _host('div', _Html.groupHeading(ref: ref, marker: '', ariaHidden: true, id: id, children: child));

Node groupItems({required String? labelledBy, required Node child}) =>
    _host('div', _Html.groupItems(marker: '', role: 'group', labelledBy: labelledBy, children: child));

Node separatorElement() => jsx(_div, _Html.separator(marker: '', role: 'separator'));

Node inputElement({
  required bool autoFocus,
  required String placeholder,
  required MenuIds ids,
  required String? active,
  required String value,
  required void Function(ChangeEvent) onChange,
}) => jsx(
  _input,
  _Html.input(
    autoFocus: autoFocus,
    placeholder: placeholder,
    marker: '',
    autoComplete: 'off',
    autoCorrect: 'off',
    spellCheck: false,
    ariaAutocomplete: 'list',
    role: 'combobox',
    ariaExpanded: true,
    ariaControls: ids.list,
    labelledBy: ids.label,
    active: active,
    id: ids.input,
    type: 'text',
    value: value,
    onChange: onChange.toJS,
  ),
);

Node listElement({
  required ElementRef ref,
  required String maxHeight,
  required String? active,
  required String id,
  required Node child,
}) => jsx(
  _div,
  _Html.list(
    ref: ref,
    style: _Style.scrolling(maxHeight: maxHeight, overflow: 'auto'),
    marker: '',
    role: 'listbox',
    tabIndex: -1,
    active: active,
    label: 'Suggestions',
    id: id,
    children: child,
  ),
);

/// [onRef] is a new function in every render, as in the original, so that React sets it again.
Node listSizer({required void Function(Element?) onRef, required Node child}) =>
    _host('div', _Html.listSizer(ref: onRef.toJS, marker: '', children: child));

Node emptyElement({required String className, required Node child}) =>
    jsx(_div, _Html.empty(className: className, marker: '', role: 'presentation', children: child));

// The application's own elements

Node fragment(List<Node> children) => jsxs(fragmentType, _Html(children: children.toJS));
Node span(String text) => _host('span', _Html(children: text.toJS));
Node kbd(String text) => _host('kbd', _Html(children: text.toJS));
Node strong(String text) => _host('strong', _Html(children: text.toJS));
Node footer(String text) => _host('footer', _Html(children: text.toJS));
