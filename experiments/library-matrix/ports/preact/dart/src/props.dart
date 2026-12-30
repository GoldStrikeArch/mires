/// diff/props.js
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'dom.dart';
import 'options.dart';
import 'vnode.dart';

/// Properties that Preact writes as attributes even when the element has them.
const _attributeNames = {
  'width',
  'height',
  'href',
  'list',
  'form',
  'tabIndex',
  'download',
  'rowSpan',
  'colSpan',
  'role',
  'popover', //
};
final _captureSuffix = RegExp(r'(PointerCapture)$|Capture$', caseSensitive: false);
final _xlinkPrefix = RegExp('xlink(H|:h)');
final _pluralName = RegExp(r'sName$');

/// A logical clock: an event that is still bubbling does not call a listener that an earlier one attached
/// above it.
int _eventClock = 0;
final Map<String, JSFunction> _eventProxies = {};

void setProperty(DomNode dom, String name, Value? value, Value? old, Namespace namespace) {
  if (name == 'style') {
    _setStyles(dom.style, value, old);
  } else if (name.startsWith('on')) {
    _setListener(dom, name, value, old);
  } else if (namespace == .svg) {
    _setAttribute(dom, name.replaceFirst(_xlinkPrefix, 'h').replaceFirst(_pluralName, 's'), value);
  } else if (_attributeNames.contains(name) || !dom.has(name) || !dom.assign(name, _toJs(value) ?? ''.toJS)) {
    _setAttribute(dom, name, value);
  }
}

JSAny? _toJs(Value? value) => switch (value) {
  TextValue(:final text) => text.toJS,
  NumberValue(:final number) => number.toJS,
  FlagValue(:final flag) => flag.toJS,
  StyleValue() || ListenerValue() || null => null,
};

void _setAttribute(DomNode dom, String name, Value? value) {
  switch (value) {
    case ListenerValue():
      return;
    case FlagValue(flag: true) when name == 'popover':
      dom.setAttribute(name, ''.toJS);
    case FlagValue(flag: false) when name.length <= 4 || name[4] != '-':
      dom.removeAttribute(name);
    default:
      if (_toJs(value) case final attribute?) {
        dom.setAttribute(name, attribute);
      } else {
        dom.removeAttribute(name);
      }
  }
}

void _setStyles(CssStyle style, Value? value, Value? old) {
  if (value is TextValue) {
    style.cssText = value.text;
    return;
  }
  if (old is TextValue) style.cssText = '';
  final properties = value is StyleValue ? value.properties : const <String, String?>{};
  final oldProperties = old is StyleValue ? old.properties : const <String, String?>{};
  for (final name in oldProperties.keys) {
    if (!properties.containsKey(name)) _setStyle(style, name, null);
  }
  for (final MapEntry(key: name, value: property) in properties.entries) {
    if (!oldProperties.containsKey(name) || property != oldProperties[name]) _setStyle(style, name, property);
  }
}

void _setStyle(CssStyle style, String name, String? value) {
  if (name.startsWith('-')) {
    style.setProperty(name, value ?? '');
  } else {
    reflectSet(style, name, (value ?? '').toJS);
  }
}

void _setListener(DomNode dom, String name, Value? value, Value? old) {
  final listeners = dom.stateOrNew.listeners;
  var listener = listeners.named(name);
  if (listener == null) listeners.add(listener = Listener(name));
  listener.handler = value is ListenerValue ? value.handler : null;
  if (value is ListenerValue && old is ListenerValue) return;

  final proxy = _eventProxies[name] ??= ((DomEvent event) => _dispatch(name, event)).toJS;
  listener.attached = _eventClock;
  final bubbling = name.replaceFirstMapped(_captureSuffix, (match) => match[1] ?? '');
  final suffix = bubbling.substring(2);
  final event = suffix.codeUnitAt(0) < 'a'.codeUnitAt(0) ? suffix.toLowerCase() : suffix;
  if (listener.handler != null) {
    dom.addEventListener(event, proxy, name != bubbling);
  } else {
    dom.removeEventListener(event, proxy, name != bubbling);
  }
}

void _dispatch(String name, DomEvent event) {
  final listener = event.currentTarget.state?.listeners.named(name);
  if (listener == null) return;
  if (event.dispatched case final dispatched?) {
    if (dispatched < listener.attached) return;
  } else {
    event.dispatched = _eventClock++;
  }
  listener.handler?.call(Options.event?.call(event) ?? event);
}

extension on List<Listener> {
  Listener? named(String name) {
    for (final listener in this) {
      if (listener.name == name) return listener;
    }
    return null;
  }
}
