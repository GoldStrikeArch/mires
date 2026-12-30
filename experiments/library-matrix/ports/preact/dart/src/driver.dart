/// The driver of libraries/preact/app.mjs: it clicks through the app and reports what the DOM shows.
library;

import 'dart:js_interop';
import 'dart:math' as math;

import 'app.dart';
import 'dom.dart';
import 'hooks.dart';
import 'journal.dart';
import 'options.dart';
import 'page.dart';
import 'random.dart';
import 'root.dart';
import 'store.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get rows;
  external int get depth;
  external int get breadth;
  external String get text;
  external int get repeat;
  external JSArray<JSString> get script;
  external bool get detail;
}

/// Synchronous rendering as `act` in preact/test-utils does it: Preact hands over its flushes, the
/// driver runs them once the event has been dispatched.
abstract final class _Scheduler {
  static Flush? _rerender;
  static Flush? _effects;

  static void install() {
    CurrentHooks.install();
    Options.debounceRendering = (flush) => _rerender = flush;
    Options.requestAnimationFrame = (flush) => _effects = flush;
  }

  static void settle() {
    while (true) {
      if (_rerender case final flush?) {
        _rerender = null;
        flush();
      } else if (_effects case final flush?) {
        _effects = null;
        flush();
      } else {
        return;
      }
    }
  }
}

const _sampled = 8;

typedef _Sample = ({PageNode node, String id});

final class _Session {
  _Session(this._input);
  final Input _input;
  late final Random _random = Random(_input.seed);
  final PageNode _host = document.createElement('div') as PageNode;
  late final Root _root = Root(_host);
  final MutationObserver _observer = MutationObserver((() {}).toJS);
  int _mounts = 0;
  final List<JSAny> _out = [];

  void _mount() {
    _mounts++;
    _root.render(
      app((size: _input.rows, depth: _input.depth, breadth: _input.breadth, hint: 'mount $_mounts')),
    );
  }

  void _clickAny(String selector) {
    final nodes = _host.querySelectorAll(selector);
    if (nodes.length > 0) nodes.item(_random.below(nodes.length)).click();
  }

  void _perform(String step) {
    switch (step) {
      case 'select':
        _clickAny('.col-md-4 a');
      case 'remove':
        _clickAny('.col-md-1 a');
      case 'bump' || 'toggle' || 'fuse' || 'retry':
        _clickAny('.$step');
      case 'type':
        final field = _host.querySelector('#text');
        field.value += _input.text;
        field.dispatchEvent(DomEvent('input', DomEventInit(bubbles: true)));
      case 'render':
        _mount();
      case 'remount':
        _root.render(null);
        _mount();
      default:
        _host.querySelector('#$step').click();
    }
  }

  PageNodes get _rows => _host.querySelector('tbody').children;

  List<_Sample> _sampleRows() {
    final rows = _rows;
    return List.generate(math.min(_sampled, rows.length), (i) {
      final node = rows.item(i * rows.length ~/ _sampled);
      return (node: node, id: node.firstChild.textContent);
    });
  }

  void _report(List<_Sample> before) {
    final rows = _rows;
    final length = rows.length;
    final kept = before.where((it) => it.node.isConnected && it.node.firstChild.textContent == it.id).length;
    final line = <JSAny>[
      length.toJS,
      kept.toJS,
      _host.querySelectorAll('.danger').length.toJS,
      journal.length.toJS,
      if (length > 0)
        for (final index in [0, length ~/ 2, length - 1]) rows.item(index).textContent.toJS,
    ];
    _out.add(line.toJS);
    if (_input.detail) {
      _out
        ..add(_host.innerHTML.toJS)
        ..add(_observer.takeRecords().toDart.map(_describe).join(' ').toJS);
    }
  }

  static String _describe(MutationRecord record) {
    final target = record.target;
    return switch (record.type) {
      'childList' => '${target.nodeName}+${record.addedNodes.length}-${record.removedNodes.length}',
      'attributes' => '${target.nodeName}@${record.attributeName}',
      _ => '~${target.data}',
    };
  }

  void _play() {
    _mount();
    _Scheduler.settle();
    _report(const []);
    final script = [for (final step in _input.script.toDart) step.toDart];
    for (var repeat = 0; repeat < _input.repeat; repeat++) {
      for (final step in script) {
        final before = _sampleRows();
        _perform(step);
        _Scheduler.settle();
        _report(before);
      }
    }
    _out.add(hashText(0, _host.innerHTML).toJS);
  }

  JSArray<JSAny> run() {
    (document.body as PageNode).appendChild(_host);
    if (_input.detail) {
      _observer.observe(
        _host,
        ObserverInit(attributes: true, characterData: true, childList: true, subtree: true),
      );
    }
    try {
      _play();
    } finally {
      _root.render(null);
      _Scheduler.settle();
      _observer.disconnect();
      _host.remove();
    }
    _out.add([_host.childNodes.length.toJS, journal.length.toJS, journal.fold(0, hashText).toJS].toJS);
    if (_input.detail) _out.add([for (final entry in journal) entry.toJS].toJS);
    return _out.toJS;
  }
}

JSArray<JSAny> run(Input input) {
  seed(input.seed + input.salt, 1 + input.salt);
  journal.clear();
  _Scheduler.install();
  return _Session(input).run();
}
