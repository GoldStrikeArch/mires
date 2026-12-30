import 'diff.dart';
import 'dom.dart';
import 'options.dart';
import 'vnode.dart';

/// render.js: a container and what was rendered into it last.
final class Root {
  Root(this._container);
  final DomNode _container;
  VNode? _current;

  void render(Child? child) {
    Options.root?.call(child, _container);
    final old = _current;
    final root = _current = VNode(FragmentElement(Children([child])));
    final commit = Commit();
    final oldDom = old == null ? _container.firstChild : old.dom;
    diff(_container, root, old, const {}, _container.namespace, commit, oldDom);
    commit.run(root);
  }
}
