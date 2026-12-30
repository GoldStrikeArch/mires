import 'component.dart';
import 'dom.dart';
import 'vnode.dart';

typedef Flush = void Function();

/// options.js: the hooks through which `CurrentHooks` and the driver extend the renderer.
abstract final class Options {
  static void Function(VNode vnode)? vnode;
  static void Function(Child? child, DomNode container)? root;
  static void Function(VNode vnode)? diff;
  static void Function(VNode vnode)? render;
  static void Function(VNode vnode)? diffed;
  static void Function(VNode root, List<AnyComponent> components)? commit;
  static void Function(VNode vnode)? unmount;
  static void Function()? flushEffects;
  static DomEvent Function(DomEvent event)? event;
  static void Function(Object error, VNode? parent) catchError = defaultCatchError;
  static void Function(Flush flush) debounceRendering = (flush) => flush();
  static void Function(Flush flush) requestAnimationFrame = (flush) => flush();
}
