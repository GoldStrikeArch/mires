// render.js
open Vnode

@get external rootOf: Host.node => nullable<vnode> = "_children"
@set external setRoot: (Host.node, vnode) => unit = "_children"

let render = (child, parentDom) => {
  options.root->Option.forEach(hook => hook(child, parentDom))
  let oldVnode = parentDom->rootOf->Nullable.toOption
  let root = createVnode(Fragment(List([child])))
  parentDom->setRoot(root)
  let commitQueue = []
  let refQueue = []
  Diff.diff(
    parentDom,
    root,
    oldVnode,
    Dict.make(),
    parentDom->Host.namespaceURI->Null.getOr(""),
    commitQueue,
    switch oldVnode {
    | Some(old) => old.dom
    | None => parentDom->Host.firstChild
    },
    refQueue,
  )->ignore
  Diff.commitRoot(commitQueue, root, refQueue)
  // The live children are tracked on `children` after diffing.
  root.kind = Fragment(Empty)
}
