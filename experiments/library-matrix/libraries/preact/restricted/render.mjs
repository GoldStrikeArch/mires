import { EMPTY_OBJ } from './constants.mjs';
import { commitRoot, diff } from './diff.mjs';
import { createVNode, Fragment } from './create-element.mjs';
import options from './options.mjs';

export function render(vnode, parentDom) {
	if (options._root) options._root(vnode, parentDom);
	let oldVNode = parentDom._children;
	parentDom._children = createVNode(Fragment, { children: [vnode] });
	let commitQueue = [],
		refQueue = [];
	diff(
		parentDom,
		parentDom._children,
		oldVNode || EMPTY_OBJ,
		EMPTY_OBJ,
		parentDom.namespaceURI,
		commitQueue,
		oldVNode ? oldVNode._dom : parentDom.firstChild,
		refQueue
	);
	commitRoot(commitQueue, parentDom._children, refQueue);
	parentDom._children.props.children = null;
}
