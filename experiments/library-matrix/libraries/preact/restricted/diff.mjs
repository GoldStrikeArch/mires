import { BaseComponent, getDomSibling } from './component.mjs';
import {
	COMPONENT_DIRTY,
	COMPONENT_FORCE,
	COMPONENT_PENDING_ERROR,
	COMPONENT_PROCESSING_EXCEPTION,
	EMPTY_ARR,
	EMPTY_OBJ,
	NULL,
	SVG_NAMESPACE,
	UNDEFINED,
	VNODE_MARKER,
	XHTML_NAMESPACE
} from './constants.mjs';
import { Fragment } from './create-element.mjs';
import options from './options.mjs';
import { assign, removeNode } from './util.mjs';
import { diffChildren } from './children.mjs';
import { setProperty } from './props.mjs';

export function diff(
	parentDom,
	newVNode,
	oldVNode,
	globalContext,
	namespace,
	commitQueue,
	oldDom,
	refQueue
) {
	let tmp,
		newType = newVNode.type;

	if (newVNode.constructor !== VNODE_MARKER) return NULL;

	if ((tmp = options._diff)) tmp(newVNode);

	outer: if (typeof newType == 'function') {
		let oldCommitQueueLength = commitQueue.length;
		try {
			let c,
				oldProps,
				oldState,
				newProps = newVNode.props;
			const isClassComponent = (tmp = newType.prototype) && tmp.render;

			if ((c = oldVNode._component)) {
				newVNode._component = c;
				if (c._bits & COMPONENT_PENDING_ERROR) {
					c._bits |= COMPONENT_PROCESSING_EXCEPTION;
				}
			} else {
				if (isClassComponent) {
					newVNode._component = c = new newType(newProps, globalContext); // eslint-disable-line new-cap
				} else {
					newVNode._component = c = new BaseComponent(
						newProps,
						globalContext
					);

					c.constructor = newType;
					c.render = doRender;
				}

				if (!c.state) c.state = {};
				c._globalContext = globalContext;
				c._bits |= COMPONENT_DIRTY;
				c._renderCallbacks = [];
				c._stateCallbacks = [];
			}

			if (isClassComponent) {
				if (!c._nextState) c._nextState = c.state;
			}

			oldProps = c.props;
			oldState = c.state;
			c._vnode = newVNode;

			if (!oldVNode._component) {
				if (isClassComponent && c.componentDidMount) {
					c._renderCallbacks.push(c.componentDidMount);
				}
			} else {
				if (
					(newVNode._original == oldVNode._original &&
						!(c._bits & COMPONENT_DIRTY)) ||
					(!(c._bits & COMPONENT_FORCE) &&
						c.shouldComponentUpdate &&
						c.shouldComponentUpdate(
							newProps,
							c._nextState,
							globalContext
						) === false)
				) {
					if (newVNode._original != oldVNode._original) {
						c.props = newProps;
						c.state = c._nextState;
						c._bits &= ~COMPONENT_DIRTY;
					}

					newVNode._dom = oldVNode._dom;
					newVNode._children = oldVNode._children;
					newVNode._children.some(vnode => {
						if (vnode) vnode._parent = newVNode;
					});

					EMPTY_ARR.push.apply(c._renderCallbacks, c._stateCallbacks);
					c._stateCallbacks = [];

					if (c._renderCallbacks.length) {
						commitQueue.push(c);
					}

					oldDom = getDomSibling(oldVNode);

					break outer;
				}

				if (isClassComponent && c.componentDidUpdate) {
					c._renderCallbacks.push(() => {
						c.componentDidUpdate(oldProps, oldState);
					});
				}
			}

			c.context = globalContext;
			c.props = newProps;
			c._parentDom = parentDom;
			c._bits &= ~COMPONENT_FORCE;

			const renderHook = options._render;
			let remaining = isClassComponent ? 1 : 25;
			do {
				c._bits &= ~COMPONENT_DIRTY;
				if (renderHook) renderHook(newVNode);
				tmp = c.render(c.props, (c.state = c._nextState), c.context);
			} while (c._bits & COMPONENT_DIRTY && --remaining);

			if (isClassComponent) {
				EMPTY_ARR.push.apply(c._renderCallbacks, c._stateCallbacks);
				c._stateCallbacks = [];
			}

			c.state = c._nextState;

			if (c.getChildContext) {
				globalContext = assign({}, globalContext, c.getChildContext());
			}

			const renderResult =
				tmp && tmp.type === Fragment && tmp.key == NULL
					? tmp.props.children
					: tmp;

			oldDom = diffChildren(
				parentDom,
				renderResult,
				newVNode,
				oldVNode,
				globalContext,
				namespace,
				commitQueue,
				oldDom,
				refQueue
			);

			if (c._renderCallbacks.length) {
				commitQueue.push(c);
			}

			if (c._bits & COMPONENT_PROCESSING_EXCEPTION) {
				c._bits &= ~(COMPONENT_PROCESSING_EXCEPTION | COMPONENT_PENDING_ERROR);
			}
		} catch (e) {
			commitQueue.length = oldCommitQueueLength;
			newVNode._original = NULL;
			newVNode._dom = oldVNode._dom;

			if (!newVNode._children) {
				newVNode._children = oldVNode._children || [];
			}
			newVNode._children.some(vnode => {
				if (vnode) vnode._parent = newVNode;
			});

			markAsForce(newVNode);
			if ((tmp = oldVNode._component) && tmp._vnode != newVNode) {
				(newVNode._component = tmp)._vnode = newVNode;
			}
			options._catchError(e, newVNode, oldVNode);
		}
	} else {
		oldDom = newVNode._dom = diffElementNodes(
			oldVNode._dom,
			newVNode,
			oldVNode,
			globalContext,
			namespace,
			commitQueue,
			refQueue,
			parentDom
		);
	}

	if ((tmp = options.diffed)) tmp(newVNode);

	return oldDom;
}

function markAsForce(vnode) {
	if (vnode) {
		if (vnode._component) vnode._component._bits |= COMPONENT_FORCE;
		if (vnode._children) vnode._children.some(markAsForce);
	}
}

export function commitRoot(commitQueue, root, refQueue) {
	for (let i = 0; i < refQueue.length; ) {
		applyRef(refQueue[i++], refQueue[i++], refQueue[i++]);
	}

	if (options._commit) options._commit(root, commitQueue);

	commitQueue.some(c => {
		try {
			commitQueue = c._renderCallbacks;
			c._renderCallbacks = [];
			commitQueue.some(cb => {
				cb.call(c);
			});
		} catch (e) {
			options._catchError(e, c._vnode);
		}
	});
}

function diffElementNodes(
	dom,
	newVNode,
	oldVNode,
	globalContext,
	namespace,
	commitQueue,
	refQueue,
	parentDom
) {
	let oldProps = oldVNode.props || EMPTY_OBJ;
	const newProps = newVNode.props;
	const nodeType = newVNode.type;
	let i;
	let newChildren;
	let value;
	let inputValue;
	let checked;

	if (nodeType == 'svg') namespace = SVG_NAMESPACE;
	else if (!namespace) namespace = XHTML_NAMESPACE;

	if (!dom) {
		const doc = parentDom.ownerDocument || document;
		if (!nodeType) {
			return doc.createTextNode(newProps);
		}

		dom = doc.createElementNS(
			namespace,
			nodeType,
			parentDom
		);
	}

	if (!nodeType) {
		if (oldProps !== newProps) {
			dom.data = newProps;
		}
	} else {
		for (i in oldProps) {
			value = oldProps[i];
			if (i != 'children' && !(i in newProps)) {
				setProperty(dom, i, NULL, value, namespace);
			}
		}

		for (i in newProps) {
			value = newProps[i];
			if (i == 'children') {
				newChildren = value;
			} else if (i == 'value') {
				inputValue = value;
			} else if (i == 'checked') {
				checked = value;
			} else if (oldProps[i] !== value) {
				setProperty(dom, i, value, oldProps[i], namespace);
			}
		}

		diffChildren(
			dom,
			newChildren,
			newVNode,
			oldVNode,
			globalContext,
			namespace,
			commitQueue,
			oldVNode._children && getDomSibling(oldVNode, 0),
			refQueue
		);

		i = 'value';
		if (inputValue != UNDEFINED && inputValue !== dom[i]) {
			setProperty(dom, i, inputValue, oldProps[i], namespace);
		}

		i = 'checked';
		if (checked != UNDEFINED && checked != dom[i]) {
			setProperty(dom, i, checked, oldProps[i], namespace);
		}
	}

	return dom;
}

export function applyRef(ref, value, vnode, owner) {
	try {
		if (typeof ref == 'function') {
			if (value) value._refCleanup = ref(value) || 1;
			else if (
				owner &&
				(owner = owner._component || owner._dom) &&
				(value = owner._refCleanup)
			) {
				owner._refCleanup = NULL;
				if (typeof value == 'function') value();
				else ref(NULL);
			}
		} else ref.current = value;
	} catch (e) {
		options._catchError(e, vnode);
	}
}

export function unmount(vnode, parentVNode, skipRemove) {
	let r;
	if (options.unmount) options.unmount(vnode);

	if ((r = vnode.ref) && (!r.current || r.current == vnode._dom)) {
		applyRef(r, NULL, parentVNode, vnode);
	}

	if ((r = vnode._component)) {
		if (r.componentWillUnmount) {
			try {
				r.componentWillUnmount();
			} catch (e) {
				options._catchError(e, parentVNode);
			}
		}

		r._parentDom = r._globalContext = NULL;
	}

	if ((r = vnode._children)) {
		for (let i = 0; i < r.length; i++) {
			if (r[i]) {
				unmount(
					r[i],
					parentVNode,
					typeof vnode.type == 'function' ? skipRemove : true
				);
			}
		}
	}

	if (!skipRemove) removeNode(vnode._dom);

	vnode._dom = vnode._component = vnode._parent = NULL;
}

function doRender(props, state, context) {
	return this.constructor(props, context);
}
