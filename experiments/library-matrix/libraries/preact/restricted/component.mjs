import {
	COMPONENT_DIRTY,
	COMPONENT_FORCE,
	NULL,
	VNODE_MARKER
} from './constants.mjs';
import { Fragment } from './create-element.mjs';
import { commitRoot, diff } from './diff.mjs';
import options from './options.mjs';
import { assign } from './util.mjs';

export function BaseComponent(props, context) {
	this.props = props;
	this.context = context;
	this._bits = 0;
}

BaseComponent.prototype.setState = function (update, callback) {
	let s = this._nextState;
	if (!s || s == this.state) {
		s = this._nextState = assign({}, this.state);
	}

	if (typeof update == 'function') {
		update = update(assign({}, s), this.props);
	}

	if (update) {
		assign(s, update);
	} else {
		return;
	}

	if (this._vnode) {
		if (callback) {
			this._stateCallbacks.push(callback);
		}
		enqueueRender(this);
	}
};

BaseComponent.prototype.forceUpdate = function (callback) {
	if (this._vnode) {
		this._bits |= COMPONENT_FORCE;
		if (callback) this._renderCallbacks.push(callback);
		enqueueRender(this);
	}
};

BaseComponent.prototype.render = Fragment;

export function getDomSibling(vnode, childIndex) {
	if (childIndex != NULL) {
		let sibling;
		for (; childIndex < vnode._children.length; childIndex++) {
			sibling = vnode._children[childIndex];

			if (sibling && sibling._dom) {
				return sibling._dom;
			}
		}

		if (typeof vnode.type != 'function') return NULL;
	}
	return vnode._parent && getDomSibling(vnode._parent, vnode._index + 1);
}

const rerenderQueue = [];

/*
 * The value of `Component.debounce` must asynchronously invoke the passed in callback. It is
 * important that contributors to Preact can consistently reason about what calls to `setState`, etc.
 * do, and when their effects will be applied. See the links below for some further reading on designing
 * asynchronous APIs.
 * * [Designing APIs for Asynchrony](https://blog.izs.me/2013/08/designing-apis-for-asynchrony)
 * * [Callbacks synchronous and asynchronous](https://blog.ometer.com/2011/07/24/callbacks-synchronous-and-asynchronous/)
 */

let prevDebounce,
	rerenderCount = 0;

export function resetRenderCount() {
	rerenderCount = 0;
}

export function enqueueRender(c) {
	if (
		(!(c._bits & COMPONENT_DIRTY) &&
			((c._bits |= COMPONENT_DIRTY),
			rerenderQueue.push(c),
			!rerenderCount++)) ||
		prevDebounce != options.debounceRendering
	) {
		prevDebounce = options.debounceRendering;
		(prevDebounce || queueMicrotask)(process);
	}
}

const depthSort = (a, b) => a._vnode._depth - b._vnode._depth;

function process() {
	try {
		let c,
			l = 1,
			oldVNode,
			newVNode,
			oldDom,
			parentDom,
			commitQueue,
			refQueue;

		while (rerenderQueue.length) {
			if (options._flushEffects) options._flushEffects();

			if (rerenderQueue.length > l) {
				rerenderQueue.sort(depthSort);
			}

			c = rerenderQueue.shift();
			l = rerenderQueue.length;

			if (c && c._bits & COMPONENT_DIRTY && (parentDom = c._parentDom)) {
				oldVNode = c._vnode;
				oldDom = oldVNode._dom;
				commitQueue = [];
				refQueue = [];
				newVNode = assign({ constructor: VNODE_MARKER }, oldVNode);
				newVNode._original = oldVNode._original + 1;
				if (options.vnode) options.vnode(newVNode);

				diff(
					parentDom,
					newVNode,
					oldVNode,
					c._globalContext,
					parentDom.namespaceURI,
					commitQueue,
					oldDom || getDomSibling(oldVNode),
					refQueue
				);

				newVNode._original = oldVNode._original;
				newVNode._parent._children[newVNode._index] = newVNode;
				commitRoot(commitQueue, newVNode, refQueue);
				oldVNode._parent = oldVNode._dom = NULL;

				if (newVNode._dom != oldDom) {
					while (
						(newVNode = newVNode._parent) &&
						newVNode._component
					) {
						newVNode._dom = NULL;
						newVNode._children.some(
							child => child && (newVNode._dom = child._dom)
						);
					}
				}
			}
		}
	} finally {
		if ((rerenderCount = rerenderQueue.length)) {
			(prevDebounce || queueMicrotask)(process);
		}
	}
}
