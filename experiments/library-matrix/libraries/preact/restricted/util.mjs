import { EMPTY_ARR } from './constants.mjs';

export const isArray = Array.isArray;
export const slice = EMPTY_ARR.slice;
export const assign = Object.assign;

export function removeNode(node) {
	if (node && node.parentNode) node.remove();
}
