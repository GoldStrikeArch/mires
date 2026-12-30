// Vnode._flags
export const INSERT_VNODE = 1 << 2;
export const MATCHED = 1 << 1;

export const COMPONENT_PROCESSING_EXCEPTION = 1 << 0;
export const COMPONENT_PENDING_ERROR = 1 << 1;
export const COMPONENT_FORCE = 1 << 2;
export const COMPONENT_DIRTY = 1 << 3;

export const SVG_NAMESPACE = 'http://www.w3.org/2000/svg';
export const XHTML_NAMESPACE = 'http://www.w3.org/1999/xhtml';

export const NULL = null;
export const UNDEFINED = undefined;
export const VNODE_MARKER = Symbol.for('pv');
export const EMPTY_OBJ = ({});
export const EMPTY_ARR = [];

export const LIS_CANDIDATE = 1 << 4;
