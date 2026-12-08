export const Fragment = Symbol.for("react.fragment");
const REACT_ELEMENT_TYPE = Symbol.for("react.transitional.element");

function createElementInternal(type, props, key) {
  return {
    $$typeof: REACT_ELEMENT_TYPE,
    type,
    key: key !== undefined && key !== null ? String(key) : null,
    props: props ?? {},
  };
}

export function jsx(type, props, key) {
  return createElementInternal(type, props, key);
}

export function jsxs(type, props, key) {
  return createElementInternal(type, props, key);
}
