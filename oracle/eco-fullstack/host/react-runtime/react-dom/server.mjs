import { __renderSSR } from "../react/index.mjs";

const VOID_TAGS = new Set([
  "area",
  "base",
  "br",
  "col",
  "embed",
  "hr",
  "img",
  "input",
  "link",
  "meta",
  "param",
  "source",
  "track",
  "wbr",
]);

const BOOLEAN_ATTRS = new Set([
  "checked",
  "disabled",
  "multiple",
  "readOnly",
  "required",
  "selected",
  "autoFocus",
  "hidden",
]);

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#x27;");
}

function mapAttrName(key) {
  if (key === "className") return "class";
  if (key === "htmlFor") return "for";
  if (key === "readOnly") return "readonly";
  if (key === "tabIndex") return "tabindex";
  return key;
}

function renderHost(tag, props, renderSubtree) {
  let attrs = "";
  for (const [key, val] of Object.entries(props)) {
    if (
      key === "children" ||
      key === "key" ||
      key === "ref" ||
      key.startsWith("on") ||
      val === undefined ||
      val === null ||
      typeof val === "function"
    ) {
      continue;
    }
    const htmlName = mapAttrName(key);
    if (BOOLEAN_ATTRS.has(key)) {
      if (val) {
        attrs += ` ${htmlName}=""`;
      }
      continue;
    }
    if (typeof val === "boolean") {
      if (htmlName.startsWith("aria-") || htmlName.startsWith("data-")) {
        attrs += ` ${htmlName}="${val ? "true" : "false"}"`;
      }
      continue;
    }
    attrs += ` ${htmlName}="${escapeHtml(val)}"`;
  }

  if (VOID_TAGS.has(tag)) {
    return `<${tag}${attrs}/>`;
  }
  const inner = renderSubtree(props.children);
  return `<${tag}${attrs}>${inner}</${tag}>`;
}

export function renderToString(element) {
  return __renderSSR(element, { escapeText: escapeHtml, renderHost });
}

export function renderToStaticMarkup(element) {
  return renderToString(element);
}

export default { renderToString, renderToStaticMarkup };
