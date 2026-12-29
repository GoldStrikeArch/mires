//! Compile-time HTML5, SVG2, MathML, and React 19 event validation for `rsx!`.
//!
//! All tag, attribute, and event tables are sorted ASCII static slices searched via
//! `binary_search` for deterministic, zero-allocation validation on valid inputs. Invalid tags,
//! attributes, or event handlers emit actionable compile errors with Damerau-Levenshtein typo
//! suggestions or per-tag guidance.

use proc_macro2::Span;

/// Element namespace controlling attribute and event validation in `rsx!`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TagNamespace {
    /// Standard HTML5 element (not shared with SVG).
    Html,
    /// Standard SVG2 element (not shared with HTML).
    Svg,
    /// Standard element present in both HTML5 and SVG (`<a>`, `<script>`, `<style>`, `<title>`).
    HtmlOrSvg,
    /// Standard MathML Core element.
    MathMl,
    /// Hyphenated custom Web Component (`<my-widget>`); exempt from tag/attr/event validation.
    CustomElement,
    /// Explicitly escaped intrinsic tag (`<tag:custom>`); exempt from tag/attr/event validation.
    Explicit,
}

/// Standard HTML5 / React 19 `JSX.IntrinsicElements` HTML tags (strictly sorted ASCII).
pub(super) const HTML_TAGS: &[&str] = &[
    "a",
    "abbr",
    "address",
    "area",
    "article",
    "aside",
    "audio",
    "b",
    "base",
    "bdi",
    "bdo",
    "big",
    "blockquote",
    "body",
    "br",
    "button",
    "canvas",
    "caption",
    "center",
    "cite",
    "code",
    "col",
    "colgroup",
    "data",
    "datalist",
    "dd",
    "del",
    "details",
    "dfn",
    "dialog",
    "div",
    "dl",
    "dt",
    "em",
    "embed",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "head",
    "header",
    "hgroup",
    "hr",
    "html",
    "i",
    "iframe",
    "img",
    "input",
    "ins",
    "kbd",
    "keygen",
    "label",
    "legend",
    "li",
    "link",
    "main",
    "map",
    "mark",
    "menu",
    "menuitem",
    "meta",
    "meter",
    "nav",
    "noindex",
    "noscript",
    "object",
    "ol",
    "optgroup",
    "option",
    "output",
    "p",
    "param",
    "picture",
    "pre",
    "progress",
    "q",
    "rp",
    "rt",
    "ruby",
    "s",
    "samp",
    "script",
    "search",
    "section",
    "select",
    "selectedcontent",
    "slot",
    "small",
    "source",
    "span",
    "strong",
    "style",
    "sub",
    "summary",
    "sup",
    "table",
    "tbody",
    "td",
    "template",
    "textarea",
    "tfoot",
    "th",
    "thead",
    "time",
    "title",
    "tr",
    "track",
    "u",
    "ul",
    "var",
    "video",
    "wbr",
    "webview",
];

/// Standard SVG2 / React 19 `JSX.IntrinsicElements` SVG tags (strictly sorted ASCII).
pub(super) const SVG_TAGS: &[&str] = &[
    "a",
    "animate",
    "animateMotion",
    "animateTransform",
    "circle",
    "clipPath",
    "defs",
    "desc",
    "ellipse",
    "feBlend",
    "feColorMatrix",
    "feComponentTransfer",
    "feComposite",
    "feConvolveMatrix",
    "feDiffuseLighting",
    "feDisplacementMap",
    "feDistantLight",
    "feDropShadow",
    "feFlood",
    "feFuncA",
    "feFuncB",
    "feFuncG",
    "feFuncR",
    "feGaussianBlur",
    "feImage",
    "feMerge",
    "feMergeNode",
    "feMorphology",
    "feOffset",
    "fePointLight",
    "feSpecularLighting",
    "feSpotLight",
    "feTile",
    "feTurbulence",
    "filter",
    "foreignObject",
    "g",
    "image",
    "line",
    "linearGradient",
    "marker",
    "mask",
    "metadata",
    "mpath",
    "path",
    "pattern",
    "polygon",
    "polyline",
    "radialGradient",
    "rect",
    "script",
    "set",
    "stop",
    "style",
    "svg",
    "switch",
    "symbol",
    "text",
    "textPath",
    "title",
    "tspan",
    "use",
    "view",
];

/// Standard MathML Core presentation and semantic tags (strictly sorted ASCII).
pub(super) const MATHML_TAGS: &[&str] = &[
    "annotation",
    "maction",
    "math",
    "menclose",
    "merror",
    "mfrac",
    "mi",
    "mmultiscripts",
    "mn",
    "mo",
    "mover",
    "mpadded",
    "mphantom",
    "mprescripts",
    "mroot",
    "mrow",
    "ms",
    "mspace",
    "msqrt",
    "mstyle",
    "msub",
    "msubsup",
    "msup",
    "mtable",
    "mtd",
    "mtext",
    "mtr",
    "munder",
    "munderover",
    "semantics",
];

/// Global HTML attributes and React 19 special props valid on all HTML/SVG/MathML tags
/// (canonical React prop names, strictly sorted ASCII).
pub(super) const GLOBAL_HTML_ATTRS: &[&str] = &[
    "about",
    "accessKey",
    "autoCapitalize",
    "autoCorrect",
    "autoFocus",
    "autoSave",
    "className",
    "color",
    "content",
    "contentEditable",
    "contextMenu",
    "dangerouslySetInnerHTML",
    "datatype",
    "defaultChecked",
    "defaultValue",
    "dir",
    "draggable",
    "elementtiming",
    "enterKeyHint",
    "exportparts",
    "hidden",
    "id",
    "inert",
    "inlist",
    "inputMode",
    "is",
    "itemID",
    "itemId",
    "itemProp",
    "itemRef",
    "itemScope",
    "itemType",
    "lang",
    "nonce",
    "part",
    "popover",
    "popoverTarget",
    "popoverTargetAction",
    "prefix",
    "property",
    "radioGroup",
    "resource",
    "rev",
    "role",
    "security",
    "slot",
    "spellCheck",
    "style",
    "suppressContentEditableWarning",
    "suppressHydrationWarning",
    "tabIndex",
    "title",
    "translate",
    "typeof",
    "unselectable",
    "virtualKeyboardPolicy",
    "vocab",
    "writingSuggestions",
    "xmlLang",
];

/// Tag-specific HTML5 / React 19 `IntrinsicElements` attributes mapped to their valid HTML tags
/// (both attribute keys and per-attribute tag lists are strictly sorted ASCII).
pub(super) const TAG_SPECIFIC_HTML_ATTRS: &[(&str, &[&str])] = &[
    ("abbr", &["td", "th"]),
    ("accept", &["form", "input"]),
    ("accept-charset", &["form"]),
    ("acceptCharset", &["form"]),
    ("action", &["form"]),
    (
        "align",
        &[
            "caption", "col", "colgroup", "hr", "iframe", "img", "table", "tbody", "td", "tfoot",
            "th", "thead", "tr",
        ],
    ),
    ("allow", &["iframe"]),
    ("allowFullScreen", &["iframe", "webview"]),
    ("allowPaymentRequest", &["iframe"]),
    ("allowTransparency", &["iframe"]),
    ("alt", &["area", "img", "input"]),
    ("as", &["link"]),
    ("async", &["script"]),
    ("attributionsrc", &["a", "area", "img", "script"]),
    ("autoComplete", &["form", "input", "select", "textarea"]),
    ("autoPlay", &["audio", "video"]),
    ("blocking", &["link", "script", "style"]),
    ("border", &["table"]),
    ("capture", &["input"]),
    ("cellPadding", &["table"]),
    ("cellSpacing", &["table"]),
    ("challenge", &["keygen"]),
    ("charSet", &["meta", "script"]),
    ("charset", &["meta", "script"]),
    ("checked", &["input"]),
    ("cite", &["blockquote", "del", "ins", "q"]),
    ("classID", &["object"]),
    ("closedby", &["dialog"]),
    ("colSpan", &["td", "th"]),
    ("cols", &["textarea"]),
    ("command", &["button"]),
    ("commandFor", &["button"]),
    ("commandfor", &["button"]),
    ("controls", &["audio", "video"]),
    ("controlsList", &["audio", "video"]),
    ("coords", &["a", "area"]),
    ("credentialless", &["iframe"]),
    ("crossOrigin", &["audio", "img", "link", "script", "video"]),
    ("data", &["object"]),
    ("dateTime", &["del", "ins", "time"]),
    ("decoding", &["img"]),
    ("default", &["track"]),
    ("defer", &["script"]),
    ("dirName", &["input", "textarea"]),
    ("dirname", &["input", "textarea"]),
    ("disablePictureInPicture", &["video"]),
    ("disableRemotePlayback", &["audio", "video"]),
    (
        "disabled",
        &[
            "button", "fieldset", "input", "link", "optgroup", "option", "select", "textarea",
        ],
    ),
    ("download", &["a", "area"]),
    ("encType", &["form"]),
    ("fetchPriority", &["iframe", "img", "link", "script"]),
    (
        "form",
        &[
            "button", "fieldset", "input", "keygen", "label", "meter", "object", "output",
            "select", "textarea",
        ],
    ),
    ("formAction", &["button", "input"]),
    ("formEncType", &["button", "input"]),
    ("formMethod", &["button", "input"]),
    ("formNoValidate", &["button", "input"]),
    ("formTarget", &["button", "input"]),
    ("frameBorder", &["iframe"]),
    ("headers", &["td", "th"]),
    (
        "height",
        &[
            "canvas", "embed", "iframe", "img", "input", "object", "source", "td", "th", "video",
        ],
    ),
    ("high", &["meter"]),
    ("href", &["a", "area", "base", "link", "style"]),
    ("hrefLang", &["a", "area", "link"]),
    ("htmlFor", &["label", "output"]),
    ("http-equiv", &["meta"]),
    ("httpEquiv", &["meta"]),
    ("imageSizes", &["link"]),
    ("imageSrcSet", &["link"]),
    ("integrity", &["link", "script"]),
    ("isMap", &["img"]),
    ("keyParams", &["keygen"]),
    ("keyType", &["keygen"]),
    ("kind", &["track"]),
    ("label", &["optgroup", "option", "track"]),
    ("list", &["input"]),
    ("loading", &["iframe", "img"]),
    ("loop", &["audio", "video"]),
    ("low", &["meter"]),
    ("manifest", &["html"]),
    ("marginHeight", &["iframe"]),
    ("marginWidth", &["iframe"]),
    ("max", &["input", "meter", "progress"]),
    ("maxLength", &["input", "textarea"]),
    ("media", &["a", "area", "link", "meta", "source", "style"]),
    ("mediaGroup", &["audio", "video"]),
    ("method", &["form"]),
    ("min", &["input", "meter"]),
    ("minLength", &["input", "textarea"]),
    ("multiple", &["input", "select"]),
    ("muted", &["audio", "video"]),
    (
        "name",
        &[
            "button", "details", "fieldset", "form", "iframe", "input", "keygen", "map", "meta",
            "object", "output", "param", "select", "slot", "textarea",
        ],
    ),
    ("noModule", &["script"]),
    ("noValidate", &["form"]),
    ("open", &["details", "dialog"]),
    ("optimum", &["meter"]),
    ("pattern", &["input"]),
    ("ping", &["a", "area"]),
    ("placeholder", &["input", "textarea"]),
    ("playsInline", &["video"]),
    ("poster", &["video"]),
    ("precedence", &["link", "style"]),
    ("preload", &["audio", "video"]),
    ("readOnly", &["input", "textarea"]),
    (
        "referrerPolicy",
        &["a", "area", "iframe", "img", "link", "script"],
    ),
    ("rel", &["a", "area", "form", "link"]),
    ("required", &["input", "select", "textarea"]),
    ("results", &["input"]),
    ("reversed", &["ol"]),
    ("rowSpan", &["td", "th"]),
    ("rows", &["textarea"]),
    ("sandbox", &["iframe"]),
    ("scope", &["td", "th"]),
    ("scoped", &["style"]),
    ("scrolling", &["iframe"]),
    ("seamless", &["iframe"]),
    ("selected", &["option"]),
    ("shadowRootClonable", &["template"]),
    ("shadowRootDelegatesFocus", &["template"]),
    ("shadowRootMode", &["template"]),
    ("shadowRootSerializable", &["template"]),
    ("shape", &["a", "area"]),
    ("size", &["input", "select"]),
    ("sizes", &["img", "link", "source"]),
    ("span", &["col", "colgroup"]),
    (
        "src",
        &[
            "audio", "embed", "iframe", "img", "input", "script", "source", "track", "video",
        ],
    ),
    ("srcDoc", &["iframe"]),
    ("srcLang", &["track"]),
    ("srcSet", &["img", "source"]),
    ("start", &["ol"]),
    ("step", &["input"]),
    ("summary", &["table"]),
    ("target", &["a", "area", "base", "form"]),
    (
        "type",
        &[
            "a", "button", "embed", "input", "li", "link", "menu", "object", "ol", "script",
            "source", "style", "ul",
        ],
    ),
    ("useMap", &["img", "object"]),
    (
        "valign",
        &[
            "col", "colgroup", "tbody", "td", "tfoot", "th", "thead", "tr",
        ],
    ),
    (
        "value",
        &[
            "button", "data", "input", "li", "meter", "option", "param", "progress", "select",
            "textarea",
        ],
    ),
    ("webkitdirectory", &["input"]),
    (
        "width",
        &[
            "canvas", "col", "colgroup", "embed", "iframe", "img", "input", "object", "source",
            "table", "td", "th", "video",
        ],
    ),
    ("wmode", &["object"]),
    ("wrap", &["textarea"]),
    ("xmlns", &["html"]),
];

/// Full React 19 `SVGAttributes` camelCase attribute table (strictly sorted ASCII).
pub(super) const SVG_ATTRS: &[&str] = &[
    "accentHeight",
    "accumulate",
    "additive",
    "alignmentBaseline",
    "allowReorder",
    "alphabetic",
    "amplitude",
    "arabicForm",
    "ascent",
    "attributeName",
    "attributeType",
    "autoReverse",
    "azimuth",
    "baseFrequency",
    "baseProfile",
    "baselineShift",
    "bbox",
    "begin",
    "bias",
    "by",
    "calcMode",
    "capHeight",
    "clip",
    "clipPath",
    "clipPathUnits",
    "clipRule",
    "color",
    "colorInterpolation",
    "colorInterpolationFilters",
    "colorProfile",
    "colorRendering",
    "contentScriptType",
    "contentStyleType",
    "crossOrigin",
    "cursor",
    "cx",
    "cy",
    "d",
    "decelerate",
    "descent",
    "diffuseConstant",
    "direction",
    "display",
    "divisor",
    "dominantBaseline",
    "dur",
    "dx",
    "dy",
    "edgeMode",
    "elevation",
    "enableBackground",
    "end",
    "exponent",
    "externalResourcesRequired",
    "fill",
    "fillOpacity",
    "fillRule",
    "filter",
    "filterRes",
    "filterUnits",
    "floodColor",
    "floodOpacity",
    "focusable",
    "fontFamily",
    "fontSize",
    "fontSizeAdjust",
    "fontStretch",
    "fontStyle",
    "fontVariant",
    "fontWeight",
    "format",
    "fr",
    "from",
    "fx",
    "fy",
    "g1",
    "g2",
    "glyphName",
    "glyphOrientationHorizontal",
    "glyphOrientationVertical",
    "glyphRef",
    "gradientTransform",
    "gradientUnits",
    "hanging",
    "height",
    "horizAdvX",
    "horizOriginX",
    "horizOriginY",
    "href",
    "ideographic",
    "imageRendering",
    "in",
    "in2",
    "intercept",
    "isolation",
    "k",
    "k1",
    "k2",
    "k3",
    "k4",
    "kernelMatrix",
    "kernelUnitLength",
    "kerning",
    "keyPoints",
    "keySplines",
    "keyTimes",
    "lengthAdjust",
    "letterSpacing",
    "lightingColor",
    "limitingConeAngle",
    "local",
    "markerEnd",
    "markerHeight",
    "markerMid",
    "markerStart",
    "markerUnits",
    "markerWidth",
    "mask",
    "maskContentUnits",
    "maskType",
    "maskUnits",
    "mathematical",
    "max",
    "media",
    "method",
    "min",
    "mix-blend-mode",
    "mixBlendMode",
    "mode",
    "name",
    "numOctaves",
    "offset",
    "opacity",
    "operator",
    "order",
    "orient",
    "orientation",
    "origin",
    "overflow",
    "overlinePosition",
    "overlineThickness",
    "paintOrder",
    "panose1",
    "path",
    "pathLength",
    "patternContentUnits",
    "patternTransform",
    "patternUnits",
    "pointerEvents",
    "points",
    "pointsAtX",
    "pointsAtY",
    "pointsAtZ",
    "preserveAlpha",
    "preserveAspectRatio",
    "primitiveUnits",
    "r",
    "radius",
    "refX",
    "refY",
    "renderingIntent",
    "repeatCount",
    "repeatDur",
    "requiredExtensions",
    "requiredFeatures",
    "restart",
    "result",
    "rotate",
    "rx",
    "ry",
    "scale",
    "seed",
    "shapeRendering",
    "slope",
    "spacing",
    "specularConstant",
    "specularExponent",
    "speed",
    "spreadMethod",
    "startOffset",
    "stdDeviation",
    "stemh",
    "stemv",
    "stitchTiles",
    "stopColor",
    "stopOpacity",
    "strikethroughPosition",
    "strikethroughThickness",
    "string",
    "stroke",
    "strokeDasharray",
    "strokeDashoffset",
    "strokeLinecap",
    "strokeLinejoin",
    "strokeMiterlimit",
    "strokeOpacity",
    "strokeWidth",
    "surfaceScale",
    "systemLanguage",
    "tableValues",
    "target",
    "targetX",
    "targetY",
    "textAnchor",
    "textDecoration",
    "textLength",
    "textRendering",
    "to",
    "transform",
    "transform-box",
    "transformBox",
    "transformOrigin",
    "type",
    "u1",
    "u2",
    "underlinePosition",
    "underlineThickness",
    "unicode",
    "unicodeBidi",
    "unicodeRange",
    "unitsPerEm",
    "vAlphabetic",
    "vHanging",
    "vIdeographic",
    "vMathematical",
    "values",
    "vectorEffect",
    "version",
    "vertAdvY",
    "vertOriginX",
    "vertOriginY",
    "viewBox",
    "viewTarget",
    "visibility",
    "width",
    "widths",
    "wordSpacing",
    "writingMode",
    "x",
    "x1",
    "x2",
    "xChannelSelector",
    "xHeight",
    "xlinkActuate",
    "xlinkArcrole",
    "xlinkHref",
    "xlinkRole",
    "xlinkShow",
    "xlinkTitle",
    "xlinkType",
    "xmlBase",
    "xmlLang",
    "xmlSpace",
    "xmlns",
    "xmlnsXlink",
    "y",
    "y1",
    "y2",
    "yChannelSelector",
    "z",
    "zoomAndPan",
];

/// Standard MathML presentation attributes (strictly sorted ASCII).
pub(super) const MATHML_ATTRS: &[&str] = &[
    "accent",
    "accentunder",
    "actiontype",
    "align",
    "altimg",
    "alttext",
    "bevelled",
    "close",
    "colspan",
    "columnalign",
    "columnlines",
    "columnspacing",
    "columnspan",
    "crossout",
    "depth",
    "display",
    "displaystyle",
    "encoding",
    "equalcolumns",
    "equalrows",
    "fence",
    "form",
    "frame",
    "framespacing",
    "height",
    "href",
    "largeop",
    "linethickness",
    "lquote",
    "lspace",
    "mathbackground",
    "mathcolor",
    "mathsize",
    "mathvariant",
    "maxsize",
    "minsize",
    "movablelimits",
    "notation",
    "numalign",
    "open",
    "rowalign",
    "rowlines",
    "rowspacing",
    "rowspan",
    "rquote",
    "rspace",
    "scriptlevel",
    "selection",
    "separator",
    "separators",
    "shift",
    "stretchy",
    "subscriptshift",
    "superscriptshift",
    "symmetric",
    "voffset",
    "width",
    "xmlns",
];

/// Full React 19 `DOMAttributes` synthetic event set including `*Capture` variants
/// (strictly sorted ASCII).
pub(super) const REACT_EVENTS: &[&str] = &[
    "onAbort",
    "onAbortCapture",
    "onAnimationEnd",
    "onAnimationEndCapture",
    "onAnimationIteration",
    "onAnimationIterationCapture",
    "onAnimationStart",
    "onAnimationStartCapture",
    "onAuxClick",
    "onAuxClickCapture",
    "onBeforeInput",
    "onBeforeInputCapture",
    "onBeforeToggle",
    "onBeforeToggleCapture",
    "onBlur",
    "onBlurCapture",
    "onCanPlay",
    "onCanPlayCapture",
    "onCanPlayThrough",
    "onCanPlayThroughCapture",
    "onCancel",
    "onCancelCapture",
    "onChange",
    "onChangeCapture",
    "onClick",
    "onClickCapture",
    "onClose",
    "onCloseCapture",
    "onCompositionEnd",
    "onCompositionEndCapture",
    "onCompositionStart",
    "onCompositionStartCapture",
    "onCompositionUpdate",
    "onCompositionUpdateCapture",
    "onContextMenu",
    "onContextMenuCapture",
    "onCopy",
    "onCopyCapture",
    "onCut",
    "onCutCapture",
    "onDoubleClick",
    "onDoubleClickCapture",
    "onDrag",
    "onDragCapture",
    "onDragEnd",
    "onDragEndCapture",
    "onDragEnter",
    "onDragEnterCapture",
    "onDragExit",
    "onDragExitCapture",
    "onDragLeave",
    "onDragLeaveCapture",
    "onDragOver",
    "onDragOverCapture",
    "onDragStart",
    "onDragStartCapture",
    "onDrop",
    "onDropCapture",
    "onDurationChange",
    "onDurationChangeCapture",
    "onEmptied",
    "onEmptiedCapture",
    "onEncrypted",
    "onEncryptedCapture",
    "onEnded",
    "onEndedCapture",
    "onError",
    "onErrorCapture",
    "onFocus",
    "onFocusCapture",
    "onFullscreenChange",
    "onFullscreenChangeCapture",
    "onFullscreenError",
    "onFullscreenErrorCapture",
    "onGotPointerCapture",
    "onGotPointerCaptureCapture",
    "onInput",
    "onInputCapture",
    "onInvalid",
    "onInvalidCapture",
    "onKeyDown",
    "onKeyDownCapture",
    "onKeyPress",
    "onKeyPressCapture",
    "onKeyUp",
    "onKeyUpCapture",
    "onLoad",
    "onLoadCapture",
    "onLoadStart",
    "onLoadStartCapture",
    "onLoadedData",
    "onLoadedDataCapture",
    "onLoadedMetadata",
    "onLoadedMetadataCapture",
    "onLostPointerCapture",
    "onLostPointerCaptureCapture",
    "onMouseDown",
    "onMouseDownCapture",
    "onMouseEnter",
    "onMouseLeave",
    "onMouseMove",
    "onMouseMoveCapture",
    "onMouseOut",
    "onMouseOutCapture",
    "onMouseOver",
    "onMouseOverCapture",
    "onMouseUp",
    "onMouseUpCapture",
    "onPaste",
    "onPasteCapture",
    "onPause",
    "onPauseCapture",
    "onPlay",
    "onPlayCapture",
    "onPlaying",
    "onPlayingCapture",
    "onPointerCancel",
    "onPointerCancelCapture",
    "onPointerDown",
    "onPointerDownCapture",
    "onPointerEnter",
    "onPointerLeave",
    "onPointerMove",
    "onPointerMoveCapture",
    "onPointerOut",
    "onPointerOutCapture",
    "onPointerOver",
    "onPointerOverCapture",
    "onPointerUp",
    "onPointerUpCapture",
    "onProgress",
    "onProgressCapture",
    "onRateChange",
    "onRateChangeCapture",
    "onReset",
    "onResetCapture",
    "onResize",
    "onResizeCapture",
    "onScroll",
    "onScrollCapture",
    "onScrollEnd",
    "onScrollEndCapture",
    "onSearch",
    "onSearchCapture",
    "onSecurityPolicyViolation",
    "onSecurityPolicyViolationCapture",
    "onSeeked",
    "onSeekedCapture",
    "onSeeking",
    "onSeekingCapture",
    "onSelect",
    "onSelectCapture",
    "onStalled",
    "onStalledCapture",
    "onSubmit",
    "onSubmitCapture",
    "onSuspend",
    "onSuspendCapture",
    "onTimeUpdate",
    "onTimeUpdateCapture",
    "onToggle",
    "onToggleCapture",
    "onTouchCancel",
    "onTouchCancelCapture",
    "onTouchEnd",
    "onTouchEndCapture",
    "onTouchMove",
    "onTouchMoveCapture",
    "onTouchStart",
    "onTouchStartCapture",
    "onTransitionCancel",
    "onTransitionCancelCapture",
    "onTransitionEnd",
    "onTransitionEndCapture",
    "onTransitionRun",
    "onTransitionRunCapture",
    "onTransitionStart",
    "onTransitionStartCapture",
    "onVolumeChange",
    "onVolumeChangeCapture",
    "onWaiting",
    "onWaitingCapture",
    "onWheel",
    "onWheelCapture",
];

/// Classifies an intrinsic `rsx!` tag name into its namespace or rejects unknown non-hyphenated
/// tags with a Damerau-Levenshtein typo suggestion.
pub(super) fn classify_and_validate_tag(tag: &str, span: Span) -> syn::Result<TagNamespace> {
    if tag.contains('-') {
        return Ok(TagNamespace::CustomElement);
    }
    let is_html = HTML_TAGS.binary_search(&tag).is_ok();
    let is_svg = SVG_TAGS.binary_search(&tag).is_ok();
    match (is_html, is_svg) {
        (true, true) => Ok(TagNamespace::HtmlOrSvg),
        (true, false) => Ok(TagNamespace::Html),
        (false, true) => Ok(TagNamespace::Svg),
        (false, false) => {
            if MATHML_TAGS.binary_search(&tag).is_ok() {
                return Ok(TagNamespace::MathMl);
            }
            let msg = match suggest_tag(tag) {
                Some(suggestion) => {
                    format!(
                        "unknown HTML/SVG element '<{tag}>'; did you mean '<{suggestion}>'? \
                         (use '<tag:...>' to bypass)"
                    )
                }
                None => format!(
                    "unknown HTML/SVG element '<{tag}>' (custom elements must contain '-', \
                     Rust components must start with an uppercase ASCII letter, \
                     or use '<tag:...>' to bypass)"
                ),
            };
            Err(syn::Error::new(span, msg))
        }
    }
}

/// Validates a non-escaped event handler attribute against React 19's synthetic event set.
pub(super) fn validate_event_attr(
    tag: &str,
    ns: TagNamespace,
    raw_name: &str,
    js_event_name: &str,
    span: Span,
) -> syn::Result<()> {
    if matches!(ns, TagNamespace::CustomElement | TagNamespace::Explicit) {
        return Ok(());
    }
    if REACT_EVENTS.binary_search(&js_event_name).is_ok() {
        return Ok(());
    }

    let prefer_snake = raw_name.starts_with("on_");
    let msg = match best_match(js_event_name, REACT_EVENTS.iter().copied()) {
        Some(matched) => {
            let suggestion = if prefer_snake {
                camel_to_snake(matched)
            } else {
                matched.to_owned()
            };
            format!(
                "unknown event handler '{raw_name}' on '<{tag}>'; did you mean '{suggestion}'? \
                 (use 'on:...' for custom events)"
            )
        }
        None => format!(
            "unknown event handler '{raw_name}' on '<{tag}>' (use 'on:...' for custom events)"
        ),
    };
    Err(syn::Error::new(span, msg))
}

/// Validates a non-escaped intrinsic element attribute at both namespace and per-tag granularity.
pub(super) fn validate_prop_attr(
    tag: &str,
    ns: TagNamespace,
    raw_name: &str,
    js_name: &str,
    span: Span,
) -> syn::Result<()> {
    if matches!(ns, TagNamespace::CustomElement | TagNamespace::Explicit) {
        return Ok(());
    }
    if raw_name.starts_with("data-") || raw_name.starts_with("aria-") {
        return Ok(());
    }
    if matches!(js_name, "key" | "children" | "ref") {
        return Ok(());
    }
    if GLOBAL_HTML_ATTRS.binary_search(&js_name).is_ok() {
        return Ok(());
    }

    match ns {
        TagNamespace::Html => validate_html_prop(tag, raw_name, js_name, false, span),
        TagNamespace::HtmlOrSvg => validate_html_prop(tag, raw_name, js_name, true, span),
        TagNamespace::Svg => {
            if is_valid_svg_attr(js_name) {
                return Ok(());
            }
            if let Some(msg) = lowercase_event_hint("SVG", tag, raw_name) {
                return Err(syn::Error::new(span, msg));
            }
            let candidates = GLOBAL_HTML_ATTRS
                .iter()
                .copied()
                .chain(SVG_ATTRS.iter().copied())
                .chain(core::iter::once("class"));
            Err(syn::Error::new(
                span,
                format_unknown_attr_error("SVG", tag, raw_name, true, candidates),
            ))
        }
        TagNamespace::MathMl => {
            if MATHML_ATTRS.binary_search(&js_name).is_ok() {
                return Ok(());
            }
            if let Some(msg) = lowercase_event_hint("MathML", tag, raw_name) {
                return Err(syn::Error::new(span, msg));
            }
            let candidates = GLOBAL_HTML_ATTRS
                .iter()
                .copied()
                .chain(MATHML_ATTRS.iter().copied())
                .chain(core::iter::once("class"));
            Err(syn::Error::new(
                span,
                format_unknown_attr_error("MathML", tag, raw_name, false, candidates),
            ))
        }
        TagNamespace::CustomElement | TagNamespace::Explicit => unreachable!("handled above"),
    }
}

fn validate_html_prop(
    tag: &str,
    raw_name: &str,
    js_name: &str,
    allow_svg: bool,
    span: Span,
) -> syn::Result<()> {
    if let Ok(idx) = TAG_SPECIFIC_HTML_ATTRS.binary_search_by_key(&js_name, |(attr, _)| *attr) {
        let valid_tags = TAG_SPECIFIC_HTML_ATTRS[idx].1;
        if valid_tags.binary_search(&tag).is_ok() {
            return Ok(());
        }
        if allow_svg && is_valid_svg_attr(js_name) {
            return Ok(());
        }
        let tags_list = valid_tags
            .iter()
            .map(|t| format!("<{t}>"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(syn::Error::new(
            span,
            format!(
                "attribute '{raw_name}' is not valid on '<{tag}>' \
                 (valid on {tags_list}; use 'attr:{raw_name}' to bypass)"
            ),
        ));
    }

    if allow_svg && is_valid_svg_attr(js_name) {
        return Ok(());
    }

    let ns_label = if allow_svg { "HTML/SVG" } else { "HTML" };
    if let Some(msg) = lowercase_event_hint(ns_label, tag, raw_name) {
        return Err(syn::Error::new(span, msg));
    }

    let tag_attrs = TAG_SPECIFIC_HTML_ATTRS
        .iter()
        .filter(|(_, tags)| tags.binary_search(&tag).is_ok())
        .map(|(attr, _)| *attr);
    let extra_aliases = core::iter::once("class")
        .chain((tag == "label" || tag == "output").then_some("for"))
        .chain(
            allow_svg
                .then_some(SVG_ATTRS)
                .into_iter()
                .flatten()
                .copied(),
        );
    let candidates = GLOBAL_HTML_ATTRS
        .iter()
        .copied()
        .chain(tag_attrs)
        .chain(extra_aliases);

    Err(syn::Error::new(
        span,
        format_unknown_attr_error(ns_label, tag, raw_name, allow_svg, candidates),
    ))
}

fn is_valid_svg_attr(name: &str) -> bool {
    if SVG_ATTRS.binary_search(&name).is_ok() {
        return true;
    }
    if name.contains('-') {
        if let Some(camel) = kebab_to_camel(name) {
            return SVG_ATTRS.binary_search(&camel.as_str()).is_ok();
        }
    }
    false
}

fn kebab_to_camel(input: &str) -> Option<String> {
    let mut out = String::with_capacity(input.len());
    let mut first_part = true;
    for part in input.split('-') {
        if part.is_empty() {
            return None;
        }
        if first_part {
            out.push_str(part);
            first_part = false;
        } else {
            let mut chars = part.chars();
            if let Some(ch) = chars.next() {
                out.push(ch.to_ascii_uppercase());
                out.push_str(chars.as_str());
            }
        }
    }
    Some(out)
}

fn camel_to_snake(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    for (idx, ch) in input.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if idx > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn camel_to_kebab(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    for (idx, ch) in input.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if idx > 0 {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn lowercase_event_hint(ns_label: &str, tag: &str, raw_name: &str) -> Option<String> {
    if !raw_name.starts_with("on") || raw_name.len() < 4 || raw_name.contains('-') {
        return None;
    }
    let matched = REACT_EVENTS
        .iter()
        .copied()
        .find(|ev| ev.eq_ignore_ascii_case(raw_name))?;
    let snake = camel_to_snake(matched);
    Some(format!(
        "unknown {ns_label} attribute '{raw_name}' on '<{tag}>'; \
         did you mean '{snake}' (or '{matched}')?"
    ))
}

fn format_unknown_attr_error<'a>(
    ns_label: &str,
    tag: &str,
    raw_name: &str,
    allow_kebab_svg: bool,
    candidates: impl Iterator<Item = &'a str>,
) -> String {
    let best = best_attr_match(raw_name, allow_kebab_svg, candidates);
    match best {
        Some(matched) => {
            let hint = match matched.as_str() {
                "class" | "className" => String::from("'class' (or 'className')"),
                "for" | "htmlFor" | "html_for" => String::from("'for' (or 'htmlFor')"),
                other => format!("'{other}'"),
            };
            format!("unknown {ns_label} attribute '{raw_name}' on '<{tag}>'; did you mean {hint}?")
        }
        None => format!(
            "unknown {ns_label} attribute '{raw_name}' on '<{tag}>' \
             (use 'attr:{raw_name}' to bypass)"
        ),
    }
}

fn suggest_tag(tag: &str) -> Option<&'static str> {
    let all_tags = HTML_TAGS
        .iter()
        .copied()
        .chain(SVG_TAGS.iter().copied())
        .chain(MATHML_TAGS.iter().copied());
    best_match(tag, all_tags)
}

fn best_match<'a>(input: &str, candidates: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut best: Option<(usize, &'a str)> = None;
    for cand in candidates {
        let dist = if input.eq_ignore_ascii_case(cand) {
            0
        } else {
            let max_dist = max_edit_distance(input, cand);
            let d = damerau_levenshtein(input, cand);
            if d > max_dist {
                continue;
            }
            d
        };
        let replace = match best {
            None => true,
            Some((best_dist, best_cand)) => {
                dist < best_dist || (dist == best_dist && cand < best_cand)
            }
        };
        if replace {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, cand)| cand)
}

fn best_attr_match<'a>(
    input: &str,
    allow_kebab_svg: bool,
    candidates: impl Iterator<Item = &'a str>,
) -> Option<String> {
    let wants_snake = input.contains('_');
    let wants_kebab = input.contains('-');
    let mut best: Option<(usize, String)> = None;

    for cand in candidates {
        // Always compare against the canonical candidate name. Only generate snake_case forms
        // actually accepted by `map_html_attr_name`, and ONLY generate kebab-case forms for SVG
        // attributes (where kebab-case is valid), never suggesting invalid kebab-case HTML props.
        let mut forms: Vec<String> = Vec::with_capacity(3);
        forms.push(cand.to_owned());
        if cand.bytes().any(|b| b.is_ascii_uppercase()) {
            if wants_snake || wants_kebab {
                let snake = camel_to_snake(cand);
                if super::parse::map_html_attr_name(&snake) == cand {
                    forms.push(snake);
                }
            }
            if wants_kebab && allow_kebab_svg && SVG_ATTRS.binary_search(&cand).is_ok() {
                forms.push(camel_to_kebab(cand));
            }
        }

        for form in forms {
            let dist = if input.eq_ignore_ascii_case(&form) {
                0
            } else {
                let max_dist = max_edit_distance(input, &form);
                let d = damerau_levenshtein(input, &form);
                if d > max_dist {
                    continue;
                }
                d
            };
            let replace = match &best {
                None => true,
                Some((best_dist, best_cand)) => {
                    dist < *best_dist || (dist == *best_dist && form < *best_cand)
                }
            };
            if replace {
                best = Some((dist, form));
            }
        }
    }

    best.map(|(_, cand)| cand)
}

fn max_edit_distance(a: &str, b: &str) -> usize {
    if a.len().min(b.len()) <= 2 {
        1
    } else {
        2
    }
}

/// Optimal string alignment (restricted Damerau-Levenshtein) edit distance.
pub(super) fn damerau_levenshtein(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }

    let mut prev_prev = vec![0_usize; n + 1];
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0_usize; n + 1];

    for i in 1..=m {
        curr[0] = i;
        let ai = a_chars[i - 1];
        for j in 1..=n {
            let bj = b_chars[j - 1];
            let cost = usize::from(ai != bj);
            let mut best = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && ai == b_chars[j - 2] && a_chars[i - 2] == bj {
                best = best.min(prev_prev[j - 2] + 1);
            }
            curr[j] = best;
        }
        core::mem::swap(&mut prev_prev, &mut prev);
        core::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}
