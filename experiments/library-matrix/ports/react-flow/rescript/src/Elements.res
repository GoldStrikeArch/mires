// The host elements of the graph. Record fields are emitted in the order of their type, so each
// element has a type of its own, in the reference's attribute order.
type handleProps = {
  @as("data-handleid") handleId: Null.t<string>,
  @as("data-nodeid") nodeId: string,
  @as("data-handlepos") handlePosition: Model.position,
  @as("data-id") id: string,
  className: string,
}
type nodeStyle = {
  zIndex: float,
  transform: string,
  pointerEvents: string,
  visibility: string,
  width?: float,
  height?: float,
}
type nodeProps = {
  className: string,
  ref: React.ref<Nullable.t<Dom.element>>,
  style: nodeStyle,
  @as("data-id") id: string,
  @as("data-testid") testId: string,
  onClick: unit => unit,
  tabIndex: option<int>,
  role: option<string>,
  @as("aria-roledescription") roleDescription: string,
  @as("aria-describedby") describedBy: string,
  children: React.element,
}
type edgeStyle = {zIndex: float}
type svgProps = {style: edgeStyle, children: React.element}
type edgeProps = {
  className: string,
  onClick: unit => unit,
  tabIndex: option<int>,
  role: string,
  @as("aria-roledescription") roleDescription: string,
  @as("data-id") id: string,
  @as("data-testid") testId: string,
  @as("aria-label") label: string,
  @as("aria-describedby") describedBy: option<string>,
  ref: React.ref<Nullable.t<Dom.element>>,
  children: React.element,
}
type pathProps = {d: string, fill: string, strokeOpacity?: int, strokeWidth?: float, className: string}
type layerStyle = {position: string, width: string, height: string, top: int, left: int}
type layerProps = {className: string, style?: layerStyle, children: React.element}
type viewportStyle = {transform: string}
type viewportProps = {
  ref: React.ref<Nullable.t<Dom.element>>,
  className: string,
  style: viewportStyle,
  children: React.element,
}

@module("react/jsx-runtime") external handle: (@as("div") _, handleProps) => React.element = "jsx"
@module("react/jsx-runtime") external node: (@as("div") _, nodeProps) => React.element = "jsx"
@module("react/jsx-runtime") external svg: (@as("svg") _, svgProps) => React.element = "jsx"
@module("react/jsx-runtime") external edge: (@as("g") _, edgeProps) => React.element = "jsx"
@module("react/jsx-runtime") external path: (@as("path") _, pathProps) => React.element = "jsx"
@module("react/jsx-runtime") external layer: (@as("div") _, layerProps) => React.element = "jsx"
@module("react/jsx-runtime") external viewport: (@as("div") _, viewportProps) => React.element = "jsx"

// The names that are not empty.
let classes = names => names->Array.filter(name => name !== "")->Array.join(" ")
