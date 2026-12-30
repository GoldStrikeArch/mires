// The application of program.mjs: random tiles in a controlled GridLayout.
open Model

type tile = {id: string, title: string, text: string, color: string, grid: option<dataGrid>}
type log = {mutable tiles: int, mutable styled: int, mutable changes: int, mutable events: int}
type setup = {
  tiles: array<tile>,
  layout: layout,
  cols: float,
  width: float,
  compactor: option<compactor>,
  constraints: array<constraint_>,
  log: log,
  autoSize: bool,
  style: Positions.style,
  grid: GridLayout.gridConfig,
  drag: GridLayout.dragConfig,
  resize: GridLayout.resizeConfig,
  strategy: Positions.strategy,
  onDragStart: GridLayout.gestureHandler,
  onDrag: GridLayout.gestureHandler,
  onDragStop: GridLayout.gestureHandler,
  onResizeStart: GridLayout.gestureHandler,
  onResize: GridLayout.gestureHandler,
  onResizeStop: GridLayout.gestureHandler,
}
type update<'state> = ('state => 'state) => unit
type app = {
  tiles: array<tile>,
  layout: layout,
  setTiles: update<array<tile>>,
  setLayout: update<layout>,
  setCols: update<float>,
  setWidth: update<float>,
  setCompactor: update<option<compactor>>,
}

module Tile = {
  type props = {tile: tile, log: log}
  let make = ({tile, log}) => {
    log.tiles = log.tiles + 1
    <>
      <h3> {React.string(tile.title)} </h3>
      <p> {React.string(tile.text)} </p>
    </>
  }
}

type boxStyle = {backgroundColor: string}
type boxProps = {
  className: string,
  style: boxStyle,
  @as("data-grid") grid: option<dataGrid>,
  children: React.element,
}
@module("react/jsx-runtime")
external box: (@as("div") _, boxProps, string) => React.element = "jsx"

type props = {setup: setup, app: React.ref<option<app>>}
let make = ({setup, app}: props) => {
  let {log} = setup
  let (tiles, setTiles) = React.useState(() => setup.tiles)
  let (layout, setLayout) = React.useState(() => setup.layout)
  let (cols, setCols) = React.useState(() => setup.cols)
  let (width, setWidth) = React.useState(() => setup.width)
  let (compactor, setCompactor) = React.useState(() => setup.compactor)
  app.current = Some({tiles, layout, setTiles, setLayout, setCols, setWidth, setCompactor})
  let gridConfig = React.useMemo(() => {...setup.grid, cols}, (setup, cols))
  let onLayoutChange = React.useCallback(next => {
    log.changes = log.changes + 1
    setLayout(_ => next)
  }, [log])
  let children = React.useMemo(
    () =>
      tiles
      ->Array.map(tile =>
        box(
          {
            className: "tile",
            style: {backgroundColor: tile.color},
            grid: tile.grid,
            children: <Tile tile log />,
          },
          tile.id,
        )
      )
      ->React.array,
    (tiles, log),
  )
  <GridLayout
    className="dashboard"
    style=setup.style
    width
    autoSize=setup.autoSize
    layout
    gridConfig
    compactor
    dragConfig=setup.drag
    resizeConfig=setup.resize
    positionStrategy=setup.strategy
    constraints=setup.constraints
    onLayoutChange
    onDragStart=setup.onDragStart
    onDrag=setup.onDrag
    onDragStop=setup.onDragStop
    onResizeStart=setup.onResizeStart
    onResize=setup.onResize
    onResizeStop=setup.onResizeStop
  >
    {children}
  </GridLayout>
}

// An update that takes the ones waiting from passive effects along.
module Pulse = {
  type props = {pulse: React.ref<update<int>>}
  let make = ({pulse}: props) => {
    let (_, setCount) = React.useState(() => 0)
    pulse.current = setCount
    React.null
  }
}
