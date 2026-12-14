let rect = (x,y,width,height) => {
  [x,y,width,height]->Array.map(n => Int.toString(n))->Array.join(",")
}

module Group = {
  @react.component
  let make = (~index:int, ~x:int, ~y:int, ~width:int, ~sx:int, ~sy:int, ~sw:int, ~fill:string) => {
    let shapes = Array.fromInitializer(~length=20, id => {
      let col = mod(id,10)
      let left = col * width / 10
      let w = (col + 1) * width / 10 - left - 2
      let px = (index == 0 ? sx : x) + left
      let py = (index == 0 ? sy : y) + id / 10 * 10
      let hit = sw > 0 && px < sx + sw && px + w > sx && py < sy + 18 && py + 8 > sy
      let kind = index == 0 ? fill : hit ? "hit" : "normal"
      <i key={Int.toString(id)} title={rect(px,py,w,8)} className={kind} />
    })
    <div>{React.array(shapes)}</div>
  }
}

module Frame = {
  @react.component
  let make = (~index:int, ~width:int, ~sx:int, ~sy:int, ~sw:int, ~fill:string) => {
    let groups = Array.fromInitializer(~length=5, j => {
      let x = mod(index,10) * 120
      let y = index / 10 * 120 + j * 20
      <Group key={Int.toString(j)} index={index*5+j} x y width sx sy sw fill />
    })
    <section>{React.array(groups)}</section>
  }
}

let snap = n => {
  let nearest = (n + 5) / 10 * 10
  n >= nearest - 2 && n <= nearest + 2 ? nearest : n
}

type history = {positions:array<int>, cursor:int}
let nudge = h => {
  let positions = h.positions->Array.slice(~start=0, ~end=h.cursor+1)
  positions->Array.push(h.positions[h.cursor]->Option.getOrThrow + 17)
  {positions, cursor:h.cursor+1}
}
let undo = h => {...h, cursor:max(0,h.cursor-1)}
let redo = h => {...h, cursor:min(h.positions->Array.length-1,h.cursor+1)}

@react.component
let make = (~dx:int, ~dy:int, ~resize:int, ~fill:string, ~zoom:int, ~pan:int) => {
  let (history, setHistory) = React.useState(() => {positions:[0], cursor:0})
  let sx = snap(dx + history.positions[history.cursor]->Option.getOrThrow)
  let sy = snap(dy)
  let sw = 98 + resize
  let frames = Array.fromInitializer(~length=50, index => {
    let x = mod(index,10) * 120
    let y = index / 10 * 120
    let active = index == 0 || (x < sx+sw && x+98 > sx && y < sy+18 && y+98 > sy)
    <Frame key={Int.toString(index)} index width={index == 0 ? sw+2 : 100}
      sx={active ? sx : 0} sy={active ? sy : 0} sw={active ? sw : 0}
      fill={index == 0 ? fill : "normal"} />
  })
  let inspector = rect(sx,sy,sw,18) ++ "," ++ fill
  let view = [zoom,pan,pan*2]->Array.map(n => Int.toString(n))->Array.join(",")
  <main>
    <aside>
      <output>{React.string(inspector)}</output>
      <button onClick={_ => setHistory(nudge)}>{React.string("Nudge")}</button>
      <button onClick={_ => setHistory(undo)}>{React.string("Undo")}</button>
      <button onClick={_ => setHistory(redo)}>{React.string("Redo")}</button>
    </aside>
    <canvas width="1200" height="600" title={view}>{React.array(frames)}</canvas>
  </main>
}
