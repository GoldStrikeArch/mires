import {memo, useCallback, useMemo, useState} from "react";

type GroupProps = {
  index: number, x: number, y: number, width: number,
  sx: number, sy: number, sw: number, fill: string
};

const Group = memo(function Group({index, x, y, width, sx, sy, sw, fill}: GroupProps) {
  const shapes = useMemo(() => Array.from({length:20}, (_, id) => {
    const col = id % 10;
    const left = Math.floor(col * width / 10);
    const w = Math.floor((col + 1) * width / 10) - left - 2;
    const px = (index === 0 ? sx : x) + left;
    const py = (index === 0 ? sy : y) + Math.floor(id / 10) * 10;
    const hit = sw > 0 && px < sx + sw && px + w > sx && py < sy + 18 && py + 8 > sy;
    const kind = index === 0 ? fill : hit ? "hit" : "normal";
    return <i key={id} title={[px, py, w, 8].join(",")} className={kind}/>;
  }), [index, x, y, width, sx, sy, sw, fill]);
  return <div>{shapes}</div>;
});

type FrameProps = {index:number, width:number, sx:number, sy:number, sw:number, fill:string};
const Frame = memo(function Frame({index, width, sx, sy, sw, fill}: FrameProps) {
  const groups = useMemo(() => Array.from({length:5}, (_, j) => {
    const x = index % 10 * 120;
    const y = Math.floor(index / 10) * 120 + j * 20;
    return <Group key={j} index={index * 5 + j} x={x} y={y} width={width}
      sx={sx} sy={sy} sw={sw} fill={fill}/>;
  }), [index, width, sx, sy, sw, fill]);
  return <section>{groups}</section>;
});

function snap(n:number) {
  const nearest = Math.floor((n + 5) / 10) * 10;
  return Math.abs(nearest - n) <= 2 ? nearest : n;
}

type CanvasProps = {dx:number, dy:number, resize:number, fill:string, zoom:number, pan:number};
export function Canvas({dx, dy, resize, fill, zoom, pan}: CanvasProps) {
  const [history, setHistory] = useState({positions:[0], cursor:0});
  const nudge = useCallback(() => setHistory(h => ({
    positions:[...h.positions.slice(0, h.cursor+1), h.positions[h.cursor]+17], cursor:h.cursor+1
  })), []);
  const undo = useCallback(() => setHistory(h => ({...h, cursor:Math.max(0,h.cursor-1)})), []);
  const redo = useCallback(() => setHistory(h => ({...h, cursor:Math.min(h.positions.length-1,h.cursor+1)})), []);
  const sx = snap(dx + history.positions[history.cursor]);
  const sy = snap(dy);
  const sw = 98 + resize;
  const frames = useMemo(() => Array.from({length:50}, (_, index) => {
    const x = index % 10 * 120;
    const y = Math.floor(index / 10) * 120;
    const active = index === 0 || (x < sx+sw && x+98 > sx && y < sy+18 && y+98 > sy);
    return <Frame key={index} index={index} width={index === 0 ? sw+2 : 100}
      sx={active ? sx : 0} sy={active ? sy : 0} sw={active ? sw : 0}
      fill={index === 0 ? fill : "normal"}/>;
  }), [sx, sy, sw, fill]);
  return <main>
    <aside>
      <output>{[sx,sy,sw,18,fill].join(",")}</output>
      <button onClick={nudge}>Nudge</button>
      <button onClick={undo}>Undo</button>
      <button onClick={redo}>Redo</button>
    </aside>
    <canvas width={1200} height={600} title={[zoom,pan,pan*2].join(",")}>{frames}</canvas>
  </main>;
}
