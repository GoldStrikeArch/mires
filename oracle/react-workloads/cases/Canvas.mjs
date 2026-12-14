// The fallback subtree is the display list committed by React. Canvas commands run after commit.
const colors = {normal:"#8294ad", hit:"#ed784e", teal:"#03a39a", violet:"#8755ce"};
function draw(root) {
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const [zoom, x, y] = canvas.title.split(",").map(Number);
  ctx.resetTransform();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(zoom/100, 0, 0, zoom/100, x, y);
  const shapes = canvas.getElementsByTagName("i");
  let last;
  for (let i = 0; i < shapes.length; i++) {
    const node = shapes[i];
    const [px, py, w, h] = node.title.split(",");
    if (last !== node.className) {
      last = node.className;
      ctx.fillStyle = colors[last];
    }
    ctx.fillRect(+px,+py,+w,+h);
  }
}

function change(action, i) {
  const p = {dx:0, dy:0, resize:0, fill:"teal", zoom:100, pan:0};
  switch (action) {
    case "drag":
      p.dx = i * 19 % 980;
      p.dy = i * 13 % 450;
      break;
    case "resize":
      p.resize = i * 7 % 60;
      break;
    case "inspector":
      p.fill = i%2 ? "violet" : "teal";
      break;
    case "zoom":
      p.zoom = 100 + (i * 7 % 65);
      p.pan = i * 3 % 40;
      break;
  }
  return p;
}

function snap(value) {
  const delta = value % 10;
  return delta <= 2 ? value - delta : delta >= 8 ? value + 10 - delta : value;
}

function scenario(action) {
  let previous;
  return {
    props(i) { return change(action, i); },
    ...(action === "history" ? {
      step(root, i) {
        root.querySelectorAll("aside button")[[1,0,1,2][i%4]].click();
      }
    } : {}),
    draw,
    check(root, i) {
      function assert(test, message) {
        if (!test) throw new Error("Canvas/" + action + " step " + i + " " + message);
      }
      const p = change(action, i);
      const sx = action === "history" && i%2 ? 17 : snap(p.dx);
      const sy = snap(p.dy);
      const sw = 98 + p.resize;
      assert(root.querySelector("output").textContent === [sx,sy,sw,18,p.fill].join(","), "inspector");
      const canvas = root.querySelector("canvas");
      assert(canvas.width === 1200 && canvas.height === 600 &&
        canvas.title === [p.zoom,p.pan,p.pan*2].join(","), "viewport");
      assert(canvas.children.length === 50 && canvas.querySelectorAll("section > div").length === 250, "groups");
      const nodes = canvas.querySelectorAll("i");
      assert(nodes.length === 5000 && (!previous || previous === nodes[0]), "object keys");
      previous = nodes[0];
      for (let id = 0; id < nodes.length; id++) {
        const frame = Math.floor(id / 100);
        const width = frame === 0 ? 100 + p.resize : 100;
        const col = id % 10;
        const x = (frame % 10)*120 + Math.floor(col * width/10) + (id < 20 ? sx : 0);
        const y = Math.floor(frame/10)*120 + Math.floor(id%100/10)*10 + (id < 20 ? sy : 0);
        const w = Math.floor((col+1)*width/10) - Math.floor(col*width/10) - 2;
        const hit = Math.min(x+w,sx+sw) > Math.max(x,sx) && Math.min(y+8,sy+18) > Math.max(y,sy);
        assert(nodes[id].title === [x,y,w,8].join(",") &&
          nodes[id].className === (id<20 ? p.fill : hit ? "hit" : "normal"), "shape " + id);
      }
      const ctx = canvas.getContext("2d");
      const matrix = ctx.getTransform();
      assert(Math.abs(matrix.a - p.zoom/100) < 1e-5 && matrix.e === p.pan && matrix.f === p.pan*2, "transform");
      if (i !== 0) return;
      const pixel = ctx.getImageData(Math.floor((sx+3)*p.zoom/100+p.pan), Math.floor((sy+3)*p.zoom/100+p.pan*2),1,1);
      assert(pixel.data[3] > 0, "empty canvas");
    }
  };
}

export default {
  drag: () => scenario("drag"),
  resize: () => scenario("resize"),
  inspector: () => scenario("inspector"),
  history: () => scenario("history"),
  zoom: () => scenario("zoom"),
};
