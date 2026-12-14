const list = (n, f) => Array.from({length:n}, (_,i) => f(i));
const tree = list(500, folder => list(100, i => folder * 100 + i));
const stems = ["session", "request", "buffer", "settings", "search", "router", "editor", "service"];
const paths = list(50000, id => "src/pkg" + Math.floor(id/100) + "/" + stems[id%8] + id + ".ts");
const tabs = [12, 197, 92, 55, 5];
function buffer(id) {
  return list(120, i => "const item" + i + " = value" + id + " + " + (i * 7) + " ; //cached");
}
const lines = buffer(tabs.at(-1));
const diagnostics = list(120, () => 0);

function change(action, i) {
  const props = {tree, paths, tabs, lines, diagnostics, query:"", expanded:1};
  if (!i) return props;
  switch (action) {
    case "expand":
      props.expanded = 1 + i % 499;
      break;
    case "search": {
      const q = "srse17";
      const length = q.length - Math.abs(i % (2 * q.length) - q.length);
      props.query = q.slice(0, length);
      break;
    }
    case "edit":
      props.lines = lines.with(42, "let item42 = value5 + " + (294 + i) + " ; //changed");
      break;
    case "diagnostics":
      props.diagnostics = list(120, n => (n+i) % 7 === 0 ? 2 : (n+i) % 4 === 0 ? 1 : 0);
      break;
    case "tabs":
      if (i%2) {
        props.tabs = [...tabs, 100+i];
        props.lines = buffer(100+i);
      }
      break;
    case "move": {
      const folder = i%2;
      props.paths = paths.with(5, "src/pkg" + folder + "/renamed" + i + ".ts");
      if (folder === 1) {
        props.tree = tree.slice();
        props.tree[0] = tree[0].filter(id => id !== 5);
        props.tree[1] = [...tree[1], 5];
      }
      break;
    }
  }
  return props;
}

function reference(paths, query) {
  if (!query) return [];
  const hits = [];
  paths.forEach((path, id) => {
    let pos = -1, score = 0;
    for (const c of query) {
      pos = path.indexOf(c, pos+1);
      if (pos === -1) return;
      score += pos;
    }
    hits.push({id, score});
  });
  return hits.sort((a,b) => a.score - b.score || a.id - b.id).slice(0,40).map(hit => paths[hit.id]);
}

function scenario(action) {
  let previous;
  return {
    props(i) { return change(action, i); },
    check(root, i) {
      const p = change(action, i);
      function assert(test, message) {
        if (!test) throw new Error("Editor/" + action + " step " + i + " " + message);
      }
      const folders = root.querySelectorAll("nav > ul > li");
      assert(folders.length === 500, "folder count");
      assert(root.querySelectorAll("nav li li").length === 200, "file count");
      for (const index of [0, p.expanded]) {
        const files = folders[index].querySelectorAll("li");
        assert(files.length === p.tree[index].length && p.tree[index].every((id, j) =>
          files[j].textContent === p.paths[id]), "folder " + index);
      }
      const buttons = root.querySelectorAll("header button");
      assert(p.tabs.length === buttons.length && p.tabs.every((id, j) =>
        buttons[j].textContent === p.paths[id] && buttons[j].className ===
        (j === buttons.length-1 ? "active" : "tab")), "tabs");
      const hits = root.querySelectorAll("aside li");
      const expected = reference(p.paths, p.query);
      assert(root.querySelector("output").textContent === p.query && hits.length === expected.length &&
        expected.every((path, j) => hits[j].textContent === path), "search " + p.query);
      const code = root.querySelectorAll("pre > div");
      assert(code.length === 120, "line count");
      for (let index = 0; index < code.length; index++) {
        const row = code[index];
        assert(row.className === ["ok", "warning", "error"][p.diagnostics[index]] &&
          row.textContent === p.lines[index]+" ", "line " + index);
        const classes = ["keyword","identifier","operator","identifier","operator","number","operator","comment"];
        assert(row.children.length === classes.length && classes.every((c,j) => row.children[j].className === c),
          "tokens " + index);
      }
      assert(!previous || previous === code[0], "line key");
      previous = code[0];
    }
  };
}

export default {
  expand: () => scenario("expand"),
  search: () => scenario("search"),
  edit: () => scenario("edit"),
  tabs: () => scenario("tabs"),
  diagnostics: () => scenario("diagnostics"),
  move: () => scenario("move"),
};
