import {memo, useMemo} from "react";

type SearchProps = {paths: string[], query: string};
function search(paths: string[], query: string) {
  const matches: {score: number, id: number}[] = [];
  if (!query) return [];
  for (let id = 0; id < paths.length; id++) {
    const path = paths[id];
    let matched = 0, score = 0;
    for (let i = 0; i < path.length && matched < query.length; i++) {
      if (path.charCodeAt(i) === query.charCodeAt(matched)) {
        score += i;
        matched++;
      }
    }
    if (matched === query.length) matches.push({score, id});
  }
  matches.sort((a, b) => a.score - b.score || a.id - b.id);
  return matches.slice(0, 40).map(m => m.id);
}

const Search = memo(function Search({paths, query}: SearchProps) {
  const hits = useMemo(() => search(paths, query), [paths, query]);
  return <aside><output>{query}</output><ol>{hits.map(id => <li key={id}>{paths[id]}</li>)}</ol></aside>;
});

type TreeProps = {tree: number[][], paths: string[], expanded: number};
const Tree = memo(function Tree({tree, paths, expanded}: TreeProps) {
  const folders = useMemo(() => tree.map((ids, index) => {
    const entries = index === 0 || index === expanded
      ? ids.map(id => <li key={id}>{paths[id]}</li>) : [];
    return <li key={index}><b>{index}</b><ul>{entries}</ul></li>;
  }), [tree, paths, expanded]);
  return <nav><ul>{folders}</ul></nav>;
});

function tokenKind(word: string) {
  if (word === "let" || word === "const") return "keyword";
  if (word.startsWith("//")) return "comment";
  if (word.charCodeAt(0) >= 48 && word.charCodeAt(0) <= 57) return "number";
  return word.length === 1 ? "operator" : "identifier";
}

const Line = memo(function Line({text, severity}: {text: string, severity: number}) {
  const tokens = useMemo(() => text.split(" ").map((word, i) =>
    <span key={i} className={tokenKind(word)}>{word}{" "}</span>), [text]);
  return <div className={severity === 2 ? "error" : severity === 1 ? "warning" : "ok"}>{tokens}</div>;
});

type EditorProps = TreeProps & SearchProps & {tabs: number[], lines: string[], diagnostics: number[]};
export function Editor({tree, paths, expanded, query, tabs, lines, diagnostics}: EditorProps) {
  const buttons = useMemo(() => tabs.map((id, i) =>
    <button key={id} className={i === tabs.length - 1 ? "active" : "tab"}>{paths[id]}</button>
  ), [paths, tabs]);
  const code = useMemo(() => lines.map((text, i) =>
    <Line key={i} text={text} severity={diagnostics[i]}/>
  ), [lines, diagnostics]);
  return <section>
    <Tree tree={tree} paths={paths} expanded={expanded}/>
    <Search paths={paths} query={query}/>
    <header>{buttons}</header>
    <pre>{code}</pre>
  </section>;
}
