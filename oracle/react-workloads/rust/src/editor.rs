use mires::prelude::*;
use mires_react::prelude::*;

fn path_at(paths: JsArray<JsValue>, id: usize) -> JsString {
    paths.get(id).read()
}

fn search(paths: JsArray<JsValue>, query: JsString) -> Vec<usize> {
    let mut matches = Vec::new();
    if query.is_empty() {
        return Vec::new();
    }
    for id in 0..paths.len() {
        let path = path_at(paths, id);
        let mut matched = 0;
        let mut score = 0;
        for i in 0..path.len() {
            if matched == query.len() {
                break;
            }
            if path.code_unit_at(i) == query.code_unit_at(matched) {
                score += i;
                matched += 1;
            }
        }
        if matched == query.len() {
            matches.push((score, id));
        }
    }
    matches.sort_unstable();
    matches.into_iter().take(40).map(|(_, id)| id).collect()
}

#[component]
fn Search(paths: JsArray<JsValue>, query: JsString) -> Element {
    let hits = search(paths, query);
    let entries: Vec<Element> = hits
        .into_iter()
        .map(|id| {
            rsx! { <li key={id}>{path_at(paths, id)}</li> }
        })
        .collect();
    rsx! { <aside><output>{query}</output><ol>{entries}</ol></aside> }
}

#[component]
fn Tree(tree: JsArray<JsValue>, paths: JsArray<JsValue>, expanded: i32) -> Element {
    let folders: Vec<Element> = (0..tree.len())
        .map(|index| {
            let ids: JsArray<JsValue> = tree.get(index).read();
            let mut entries = Vec::new();
            if index == 0 || index as i32 == expanded {
                for j in 0..ids.len() {
                    let id = ids.get(j).read::<i32>() as usize;
                    entries.push(rsx! { <li key={id}>{path_at(paths, id)}</li> });
                }
            }
            rsx! { <li key={index}><b>{index}</b><ul>{entries}</ul></li> }
        })
        .collect();
    rsx! { <nav><ul>{folders}</ul></nav> }
}

fn token_kind(word: &str) -> &'static str {
    if word == "let" || word == "const" {
        "keyword"
    } else if word.starts_with("//") {
        "comment"
    } else if word.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        "number"
    } else if word.len() == 1 {
        "operator"
    } else {
        "identifier"
    }
}

#[component]
fn Line(text: String, severity: i32) -> Element {
    let tokens: Vec<Element> = text
        .split(' ')
        .enumerate()
        .map(|(i, word)| {
            rsx! { <span key={i} class={token_kind(word)}>{word}{" "}</span> }
        })
        .collect();
    let class = match severity {
        2 => "error",
        1 => "warning",
        _ => "ok",
    };
    rsx! { <div class={class}>{tokens}</div> }
}

#[component(export)]
pub fn Editor(
    tree: JsArray<JsValue>,
    paths: JsArray<JsValue>,
    expanded: i32,
    query: JsString,
    tabs: Vec<i32>,
    lines: Vec<String>,
    diagnostics: Vec<i32>,
) -> Element {
    let count = tabs.len();
    let buttons: Vec<Element> = tabs
        .into_iter()
        .enumerate()
        .map(|(i, id)| {
            let class = if i + 1 == count { "active" } else { "tab" };
            rsx! { <button key={id} class={class}>{path_at(paths, id as usize)}</button> }
        })
        .collect();
    let code: Vec<Element> = lines
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            rsx! { <Line key={i} text={text} severity={diagnostics[i]} /> }
        })
        .collect();
    rsx! {
        <section>
            <Tree tree={tree} paths={paths} expanded={expanded} />
            <Search paths={paths} query={query} />
            <header>{buttons}</header>
            <pre>{code}</pre>
        </section>
    }
}
