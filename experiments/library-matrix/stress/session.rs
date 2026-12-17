// Included inside the MiniSearch boundary so a retained index uses the same parser and scorer.
// Return the public hit shape directly. The corpus adapter flattens match into pairs.
pub fn session(config: JsValue, documents: JsValue) -> JsValue {
    let options = index_options(config);
    let mut keys = vec![options.id_field.clone()];
    for field in options.fields.iter().chain(&options.store_fields) {
        if !keys.contains(field) {
            keys.push(field.clone());
        }
    }
    let mut index = MiniSearch::new(options);
    for item in elements(documents) {
        if let Err(Error(message)) = index.add(&document(item, &keys)) {
            panic!("{}", String::from_utf16_lossy(&message));
        }
    }
    let result = Object::new();
    let info = index.stats();
    result.set("documentCount", JsValue::erase(info.document_count as f64));
    result.set("termCount", JsValue::erase(info.term_count as f64));
    result.set("search", mires::callback_mut(move |text: JsValue, opts: JsValue| {
        let hits = match index.search(&query(text), &search_options(opts)) {
            Ok(hits) => hits,
            Err(Error(message)) => panic!("{}", String::from_utf16_lossy(&message)),
        };
        let fields = index.field_names();
        array(hits.iter().map(|hit| {
            let matched = Object::new();
            for (term, ids) in &hit.matches {
                let names = array(ids.iter().map(|&i| JsValue::erase(fields[i].as_str())));
                set_property(matched.0, string(term), names);
            }
            let out = Object::new();
            out.set("id", document_id(&hit.id))
                .set("score", JsValue::erase(hit.score))
                .set("terms", own_keys(matched.0))
                .set("queryTerms", strings(&hit.query_terms))
                .set("match", matched.0);
            for (key, value) in index.stored_fields(hit.short_id) {
                out.set(key, scalar(value));
            }
            out.0
        }))
    }));
    result.0
}
