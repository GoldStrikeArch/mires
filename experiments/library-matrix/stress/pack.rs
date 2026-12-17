#[js_export]
pub fn pack(text: JsValue) -> JsValue {
    let units: Vec<u16> = (0..length(text)).map(|i| char_code(text, i)).collect();
    let packed = compress(&units, Format::Base64);
    JsValue::erase(String::from_utf16(&packed).expect("base64 is ASCII").as_str())
}

js_bindings! {
    #[js(method = "charCodeAt")]
    fn char_code(value: JsValue, index: usize) -> u16;
}
