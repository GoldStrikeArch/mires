//! Browser `Blob`, `File`, `FileList`, and `FormData` bindings.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{js_bindings, JsArray, JsError, JsObject, JsString, JsUint8Array, JsValue, Promise};

use crate::dom::HtmlFormElement;

js_bindings! {
    /// An opaque browser `Blob` handle.
    #[js(ts = "Blob")]
    pub type Blob;

    /// An opaque browser `File` handle (subtype of [`Blob`]).
    #[js(ts = "File", extends = Blob)]
    pub type File;

    /// An opaque browser `FileList` handle (`input.files`).
    #[js(ts = "FileList")]
    pub type FileList;

    /// An opaque browser `FormData` handle.
    #[js(ts = "FormData")]
    pub type FormData;

    #[js(rename_all = "camelCase")]
    impl Blob {
        /// Returns the size of this blob in bytes (`blob.size`).
        #[must_use]
        #[js(getter)]
        pub fn size(self) -> usize;

        #[js(getter = "type")]
        fn raw_type(self) -> &'static str;

        /// Returns a sub-slice of this blob (`blob.slice(start, end, contentType)`).
        #[must_use]
        pub fn slice(self, start: usize, end: usize, content_type: &str) -> Self;

        #[js(method = "text")]
        fn raw_text(self) -> Promise;

        #[js(method = "arrayBuffer")]
        fn raw_array_buffer(self) -> Promise;
    }

    #[js(rename_all = "camelCase")]
    impl File {
        #[js(getter = "name")]
        fn raw_name(self) -> &'static str;

        /// Returns the last-modified timestamp in milliseconds since the Unix epoch
        /// (`file.lastModified`).
        #[must_use]
        #[js(getter)]
        pub fn last_modified(self) -> f64;
    }

    impl FileList {
        /// Returns the number of files in this list (`fileList.length`).
        #[must_use]
        #[js(getter = "length")]
        pub fn len(self) -> usize;

        /// Returns the [`File`] at `index`, if in bounds (`fileList.item(index)`).
        #[must_use]
        #[js(method = "item", nullable)]
        pub fn get(self, index: usize) -> Option<File>;
    }

    impl FormData {
        /// Creates an empty `FormData` instance (`new FormData()`).
        #[must_use]
        #[js(constructor)]
        pub fn new() -> Self;

        /// Creates a `FormData` populated from an HTML `<form>` (`new FormData(form)`).
        #[must_use]
        #[js(constructor)]
        pub fn from_form(form: HtmlFormElement) -> Self;

        /// Appends a string field (`formData.append(name, value)`).
        #[js(method = "append")]
        pub fn append_str(self, name: &str, value: &str);

        #[js(method = "append")]
        fn raw_append_blob(self, name: &str, blob: Blob);

        #[js(method = "append")]
        fn raw_append_blob_named(self, name: &str, blob: Blob, filename: &str);

        /// Sets or replaces a string field (`formData.set(name, value)`).
        #[js(method = "set")]
        pub fn set_str(self, name: &str, value: &str);

        #[js(method = "set")]
        fn raw_set_blob(self, name: &str, blob: Blob);

        /// Returns the first value stored under `name` (`formData.get(name)`), if any.
        #[must_use]
        #[js(method = "get", nullable)]
        pub fn get(self, name: &str) -> Option<JsValue>;

        /// Returns whether `name` is present (`formData.has(name)`).
        #[must_use]
        pub fn has(self, name: &str) -> bool;

        /// Removes all entries under `name` (`formData.delete(name)`).
        pub fn delete(self, name: &str);
    }

    #[js(new = "Blob")]
    fn raw_new_blob(parts: JsArray<JsValue>, options: JsValue) -> Blob;

    #[js(new = "Uint8Array")]
    fn uint8_array_from_buffer(buffer: JsValue) -> JsUint8Array;
}

impl Blob {
    /// Creates a [`Blob`] from UTF-8 text and a MIME type (e.g. `"text/plain;charset=utf-8"`).
    #[must_use]
    pub fn from_str(content: &str, mime_type: &str) -> Self {
        let mut parts = JsArray::<JsValue>::new();
        parts.push(JsValue::erase(content));
        let opts = JsObject::new();
        let _ = opts.set("type", JsValue::erase(mime_type));
        raw_new_blob(parts, opts.as_value())
    }

    /// Creates a [`Blob`] from raw bytes and a MIME type (e.g. `"application/octet-stream"`).
    #[must_use]
    pub fn from_bytes(bytes: &[u8], mime_type: &str) -> Self {
        let mut parts = JsArray::<JsValue>::new();
        parts.push(JsUint8Array::from_slice(bytes).as_value());
        let opts = JsObject::new();
        let _ = opts.set("type", JsValue::erase(mime_type));
        raw_new_blob(parts, opts.as_value())
    }

    /// Returns the MIME type string (`blob.type`), or an empty string if unknown.
    #[must_use]
    pub fn mime_type(self) -> String {
        self.raw_type().to_string()
    }

    /// Reads the blob contents as UTF-8 text (`blob.text()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the host promise rejects or resolves to a non-string value.
    pub async fn text(self) -> Result<String, JsError> {
        let val = self
            .raw_text()
            .await
            .map_err(|err| crate::js_err_with_context("failed reading blob text", err))?;
        val.try_read::<JsString>()
            .map(JsString::to_rust_string)
            .map_err(|_| JsError::new("blob.text() did not resolve to a string"))
    }

    /// Reads the blob contents as raw bytes (`blob.arrayBuffer()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading the blob fails.
    pub async fn bytes(self) -> Result<Vec<u8>, JsError> {
        let buf = self
            .raw_array_buffer()
            .await
            .map_err(|err| crate::js_err_with_context("failed reading blob bytes", err))?;
        Ok(uint8_array_from_buffer(buf).to_vec())
    }
}

impl File {
    /// Views this file as a base [`Blob`].
    #[must_use]
    pub fn as_blob(self) -> Blob {
        self.into()
    }

    /// Returns the file name (`file.name`).
    #[must_use]
    pub fn name(self) -> String {
        self.raw_name().to_string()
    }

    /// Returns the file size in bytes (`file.size`).
    #[must_use]
    pub fn size(self) -> usize {
        self.as_blob().size()
    }

    /// Returns the file MIME type (`file.type`).
    #[must_use]
    pub fn mime_type(self) -> String {
        self.as_blob().mime_type()
    }

    /// Reads the file contents as UTF-8 text (`file.text()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading the file fails.
    pub async fn text(self) -> Result<String, JsError> {
        self.as_blob().text().await
    }

    /// Reads the file contents as raw bytes (`file.arrayBuffer()`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if reading the file fails.
    pub async fn bytes(self) -> Result<Vec<u8>, JsError> {
        self.as_blob().bytes().await
    }
}

/// Owning iterator over the files in a [`FileList`].
#[derive(Clone, Copy)]
pub struct FileListIter {
    list: FileList,
    front: usize,
    back: usize,
}

impl FileList {
    /// Returns `true` when this file list is empty.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns an iterator over every [`File`] in this list.
    #[must_use]
    pub fn iter(self) -> FileListIter {
        self.into_iter()
    }
}

impl IntoIterator for FileList {
    type Item = File;
    type IntoIter = FileListIter;

    fn into_iter(self) -> Self::IntoIter {
        FileListIter {
            list: self,
            front: 0,
            back: self.len(),
        }
    }
}

impl Iterator for FileListIter {
    type Item = File;

    fn next(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            let idx = self.front;
            self.front += 1;
            if let Some(file) = self.list.get(idx) {
                return Some(file);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.back.saturating_sub(self.front);
        (rem, Some(rem))
    }
}

impl DoubleEndedIterator for FileListIter {
    fn next_back(&mut self) -> Option<Self::Item> {
        while self.front < self.back {
            self.back -= 1;
            if let Some(file) = self.list.get(self.back) {
                return Some(file);
            }
        }
        None
    }
}

impl ExactSizeIterator for FileListIter {}
impl core::iter::FusedIterator for FileListIter {}

impl Default for FormData {
    fn default() -> Self {
        Self::new()
    }
}

impl FormData {
    /// Appends a [`Blob`] entry (`formData.append(name, blob)`).
    pub fn append_blob(self, name: &str, blob: &Blob) {
        self.raw_append_blob(name, *blob);
    }

    /// Appends a [`Blob`] entry with an explicit filename (`formData.append(name, blob, filename)`).
    pub fn append_blob_with_filename(self, name: &str, blob: &Blob, filename: &str) {
        self.raw_append_blob_named(name, *blob, filename);
    }

    /// Appends a [`File`] entry (`formData.append(name, file)`).
    pub fn append_file(self, name: &str, file: &File) {
        self.raw_append_blob(name, file.as_blob());
    }

    /// Sets or replaces a [`Blob`] entry (`formData.set(name, blob)`).
    pub fn set_blob(self, name: &str, blob: &Blob) {
        self.raw_set_blob(name, *blob);
    }

    /// Returns the first value under `name` if it is a string.
    #[must_use]
    pub fn get_str(self, name: &str) -> Option<String> {
        let val = self.get(name)?;
        val.try_read::<JsString>()
            .ok()
            .map(JsString::to_rust_string)
    }
}
