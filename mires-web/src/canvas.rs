//! HTML `<canvas>` and Canvas 2D rendering context bindings.

use alloc::string::{String, ToString};
use mires::{
    js_bindings, js_exception_message, js_opaque, HostHandle, JsError, JsFn, JsString, JsValue,
};

use crate::dom::Element;
use crate::events::{Event, EventListener};

/// An opaque browser `HTMLCanvasElement` handle.
#[js_opaque(ts = "HTMLCanvasElement")]
#[derive(Clone, Copy)]
pub struct HtmlCanvasElement(pub HostHandle);

/// An opaque browser `CanvasRenderingContext2D` handle.
#[js_opaque(ts = "CanvasRenderingContext2D")]
#[derive(Clone, Copy)]
pub struct CanvasRenderingContext2D(pub HostHandle);

/// An opaque browser `ImageData` pixel buffer handle.
#[js_opaque(ts = "ImageData")]
#[derive(Clone, Copy)]
pub struct ImageData(pub HostHandle);

impl HtmlCanvasElement {
    /// Views this canvas as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        Element(self.0)
    }

    /// Returns the canvas pixel width (`canvas.width`).
    #[must_use]
    pub fn width(self) -> u32 {
        canvas_width(self)
    }

    /// Sets the canvas pixel width (`canvas.width = width`).
    pub fn set_width(self, width: u32) {
        canvas_set_width(self, width);
    }

    /// Returns the canvas pixel height (`canvas.height`).
    #[must_use]
    pub fn height(self) -> u32 {
        canvas_height(self)
    }

    /// Sets the canvas pixel height (`canvas.height = height`).
    pub fn set_height(self, height: u32) {
        canvas_set_height(self, height);
    }

    /// Obtains the 2D rendering context (`canvas.getContext("2d")`).
    #[must_use]
    pub fn context_2d(self) -> Option<CanvasRenderingContext2D> {
        canvas_get_context_2d(self, "2d")
    }

    /// Encodes the canvas contents as a `data:` URL (`canvas.toDataURL(mime)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the canvas is tainted by cross-origin image data.
    pub fn to_data_url(self, mime: &str) -> Result<String, JsError> {
        canvas_to_data_url(self, mime)
            .map(str::to_string)
            .map_err(canvas_err)
    }

    /// Attaches a DOM event listener to this canvas element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }

    /// Attaches a typed [`JsFn`] DOM event listener to this canvas element.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        self.as_element().on_fn(event_type, listener)
    }
}

impl CanvasRenderingContext2D {
    /// Pushes the current drawing state onto the stack (`ctx.save()`).
    pub fn save(self) {
        ctx_save(self);
    }

    /// Restores the most recently saved drawing state (`ctx.restore()`).
    pub fn restore(self) {
        ctx_restore(self);
    }

    /// Sets `ctx.globalAlpha` (`0.0..=1.0`).
    pub fn set_global_alpha(self, alpha: f64) {
        ctx_set_global_alpha(self, alpha);
    }

    /// Sets `ctx.globalCompositeOperation` (e.g. `"source-over"`, `"multiply"`).
    pub fn set_global_composite_operation(self, op: &str) {
        ctx_set_global_composite_operation(self, op);
    }

    /// Applies a scaling transformation (`ctx.scale(x, y)`).
    pub fn scale(self, x: f64, y: f64) {
        ctx_scale(self, x, y);
    }

    /// Applies a clockwise rotation in radians (`ctx.rotate(angle)`).
    pub fn rotate(self, angle: f64) {
        ctx_rotate(self, angle);
    }

    /// Applies a translation transformation (`ctx.translate(x, y)`).
    pub fn translate(self, x: f64, y: f64) {
        ctx_translate(self, x, y);
    }

    /// Multiplies the current transform by matrix `[a, b, c, d, e, f]` (`ctx.transform`).
    pub fn transform(self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        ctx_transform(self, a, b, c, d, e, f);
    }

    /// Resets and sets the transform to matrix `[a, b, c, d, e, f]` (`ctx.setTransform`).
    pub fn set_transform(self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) {
        ctx_set_transform(self, a, b, c, d, e, f);
    }

    /// Resets the transform to the identity matrix (`ctx.resetTransform()`).
    pub fn reset_transform(self) {
        ctx_reset_transform(self);
    }

    /// Sets `ctx.fillStyle` to a CSS color string.
    pub fn set_fill_style(self, color: &str) {
        ctx_set_fill_style(self, color);
    }

    /// Sets `ctx.fillStyle` from a native [`JsString`].
    pub fn set_js_fill_style(self, color: JsString) {
        ctx_set_js_fill_style(self, color);
    }

    /// Sets `ctx.strokeStyle` to a CSS color string.
    pub fn set_stroke_style(self, color: &str) {
        ctx_set_stroke_style(self, color);
    }

    /// Sets `ctx.strokeStyle` from a native [`JsString`].
    pub fn set_js_stroke_style(self, color: JsString) {
        ctx_set_js_stroke_style(self, color);
    }

    /// Sets `ctx.lineWidth`.
    pub fn set_line_width(self, width: f64) {
        ctx_set_line_width(self, width);
    }

    /// Sets `ctx.lineCap` (`"butt"`, `"round"`, `"square"`).
    pub fn set_line_cap(self, cap: &str) {
        ctx_set_line_cap(self, cap);
    }

    /// Sets `ctx.lineJoin` (`"bevel"`, `"round"`, `"miter"`).
    pub fn set_line_join(self, join: &str) {
        ctx_set_line_join(self, join);
    }

    /// Sets `ctx.font` (CSS font shorthand, e.g. `"14px sans-serif"`).
    pub fn set_font(self, font: &str) {
        ctx_set_font(self, font);
    }

    /// Sets `ctx.textAlign` (`"left"`, `"right"`, `"center"`, `"start"`, `"end"`).
    pub fn set_text_align(self, align: &str) {
        ctx_set_text_align(self, align);
    }

    /// Sets `ctx.textBaseline` (`"top"`, `"hanging"`, `"middle"`, `"alphabetic"`, `"bottom"`).
    pub fn set_text_baseline(self, baseline: &str) {
        ctx_set_text_baseline(self, baseline);
    }

    /// Draws a filled rectangle (`ctx.fillRect(x, y, w, h)`).
    pub fn fill_rect(self, x: f64, y: f64, w: f64, h: f64) {
        ctx_fill_rect(self, x, y, w, h);
    }

    /// Draws a stroked rectangle (`ctx.strokeRect(x, y, w, h)`).
    pub fn stroke_rect(self, x: f64, y: f64, w: f64, h: f64) {
        ctx_stroke_rect(self, x, y, w, h);
    }

    /// Clears a rectangle to transparent black (`ctx.clearRect(x, y, w, h)`).
    pub fn clear_rect(self, x: f64, y: f64, w: f64, h: f64) {
        ctx_clear_rect(self, x, y, w, h);
    }

    /// Starts a new path (`ctx.beginPath()`).
    pub fn begin_path(self) {
        ctx_begin_path(self);
    }

    /// Closes the current sub-path (`ctx.closePath()`).
    pub fn close_path(self) {
        ctx_close_path(self);
    }

    /// Moves the path pen to `(x, y)` (`ctx.moveTo`).
    pub fn move_to(self, x: f64, y: f64) {
        ctx_move_to(self, x, y);
    }

    /// Appends a straight line segment to `(x, y)` (`ctx.lineTo`).
    pub fn line_to(self, x: f64, y: f64) {
        ctx_line_to(self, x, y);
    }

    /// Appends a circular arc (`ctx.arc(x, y, radius, startAngle, endAngle)`).
    pub fn arc(self, x: f64, y: f64, radius: f64, start_angle: f64, end_angle: f64) {
        ctx_arc(self, x, y, radius, start_angle, end_angle);
    }

    /// Appends a circular arc with explicit direction (`ctx.arc(..., counterclockwise)`).
    pub fn arc_ccw(
        self,
        x: f64,
        y: f64,
        radius: f64,
        start_angle: f64,
        end_angle: f64,
        counterclockwise: bool,
    ) {
        ctx_arc_ccw(self, x, y, radius, start_angle, end_angle, counterclockwise);
    }

    /// Appends a rectangle sub-path (`ctx.rect(x, y, w, h)`).
    pub fn rect(self, x: f64, y: f64, w: f64, h: f64) {
        ctx_rect(self, x, y, w, h);
    }

    /// Appends a quadratic Bézier curve (`ctx.quadraticCurveTo`).
    pub fn quadratic_curve_to(self, cpx: f64, cpy: f64, x: f64, y: f64) {
        ctx_quadratic_curve_to(self, cpx, cpy, x, y);
    }

    /// Appends a cubic Bézier curve (`ctx.bezierCurveTo`).
    pub fn bezier_curve_to(self, cp1x: f64, cp1y: f64, cp2x: f64, cp2y: f64, x: f64, y: f64) {
        ctx_bezier_curve_to(self, cp1x, cp1y, cp2x, cp2y, x, y);
    }

    /// Fills the current path (`ctx.fill()`).
    pub fn fill(self) {
        ctx_fill(self);
    }

    /// Strokes the current path (`ctx.stroke()`).
    pub fn stroke(self) {
        ctx_stroke(self);
    }

    /// Clips subsequent drawing to the current path (`ctx.clip()`).
    pub fn clip(self) {
        ctx_clip(self);
    }

    /// Draws filled text at `(x, y)` (`ctx.fillText`).
    pub fn fill_text(self, text: &str, x: f64, y: f64) {
        ctx_fill_text(self, text, x, y);
    }

    /// Draws filled text from a native [`JsString`] at `(x, y)` (`ctx.fillText`).
    pub fn fill_js_text(self, text: JsString, x: f64, y: f64) {
        ctx_fill_js_text(self, text, x, y);
    }

    /// Draws stroked text at `(x, y)` (`ctx.strokeText`).
    pub fn stroke_text(self, text: &str, x: f64, y: f64) {
        ctx_stroke_text(self, text, x, y);
    }

    /// Measures the width of `text` in the current font (`ctx.measureText(text).width`).
    #[must_use]
    pub fn measure_text_width(self, text: &str) -> f64 {
        text_metrics_width(ctx_measure_text(self, text))
    }

    /// Allocates a blank [`ImageData`] of size `width × height` (`ctx.createImageData`).
    #[must_use]
    pub fn create_image_data(self, width: u32, height: u32) -> ImageData {
        ctx_create_image_data(self, width, height)
    }

    /// Reads pixel data from rectangle `(x, y, width, height)` (`ctx.getImageData`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the canvas is tainted or dimensions are invalid.
    pub fn get_image_data(
        self,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    ) -> Result<ImageData, JsError> {
        ctx_get_image_data(self, x, y, width, height).map_err(canvas_err)
    }

    /// Writes `image_data` onto the canvas at `(dx, dy)` (`ctx.putImageData`).
    pub fn put_image_data(self, image_data: ImageData, dx: f64, dy: f64) {
        ctx_put_image_data(self, image_data, dx, dy);
    }
}

impl ImageData {
    /// Returns the pixel width (`imageData.width`).
    #[must_use]
    pub fn width(self) -> u32 {
        image_data_width(self)
    }

    /// Returns the pixel height (`imageData.height`).
    #[must_use]
    pub fn height(self) -> u32 {
        image_data_height(self)
    }
}

fn canvas_err(err: JsValue) -> JsError {
    let detail = js_exception_message(err);
    if detail.is_empty() {
        JsError::new("canvas operation failed")
    } else {
        JsError::new(detail)
    }
}

js_bindings! {
    #[js(get = "width")]
    fn canvas_width(canvas: HtmlCanvasElement) -> u32;

    #[js(set = "width")]
    fn canvas_set_width(canvas: HtmlCanvasElement, width: u32);

    #[js(get = "height")]
    fn canvas_height(canvas: HtmlCanvasElement) -> u32;

    #[js(set = "height")]
    fn canvas_set_height(canvas: HtmlCanvasElement, height: u32);

    #[js(method = "getContext", nullable)]
    fn canvas_get_context_2d(
        canvas: HtmlCanvasElement,
        kind: &str,
    ) -> Option<CanvasRenderingContext2D>;

    #[js(method = "toDataURL", fallible)]
    fn canvas_to_data_url(canvas: HtmlCanvasElement, mime: &str) -> Result<&'static str, JsValue>;

    #[js(method = "save")]
    fn ctx_save(ctx: CanvasRenderingContext2D);

    #[js(method = "restore")]
    fn ctx_restore(ctx: CanvasRenderingContext2D);

    #[js(set = "globalAlpha")]
    fn ctx_set_global_alpha(ctx: CanvasRenderingContext2D, alpha: f64);

    #[js(set = "globalCompositeOperation")]
    fn ctx_set_global_composite_operation(ctx: CanvasRenderingContext2D, op: &str);

    #[js(method = "scale")]
    fn ctx_scale(ctx: CanvasRenderingContext2D, x: f64, y: f64);

    #[js(method = "rotate")]
    fn ctx_rotate(ctx: CanvasRenderingContext2D, angle: f64);

    #[js(method = "translate")]
    fn ctx_translate(ctx: CanvasRenderingContext2D, x: f64, y: f64);

    #[js(method = "transform")]
    fn ctx_transform(ctx: CanvasRenderingContext2D, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64);

    #[js(method = "setTransform")]
    fn ctx_set_transform(
        ctx: CanvasRenderingContext2D,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
    );

    #[js(method = "resetTransform")]
    fn ctx_reset_transform(ctx: CanvasRenderingContext2D);

    #[js(set = "fillStyle")]
    fn ctx_set_fill_style(ctx: CanvasRenderingContext2D, color: &str);

    #[js(set = "fillStyle")]
    fn ctx_set_js_fill_style(ctx: CanvasRenderingContext2D, color: JsString);

    #[js(set = "strokeStyle")]
    fn ctx_set_stroke_style(ctx: CanvasRenderingContext2D, color: &str);

    #[js(set = "strokeStyle")]
    fn ctx_set_js_stroke_style(ctx: CanvasRenderingContext2D, color: JsString);

    #[js(set = "lineWidth")]
    fn ctx_set_line_width(ctx: CanvasRenderingContext2D, width: f64);

    #[js(set = "lineCap")]
    fn ctx_set_line_cap(ctx: CanvasRenderingContext2D, cap: &str);

    #[js(set = "lineJoin")]
    fn ctx_set_line_join(ctx: CanvasRenderingContext2D, join: &str);

    #[js(set = "font")]
    fn ctx_set_font(ctx: CanvasRenderingContext2D, font: &str);

    #[js(set = "textAlign")]
    fn ctx_set_text_align(ctx: CanvasRenderingContext2D, align: &str);

    #[js(set = "textBaseline")]
    fn ctx_set_text_baseline(ctx: CanvasRenderingContext2D, baseline: &str);

    #[js(method = "fillRect")]
    fn ctx_fill_rect(ctx: CanvasRenderingContext2D, x: f64, y: f64, w: f64, h: f64);

    #[js(method = "strokeRect")]
    fn ctx_stroke_rect(ctx: CanvasRenderingContext2D, x: f64, y: f64, w: f64, h: f64);

    #[js(method = "clearRect")]
    fn ctx_clear_rect(ctx: CanvasRenderingContext2D, x: f64, y: f64, w: f64, h: f64);

    #[js(method = "beginPath")]
    fn ctx_begin_path(ctx: CanvasRenderingContext2D);

    #[js(method = "closePath")]
    fn ctx_close_path(ctx: CanvasRenderingContext2D);

    #[js(method = "moveTo")]
    fn ctx_move_to(ctx: CanvasRenderingContext2D, x: f64, y: f64);

    #[js(method = "lineTo")]
    fn ctx_line_to(ctx: CanvasRenderingContext2D, x: f64, y: f64);

    #[js(method = "arc")]
    fn ctx_arc(
        ctx: CanvasRenderingContext2D,
        x: f64,
        y: f64,
        r: f64,
        start: f64,
        end: f64,
    );

    #[js(method = "arc")]
    fn ctx_arc_ccw(
        ctx: CanvasRenderingContext2D,
        x: f64,
        y: f64,
        r: f64,
        start: f64,
        end: f64,
        ccw: bool,
    );

    #[js(method = "rect")]
    fn ctx_rect(ctx: CanvasRenderingContext2D, x: f64, y: f64, w: f64, h: f64);

    #[js(method = "quadraticCurveTo")]
    fn ctx_quadratic_curve_to(ctx: CanvasRenderingContext2D, cpx: f64, cpy: f64, x: f64, y: f64);

    #[js(method = "bezierCurveTo")]
    fn ctx_bezier_curve_to(
        ctx: CanvasRenderingContext2D,
        cp1x: f64,
        cp1y: f64,
        cp2x: f64,
        cp2y: f64,
        x: f64,
        y: f64,
    );

    #[js(method = "fill")]
    fn ctx_fill(ctx: CanvasRenderingContext2D);

    #[js(method = "stroke")]
    fn ctx_stroke(ctx: CanvasRenderingContext2D);

    #[js(method = "clip")]
    fn ctx_clip(ctx: CanvasRenderingContext2D);

    #[js(method = "fillText")]
    fn ctx_fill_text(ctx: CanvasRenderingContext2D, text: &str, x: f64, y: f64);

    #[js(method = "fillText")]
    fn ctx_fill_js_text(ctx: CanvasRenderingContext2D, text: JsString, x: f64, y: f64);

    #[js(method = "strokeText")]
    fn ctx_stroke_text(ctx: CanvasRenderingContext2D, text: &str, x: f64, y: f64);

    #[js(method = "measureText")]
    fn ctx_measure_text(ctx: CanvasRenderingContext2D, text: &str) -> JsValue;

    #[js(get = "width")]
    fn text_metrics_width(metrics: JsValue) -> f64;

    #[js(method = "createImageData")]
    fn ctx_create_image_data(ctx: CanvasRenderingContext2D, width: u32, height: u32) -> ImageData;

    #[js(method = "getImageData", fallible)]
    fn ctx_get_image_data(
        ctx: CanvasRenderingContext2D,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    ) -> Result<ImageData, JsValue>;

    #[js(method = "putImageData")]
    fn ctx_put_image_data(ctx: CanvasRenderingContext2D, data: ImageData, dx: f64, dy: f64);

    #[js(get = "width")]
    fn image_data_width(data: ImageData) -> u32;

    #[js(get = "height")]
    fn image_data_height(data: ImageData) -> u32;
}
