//! HTML `<canvas>`, Canvas 2D rendering context, gradients, and `ImageData` pixel access bindings.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use mires::{js_bindings, JsArray, JsError, JsFn, JsString, JsUint8Array, JsValue};

use crate::dom::{Element, Node};
use crate::events::{Event, EventListener, EventListenerOptions};

/// Rectangle coordinates `(x, y, width, height)` for source/destination sub-rectangle drawing
/// (see [`CanvasRenderingContext2D::draw_image_region`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanvasRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl CanvasRect {
    /// Creates a new [`CanvasRect`].
    #[must_use]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

js_bindings! {
    /// An opaque browser `HTMLCanvasElement` handle.
    #[js(ts = "HTMLCanvasElement", extends(Element, Node))]
    pub type HtmlCanvasElement;

    /// An opaque browser `CanvasRenderingContext2D` handle.
    #[js(ts = "CanvasRenderingContext2D")]
    pub type CanvasRenderingContext2D;

    /// An opaque browser `CanvasGradient` handle.
    #[js(ts = "CanvasGradient")]
    pub type CanvasGradient;

    /// An opaque browser `ImageData` pixel buffer handle.
    #[js(ts = "ImageData")]
    pub type ImageData;

    #[js(rename_all = "camelCase")]
    impl HtmlCanvasElement {
        /// Returns the canvas pixel width (`canvas.width`).
        #[must_use]
        #[js(getter)]
        pub fn width(self) -> u32;

        /// Sets the canvas pixel width (`canvas.width = width`).
        #[js(setter)]
        pub fn set_width(self, width: u32);

        /// Returns the canvas pixel height (`canvas.height`).
        #[must_use]
        #[js(getter)]
        pub fn height(self) -> u32;

        /// Sets the canvas pixel height (`canvas.height = height`).
        #[js(setter)]
        pub fn set_height(self, height: u32);

        #[js(method = "getContext", nullable)]
        fn raw_get_context_2d(self, kind: &str) -> Option<CanvasRenderingContext2D>;

        #[js(method = "toDataURL", fallible)]
        fn raw_to_data_url(self, mime: &str) -> Result<&'static str, JsValue>;

        #[js(method = "toDataURL", fallible)]
        fn raw_to_data_url_quality(
            self,
            mime: &str,
            quality: f64,
        ) -> Result<&'static str, JsValue>;
    }

    #[js(rename_all = "camelCase")]
    impl CanvasGradient {
        /// Adds a color stop at `offset` (`0.0..=1.0`, `gradient.addColorStop(offset, color)`).
        pub fn add_color_stop(self, offset: f64, color: &str);
    }

    #[js(rename_all = "camelCase")]
    impl CanvasRenderingContext2D {
        /// Pushes the current drawing state onto the stack (`ctx.save()`).
        pub fn save(self);

        /// Restores the most recently saved drawing state (`ctx.restore()`).
        pub fn restore(self);

        /// Sets `ctx.globalAlpha` (`0.0..=1.0`).
        #[js(setter)]
        pub fn set_global_alpha(self, alpha: f64);

        /// Sets `ctx.globalCompositeOperation` (e.g. `"source-over"`, `"multiply"`).
        #[js(setter)]
        pub fn set_global_composite_operation(self, op: &str);

        /// Applies a scaling transformation (`ctx.scale(x, y)`).
        pub fn scale(self, x: f64, y: f64);

        /// Applies a clockwise rotation in radians (`ctx.rotate(angle)`).
        pub fn rotate(self, angle: f64);

        /// Applies a translation transformation (`ctx.translate(x, y)`).
        pub fn translate(self, x: f64, y: f64);

        /// Multiplies the current transform by matrix `[a, b, c, d, e, f]` (`ctx.transform`).
        pub fn transform(self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64);

        /// Resets and sets the transform to matrix `[a, b, c, d, e, f]` (`ctx.setTransform`).
        pub fn set_transform(self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64);

        /// Resets the transform to the identity matrix (`ctx.resetTransform()`).
        pub fn reset_transform(self);

        /// Sets `ctx.fillStyle` to a CSS color string.
        #[js(setter)]
        pub fn set_fill_style(self, color: &str);

        /// Sets `ctx.fillStyle` from a native [`JsString`].
        #[js(setter = "fillStyle")]
        pub fn set_js_fill_style(self, color: JsString);

        /// Sets `ctx.fillStyle` to a [`CanvasGradient`].
        #[js(setter = "fillStyle")]
        pub fn set_fill_style_gradient(self, gradient: CanvasGradient);

        /// Sets `ctx.strokeStyle` to a CSS color string.
        #[js(setter)]
        pub fn set_stroke_style(self, color: &str);

        /// Sets `ctx.strokeStyle` from a native [`JsString`].
        #[js(setter = "strokeStyle")]
        pub fn set_js_stroke_style(self, color: JsString);

        /// Sets `ctx.strokeStyle` to a [`CanvasGradient`].
        #[js(setter = "strokeStyle")]
        pub fn set_stroke_style_gradient(self, gradient: CanvasGradient);

        /// Sets `ctx.lineWidth`.
        #[js(setter)]
        pub fn set_line_width(self, width: f64);

        #[js(setter = "lineCap")]
        fn raw_set_line_cap(self, cap: &str);

        #[js(setter = "lineJoin")]
        fn raw_set_line_join(self, join: &str);

        #[js(method = "setLineDash")]
        fn raw_set_line_dash(self, segments: JsArray<f64>);

        /// Reads `ctx.lineDashOffset`.
        #[must_use]
        #[js(getter)]
        pub fn line_dash_offset(self) -> f64;

        /// Sets `ctx.lineDashOffset`.
        #[js(setter)]
        pub fn set_line_dash_offset(self, offset: f64);

        /// Reads `ctx.shadowBlur`.
        #[must_use]
        #[js(getter)]
        pub fn shadow_blur(self) -> f64;

        /// Sets `ctx.shadowBlur`.
        #[js(setter)]
        pub fn set_shadow_blur(self, blur: f64);

        #[js(getter = "shadowColor")]
        fn raw_shadow_color(self) -> &'static str;

        /// Sets `ctx.shadowColor`.
        #[js(setter)]
        pub fn set_shadow_color(self, color: &str);

        /// Reads `ctx.shadowOffsetX`.
        #[must_use]
        #[js(getter)]
        pub fn shadow_offset_x(self) -> f64;

        /// Sets `ctx.shadowOffsetX`.
        #[js(setter)]
        pub fn set_shadow_offset_x(self, offset: f64);

        /// Reads `ctx.shadowOffsetY`.
        #[must_use]
        #[js(getter)]
        pub fn shadow_offset_y(self) -> f64;

        /// Sets `ctx.shadowOffsetY`.
        #[js(setter)]
        pub fn set_shadow_offset_y(self, offset: f64);

        /// Creates a linear [`CanvasGradient`] along `(x0, y0) -> (x1, y1)`.
        #[must_use]
        pub fn create_linear_gradient(
            self,
            x0: f64,
            y0: f64,
            x1: f64,
            y1: f64,
        ) -> CanvasGradient;

        /// Creates a radial [`CanvasGradient`] between circles `(x0, y0, r0)` and `(x1, y1, r1)`.
        #[must_use]
        pub fn create_radial_gradient(
            self,
            x0: f64,
            y0: f64,
            r0: f64,
            x1: f64,
            y1: f64,
            r1: f64,
        ) -> CanvasGradient;

        /// Sets `ctx.font` (CSS font shorthand, e.g. `"14px sans-serif"`).
        #[js(setter)]
        pub fn set_font(self, font: &str);

        #[js(setter = "textAlign")]
        fn raw_set_text_align(self, align: &str);

        #[js(setter = "textBaseline")]
        fn raw_set_text_baseline(self, baseline: &str);

        /// Draws a filled rectangle (`ctx.fillRect(x, y, w, h)`).
        pub fn fill_rect(self, x: f64, y: f64, w: f64, h: f64);

        /// Draws a stroked rectangle (`ctx.strokeRect(x, y, w, h)`).
        pub fn stroke_rect(self, x: f64, y: f64, w: f64, h: f64);

        /// Clears a rectangle to transparent black (`ctx.clearRect(x, y, w, h)`).
        pub fn clear_rect(self, x: f64, y: f64, w: f64, h: f64);

        /// Starts a new path (`ctx.beginPath()`).
        pub fn begin_path(self);

        /// Closes the current sub-path (`ctx.closePath()`).
        pub fn close_path(self);

        /// Moves the path pen to `(x, y)` (`ctx.moveTo`).
        pub fn move_to(self, x: f64, y: f64);

        /// Appends a straight line segment to `(x, y)` (`ctx.lineTo`).
        pub fn line_to(self, x: f64, y: f64);

        /// Appends a circular arc (`ctx.arc(x, y, radius, startAngle, endAngle)`).
        pub fn arc(self, x: f64, y: f64, radius: f64, start_angle: f64, end_angle: f64);

        /// Appends a circular arc with explicit direction (`ctx.arc(..., counterclockwise)`).
        #[js(method = "arc")]
        pub fn arc_ccw(
            self,
            x: f64,
            y: f64,
            radius: f64,
            start_angle: f64,
            end_angle: f64,
            counterclockwise: bool,
        );

        /// Appends a circular arc tangent to `(x1, y1)` and `(x2, y2)` with `radius` (`ctx.arcTo`).
        pub fn arc_to(self, x1: f64, y1: f64, x2: f64, y2: f64, radius: f64);

        #[expect(
            clippy::too_many_arguments,
            reason = "matches CanvasRenderingContext2D.ellipse standard Web API signature"
        )]
        #[js(method = "ellipse")]
        fn raw_ellipse(
            self,
            x: f64,
            y: f64,
            radius_x: f64,
            radius_y: f64,
            rotation: f64,
            start_angle: f64,
            end_angle: f64,
        );

        #[expect(
            clippy::too_many_arguments,
            reason = "matches CanvasRenderingContext2D.ellipse counterclockwise overload"
        )]
        #[js(method = "ellipse")]
        fn raw_ellipse_ccw(
            self,
            x: f64,
            y: f64,
            radius_x: f64,
            radius_y: f64,
            rotation: f64,
            start_angle: f64,
            end_angle: f64,
            counterclockwise: bool,
        );

        /// Appends a rectangle sub-path (`ctx.rect(x, y, w, h)`).
        pub fn rect(self, x: f64, y: f64, w: f64, h: f64);

        /// Appends a rounded rectangle sub-path with uniform corner `radius` (`ctx.roundRect`).
        pub fn round_rect(self, x: f64, y: f64, w: f64, h: f64, radius: f64);

        #[js(method = "roundRect")]
        fn raw_round_rect_radii(self, x: f64, y: f64, w: f64, h: f64, radii: JsArray<f64>);

        /// Appends a quadratic Bézier curve (`ctx.quadraticCurveTo`).
        pub fn quadratic_curve_to(self, cpx: f64, cpy: f64, x: f64, y: f64);

        /// Appends a cubic Bézier curve (`ctx.bezierCurveTo`).
        pub fn bezier_curve_to(
            self,
            cp1x: f64,
            cp1y: f64,
            cp2x: f64,
            cp2y: f64,
            x: f64,
            y: f64,
        );

        /// Fills the current path (`ctx.fill()`).
        pub fn fill(self);

        /// Strokes the current path (`ctx.stroke()`).
        pub fn stroke(self);

        /// Clips subsequent drawing to the current path (`ctx.clip()`).
        pub fn clip(self);

        /// Draws filled text at `(x, y)` (`ctx.fillText`).
        pub fn fill_text(self, text: &str, x: f64, y: f64);

        /// Draws filled text from a native [`JsString`] at `(x, y)` (`ctx.fillText`).
        #[js(method = "fillText")]
        pub fn fill_js_text(self, text: JsString, x: f64, y: f64);

        /// Draws stroked text at `(x, y)` (`ctx.strokeText`).
        pub fn stroke_text(self, text: &str, x: f64, y: f64);

        #[js(method = "measureText")]
        fn raw_measure_text(self, text: &str) -> JsValue;

        #[js(method = "drawImage")]
        fn raw_draw_image(self, image: JsValue, dx: f64, dy: f64);

        #[js(method = "drawImage")]
        fn raw_draw_image_sized(self, image: JsValue, dx: f64, dy: f64, dw: f64, dh: f64);

        #[expect(
            clippy::too_many_arguments,
            reason = "matches CanvasRenderingContext2D.drawImage 9-argument overload"
        )]
        #[js(method = "drawImage")]
        fn raw_draw_image_subrect(
            self,
            image: JsValue,
            sx: f64,
            sy: f64,
            sw: f64,
            sh: f64,
            dx: f64,
            dy: f64,
            dw: f64,
            dh: f64,
        );

        /// Allocates a blank [`ImageData`] of size `width × height` (`ctx.createImageData`).
        #[must_use]
        pub fn create_image_data(self, width: u32, height: u32) -> ImageData;

        #[js(method = "getImageData", fallible)]
        fn raw_get_image_data(
            self,
            x: f64,
            y: f64,
            width: f64,
            height: f64,
        ) -> Result<ImageData, JsValue>;

        /// Writes `image_data` onto the canvas at `(dx, dy)` (`ctx.putImageData`).
        pub fn put_image_data(self, image_data: ImageData, dx: f64, dy: f64);
    }

    impl ImageData {
        #[js(constructor, fallible)]
        fn raw_new(width: u32, height: u32) -> Result<Self, JsValue>;

        #[js(constructor, fallible)]
        fn raw_new_with_data(data: JsValue, width: u32, height: u32) -> Result<Self, JsValue>;

        /// Returns the pixel width (`imageData.width`).
        #[must_use]
        #[js(getter)]
        pub fn width(self) -> u32;

        /// Returns the pixel height (`imageData.height`).
        #[must_use]
        #[js(getter)]
        pub fn height(self) -> u32;

        #[js(getter = "data")]
        fn raw_data(self) -> JsValue;
    }

    #[js(get = "width")]
    fn text_metrics_width(metrics: JsValue) -> f64;

    #[js(get = "buffer")]
    fn typed_array_buffer(view: JsValue) -> JsValue;

    #[js(get = "byteOffset")]
    fn typed_array_byte_offset(view: JsValue) -> usize;

    #[js(get = "byteLength")]
    fn typed_array_byte_length(view: JsValue) -> usize;

    #[js(new = "Uint8Array")]
    fn uint8_array_view(buffer: JsValue, byte_offset: usize, byte_length: usize) -> JsUint8Array;

    #[js(new = "Uint8ClampedArray")]
    fn uint8_clamped_view(buffer: JsValue, byte_offset: usize, byte_length: usize) -> JsValue;

    #[js(method = "set")]
    fn clamped_set_from_u8(target: JsValue, source: JsUint8Array);

    #[js(index)]
    fn clamped_get_byte(target: JsValue, index: usize) -> u8;

    #[js(index_set)]
    fn clamped_set_byte(target: JsValue, index: usize, value: u8);
}

impl HtmlCanvasElement {
    /// Views this canvas as a generic [`Element`].
    #[must_use]
    pub fn as_element(self) -> Element {
        self.into()
    }

    /// Obtains the 2D rendering context (`canvas.getContext("2d")`).
    #[must_use]
    pub fn context_2d(self) -> Option<CanvasRenderingContext2D> {
        self.raw_get_context_2d("2d")
    }

    /// Encodes the canvas contents as a `data:` URL (`canvas.toDataURL(mime)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the canvas is tainted by cross-origin image data.
    pub fn to_data_url(self, mime: &str) -> Result<String, JsError> {
        self.raw_to_data_url(mime)
            .map(str::to_string)
            .map_err(|err| crate::js_err("canvas operation failed", err))
    }

    /// Encodes the canvas contents as a `data:` URL with explicit encoder quality (`0.0..=1.0`,
    /// e.g. for `"image/jpeg"` or `"image/webp"`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if the canvas is tainted by cross-origin image data.
    pub fn to_data_url_with_quality(self, mime: &str, quality: f64) -> Result<String, JsError> {
        self.raw_to_data_url_quality(mime, quality)
            .map(str::to_string)
            .map_err(|err| crate::js_err("canvas operation failed", err))
    }

    /// Attaches a DOM event listener to this canvas element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
    }

    /// Attaches a DOM event listener with [`EventListenerOptions`] to this canvas element.
    pub fn on_with_options(
        self,
        event_type: &str,
        options: EventListenerOptions,
        handler: impl FnMut(Event) + 'static,
    ) -> EventListener {
        self.as_element()
            .on_with_options(event_type, options, handler)
    }

    /// Attaches a typed [`JsFn`] DOM event listener to this canvas element.
    pub fn on_fn(self, event_type: &str, listener: JsFn<(Event,), ()>) -> EventListener {
        self.as_element().on_fn(event_type, listener)
    }
}

/// Line cap style for Canvas 2D strokes (`ctx.lineCap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineCap {
    /// Ends lines squared off at the endpoints (`"butt"`).
    Butt,
    /// Rounds the ends of lines (`"round"`).
    Round,
    /// Extends lines past endpoints with a square cap (`"square"`).
    Square,
}

impl LineCap {
    /// Returns the Canvas 2D string value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Butt => "butt",
            Self::Round => "round",
            Self::Square => "square",
        }
    }
}

/// Corner join style for Canvas 2D strokes (`ctx.lineJoin`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineJoin {
    /// Fills an additional triangular bevel at corners (`"bevel"`).
    Bevel,
    /// Rounds off corners (`"round"`).
    Round,
    /// Extends outer edges to a sharp point (`"miter"`).
    Miter,
}

impl LineJoin {
    /// Returns the Canvas 2D string value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bevel => "bevel",
            Self::Round => "round",
            Self::Miter => "miter",
        }
    }
}

/// Horizontal text alignment for Canvas 2D text drawing (`ctx.textAlign`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Right,
    Center,
    Start,
    End,
}

impl TextAlign {
    /// Returns the Canvas 2D string value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Center => "center",
            Self::Start => "start",
            Self::End => "end",
        }
    }
}

/// Vertical text baseline for Canvas 2D text drawing (`ctx.textBaseline`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextBaseline {
    Top,
    Hanging,
    Middle,
    Alphabetic,
    Ideographic,
    Bottom,
}

impl TextBaseline {
    /// Returns the Canvas 2D string value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Hanging => "hanging",
            Self::Middle => "middle",
            Self::Alphabetic => "alphabetic",
            Self::Ideographic => "ideographic",
            Self::Bottom => "bottom",
        }
    }
}

impl CanvasRenderingContext2D {
    /// Saves the current drawing state (`ctx.save()`), invokes `f(self)`, and guarantees
    /// `ctx.restore()` runs via an RAII drop guard even on early return or panic unwind.
    pub fn with_saved<R>(self, f: impl FnOnce(Self) -> R) -> R {
        struct RestoreGuard(CanvasRenderingContext2D);
        impl Drop for RestoreGuard {
            fn drop(&mut self) {
                self.0.restore();
            }
        }
        self.save();
        let _guard = RestoreGuard(self);
        f(self)
    }

    /// Sets `ctx.lineCap`.
    pub fn set_line_cap(self, cap: LineCap) {
        self.raw_set_line_cap(cap.as_str());
    }

    /// Sets `ctx.lineJoin`.
    pub fn set_line_join(self, join: LineJoin) {
        self.raw_set_line_join(join.as_str());
    }

    /// Sets the stroke dash pattern (`ctx.setLineDash(segments)`).
    pub fn set_line_dash(self, segments: &[f64]) {
        let mut arr = JsArray::<f64>::new();
        for &seg in segments {
            arr.push(seg);
        }
        self.raw_set_line_dash(arr);
    }

    /// Reads `ctx.shadowColor`.
    #[must_use]
    pub fn shadow_color(self) -> String {
        self.raw_shadow_color().to_string()
    }

    /// Sets `ctx.textAlign`.
    pub fn set_text_align(self, align: TextAlign) {
        self.raw_set_text_align(align.as_str());
    }

    /// Sets `ctx.textBaseline`.
    pub fn set_text_baseline(self, baseline: TextBaseline) {
        self.raw_set_text_baseline(baseline.as_str());
    }

    /// Appends an elliptical arc (`ctx.ellipse`).
    #[expect(
        clippy::too_many_arguments,
        reason = "matches CanvasRenderingContext2D.ellipse standard Web API signature"
    )]
    pub fn ellipse(
        self,
        x: f64,
        y: f64,
        radius_x: f64,
        radius_y: f64,
        rotation: f64,
        start_angle: f64,
        end_angle: f64,
    ) {
        self.raw_ellipse(x, y, radius_x, radius_y, rotation, start_angle, end_angle);
    }

    /// Appends an elliptical arc with explicit direction (`ctx.ellipse(..., counterclockwise)`).
    #[expect(
        clippy::too_many_arguments,
        reason = "matches CanvasRenderingContext2D.ellipse counterclockwise overload"
    )]
    pub fn ellipse_ccw(
        self,
        x: f64,
        y: f64,
        radius_x: f64,
        radius_y: f64,
        rotation: f64,
        start_angle: f64,
        end_angle: f64,
        counterclockwise: bool,
    ) {
        self.raw_ellipse_ccw(
            x,
            y,
            radius_x,
            radius_y,
            rotation,
            start_angle,
            end_angle,
            counterclockwise,
        );
    }

    /// Appends a rounded rectangle sub-path with per-corner `radii` (`ctx.roundRect`).
    pub fn round_rect_radii(self, x: f64, y: f64, w: f64, h: f64, radii: &[f64]) {
        let mut arr = JsArray::<f64>::new();
        for &r in radii {
            arr.push(r);
        }
        self.raw_round_rect_radii(x, y, w, h, arr);
    }

    /// Draws `image` (`HtmlCanvasElement`, `<img>`, `<video>`, `ImageBitmap`, etc.) at `(dx, dy)`
    /// (`ctx.drawImage(image, dx, dy)`).
    pub fn draw_image(self, image: impl Into<JsValue>, dx: f64, dy: f64) {
        self.raw_draw_image(image.into(), dx, dy);
    }

    /// Draws `image` scaled to `(dw, dh)` at `(dx, dy)` (`ctx.drawImage(image, dx, dy, dw, dh)`).
    pub fn draw_image_sized(self, image: impl Into<JsValue>, dx: f64, dy: f64, dw: f64, dh: f64) {
        self.raw_draw_image_sized(image.into(), dx, dy, dw, dh);
    }

    /// Draws the source rectangle `src` of `image` into destination rectangle `dst`
    /// (`ctx.drawImage(image, sx, sy, sw, sh, dx, dy, dw, dh)`).
    pub fn draw_image_region(self, image: impl Into<JsValue>, src: CanvasRect, dst: CanvasRect) {
        self.raw_draw_image_subrect(
            image.into(),
            src.x,
            src.y,
            src.width,
            src.height,
            dst.x,
            dst.y,
            dst.width,
            dst.height,
        );
    }

    /// Measures the width of `text` in the current font (`ctx.measureText(text).width`).
    #[must_use]
    pub fn measure_text_width(self, text: &str) -> f64 {
        text_metrics_width(self.raw_measure_text(text))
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
        self.raw_get_image_data(x, y, width, height)
            .map_err(|err| crate::js_err("canvas operation failed", err))
    }
}

fn image_data_byte_len(width: u32, height: u32) -> Result<usize, JsError> {
    if width == 0 || height == 0 {
        return Err(JsError::new("ImageData width and height must be non-zero"));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| JsError::new("ImageData dimensions overflow byte length"))
}

impl ImageData {
    /// Allocates a blank transparent-black `ImageData` of size `width × height`
    /// (`new ImageData(width, height)`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if `width` or `height` is zero or allocation fails.
    pub fn new(width: u32, height: u32) -> Result<Self, JsError> {
        let _ = image_data_byte_len(width, height)?;
        Self::raw_new(width, height).map_err(|err| crate::js_err("ImageData::new failed", err))
    }

    /// Constructs an `ImageData` from packed RGBA bytes (`bytes.len() == width * height * 4`).
    ///
    /// # Errors
    ///
    /// Returns [`JsError`] if dimensions are zero, `bytes.len()` does not match `width * height * 4`,
    /// or the browser rejects construction.
    pub fn from_bytes(bytes: &[u8], width: u32, height: u32) -> Result<Self, JsError> {
        let expected = image_data_byte_len(width, height)?;
        if bytes.len() != expected {
            return Err(JsError::new(
                "ImageData::from_bytes: byte length must equal width * height * 4",
            ));
        }
        let u8_arr = JsUint8Array::from_slice(bytes);
        let raw_u8 = u8_arr.as_value();
        let clamped = uint8_clamped_view(
            typed_array_buffer(raw_u8),
            typed_array_byte_offset(raw_u8),
            typed_array_byte_length(raw_u8),
        );
        Self::raw_new_with_data(clamped, width, height)
            .map_err(|err| crate::js_err("ImageData::from_bytes failed", err))
    }

    /// Returns the raw backing `Uint8ClampedArray` (`imageData.data`).
    #[must_use]
    pub fn data_raw(&self) -> JsValue {
        self.raw_data()
    }

    /// Returns a zero-copy [`JsUint8Array`] view over the same backing `ArrayBuffer` as
    /// `imageData.data`.
    #[must_use]
    pub fn data_u8_view(&self) -> JsUint8Array {
        let data = self.raw_data();
        uint8_array_view(
            typed_array_buffer(data),
            typed_array_byte_offset(data),
            typed_array_byte_length(data),
        )
    }

    /// Copies all packed RGBA pixel bytes into a Rust `Vec<u8>`.
    #[must_use]
    pub fn data_bytes(&self) -> Vec<u8> {
        self.data_u8_view().to_vec()
    }

    /// Copies packed RGBA bytes from `bytes` into `imageData.data` starting at byte 0.
    ///
    /// # Panics
    ///
    /// Panics if `bytes.len()` exceeds `imageData.data.byteLength`.
    pub fn set_data_bytes(&self, bytes: &[u8]) {
        let data = self.raw_data();
        let capacity = typed_array_byte_length(data);
        assert!(
            bytes.len() <= capacity,
            "ImageData::set_data_bytes: slice length exceeds ImageData byte length"
        );
        clamped_set_from_u8(data, JsUint8Array::from_slice(bytes));
    }

    /// Reads the `[r, g, b, a]` pixel at `(x, y)`, or `None` if out of bounds.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        let w = self.width();
        let h = self.height();
        if x >= w || y >= h {
            return None;
        }
        let offset = (y as usize)
            .checked_mul(w as usize)?
            .checked_add(x as usize)?
            .checked_mul(4)?;
        let data = self.raw_data();
        Some([
            clamped_get_byte(data, offset),
            clamped_get_byte(data, offset + 1),
            clamped_get_byte(data, offset + 2),
            clamped_get_byte(data, offset + 3),
        ])
    }

    /// Writes `[r, g, b, a]` to pixel `(x, y)`. Out-of-bounds coordinates are ignored.
    pub fn set_pixel(&self, x: u32, y: u32, rgba: [u8; 4]) {
        let w = self.width();
        let h = self.height();
        if x >= w || y >= h {
            return;
        }
        let Some(offset) = (y as usize)
            .checked_mul(w as usize)
            .and_then(|row| row.checked_add(x as usize))
            .and_then(|px| px.checked_mul(4))
        else {
            return;
        };
        let data = self.raw_data();
        clamped_set_byte(data, offset, rgba[0]);
        clamped_set_byte(data, offset + 1, rgba[1]);
        clamped_set_byte(data, offset + 2, rgba[2]);
        clamped_set_byte(data, offset + 3, rgba[3]);
    }
}
