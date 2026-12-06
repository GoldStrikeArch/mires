//! HTML `<canvas>` and Canvas 2D rendering context bindings.

use alloc::string::{String, ToString};
use mires::{js_bindings, JsError, JsFn, JsString, JsValue};

use crate::dom::{Element, Node};
use crate::events::{Event, EventListener};

js_bindings! {
    /// An opaque browser `HTMLCanvasElement` handle.
    #[js(ts = "HTMLCanvasElement", extends(Element, Node))]
    pub type HtmlCanvasElement;

    /// An opaque browser `CanvasRenderingContext2D` handle.
    pub type CanvasRenderingContext2D;

    /// An opaque browser `ImageData` pixel buffer handle.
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

        /// Sets `ctx.strokeStyle` to a CSS color string.
        #[js(setter)]
        pub fn set_stroke_style(self, color: &str);

        /// Sets `ctx.strokeStyle` from a native [`JsString`].
        #[js(setter = "strokeStyle")]
        pub fn set_js_stroke_style(self, color: JsString);

        /// Sets `ctx.lineWidth`.
        #[js(setter)]
        pub fn set_line_width(self, width: f64);

        #[js(setter = "lineCap")]
        fn raw_set_line_cap(self, cap: &str);

        #[js(setter = "lineJoin")]
        fn raw_set_line_join(self, join: &str);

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

        /// Appends a rectangle sub-path (`ctx.rect(x, y, w, h)`).
        pub fn rect(self, x: f64, y: f64, w: f64, h: f64);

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
        /// Returns the pixel width (`imageData.width`).
        #[must_use]
        #[js(getter)]
        pub fn width(self) -> u32;

        /// Returns the pixel height (`imageData.height`).
        #[must_use]
        #[js(getter)]
        pub fn height(self) -> u32;
    }

    #[js(get = "width")]
    fn text_metrics_width(metrics: JsValue) -> f64;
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

    /// Attaches a DOM event listener to this canvas element.
    pub fn on(self, event_type: &str, handler: impl FnMut(Event) + 'static) -> EventListener {
        self.as_element().on(event_type, handler)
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

    /// Sets `ctx.textAlign`.
    pub fn set_text_align(self, align: TextAlign) {
        self.raw_set_text_align(align.as_str());
    }

    /// Sets `ctx.textBaseline`.
    pub fn set_text_baseline(self, baseline: TextBaseline) {
        self.raw_set_text_baseline(baseline.as_str());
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
