// Functions of the platform that dart:math does not have, or that round differently.

import 'dart:js_interop';

@JS('Math.hypot')
external double hypot(double a, double b);

/// Rounds a half up; `double.round` rounds it away from zero.
@JS('Math.round')
external double roundHalfUp(double value);

/// The only 32-bit wrapping multiplication: `*` on web ints is a double
/// multiplication.
@JS('Math.imul')
external int imul(int a, int b);
