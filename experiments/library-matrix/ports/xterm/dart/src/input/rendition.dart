import '../buffer/attributes.dart';
import '../parser/params.dart';
import 'input_handler.dart';

const _defaultMask = ~(ColorBits.modeMask | ColorBits.rgbMask);
const _paletteKeep = ~(ColorBits.modeMask | ColorBits.paletteMask);

int _palette16(int word, int index) => (word & _paletteKeep) | ColorBits.modeP16 | index;

/// [mode] is 2 for truecolor and 5 for the palette; anything else leaves the colour alone.
int _updateColor(int word, int mode, int c1, int c2, int c3) => switch (mode) {
  2 => ((word | ColorBits.modeRgb) & ~ColorBits.rgbMask) | (c1 & 255) << 16 | (c2 & 255) << 8 | c3 & 255,
  5 => (word & _paletteKeep) | ColorBits.modeP256 | c1 & 255,
  _ => word,
};

/// SGR.
extension RenditionHandlers on InputHandler {
  void _resetAttributes() {
    attributes.fg = 0;
    attributes.bg = 0;
    attributes.updateExtended(attributes.extended.copyWith(underlineStyle: .none, underlineColor: 0));
  }

  void _underline(UnderlineStyle style) {
    if (style == .none) {
      attributes.fg &= ~FgFlags.underline;
    } else {
      attributes.fg |= FgFlags.underline;
    }
    attributes.updateExtended(attributes.extended.copyWith(underlineStyle: style));
  }

  /// Reads a colour from `38`, `48` or `58` on, in semicolon or colon form, and returns how many
  /// further parameters it took. The colours sit at 3 to 5; position 2 is the colour space, which
  /// only the colon form can have.
  int _extractColor(Params params, int position) {
    const length = 6;
    // One longer, since a sub-parameter can land just past the end.
    final accu = [0, 0, -1, 0, 0, 0, 0];
    var colorSpace = 0;
    var advance = 0;
    do {
      accu[advance + colorSpace] = params[position + advance];
      final subParams = params.subParams(position + advance);
      if (subParams != null) {
        var i = 0;
        do {
          if (accu[1] == 5) colorSpace = 1;
          accu[advance + i + 1 + colorSpace] = subParams[i];
        } while (++i < subParams.length && i + advance + 1 + colorSpace < length);
        break;
      }
      if ((accu[1] == 5 && advance + colorSpace >= 2) || (accu[1] == 2 && advance + colorSpace >= 5)) break;
      if (accu[1] != 0) colorSpace = 1;
    } while (++advance + position < params.length && advance + colorSpace < length);

    for (var i = 2; i < length; i++) {
      if (accu[i] == -1) accu[i] = 0;
    }
    final [target, mode, _, c1, c2, c3, _] = accu;
    switch (target) {
      case 38:
        attributes.fg = _updateColor(attributes.fg, mode, c1, c2, c3);
      case 48:
        attributes.bg = _updateColor(attributes.bg, mode, c1, c2, c3);
      case 58:
        final color = _updateColor(attributes.extended.underlineColor, mode, c1, c2, c3);
        attributes.extended = attributes.extended.copyWith(underlineColor: color);
    }
    return advance;
  }

  bool charAttributes(Params params) {
    if (params.length == 1 && params[0] == 0) {
      _resetAttributes();
      return true;
    }
    final attributes = this.attributes;
    for (var i = 0; i < params.length; i++) {
      final p = params[i];
      switch (p) {
        case >= 30 && <= 37:
          attributes.fg = _palette16(attributes.fg, p - 30);
        case >= 40 && <= 47:
          attributes.bg = _palette16(attributes.bg, p - 40);
        case >= 90 && <= 97:
          attributes.fg = _palette16(attributes.fg, (p - 90) | 8);
        case >= 100 && <= 107:
          attributes.bg = _palette16(attributes.bg, (p - 100) | 8);
        case 0:
          _resetAttributes();
        case 1:
          attributes.fg |= FgFlags.bold;
        case 2:
          attributes.bg |= BgFlags.dim;
        case 3:
          attributes.bg |= BgFlags.italic;
        case 4:
          final style = params.subParams(i)?.first ?? 1;
          _underline(style >= 0 && style < UnderlineStyle.values.length ? UnderlineStyle.values[style] : .single);
        case 5:
          attributes.fg |= FgFlags.blink;
        case 7:
          attributes.fg |= FgFlags.inverse;
        case 8:
          attributes.fg |= FgFlags.invisible;
        case 9:
          attributes.fg |= FgFlags.strikethrough;
        case 21:
          _underline(.doubled);
        case 22:
          attributes.fg &= ~FgFlags.bold;
          attributes.bg &= ~BgFlags.dim;
        case 23:
          attributes.bg &= ~BgFlags.italic;
        case 24:
          _underline(.none);
        case 25:
          attributes.fg &= ~FgFlags.blink;
        case 27:
          attributes.fg &= ~FgFlags.inverse;
        case 28:
          attributes.fg &= ~FgFlags.invisible;
        case 29:
          attributes.fg &= ~FgFlags.strikethrough;
        case 39:
          attributes.fg &= _defaultMask;
        case 49:
          attributes.bg &= _defaultMask;
        case 38 || 48 || 58:
          i += _extractColor(params, i);
        case 53:
          attributes.bg |= BgFlags.overline;
        case 55:
          attributes.bg &= ~BgFlags.overline;
        case 59:
          attributes.updateExtended(attributes.extended.copyWith(underlineColor: -1));
      }
    }
    return true;
  }
}
