/// Bit layout of a cell: a content word and two attribute words, plus underline and link data that
/// only some cells carry.
library;

abstract final class Content {
  static const codepointMask = 0x1fffff;
  static const isCombined = 0x200000;
  static const hasContent = 0x3fffff;
  static const widthMask = 0xc00000;
  static const widthShift = 22;
}

abstract final class ColorBits {
  static const paletteMask = 0xff;
  static const rgbMask = 0xffffff;
  static const modeMask = 0x3000000;
  static const modeP16 = 0x1000000;
  static const modeP256 = 0x2000000;
  static const modeRgb = 0x3000000;
}

abstract final class FgFlags {
  static const inverse = 0x4000000;
  static const bold = 0x8000000;
  static const underline = 0x10000000;
  static const blink = 0x20000000;
  static const invisible = 0x40000000;
  static const strikethrough = 0x80000000;
}

abstract final class BgFlags {
  static const italic = 0x4000000;
  static const dim = 0x8000000;
  static const hasExtended = 0x10000000;
  static const protected = 0x20000000;
  static const overline = 0x40000000;
}

enum UnderlineStyle {
  none,
  single,
  doubled,
  curly,
  dotted,
  dashed;

  static const mask = 0x1c000000;
  static const shift = 26;

  int get bits => index << shift;
}

/// Underline style, underline colour and link of a cell. Lines share these objects, so they do not
/// change.
class ExtendedAttrs {
  const ExtendedAttrs([this._bits = 0, this.urlId = 0]);

  static const _colorMask = ColorBits.modeMask | ColorBits.rgbMask;

  final int _bits;
  final int urlId;

  /// The packed word; a linked cell reports a dashed underline.
  int get packed => urlId == 0 ? _bits : (_bits & ~UnderlineStyle.mask) | UnderlineStyle.dashed.bits;

  int get underlineColor => _bits & _colorMask;

  bool get isEmpty => _bits & UnderlineStyle.mask == 0 && urlId == 0;

  ExtendedAttrs copyWith({UnderlineStyle? underlineStyle, int? underlineColor, int? urlId}) {
    var bits = _bits;
    if (underlineStyle != null) bits = (bits & ~UnderlineStyle.mask) | underlineStyle.bits;
    if (underlineColor != null) bits = (bits & ~_colorMask) | (underlineColor & _colorMask);
    return ExtendedAttrs(bits, urlId ?? this.urlId);
  }
}

class Attributes {
  Attributes({this.fg = 0, this.bg = 0, this.extended = const ExtendedAttrs()});

  int fg;
  int bg;
  ExtendedAttrs extended;

  bool get isProtected => bg & BgFlags.protected != 0;
  bool get hasExtended => bg & BgFlags.hasExtended != 0;

  /// Replaces the extended attributes and keeps the flag that announces them in step.
  void updateExtended(ExtendedAttrs value) {
    extended = value;
    if (value.isEmpty) {
      bg &= ~BgFlags.hasExtended;
    } else {
      bg |= BgFlags.hasExtended;
    }
  }
}

/// A cell outside of a line.
class Cell extends Attributes {
  Cell() : content = 0;

  /// An empty cell of width 1.
  Cell.empty(Attributes attributes) : this.of(0, attributes);

  Cell.of(int codepoint, Attributes attributes)
    : content = codepoint | (1 << Content.widthShift),
      super(fg: attributes.fg, bg: attributes.bg, extended: attributes.extended);

  int content;

  /// Text of a cell whose content word has [Content.isCombined].
  String combined = '';

  bool get isCombined => content & Content.isCombined != 0;
}
