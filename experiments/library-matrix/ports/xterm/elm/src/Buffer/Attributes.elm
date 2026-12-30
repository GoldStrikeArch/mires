module Buffer.Attributes exposing
    ( Attributes
    , Extended
    , UnderlineStyle(..)
    , bg
    , color
    , colorMask
    , default
    , fg
    , hasExtended
    , isProtected
    , noExtended
    , packed
    , underlineColor
    , updateExtended
    , withUnderlineColor
    , withUnderlineStyle
    )

{-| Bit layout of the two attribute words of a cell, plus underline and link data that only some
cells carry.
-}

import Bits
import Bitwise


type alias Attributes =
    { fg : Int
    , bg : Int
    , extended : Extended
    }


color =
    { paletteMask = 0xFF
    , rgbMask = 0x00FFFFFF
    , modeMask = 0x03000000
    , modeP16 = 0x01000000
    , modeP256 = 0x02000000
    , modeRgb = 0x03000000
    }


colorMask : Int
colorMask =
    0x03FFFFFF


{-| Flags of the foreground word.
-}
fg =
    { inverse = 0x04000000
    , bold = 0x08000000
    , underline = 0x10000000
    , blink = 0x20000000
    , invisible = 0x40000000
    , strikethrough = Bitwise.shiftLeftBy 31 1
    }


{-| Flags of the background word.
-}
bg =
    { italic = 0x04000000
    , dim = 0x08000000
    , hasExtended = 0x10000000
    , protected = 0x20000000
    , overline = 0x40000000
    }


default : Attributes
default =
    { fg = 0, bg = 0, extended = noExtended }


isProtected : Attributes -> Bool
isProtected attributes =
    Bits.has bg.protected attributes.bg


hasExtended : { a | bg : Int } -> Bool
hasExtended attributes =
    Bits.has bg.hasExtended attributes.bg


{-| Replaces the extended attributes and keeps the flag that announces them in step.
-}
updateExtended : (Extended -> Extended) -> Attributes -> Attributes
updateExtended change attributes =
    let
        extended =
            change attributes.extended
    in
    { attributes
        | extended = extended
        , bg =
            if isEmpty extended then
                Bits.clear bg.hasExtended attributes.bg

            else
                Bits.set bg.hasExtended attributes.bg
    }



-- EXTENDED ATTRIBUTES


{-| Underline style and colour in one word, and the link of a cell; 0 is no link.
-}
type alias Extended =
    { bits : Int
    , urlId : Int
    }


type UnderlineStyle
    = NoUnderline
    | Single
    | Double
    | Curly
    | Dotted
    | Dashed


noExtended : Extended
noExtended =
    { bits = 0, urlId = 0 }


styleMask : Int
styleMask =
    0x1C000000


styleCode : UnderlineStyle -> Int
styleCode style =
    case style of
        NoUnderline ->
            0

        Single ->
            1

        Double ->
            2

        Curly ->
            3

        Dotted ->
            4

        Dashed ->
            5


withUnderlineStyle : UnderlineStyle -> Extended -> Extended
withUnderlineStyle style extended =
    { extended
        | bits =
            extended.bits
                |> Bits.clear styleMask
                |> Bits.set (Bitwise.shiftLeftBy 26 (styleCode style))
    }


withUnderlineColor : Int -> Extended -> Extended
withUnderlineColor value extended =
    { extended
        | bits =
            extended.bits
                |> Bits.clear colorMask
                |> Bits.set (Bitwise.and colorMask value)
    }


underlineColor : Extended -> Int
underlineColor extended =
    Bitwise.and colorMask extended.bits


isEmpty : Extended -> Bool
isEmpty extended =
    not (Bits.has styleMask extended.bits) && extended.urlId == 0


{-| The packed word; a linked cell reports a dashed underline.
-}
packed : Extended -> Int
packed extended =
    if extended.urlId == 0 then
        extended.bits

    else
        (withUnderlineStyle Dashed extended).bits
