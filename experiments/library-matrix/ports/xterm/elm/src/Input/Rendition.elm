module Input.Rendition exposing (charAttributes)

{-| SGR.
-}

import Array exposing (Array)
import Bits
import Bitwise
import Buffer.Attributes as Attributes exposing (Attributes, UnderlineStyle(..), bg, color, colorMask, fg)
import Input.State as State exposing (State)
import Parser.Params exposing (Param)


charAttributes : List Param -> State -> State
charAttributes params =
    State.updateAttributes (applyAll params)


applyAll : List Param -> Attributes -> Attributes
applyAll params attributes =
    case params of
        [] ->
            attributes

        param :: rest ->
            if param.value == 38 || param.value == 48 || param.value == 58 then
                let
                    ( colored, left ) =
                        applyColor param.value params attributes
                in
                applyAll left colored

            else
                applyAll rest (apply param attributes)


updateFg : (Int -> Int) -> Attributes -> Attributes
updateFg change attributes =
    { attributes | fg = change attributes.fg }


updateBg : (Int -> Int) -> Attributes -> Attributes
updateBg change attributes =
    { attributes | bg = change attributes.bg }


{-| Applies one attribute other than a palette index or truecolor.
-}
apply : Param -> Attributes -> Attributes
apply param =
    case param.value of
        0 ->
            reset

        1 ->
            updateFg (Bits.set fg.bold)

        2 ->
            updateBg (Bits.set bg.dim)

        3 ->
            updateBg (Bits.set bg.italic)

        4 ->
            underline (underlineStyle (List.head param.subParams))

        5 ->
            updateFg (Bits.set fg.blink)

        7 ->
            updateFg (Bits.set fg.inverse)

        8 ->
            updateFg (Bits.set fg.invisible)

        9 ->
            updateFg (Bits.set fg.strikethrough)

        21 ->
            underline Double

        22 ->
            updateFg (Bits.clear fg.bold) >> updateBg (Bits.clear bg.dim)

        23 ->
            updateBg (Bits.clear bg.italic)

        24 ->
            underline NoUnderline

        25 ->
            updateFg (Bits.clear fg.blink)

        27 ->
            updateFg (Bits.clear fg.inverse)

        28 ->
            updateFg (Bits.clear fg.invisible)

        29 ->
            updateFg (Bits.clear fg.strikethrough)

        39 ->
            updateFg (Bits.clear colorMask)

        49 ->
            updateBg (Bits.clear colorMask)

        53 ->
            updateBg (Bits.set bg.overline)

        55 ->
            updateBg (Bits.clear bg.overline)

        59 ->
            Attributes.updateExtended (Attributes.withUnderlineColor -1)

        code ->
            if code >= 30 && code <= 37 then
                updateFg (palette16 (code - 30))

            else if code >= 40 && code <= 47 then
                updateBg (palette16 (code - 40))

            else if code >= 90 && code <= 97 then
                updateFg (palette16 (code - 90 + 8))

            else if code >= 100 && code <= 107 then
                updateBg (palette16 (code - 100 + 8))

            else
                identity


reset : Attributes -> Attributes
reset attributes =
    { attributes | fg = 0, bg = 0 }
        |> Attributes.updateExtended
            (Attributes.withUnderlineStyle NoUnderline >> Attributes.withUnderlineColor 0)


underline : UnderlineStyle -> Attributes -> Attributes
underline style attributes =
    attributes
        |> updateFg
            (if style == NoUnderline then
                Bits.clear fg.underline

             else
                Bits.set fg.underline
            )
        |> Attributes.updateExtended (Attributes.withUnderlineStyle style)


underlineStyle : Maybe Int -> UnderlineStyle
underlineStyle param =
    case param of
        Just 0 ->
            NoUnderline

        Just 2 ->
            Double

        Just 3 ->
            Curly

        Just 4 ->
            Dotted

        Just 5 ->
            Dashed

        _ ->
            Single



-- COLOURS


withoutPalette : Int -> Int
withoutPalette =
    Bits.clear (Bitwise.or color.modeMask color.paletteMask)


palette16 : Int -> Int -> Int
palette16 index word =
    withoutPalette word |> Bits.set color.modeP16 |> Bits.set index


{-| The mode is 2 for truecolor and 5 for the palette; anything else leaves the colour alone.
-}
updateColor : ColorSpec -> Int -> Int
updateColor spec word =
    let
        component position =
            Bitwise.and 0xFF (max (componentAt position spec) 0)
    in
    case componentAt 1 spec of
        2 ->
            Bits.set color.modeRgb word
                |> Bits.clear color.rgbMask
                |> Bits.set (Bitwise.shiftLeftBy 16 (component 3))
                |> Bits.set (Bitwise.shiftLeftBy 8 (component 4))
                |> Bits.set (component 5)

        5 ->
            withoutPalette word |> Bits.set color.modeP256 |> Bits.set (component 3)

        _ ->
            word


{-| The numbers of a colour: `38`, `48` or `58`, the mode, the colour space, which only the colon form can
have, and three components. One longer, since a sub-parameter can land just past the end.
-}
type alias ColorSpec =
    Array Int


componentAt : Int -> ColorSpec -> Int
componentAt position spec =
    Array.get position spec |> Maybe.withDefault 0


{-| Applies the colour at the start of the parameters and returns the parameters behind it.
-}
applyColor : Int -> List Param -> Attributes -> ( Attributes, List Param )
applyColor target params attributes =
    let
        ( spec, left ) =
            readColor params 0 0 (Array.fromList [ 0, 0, -1, 0, 0, 0, 0 ])

        { extended } =
            attributes
    in
    ( case target of
        38 ->
            updateFg (updateColor spec) attributes

        48 ->
            updateBg (updateColor spec) attributes

        _ ->
            { attributes
                | extended =
                    Attributes.withUnderlineColor (updateColor spec (Attributes.underlineColor extended)) extended
            }
    , left
    )


{-| Reads a colour in semicolon or colon form. `taken` counts the parameters before the first of `params`;
`shift` is 1 where the colour space was skipped.
-}
readColor : List Param -> Int -> Int -> ColorSpec -> ( ColorSpec, List Param )
readColor params taken shift spec =
    case params of
        [] ->
            ( spec, [] )

        param :: rest ->
            let
                read =
                    Array.set (taken + shift) param.value spec

                mode =
                    componentAt 1 read

                nextShift =
                    if mode /= 0 then
                        1

                    else
                        shift
            in
            if not (List.isEmpty param.subParams) then
                ( readSubParams param.subParams (taken + 1) (taken + 1) shift read, rest )

            else if (mode == 5 && taken + shift >= 2) || (mode == 2 && taken + shift >= 5) then
                ( read, rest )

            else if taken + 1 + nextShift < 6 then
                readColor rest (taken + 1) nextShift read

            else
                -- As in the original, the parameter that no longer fits is skipped.
                ( read, List.drop 1 rest )


{-| Reads the first sub-parameter and all others that fit. `first` is where the first one goes.
-}
readSubParams : List Int -> Int -> Int -> Int -> ColorSpec -> ColorSpec
readSubParams subParams first position shift spec =
    case subParams of
        [] ->
            spec

        subParam :: rest ->
            let
                nextShift =
                    if componentAt 1 spec == 5 then
                        1

                    else
                        shift
            in
            if position == first || position + shift < 6 then
                readSubParams rest first (position + 1) nextShift (Array.set (position + nextShift) subParam spec)

            else
                spec
