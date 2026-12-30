module Input.Utf8 exposing (Decoder, decode, start)

{-| Incremental decoder from UTF-8 chunks to code points. It keeps a sequence that is cut at the end of a
chunk and drops byte order marks. Malformed sequences are skipped.
-}

import Array exposing (Array)
import Bitwise


{-| The bytes of a sequence that was cut; 0 behind them.
-}
type Decoder
    = Decoder (Array Int)


start : Decoder
start =
    Decoder (Array.repeat 3 0)


isContinuation : Int -> Bool
isContinuation byte =
    Bitwise.and 0xC0 byte == 0x80


{-| The length of a sequence by its first byte; 4 for anything that is not 2 or 3.
-}
sequenceLength : Int -> Int
sequenceLength byte =
    if Bitwise.and 0xE0 byte == 0xC0 then
        2

    else if Bitwise.and 0xF0 byte == 0xE0 then
        3

    else
        4


{-| The bits of the first byte.
-}
payload : Int -> Int -> Int
payload length first =
    Bitwise.and (Bitwise.shiftRightZfBy length 0x7F) first


append : Int -> Int -> Int
append byte codepoint =
    Bitwise.shiftLeftBy 6 codepoint |> Bitwise.or (Bitwise.and 0x3F byte)


{-| Whether a sequence of `length` bytes may encode the code point.
-}
isValid : Int -> Int -> Bool
isValid length codepoint =
    case length of
        2 ->
            codepoint >= 0x80

        3 ->
            codepoint >= 0x0800 && (codepoint < 0xD800 || codepoint > 0xDFFF) && codepoint /= 0xFEFF

        _ ->
            codepoint >= 0x00010000 && codepoint <= 0x0010FFFF


decode : Decoder -> List Int -> ( List Int, Decoder )
decode (Decoder interim) input =
    let
        first =
            byteAt 0 interim

        length =
            sequenceLength first

        ( codepoint, kept ) =
            readInterim interim (payload length first) 1
    in
    if List.isEmpty input then
        ( [], Decoder interim )

    else if first == 0 then
        decodeFrom input []

    else
        resume length (length - kept) codepoint kept interim input


byteAt : Int -> Array Int -> Int
byteAt index interim =
    Array.get index interim |> Maybe.withDefault 0


{-| The original looks for the end of the kept bytes by their payload, so it also stops at a continuation
byte 0x80 and then expects one byte too many.
-}
readInterim : Array Int -> Int -> Int -> ( Int, Int )
readInterim interim codepoint kept =
    if Bitwise.and 0x3F (byteAt kept interim) == 0 then
        ( codepoint, kept )

    else
        readInterim interim (append (byteAt kept interim) codepoint) (kept + 1)


{-| Goes on with the sequence that was cut before.
-}
resume : Int -> Int -> Int -> Int -> Array Int -> List Int -> ( List Int, Decoder )
resume length missing codepoint kept interim input =
    if missing <= 0 then
        decodeFrom input (addIfValid length codepoint [])

    else
        case input of
            [] ->
                ( [], Decoder interim )

            byte :: rest ->
                if isContinuation byte then
                    resume length
                        (missing - 1)
                        (append byte codepoint)
                        (kept + 1)
                        (Array.set kept byte interim)
                        rest

                else
                    decodeFrom input []


addIfValid : Int -> Int -> List Int -> List Int
addIfValid length codepoint decoded =
    if isValid length codepoint then
        codepoint :: decoded

    else
        decoded


{-| `decoded` has the last code point first.
-}
decodeFrom : List Int -> List Int -> ( List Int, Decoder )
decodeFrom input decoded =
    case input of
        [] ->
            ( List.reverse decoded, start )

        byte :: rest ->
            if byte < 0x80 then
                decodeFrom rest (byte :: decoded)

            else if byte < 0xC0 || byte >= 0xF8 then
                decodeFrom rest decoded

            else
                let
                    length =
                        sequenceLength byte
                in
                case takeSequence (length - 1) (payload length byte) rest of
                    Complete codepoint others ->
                        decodeFrom others (addIfValid length codepoint decoded)

                    EndsEarly others ->
                        decodeFrom others decoded

                    IsCut ->
                        ( List.reverse decoded, Decoder (keep input) )


keep : List Int -> Array Int
keep bytes =
    Array.fromList (List.take 3 (bytes ++ [ 0, 0 ]))


type Sequence
    = Complete Int (List Int)
    | EndsEarly (List Int)
    | IsCut


takeSequence : Int -> Int -> List Int -> Sequence
takeSequence missing codepoint input =
    if missing == 0 then
        Complete codepoint input

    else
        case input of
            [] ->
                IsCut

            byte :: rest ->
                if isContinuation byte then
                    takeSequence (missing - 1) (append byte codepoint) rest

                else
                    EndsEarly input
