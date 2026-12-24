module Encoder exposing (Encoder, empty, finish, write, writeAny, writeVarString, writeVarUint)

{-| lib0 V1 encodings. Each chunk collects encoder instructions in reverse order.
The byte package materializes a chunk when it fills, then joins the chunks into
the update. A string or float stays in one chunk.
-}

import Array
import Bitwise exposing (and, or, shiftRightZfBy)
import Bytes exposing (Bytes, Endianness(..))
import Bytes.Decode as D
import Bytes.Encode as E
import Value exposing (Value(..))


type alias Encoder =
    { capacity : Int
    , used : Int
    , parts : List E.Encoder
    , chunks : List E.Encoder
    }


empty : Encoder
empty =
    { capacity = 100, used = 0, parts = [], chunks = [] }


chunk : List E.Encoder -> E.Encoder
chunk parts =
    E.bytes (E.encode (E.sequence (List.reverse parts)))


finish : Encoder -> Bytes
finish encoder =
    E.encode (E.sequence (List.reverse (chunk encoder.parts :: encoder.chunks)))


append : Int -> E.Encoder -> Encoder -> Encoder
append width part encoder =
    if encoder.used + width <= encoder.capacity then
        { encoder | used = encoder.used + width, parts = part :: encoder.parts }

    else
        { capacity = max width (2 * encoder.capacity)
        , used = width
        , parts = [ part ]
        , chunks = chunk encoder.parts :: encoder.chunks
        }


write : Int -> Encoder -> Encoder
write byte =
    append 1 (E.unsignedInt8 byte)


writeVarUint : Int -> Encoder -> Encoder
writeVarUint num encoder =
    if num > 127 then
        writeVarUint (shiftRightZfBy 7 num) (write (or 128 (and 127 num)) encoder)

    else
        write num encoder


{-| Signed integers use six payload bits in the first byte. Preserve the sign of zero.
-}
writeVarInt : Float -> Encoder -> Encoder
writeVarInt value encoder =
    let
        sign =
            if value < 0 || (value == 0 && 1 / value < 0) then
                64

            else
                0

        num =
            truncate (abs value)

        first =
            or sign (and 63 num)
    in
    if num > 63 then
        writeVarUint (shiftRightZfBy 6 num) (write (or 128 first) encoder)

    else
        write first encoder


writeVarString : String -> Encoder -> Encoder
writeVarString string encoder =
    let
        width =
            E.getStringWidth string
    in
    append width (E.string string) (writeVarUint width encoder)


writeAny : Value -> Encoder -> Encoder
writeAny data encoder =
    case data of
        Text string ->
            writeVarString string (write 119 encoder)

        Number num ->
            if toFloat (floor num) == num && abs num <= 2147483647 then
                writeVarInt num (write 125 encoder)

            else if D.decode (D.float32 BE) (E.encode (E.float32 BE num)) == Just num then
                append 4 (E.float32 BE num) (write 124 encoder)

            else
                append 8 (E.float64 BE num) (write 123 encoder)

        Null ->
            write 126 encoder

        List items ->
            Array.foldl writeAny (writeVarUint (Array.length items) (write 117 encoder)) items

        Object fields ->
            List.foldl (\( key, value ) out -> writeAny value (writeVarString key out))
                (writeVarUint (List.length fields) (write 118 encoder))
                fields

        Boolean True ->
            write 120 encoder

        Boolean False ->
            write 121 encoder

        Undefined ->
            write 127 encoder
