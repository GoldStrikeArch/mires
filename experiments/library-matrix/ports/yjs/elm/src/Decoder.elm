module Decoder exposing (readAnys, readCounted, readUint8, readVarString, readVarUint)

{-| lib0 V1 encodings. All decoders share the byte package's offset into the update.
-}

import Array exposing (Array)
import Bitwise exposing (and, or, shiftLeftBy)
import Bytes exposing (Endianness(..))
import Bytes.Decode as D exposing (Decoder)
import Value exposing (Value(..))


readUint8 : Decoder Int
readUint8 =
    D.unsignedInt8


readVarUint : Decoder Int
readVarUint =
    D.loop ( 0, 0 ) readGroup


{-| The contract bounds both the unsigned values and the signed magnitudes to 31 bits.
-}
readGroup : ( Int, Int ) -> Decoder (D.Step ( Int, Int ) Int)
readGroup ( shift, num ) =
    D.andThen
        (\byte ->
            let
                next =
                    or num (shiftLeftBy shift (and 127 byte))
            in
            if (shift == 28 && byte > 7) || (shift == 27 && byte > 15) then
                D.fail

            else if byte < 128 then
                D.succeed (D.Done next)

            else
                D.succeed (D.Loop ( shift + 7, next ))
        )
        readUint8


readVarInt : Decoder Float
readVarInt =
    D.andThen
        (\first ->
            let
                num =
                    and 63 first

                magnitude =
                    if first < 128 then
                        D.succeed num

                    else
                        D.loop ( 6, num ) readGroup
            in
            if and 64 first > 0 then
                D.map (\n -> -(toFloat n)) magnitude

            else
                D.map toFloat magnitude
        )
        readUint8


readVarString : Decoder String
readVarString =
    D.andThen D.string readVarUint


{-| A count followed by that many values. Keep decoding stack usage independent of the count.
-}
readCounted : (state -> Decoder state) -> state -> Decoder state
readCounted step initial =
    let
        advance ( left, state ) =
            if left == 0 then
                D.succeed (D.Done state)

            else
                D.map (\next -> D.Loop ( left - 1, next )) (step state)
    in
    D.andThen (\count -> D.loop ( count, initial ) advance) readVarUint


readAny : () -> Decoder Value
readAny () =
    D.andThen readTagged readUint8


readTagged : Int -> Decoder Value
readTagged tag =
    case tag of
        127 ->
            D.succeed Undefined

        126 ->
            D.succeed Null

        125 ->
            D.map Number readVarInt

        124 ->
            D.map Number (D.float32 BE)

        123 ->
            D.map Number (D.float64 BE)

        121 ->
            D.succeed (Boolean False)

        120 ->
            D.succeed (Boolean True)

        119 ->
            D.map Text readVarString

        118 ->
            let
                readField fields =
                    D.map2 (\key value -> ( key, value ) :: fields) readVarString (readAny ())
            in
            D.map (List.reverse >> Object) (readCounted readField [])

        117 ->
            D.map List (readAnys ())

        _ ->
            D.fail


readAnys : () -> Decoder (Array Value)
readAnys () =
    readCounted (\items -> D.map (\value -> value :: items) (readAny ())) []
        |> D.map (List.reverse >> Array.fromList)
