module Program.Output exposing
    ( Output
    , append
    , ascii
    , below
    , byte
    , csi
    , csi2
    , make
    , number
    , pick
    , repeat
    , take
    )

{-| The bytes generated so far, as a pty would hold them, and the random numbers they are made from.
-}

import Array exposing (Array)
import Program.Bytes exposing (Bytes)
import Program.Random as Random exposing (Seed)


type alias Output =
    { seed : Seed
    , fullScreen : Bool

    -- The last byte first.
    , bytes : Bytes
    , length : Int
    }


make : Int -> Output
make salt =
    { seed = Random.seed salt, fullScreen = False, bytes = [], length = 0 }


append : Bytes -> Output -> Output
append bytes out =
    { out
        | bytes = List.foldl (::) out.bytes bytes
        , length = out.length + List.length bytes
    }


byte : Int -> Output -> Output
byte value out =
    { out | bytes = value :: out.bytes, length = out.length + 1 }


ascii : String -> Output -> Output
ascii text out =
    { out
        | bytes = String.foldl (\char bytes -> Char.toCode char :: bytes) out.bytes text
        , length = out.length + String.length text
    }


number : Int -> Output -> Output
number value =
    ascii (String.fromInt value)


{-| CSI with one or two numbers and whatever follows them.
-}
csi : Int -> String -> Output -> Output
csi value end =
    ascii "\u{001B}[" >> number value >> ascii end


csi2 : Int -> Int -> String -> Output -> Output
csi2 first second end =
    ascii "\u{001B}[" >> number first >> ascii ";" >> number second >> ascii end


{-| Goes on with a random number below a limit.
-}
below : Int -> (Int -> Output -> Output) -> Output -> Output
below limit next out =
    let
        ( value, seed ) =
            Random.below limit out.seed
    in
    next value { out | seed = seed }


{-| Goes on with a random item.
-}
pick : Array a -> (a -> Output -> Output) -> Output -> Output
pick items next =
    below (Array.length items)
        (\index ->
            case Array.get index items of
                Just item ->
                    next item

                Nothing ->
                    identity
        )


repeat : Int -> (Output -> Output) -> Output -> Output
repeat count next out =
    if count <= 0 then
        out

    else
        repeat (count - 1) next (next out)


{-| Takes everything out, in order.
-}
take : Output -> ( Bytes, Output )
take out =
    ( List.reverse out.bytes, { out | bytes = [], length = 0 } )
