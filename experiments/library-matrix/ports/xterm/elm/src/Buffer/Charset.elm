module Buffer.Charset exposing (Charset, Charsets, byFinalByte, default, designate, setLevel, translate)

{-| National and line-drawing character sets.
-}

import Dict exposing (Dict)


{-| The characters that a set replaces.
-}
type alias Charset =
    Dict Int Int


translate : Int -> Charset -> Int
translate code charset =
    Dict.get code charset |> Maybe.withDefault code


{-| From pairs of characters.
-}
fromPairs : String -> Charset
fromPairs pairs =
    let
        add codes charset =
            case codes of
                from :: to :: rest ->
                    add rest (Dict.insert from to charset)

                _ ->
                    charset
    in
    add (List.map Char.toCode (String.toList pairs)) Dict.empty


lineDrawing : Charset
lineDrawing =
    fromPairs "`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·"


british : Charset
british =
    fromPairs "#£"


dutch : Charset
dutch =
    fromPairs "#£@¾[i\\½]|{¨|f}¼~´"


finnish : Charset
finnish =
    fromPairs "[Ä\\Ö]Å^Ü`é{ä|ö}å~ü"


french : Charset
french =
    fromPairs "#£@à[°\\ç]§{é|ù}è~¨"


frenchCanadian : Charset
frenchCanadian =
    fromPairs "@à[â\\ç]ê^î`ô{é|ù}è~û"


german : Charset
german =
    fromPairs "@§[Ä\\Ö]Ü{ä|ö}ü~ß"


italian : Charset
italian =
    fromPairs "#£@§[°\\ç]é`ù{à|ò}è~ì"


norwegianDanish : Charset
norwegianDanish =
    fromPairs "@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü"


spanish : Charset
spanish =
    fromPairs "#£@§[¡\\Ñ]¿{°|ñ}ç"


swedish : Charset
swedish =
    fromPairs "@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü"


swiss : Charset
swiss =
    fromPairs "#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û"


{-| By the final byte of a designation. US ASCII has no table.
-}
byFinalByte : List ( String, Maybe Charset )
byFinalByte =
    [ ( "0", Just lineDrawing )
    , ( "A", Just british )
    , ( "4", Just dutch )
    , ( "5", Just finnish )
    , ( "C", Just finnish )
    , ( "R", Just french )
    , ( "Q", Just frenchCanadian )
    , ( "K", Just german )
    , ( "Y", Just italian )
    , ( "6", Just norwegianDanish )
    , ( "E", Just norwegianDanish )
    , ( "Z", Just spanish )
    , ( "7", Just swedish )
    , ( "H", Just swedish )
    , ( "=", Just swiss )
    , ( "B", Nothing )
    ]


{-| The designated sets G0 to G3, by number, and the one in use.
-}
type alias Charsets =
    { inUse : Maybe Charset
    , level : Int
    , designated : Dict Int Charset
    }


default : Charsets
default =
    { inUse = Nothing, level = 0, designated = Dict.empty }


setLevel : Int -> Charsets -> Charsets
setLevel level charsets =
    { charsets | level = level, inUse = Dict.get level charsets.designated }


designate : Int -> Maybe Charset -> Charsets -> Charsets
designate level charset charsets =
    { charsets
        | designated = Dict.update level (always charset) charsets.designated
        , inUse =
            if level == charsets.level then
                charset

            else
                charsets.inUse
    }
