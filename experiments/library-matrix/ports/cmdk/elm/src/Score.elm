module Score exposing (commandScore)

{-| command-score: how well a typed text matches a command.

The places are those of UTF-16 units, as in JavaScript, which is what `String.slice` and
`String.length` count.

-}

import Dict exposing (Dict)


continueMatch : Float
continueMatch =
    1


spaceWordJump : Float
spaceWordJump =
    0.9


nonSpaceWordJump : Float
nonSpaceWordJump =
    0.8


characterJump : Float
characterJump =
    0.17


transposition : Float
transposition =
    0.1


skipped : Float
skipped =
    0.999


caseMismatch : Float
caseMismatch =
    0.9999


notComplete : Float
notComplete =
    0.99


{-| These take one UTF-16 unit. It can be half of a character, on which `String.any` never returns.
-}
isGap : String -> Bool
isGap unit =
    String.contains unit "\\/_+.#\"@[({&"


{-| White space in JavaScript's sense, which is what `String.trim` removes, or a hyphen.
-}
isSpace : String -> Bool
isSpace unit =
    unit == "-" || String.isEmpty (String.trim unit)


formatInput : String -> String
formatInput text =
    String.map
        (\character ->
            if isSpace (String.fromChar character) then
                ' '

            else
                character
        )
        (String.toLower text)


type alias Texts =
    { text : String
    , query : String
    , lowerText : String
    , lowerQuery : String
    }


{-| The scores that are known, by "textIndex,queryIndex".
-}
type alias Memo =
    Dict String Float


commandScore : String -> String -> List String -> Float
commandScore value query aliases =
    let
        text =
            if List.isEmpty aliases then
                value

            else
                value ++ " " ++ String.join " " aliases
    in
    score (Texts text query (formatInput text) (formatInput query)) 0 0 Dict.empty
        |> Tuple.first


unitAt : Int -> String -> String
unitAt index text =
    if index < 0 then
        ""

    else
        String.slice index (index + 1) text


{-| The places of a character from a place on.
-}
placesFrom : Int -> String -> String -> List Int
placesFrom from wanted text =
    List.map ((+) from) (String.indexes wanted (String.dropLeft from text))


penalty : Int -> Int -> Float
penalty from count =
    if from > 0 then
        skipped ^ toFloat count

    else
        1


{-| The score of a match at `index` after a jump from `from`.
-}
jump : Texts -> Int -> Int -> Float -> Float
jump { text } from index found =
    let
        before =
            unitAt (index - 1) text

        count test =
            String.slice from (index - 1) text |> String.filter (String.fromChar >> test) |> String.length
    in
    if index == from then
        found * continueMatch

    else if isGap before then
        found * nonSpaceWordJump * penalty from (count isGap)

    else if isSpace before then
        found * spaceWordJump * penalty from (count isSpace)

    else
        found * characterJump * penalty from (index - from)


score : Texts -> Int -> Int -> Memo -> ( Float, Memo )
score texts from at memo =
    if at == String.length texts.query then
        ( if from == String.length texts.text then
            continueMatch

          else
            notComplete
        , memo
        )

    else
        let
            key =
                String.fromInt from ++ "," ++ String.fromInt at
        in
        case Dict.get key memo of
            Just known ->
                ( known, memo )

            Nothing ->
                let
                    ( highScore, known ) =
                        placesFrom from (unitAt at texts.lowerQuery) texts.lowerText
                            |> List.foldl (tryMatch texts from at) ( 0, memo )
                in
                ( highScore, Dict.insert key highScore known )


{-| The better of the best score so far and that of a match at `index`.
-}
tryMatch : Texts -> Int -> Int -> Int -> ( Float, Memo ) -> ( Float, Memo )
tryMatch texts from at index ( highScore, memo ) =
    let
        wanted =
            unitAt at texts.lowerQuery

        after =
            unitAt (at + 1) texts.lowerQuery

        before =
            unitAt (index - 1) texts.lowerText

        ( rest, restMemo ) =
            score texts (index + 1) (at + 1) memo

        found =
            if rest <= highScore then
                rest

            else if unitAt index texts.text == unitAt at texts.query then
                jump texts from index rest

            else
                jump texts from index rest * caseMismatch
    in
    if (found < transposition && before == after) || (after == wanted && before /= wanted) then
        score texts (index + 1) (at + 2) restMemo
            |> Tuple.mapFirst (\transposed -> max highScore (max found (transposed * transposition)))

    else
        ( max highScore found, restMemo )
