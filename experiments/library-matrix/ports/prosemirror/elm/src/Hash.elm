module Hash exposing (ints, node, step, text)

{-| Folds everything that the session does into one 32-bit number.
-}

import Array
import Bitwise
import Fragment
import Model exposing (Body(..), Fragment, Mark, Node, Slice)
import Named
import Step exposing (Step(..))
import StepMap
import Text
import Value exposing (Attrs, Value(..))


int : Int -> Int -> Int
int value hash =
    Bitwise.or 0 (hash * 31 + value)


ints : List Int -> Int -> Int
ints values hash =
    List.foldl int hash values


text : String -> Int -> Int
text string hash =
    Text.foldUnits int hash string


attr : String -> Value -> Int -> Int
attr name value hash =
    case value of
        Number number ->
            int number (text name hash)

        String string ->
            text string (text name hash)

        _ ->
            int 7 (text name hash)


attrList : Attrs -> Int -> Int
attrList attrs hash =
    Named.foldl attr hash attrs


mark : Mark -> Int -> Int
mark { type_, attrs } hash =
    hash |> text type_.name |> attrList attrs


node : Node -> Int -> Int
node { type_, attrs, marks, body } hash =
    let
        markup =
            Array.foldl mark (hash |> text type_.name |> attrList attrs) marks
    in
    case body of
        Text string ->
            text string markup

        Children content ->
            fragment content markup


fragment : Fragment -> Int -> Int
fragment content hash =
    Array.foldl node (int (Fragment.childCount content) hash) content.nodes


slice : Slice -> Int -> Int
slice { content, openStart, openEnd } hash =
    hash |> fragment content |> ints [ openStart, openEnd ]


step : Step -> Int -> Int
step change hash =
    let
        start =
            hash |> text (Step.id change) |> ints (StepMap.numbers (Step.stepMap change))
    in
    case change of
        Replace replaced ->
            start |> slice replaced.slice |> ints [ replaced.from, replaced.to ]

        ReplaceAround replaced ->
            start |> slice replaced.slice |> ints [ replaced.from, replaced.to ]

        ChangeMark markStep ->
            start |> mark markStep.mark |> ints [ markStep.from, markStep.to ]

        ChangeMarks markSteps ->
            Array.foldl (ChangeMark >> step) start markSteps

        ChangeNodeMark changed ->
            start |> mark changed.mark |> int changed.pos

        SetAttr set ->
            attr set.attr set.value start

        SetDocAttr set ->
            attr set.attr set.value start
