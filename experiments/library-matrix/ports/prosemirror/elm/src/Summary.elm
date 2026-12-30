module Summary exposing (Difference, Summary, difference, summarize)

{-| What the output says about whole documents.
-}

import Diff
import Error exposing (Error)
import Fragment
import Hash
import Model exposing (Node, Schema)
import Node


{-| Identifies a document.
-}
type alias Summary =
    { size : Int, childCount : Int, hash : Int, textHash : Int }


summarize : Schema -> Node -> Result Error Summary
summarize schema doc =
    let
        { size } =
            Model.content doc

        text =
            Node.textBetween { blockSeparator = "\n", leafText = "\u{FFFC}" } 0 size doc
    in
    Node.check schema doc
        |> Result.map
            (\_ ->
                { size = size
                , childCount = Fragment.childCount (Model.content doc)
                , hash = Hash.node doc 0
                , textHash = Hash.text text 0
                }
            )


{-| Where two documents start to differ, and where they end to, in each of them.
-}
type alias Difference =
    { start : Int, endA : Int, endB : Int }


difference : Node -> Node -> Maybe Difference
difference a b =
    let
        ( contentA, contentB ) =
            ( Model.content a, Model.content b )
    in
    Maybe.map2 (\start ( endA, endB ) -> { start = start, endA = endA, endB = endB })
        (Diff.diffStart 0 contentA contentB)
        (Diff.diffEnd ( contentA.size, contentB.size ) contentA contentB)
