module Collaboration exposing (Round, collaborate, compress)

{-| Rounds in which two authors edit the same document, and the second one's steps are rebased over the first
one's.
-}

import Array exposing (Array)
import Arrays
import Author exposing (Direction(..), Entry)
import Editing exposing (Session)
import Error exposing (Error)
import Hash
import Mapping
import Model exposing (Node, Schema)
import Step exposing (Step)
import StepJson
import StepMap exposing (Assoc(..))
import Summary exposing (Summary)
import Transform exposing (Transform)


{-| What one round did. `equal` says whether both authors have the same document.
-}
type alias Round =
    { first : Int
    , sent : Int
    , second : Int
    , rebased : Array Step
    , cursor : Int
    , doc : Node
    , summary : Summary
    , equal : Bool
    }


{-| Merges the steps that can be merged with the one before them.
-}
compress : Array Step -> Array Step
compress steps =
    let
        add step compressed =
            case Maybe.andThen (\last -> Step.merge last step) (Arrays.last compressed) of
                Just merged ->
                    Array.set (Array.length compressed - 1) merged compressed

                Nothing ->
                    Array.push step compressed
    in
    Array.foldl add Array.empty steps


{-| Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply the other
steps, and apply what is left of them after mapping. A step mirrors the map that undid it.
-}
rebase : Array Entry -> Array Step -> Transform -> Result Error ( Transform, Array Step )
rebase entries over tr =
    let
        addMapped entry ( mapFrom, current, rebased ) =
            case Step.map (Mapping.sliceFrom mapFrom current.mapping) entry.step of
                Just mapped ->
                    Transform.maybeStep mapped current
                        |> Result.map
                            (\applied ->
                                case applied of
                                    Just next ->
                                        ( mapFrom - 1, mirrorLast (mapFrom - 1) next, Array.push mapped rebased )

                                    Nothing ->
                                        ( mapFrom - 1, current, rebased )
                            )

                Nothing ->
                    Ok ( mapFrom - 1, current, rebased )

        addAll current =
            Arrays.foldResult addMapped ( Array.length entries, current, Array.empty ) entries
    in
    Author.replay Backward (Arrays.reverse entries) tr
        |> Result.andThen (applyAll over)
        |> Result.andThen addAll
        |> Result.map (\( _, final, rebased ) -> ( final, rebased ))


mirrorLast : Int -> Transform -> Transform
mirrorLast undoneBy tr =
    { tr | mapping = Mapping.setMirror undoneBy (Transform.stepCount tr - 1) tr.mapping }


applyAll : Array Step -> Transform -> Result Error Transform
applyAll steps tr =
    Arrays.foldResult Transform.step tr steps


{-| Sends steps through their JSON form.
-}
transmit : Schema -> Array Step -> Result Error (Array Step)
transmit schema =
    Arrays.traverse (StepJson.encode >> StepJson.decode schema)


collaborate : Int -> Node -> Session -> Result Error ( Round, Session )
collaborate burst base session =
    let
        ( first, afterFirst ) =
            Editing.edits burst ( Author.open base, session )

        ( second, afterSecond ) =
            Editing.edits burst ( Author.open base, afterFirst )

        schema =
            session.kit.schema

        receive sent ( tr, rebased ) =
            Result.map2
                (\received summary ->
                    ( { first = Array.length first.log
                      , sent = Array.length sent
                      , second = Array.length second.log
                      , rebased = rebased
                      , cursor = Mapping.map After second.cursor tr.mapping
                      , doc = tr.doc
                      , summary = summary
                      , equal = received.doc == tr.doc
                      }
                    , { afterSecond | hash = Array.foldl Hash.step afterSecond.hash rebased }
                    )
                )
                (applyAll rebased (Transform.fromDoc schema first.doc))
                (Summary.summarize schema tr.doc)
    in
    transmit schema (compress (Array.map .step first.log))
        |> Result.andThen
            (\sent ->
                rebase second.log sent (Transform.fromDoc schema second.doc)
                    |> Result.andThen (receive sent)
            )
