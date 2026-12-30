module Compiler exposing (compile, describe, emptyMatch)

{-| From the source of a content expression to its states in the table of matches.
-}

import Array exposing (Array)
import Arrays
import Attributes
import Automaton
import ContentExpression
import Error exposing (Error)
import Model exposing (ContentMatch, NodeType, NodeTypes)


{-| The state of all types without content, which is the first in every table.
-}
emptyMatch : ContentMatch
emptyMatch =
    { id = 0, validEnd = True, edges = Array.empty }


{-| Adds the states of an expression to the table. Returns the number of the first.
-}
compile : NodeTypes -> String -> Array ContentMatch -> Result Error ( Int, Array ContentMatch )
compile types source matches =
    ContentExpression.parse types source
        |> Result.andThen
            (\parsed ->
                case parsed of
                    Nothing ->
                        Ok ( emptyMatch.id, matches )

                    Just expression ->
                        let
                            ( start, compiled ) =
                                Automaton.compile expression matches
                        in
                        checkForDeadEnds types source compiled 0 (Array.fromList [ start ])
                            |> Result.map (\_ -> ( start, compiled ))
            )


typesOf : NodeTypes -> ContentMatch -> Array NodeType
typesOf types match =
    Arrays.filterMap (\edge -> Array.get edge.accepts types.list) match.edges


names : Array String -> String
names =
    String.join ", " << Array.toList


{-| Goes over the states breadth first. Every state has to be an end, or accept a node that can be made
up. `work` has all states that were found, those before the index with their edges.
-}
checkForDeadEnds : NodeTypes -> String -> Array ContentMatch -> Int -> Array Int -> Result Error ()
checkForDeadEnds types source matches index work =
    case Maybe.andThen (\id -> Array.get id matches) (Array.get index work) of
        Just match ->
            let
                accepted =
                    typesOf types match

                addNew edge found =
                    if Arrays.member edge.next found then
                        found

                    else
                        Array.push edge.next found

                isGeneratable type_ =
                    not (type_.name == "text" || Attributes.hasRequired type_.attributes)
            in
            if match.validEnd || Arrays.any isGeneratable accepted then
                checkForDeadEnds types source matches (index + 1) (Array.foldl addNew work match.edges)

            else
                ContentExpression.invalid source
                    ("Only non-generatable nodes ("
                        ++ names (Array.map .name accepted)
                        ++ ") in a required position (see https://prosemirror.net/docs/guide/#generatable)"
                    )

        Nothing ->
            Ok ()


{-| Lists the states of an expression and their edges.
-}
describe : NodeTypes -> String -> Result Error String
describe types source =
    compile types source (Array.fromList [ emptyMatch ])
        |> Result.map
            (\( start, matches ) ->
                let
                    states =
                        collect matches start Array.empty
                in
                String.join "\n" (Array.toList (Array.indexedMap (describeState types states) states))
            )


{-| The states that can be reached, depth first.
-}
collect : Array ContentMatch -> Int -> Array ContentMatch -> Array ContentMatch
collect matches id seen =
    case Array.get id matches of
        Just match ->
            if Arrays.any (\other -> other.id == id) seen then
                seen

            else
                Array.foldl (\edge -> collect matches edge.next) (Array.push match seen) match.edges

        Nothing ->
            seen


describeState : NodeTypes -> Array ContentMatch -> Int -> ContentMatch -> String
describeState types states index match =
    let
        numberOf id =
            Maybe.withDefault -1 (Arrays.findIndex (\state -> state.id == id) states)

        describeEdge edge =
            Array.get edge.accepts types.list
                |> Maybe.map (\type_ -> type_.name ++ "->" ++ String.fromInt (numberOf edge.next))

        end =
            if match.validEnd then
                "*"

            else
                " "
    in
    String.fromInt index ++ end ++ " " ++ names (Arrays.filterMap describeEdge match.edges)
