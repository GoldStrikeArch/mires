module Automaton exposing (compile)

{-| The compiler from content expressions to content matches: a nondeterministic automaton first, and
then a deterministic one, each state of which stands for a set of states of the first.
-}

import Array exposing (Array)
import Arrays
import ContentExpression exposing (Expression(..))
import Dict exposing (Dict)
import Model exposing (ContentMatch, Edge)


{-| The states of the nondeterministic automaton, each with its edges. The first state is the entry,
and the last the success state. The order of the edges is significant: it decides which content is
generated to fill a node.
-}
type alias Nfa =
    Array (Array NfaEdge)


{-| An edge without a type consumes nothing. While `to` is not known yet, it is zero.
-}
type alias NfaEdge =
    { accepts : Maybe Int, to : Int }


{-| Points at an edge that is still open, for a caller to connect.
-}
type alias OpenEdge =
    { state : Int, index : Int }


addState : Nfa -> ( Int, Nfa )
addState nfa =
    ( Array.length nfa, Array.push Array.empty nfa )


addEdge : Int -> NfaEdge -> Nfa -> ( OpenEdge, Nfa )
addEdge from edge nfa =
    let
        edges =
            Maybe.withDefault Array.empty (Array.get from nfa)
    in
    ( { state = from, index = Array.length edges }, Array.set from (Array.push edge edges) nfa )


connect : Int -> Array OpenEdge -> Nfa -> Nfa
connect to open nfa =
    let
        close { state, index } =
            updateAt state (updateAt index (\edge -> { edge | to = to }))
    in
    Array.foldl close nfa open


updateAt : Int -> (a -> a) -> Array a -> Array a
updateAt index change array =
    case Array.get index array of
        Just value ->
            Array.set index (change value) array

        Nothing ->
            array


toNfa : Expression -> Nfa
toNfa expression =
    let
        ( open, nfa ) =
            compileFrom 0 expression (Array.fromList [ Array.empty ])

        ( end, withEnd ) =
            addState nfa
    in
    connect end open withEnd


{-| Adds an expression that starts at a state. Returns the edges that leave it.
-}
compileFrom : Int -> Expression -> Nfa -> ( Array OpenEdge, Nfa )
compileFrom from expression nfa =
    case expression of
        Name type_ ->
            Tuple.mapFirst single (addEdge from { accepts = Just type_.id, to = 0 } nfa)

        Choice options ->
            Array.foldl
                (\option ( open, current ) -> Tuple.mapFirst (Array.append open) (compileFrom from option current))
                ( Array.empty, nfa )
                options

        Sequence parts ->
            compileSequence from parts 0 nfa

        Star inner ->
            let
                ( loop, withLoop ) =
                    addState nfa
            in
            Tuple.second (addEdge from { accepts = Nothing, to = loop } withLoop)
                |> compileInto loop inner loop
                |> openFrom loop

        Plus inner ->
            let
                ( loop, withLoop ) =
                    addState nfa
            in
            withLoop
                |> compileInto from inner loop
                |> compileInto loop inner loop
                |> openFrom loop

        Optional inner ->
            let
                ( skip, withSkip ) =
                    openFrom from nfa
            in
            Tuple.mapFirst (Array.append skip) (compileFrom from inner withSkip)

        Repeated { min, max } inner ->
            let
                ( last, required ) =
                    repeat min (compileNext inner) ( from, nfa )
            in
            case max of
                Nothing ->
                    openFrom last (compileInto last inner last required)

                Just count ->
                    let
                        ( end, compiled ) =
                            repeat (count - min) (compileOptionalNext inner) ( last, required )
                    in
                    openFrom end compiled


{-| Adds an expression between two states.
-}
compileInto : Int -> Expression -> Int -> Nfa -> Nfa
compileInto from expression to nfa =
    let
        ( open, compiled ) =
            compileFrom from expression nfa
    in
    connect to open compiled


openFrom : Int -> Nfa -> ( Array OpenEdge, Nfa )
openFrom from nfa =
    Tuple.mapFirst single (addEdge from { accepts = Nothing, to = 0 } nfa)


single : a -> Array a
single item =
    Array.fromList [ item ]


compileSequence : Int -> Array Expression -> Int -> Nfa -> ( Array OpenEdge, Nfa )
compileSequence from parts index nfa =
    case Array.get index parts of
        Nothing ->
            ( Array.empty, nfa )

        Just part ->
            let
                ( open, compiled ) =
                    compileFrom from part nfa

                ( next, withNext ) =
                    addState compiled
            in
            if index == Array.length parts - 1 then
                ( open, compiled )

            else
                compileSequence next parts (index + 1) (connect next open withNext)


compileNext : Expression -> ( Int, Nfa ) -> ( Int, Nfa )
compileNext inner ( from, nfa ) =
    let
        ( next, withNext ) =
            addState nfa
    in
    ( next, compileInto from inner next withNext )


compileOptionalNext : Expression -> ( Int, Nfa ) -> ( Int, Nfa )
compileOptionalNext inner ( from, nfa ) =
    let
        ( next, withNext ) =
            addState nfa
    in
    ( next, compileInto from inner next (Tuple.second (addEdge from { accepts = Nothing, to = next } withNext)) )


repeat : Int -> (a -> a) -> a -> a
repeat count step value =
    if count <= 0 then
        value

    else
        repeat (count - 1) step (step value)


{-| The states that a state reaches through empty edges, in descending order. States with a single empty
edge are left out, as they would only lead to duplicated states.
-}
reachable : Nfa -> Int -> Array Int
reachable nfa state =
    descending (scan nfa state Array.empty)


scan : Nfa -> Int -> Array Int -> Array Int
scan nfa state found =
    let
        edges =
            edgesOf nfa state

        follow edge known =
            if edge.accepts /= Nothing || Arrays.member edge.to known then
                known

            else
                scan nfa edge.to known

        scanAll () =
            Array.foldl follow (Array.push state found) edges
    in
    case ( Array.length edges, Array.get 0 edges ) of
        ( 1, Just only ) ->
            if only.accepts == Nothing then
                scan nfa only.to found

            else
                scanAll ()

        _ ->
            scanAll ()


edgesOf : Nfa -> Int -> Array NfaEdge
edgesOf nfa state =
    Maybe.withDefault Array.empty (Array.get state nfa)


descending : Array Int -> Array Int
descending states =
    Array.fromList (List.sortBy negate (Array.toList states))


{-| The content matches so far, and the number of each set of states that has one.
-}
type alias Dfa =
    { matches : Array ContentMatch, labeled : Dict String Int }


label : Array Int -> String
label states =
    String.join "," (List.map String.fromInt (Array.toList states))


{-| Adds the states of an expression to the table of matches. Returns the number of the first.
-}
compile : Expression -> Array ContentMatch -> ( Int, Array ContentMatch )
compile expression matches =
    let
        nfa =
            toNfa expression

        ( start, dfa ) =
            explore nfa (reachable nfa 0) { matches = matches, labeled = Dict.empty }
    in
    ( start, dfa.matches )


explore : Nfa -> Array Int -> Dfa -> ( Int, Dfa )
explore nfa states dfa =
    let
        match =
            { id = Array.length dfa.matches
            , validEnd = Arrays.member (Array.length nfa - 1) states
            , edges = Array.empty
            }

        follow { accepts, targets } ( edges, current ) =
            let
                sorted =
                    descending targets

                ( next, explored ) =
                    case Dict.get (label sorted) current.labeled of
                        Just known ->
                            ( known, current )

                        Nothing ->
                            explore nfa sorted current
            in
            ( Array.push { accepts = accepts, next = next } edges, explored )

        ( allEdges, after ) =
            Array.foldl follow
                ( Array.empty
                , { matches = Array.push match dfa.matches, labeled = Dict.insert (label states) match.id dfa.labeled }
                )
                (transitions nfa states)
    in
    ( match.id, { after | matches = Array.set match.id { match | edges = allEdges } after.matches } )


{-| The states that a type leads to.
-}
type alias Transition =
    { accepts : Int, targets : Array Int }


transitions : Nfa -> Array Int -> Array Transition
transitions nfa states =
    let
        add edge known =
            case edge.accepts of
                Just accepts ->
                    addTargets accepts (reachable nfa edge.to) known

                Nothing ->
                    known
    in
    Array.foldl (\state known -> Array.foldl add known (edgesOf nfa state)) Array.empty states


addTargets : Int -> Array Int -> Array Transition -> Array Transition
addTargets accepts targets known =
    let
        addTarget target all =
            if Arrays.member target all then
                all

            else
                Array.push target all

        extend all =
            { accepts = accepts, targets = Array.foldl addTarget all targets }
    in
    case Arrays.findIndex (\transition -> transition.accepts == accepts) known of
        Just index ->
            updateAt index (\transition -> extend transition.targets) known

        Nothing ->
            Array.push (extend Array.empty) known
