module ContentMatch exposing
    ( compatible
    , createAndFill
    , fillBefore
    , findWrapping
    , matchFragment
    , matchType
    )

{-| What a content match accepts next, and the search for nodes that make other content fit.
-}

import Array exposing (Array)
import Arrays
import Attributes
import Fragment
import Model exposing (Body(..), ContentMatch, Edge, Fragment, Node, NodeType, Schema)
import Set exposing (Set)


{-| The state after a node of the given type.
-}
matchType : Schema -> NodeType -> ContentMatch -> Maybe ContentMatch
matchType schema type_ match =
    Arrays.find (\edge -> edge.accepts == type_.id) match.edges
        |> Maybe.andThen (\edge -> Array.get edge.next schema.matches)


{-| The state after the children between two indices.
-}
matchFragment : Schema -> Int -> Int -> Fragment -> ContentMatch -> Maybe ContentMatch
matchFragment schema start end fragment match =
    if start >= end then
        Just match

    else
        case Fragment.child start fragment of
            Just node ->
                case matchType schema node.type_ match of
                    Just next ->
                        matchFragment schema (start + 1) end fragment next

                    Nothing ->
                        Nothing

            Nothing ->
                Just match


{-| Whether there is a type that both accept next.
-}
compatible : ContentMatch -> ContentMatch -> Bool
compatible a b =
    Arrays.any (\edge -> Arrays.any (\other -> other.accepts == edge.accepts) b.edges) a.edges


{-| What an edge accepts and where it leads.
-}
resolve : Schema -> Edge -> Maybe ( NodeType, ContentMatch )
resolve schema edge =
    Maybe.map2 Tuple.pair (Array.get edge.accepts schema.nodeTypes.list) (Array.get edge.next schema.matches)


type alias Filler =
    { schema : Schema, after : Fragment, toEnd : Bool, start : Int }


{-| The nodes to insert before the children of a fragment from an index on so that they match here, and
with `toEnd` up to a valid end.
-}
fillBefore : Schema -> { toEnd : Bool, start : Int } -> Fragment -> ContentMatch -> Maybe Fragment
fillBefore schema { toEnd, start } after match =
    Tuple.first (search { schema = schema, after = after, toEnd = toEnd, start = start } match Array.empty (Array.fromList [ match.id ]))


{-| Tries the state with the types before it. Returns the states that were seen too.
-}
search : Filler -> ContentMatch -> Array NodeType -> Array Int -> ( Maybe Fragment, Array Int )
search filler match types seen =
    let
        finished =
            matchFragment filler.schema filler.start (Fragment.childCount filler.after) filler.after match
    in
    if Maybe.withDefault False (Maybe.map (\end -> not filler.toEnd || end.validEnd) finished) then
        ( Just (Fragment.fromArray (Arrays.filterMap (createAndFill filler.schema) types)), seen )

    else
        searchEdges filler match.edges 0 types seen


searchEdges : Filler -> Array Edge -> Int -> Array NodeType -> Array Int -> ( Maybe Fragment, Array Int )
searchEdges filler edges index types seen =
    case Array.get index edges of
        Nothing ->
            ( Nothing, seen )

        Just edge ->
            case resolve filler.schema edge of
                Just ( type_, next ) ->
                    if isGeneratable type_ && not (Arrays.member next.id seen) then
                        case search filler next (Array.push type_ types) (Array.push next.id seen) of
                            ( Nothing, seenNow ) ->
                                searchEdges filler edges (index + 1) types seenNow

                            found ->
                                found

                    else
                        searchEdges filler edges (index + 1) types seen

                Nothing ->
                    searchEdges filler edges (index + 1) types seen


isGeneratable : NodeType -> Bool
isGeneratable type_ =
    not (type_.name == "text" || Attributes.hasRequired type_.attributes)


{-| Makes a node with the content that its type requires. That is impossible for types with required
attributes.
-}
createAndFill : Schema -> NodeType -> Maybe Node
createAndFill schema type_ =
    Maybe.map2
        (\attrs content -> { type_ = type_, attrs = attrs, marks = Array.empty, body = Children content })
        type_.defaultAttrs
        (fillBefore schema { toEnd = True, start = 0 } Fragment.empty type_.contentMatch)


{-| The shortest list of types that a target can be wrapped in to fit here, the outermost first. It is
empty when the target fits directly.
-}
findWrapping : Schema -> NodeType -> ContentMatch -> Maybe (Array NodeType)
findWrapping schema target match =
    searchWrapping schema target Set.empty (Array.fromList [ Active match Nothing ])


{-| A state that the search has reached, with the type and the step that led to it.
-}
type Active
    = Active ContentMatch (Maybe ( NodeType, Active ))


typesTo : Active -> Array NodeType
typesTo (Active _ via) =
    case via of
        Just ( type_, previous ) ->
            Array.push type_ (typesTo previous)

        Nothing ->
            Array.empty


searchWrapping : Schema -> NodeType -> Set String -> Array Active -> Maybe (Array NodeType)
searchWrapping schema target seen active =
    case Array.get 0 active of
        Nothing ->
            Nothing

        Just ((Active match via) as current) ->
            if matchType schema target match /= Nothing then
                Just (typesTo current)

            else
                let
                    enter edge ( waiting, seenNow ) =
                        case resolve schema edge of
                            Just ( type_, next ) ->
                                if canWrap type_ && not (Set.member type_.name seenNow) && (via == Nothing || next.validEnd) then
                                    ( Array.push (Active type_.contentMatch (Just ( type_, current ))) waiting
                                    , Set.insert type_.name seenNow
                                    )

                                else
                                    ( waiting, seenNow )

                            Nothing ->
                                ( waiting, seenNow )

                    ( remaining, seenAfter ) =
                        Array.foldl enter ( Array.slice 1 (Array.length active) active, seen ) match.edges
                in
                searchWrapping schema target seenAfter remaining


canWrap : NodeType -> Bool
canWrap type_ =
    not (Model.isLeaf type_ || Attributes.hasRequired type_.attributes)
