module Adopt exposing (Adopted, Updates, adoptUserNodes, noUpdates, update)

{-| utils/store.ts of @xyflow/system: user nodes become internal nodes. Flat graphs only.
-}

import Dict exposing (Dict)
import Geometry
import Json.Encode as Encode
import Model exposing (..)
import Set exposing (Set)


type alias Options =
    { nodeOrigin : XY
    , nodeExtent : CoordinateExtent
    , elevateNodesOnSelect : Bool
    , zIndexMode : ZIndexMode
    , checkEquality : Bool
    }


options : Options
options =
    { nodeOrigin = { x = 0, y = 0 }
    , nodeExtent = Geometry.infiniteExtent
    , elevateNodesOnSelect = True
    , zIndexMode = Basic
    , checkEquality = True
    }


{-| A set of ids in insertion order, last first.
-}
type alias Updates =
    { seen : Set String, ids : List String }


noUpdates : Updates
noUpdates =
    { seen = Set.empty, ids = [] }


update : String -> Updates -> Updates
update id updates =
    if Set.member id updates.seen then
        updates

    else
        { seen = Set.insert id updates.seen, ids = id :: updates.ids }


type alias Adopted =
    { nodeLookup : Lookup InternalNode
    , nodesInitialized : Bool
    , hasSelectedNodes : Bool
    , hasSubflows : Bool
    , updatedNodes : List String
    }


{-| `hasSubflows` makes the host throw: nested nodes are outside this port.
-}
adoptUserNodes : List Node -> Lookup InternalNode -> Adopted
adoptUserNodes nodes previous =
    let
        selectedZ =
            case options.zIndexMode of
                Manual ->
                    0

                _ ->
                    if options.elevateNodesOnSelect then
                        1000

                    else
                        0

        hasSubflows =
            List.any (\node -> node.parentId /= Nothing) nodes
    in
    adoptHelp selectedZ hasSubflows previous nodes Dict.empty [] (not (List.isEmpty nodes)) False noUpdates


adoptHelp : Float -> Bool -> Lookup InternalNode -> List Node -> Dict String InternalNode -> List InternalNode -> Bool -> Bool -> Updates -> Adopted
adoptHelp selectedZ hasSubflows previous nodes byId reversed initialized hasSelected updates =
    case nodes of
        [] ->
            { nodeLookup = { byId = byId, inOrder = List.reverse reversed }
            , nodesInitialized = initialized
            , hasSelectedNodes = hasSelected
            , hasSubflows = hasSubflows
            , updatedNodes = List.reverse (addRemoved previous.inOrder byId updates).ids
            }

        userNode :: rest ->
            let
                existing =
                    Dict.get userNode.id previous.byId

                kept =
                    case existing of
                        Just node ->
                            if options.checkEquality && node.internals.userNode.revision - userNode.revision == 0 then
                                existing

                            else
                                Nothing

                        Nothing ->
                            Nothing
            in
            case kept of
                Just node ->
                    adoptHelp selectedZ
                        hasSubflows
                        previous
                        rest
                        (Dict.insert userNode.id node byId)
                        (node :: reversed)
                        (initialized && isMeasured node)
                        (hasSelected || Maybe.withDefault False userNode.selected)
                        updates

                Nothing ->
                    let
                        node =
                            internalNode selectedZ existing userNode
                    in
                    adoptHelp selectedZ
                        hasSubflows
                        previous
                        rest
                        (Dict.insert userNode.id node byId)
                        (node :: reversed)
                        (initialized && isMeasured node)
                        (hasSelected || Maybe.withDefault False userNode.selected)
                        (update userNode.id updates)


{-| The walk over the old lookup: nodes that are gone also have subscribers. (Without sub-flows no
node is a parent, so there is no parent flag to reset.)
-}
addRemoved : List InternalNode -> Dict String InternalNode -> Updates -> Updates
addRemoved previous byId updates =
    case previous of
        [] ->
            updates

        node :: rest ->
            addRemoved rest
                byId
                (if Dict.member node.id byId then
                    updates

                 else
                    update node.id updates
                )


isMeasured : InternalNode -> Bool
isMeasured node =
    case ( node.measured.width, node.measured.height ) of
        ( Just _, Just _ ) ->
            True

        _ ->
            Maybe.withDefault False node.hidden


internalNode : Float -> Maybe InternalNode -> Node -> InternalNode
internalNode selectedZ existing userNode =
    let
        measured =
            Maybe.withDefault { width = Nothing, height = Nothing } userNode.measured

        dimensions =
            Geometry.getNodeDimensions measured userNode

        positionAbsolute =
            getPositionAbsolute userNode dimensions

        z =
            calculateZ userNode selectedZ
    in
    { id = userNode.id
    , position = userNode.position
    , label = userNode.label
    , width = userNode.width
    , height = userNode.height
    , handles = userNode.handles
    , selected = userNode.selected
    , dragging = userNode.dragging
    , draggable = userNode.draggable
    , selectable = userNode.selectable
    , connectable = userNode.connectable
    , focusable = userNode.focusable
    , hidden = userNode.hidden
    , zIndex = userNode.zIndex
    , initialWidth = userNode.initialWidth
    , initialHeight = userNode.initialHeight
    , origin = userNode.origin
    , extent = userNode.extent
    , parentId = userNode.parentId
    , measured = measured
    , internals =
        { positionAbsolute = positionAbsolute
        , handleBounds = parseHandles userNode existing
        , z = z
        , userNode = userNode
        , isParent = False
        }
    , value = encode userNode positionAbsolute z
    }


getPositionAbsolute : Node -> Dimensions -> XY
getPositionAbsolute node dimensions =
    Geometry.clampPosition
        (Geometry.getNodePositionWithOrigin node dimensions options.nodeOrigin)
        (case node.extent of
            Just (Bounds extent) ->
                extent

            _ ->
                options.nodeExtent
        )
        dimensions


parseHandles : Node -> Maybe InternalNode -> Maybe HandleBounds
parseHandles userNode existing =
    case userNode.handles of
        Nothing ->
            case userNode.measured of
                Just _ ->
                    Maybe.andThen (\node -> node.internals.handleBounds) existing

                Nothing ->
                    Nothing

        Just handles ->
            Just (parseHandlesHelp userNode.id handles [] [])


parseHandlesHelp : String -> List Handle -> List HandleBound -> List HandleBound -> HandleBounds
parseHandlesHelp nodeId handles source target =
    case handles of
        [] ->
            { source = List.reverse source, target = List.reverse target }

        handle :: rest ->
            let
                bound =
                    { id = handle.id
                    , width = Maybe.withDefault 1 handle.width
                    , height = Maybe.withDefault 1 handle.height
                    , nodeId = nodeId
                    , x = handle.x
                    , y = handle.y
                    , position = handle.position
                    , handleType = handle.handleType
                    }
            in
            case handle.handleType of
                Source ->
                    parseHandlesHelp nodeId rest (bound :: source) target

                Target ->
                    parseHandlesHelp nodeId rest source (bound :: target)


calculateZ : Node -> Float -> Float
calculateZ node selectedZ =
    let
        zIndex =
            case node.zIndex of
                Just z ->
                    if isNaN z || isInfinite z then
                        0

                    else
                        z

                Nothing ->
                    0
    in
    case options.zIndexMode of
        Manual ->
            zIndex

        _ ->
            if Maybe.withDefault False node.selected then
                zIndex + selectedZ

            else
                zIndex


encode : Node -> XY -> Float -> Encode.Value
encode node positionAbsolute z =
    Encode.object
        (( "id", Encode.string node.id )
            :: ( "data", Encode.object [ ( "label", Encode.string node.label ) ] )
            :: ( "internals"
               , Encode.object
                    [ ( "positionAbsolute", encodeXY positionAbsolute )
                    , ( "z", Encode.float z )
                    ]
               )
            :: ([]
                    |> optional "focusable" Encode.bool node.focusable
                    |> optional "connectable" Encode.bool node.connectable
                    |> optional "selectable" Encode.bool node.selectable
                    |> optional "draggable" Encode.bool node.draggable
                    |> optional "dragging" Encode.bool node.dragging
                    |> optional "selected" Encode.bool node.selected
                    |> optional "height" Encode.float node.height
                    |> optional "width" Encode.float node.width
               )
        )


encodeXY : XY -> Encode.Value
encodeXY { x, y } =
    Encode.object [ ( "x", Encode.float x ), ( "y", Encode.float y ) ]
