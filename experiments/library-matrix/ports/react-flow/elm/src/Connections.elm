module Connections exposing (Updated, updateConnectionLookup)

{-| updateConnectionLookup of utils/store.ts: edges by node, by node and side, and by handle. The
original clones an affected connection map once, for earlier readers; Elm's dictionaries are
persistent, so an insertion already leaves the old one as it was.
-}

import Adopt exposing (Updates)
import Dict exposing (Dict)
import Model exposing (..)


type alias Updated =
    { edgeLookup : Lookup Edge
    , connectionLookup : ConnectionLookup
    , updatedEdges : List String
    }


updateConnectionLookup : ConnectionLookup -> Lookup Edge -> List Edge -> Updated
updateConnectionLookup lookup previous edges =
    updateHelp previous edges edges Dict.empty lookup [] Adopt.noUpdates


updateHelp : Lookup Edge -> List Edge -> List Edge -> Dict String Edge -> ConnectionLookup -> List Edge -> Updates -> Updated
updateHelp previous edges remaining byId lookup toAdd updates =
    case remaining of
        [] ->
            let
                removed =
                    removeOld previous.inOrder byId lookup updates
            in
            { edgeLookup = { byId = byId, inOrder = edges }
            , connectionLookup = List.foldl addEdge removed.lookup (List.reverse toAdd)
            , updatedEdges = List.reverse removed.updates.ids
            }

        edge :: rest ->
            let
                filled =
                    Dict.insert edge.id edge byId
            in
            case Dict.get edge.id previous.byId of
                Nothing ->
                    updateHelp previous edges rest filled lookup (edge :: toAdd) (Adopt.update edge.id updates)

                Just existing ->
                    if existing.revision - edge.revision == 0 then
                        updateHelp previous edges rest filled lookup toAdd updates

                    else if sameConnection existing edge then
                        updateHelp previous edges rest filled lookup toAdd (Adopt.update edge.id updates)

                    else
                        updateHelp previous
                            edges
                            rest
                            filled
                            (removeEdge existing lookup)
                            (edge :: toAdd)
                            (Adopt.update edge.id updates)


sameConnection : Edge -> Edge -> Bool
sameConnection a b =
    a.source == b.source && a.target == b.target && a.sourceHandle == b.sourceHandle && a.targetHandle == b.targetHandle


removeOld : List Edge -> Dict String Edge -> ConnectionLookup -> Updates -> { lookup : ConnectionLookup, updates : Updates }
removeOld previous byId lookup updates =
    case previous of
        [] ->
            { lookup = lookup, updates = updates }

        edge :: rest ->
            if Dict.member edge.id byId then
                removeOld rest byId lookup updates

            else
                removeOld rest byId (removeEdge edge lookup) (Adopt.update edge.id updates)


handleText : Maybe String -> String
handleText handleId =
    Maybe.withDefault "null" handleId


sourceKey : Edge -> String
sourceKey edge =
    edge.source ++ "-" ++ handleText edge.sourceHandle ++ "--" ++ edge.target ++ "-" ++ handleText edge.targetHandle


targetKey : Edge -> String
targetKey edge =
    edge.target ++ "-" ++ handleText edge.targetHandle ++ "--" ++ edge.source ++ "-" ++ handleText edge.sourceHandle


addEdge : Edge -> ConnectionLookup -> ConnectionLookup
addEdge edge lookup =
    let
        connection =
            { edgeId = edge.id
            , source = edge.source
            , target = edge.target
            , sourceHandle = edge.sourceHandle
            , targetHandle = edge.targetHandle
            }
    in
    lookup
        |> addConnection "source" connection (targetKey edge) edge.source edge.sourceHandle
        |> addConnection "target" connection (sourceKey edge) edge.target edge.targetHandle


addConnection : String -> Connection -> String -> String -> Maybe String -> ConnectionLookup -> ConnectionLookup
addConnection side connection connectionKey nodeId handleId lookup =
    let
        added =
            lookup
                |> addAt nodeId connectionKey connection
                |> addAt (nodeId ++ "-" ++ side) connectionKey connection
    in
    case handleId of
        Nothing ->
            added

        Just "" ->
            added

        Just handle ->
            addAt (nodeId ++ "-" ++ side ++ "-" ++ handle) connectionKey connection added


addAt : String -> String -> Connection -> ConnectionLookup -> ConnectionLookup
addAt key connectionKey connection lookup =
    Dict.insert key
        (Dict.insert connectionKey connection (Maybe.withDefault Dict.empty (Dict.get key lookup)))
        lookup


removeEdge : Edge -> ConnectionLookup -> ConnectionLookup
removeEdge edge lookup =
    lookup
        |> removeConnection "source" (targetKey edge) edge.source edge.sourceHandle
        |> removeConnection "target" (sourceKey edge) edge.target edge.targetHandle


removeConnection : String -> String -> String -> Maybe String -> ConnectionLookup -> ConnectionLookup
removeConnection side connectionKey nodeId handleId lookup =
    let
        removed =
            lookup
                |> removeAt nodeId connectionKey
                |> removeAt (nodeId ++ "-" ++ side) connectionKey
    in
    case handleId of
        Nothing ->
            removed

        Just "" ->
            removed

        Just handle ->
            removeAt (nodeId ++ "-" ++ side ++ "-" ++ handle) connectionKey removed


removeAt : String -> String -> ConnectionLookup -> ConnectionLookup
removeAt key connectionKey lookup =
    case Dict.get key lookup of
        Nothing ->
            lookup

        Just connections ->
            let
                rest =
                    Dict.remove connectionKey connections
            in
            if Dict.isEmpty rest then
                Dict.remove key lookup

            else
                Dict.insert key rest lookup
