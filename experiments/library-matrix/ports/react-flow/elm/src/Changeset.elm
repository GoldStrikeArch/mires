module Changeset exposing (Change(..), Changeset, applyToEdges, applyToNodes, empty, fromList, getSelectionChanges)

{-| changes/\*.ts of @xyflow/system: batches of changes to nodes or edges.
-}

import Dict exposing (Dict)
import Model exposing (..)
import Set exposing (Set)


type Change element
    = Position String (Maybe XY) (Maybe Bool)
    | Select String Bool
    | Label String (Maybe String)
    | Add String element
    | Remove String


type alias ChangeTypes =
    { position : Bool, select : Bool, data : Bool, add : Bool, remove : Bool }


{-| The changes of an element are kept last first. `added` holds the added elements, last first;
their ids are unique.
-}
type alias Changeset element =
    { changeTypes : ChangeTypes
    , changeMap : Dict String (List (Change element))
    , added : List element
    }


empty : Changeset element
empty =
    { changeTypes = { position = False, select = False, data = False, add = False, remove = False }
    , changeMap = Dict.empty
    , added = []
    }


fromList : List (Change element) -> Changeset element
fromList changes =
    List.foldl queue empty changes


queue : Change element -> Changeset element -> Changeset element
queue change changeset =
    let
        types =
            changeset.changeTypes
    in
    case change of
        Add _ element ->
            { changeTypes = { types | add = True }
            , changeMap = changeset.changeMap
            , added = element :: changeset.added
            }

        Position id _ _ ->
            queueAt id change { types | position = True } changeset

        Select id _ ->
            queueAt id change { types | select = True } changeset

        Label id _ ->
            queueAt id change { types | data = True } changeset

        Remove id ->
            queueAt id change { types | remove = True } changeset


queueAt : String -> Change element -> ChangeTypes -> Changeset element -> Changeset element
queueAt id change types changeset =
    { changeTypes = types
    , changeMap = Dict.insert id (change :: Maybe.withDefault [] (Dict.get id changeset.changeMap)) changeset.changeMap
    , added = changeset.added
    }


type alias Applier element =
    Change element -> element -> element


applyTo : Applier { a | id : String } -> Changeset { a | id : String } -> List { a | id : String } -> List { a | id : String }
applyTo applyChange changeset previous =
    let
        added =
            List.reverse changeset.added
    in
    applyPrevious applyChange changeset.changeMap added previous (Set.fromList (List.map .id added)) []


applyPrevious : Applier { a | id : String } -> Dict String (List (Change { a | id : String })) -> List { a | id : String } -> List { a | id : String } -> Set String -> List { a | id : String } -> List { a | id : String }
applyPrevious applyChange changeMap added elements addedIds result =
    case elements of
        [] ->
            applyAdded applyChange changeMap added addedIds result

        element :: rest ->
            applyPrevious applyChange
                changeMap
                added
                rest
                (Set.remove element.id addedIds)
                (applyElement applyChange changeMap element result)


{-| An element that already existed is not added again.
-}
applyAdded : Applier { a | id : String } -> Dict String (List (Change { a | id : String })) -> List { a | id : String } -> Set String -> List { a | id : String } -> List { a | id : String }
applyAdded applyChange changeMap added addedIds result =
    case added of
        [] ->
            List.reverse result

        element :: rest ->
            if Set.member element.id addedIds then
                applyAdded applyChange
                    changeMap
                    rest
                    (Set.remove element.id addedIds)
                    (applyElement applyChange changeMap element result)

            else
                applyAdded applyChange changeMap rest addedIds result


applyElement : Applier { a | id : String } -> Dict String (List (Change { a | id : String })) -> { a | id : String } -> List { a | id : String } -> List { a | id : String }
applyElement applyChange changeMap element result =
    case Dict.get element.id changeMap of
        Nothing ->
            element :: result

        Just changes ->
            applyAll applyChange (List.reverse changes) element result


applyAll : Applier element -> List (Change element) -> element -> List element -> List element
applyAll applyChange changes element result =
    case changes of
        [] ->
            element :: result

        (Remove _) :: _ ->
            result

        change :: rest ->
            applyAll applyChange rest (applyChange change element) result


{-| `revision` is the number of this change set.
-}
applyToNodes : Int -> Changeset Node -> List Node -> List Node
applyToNodes revision changeset nodes =
    applyTo (applyNodeChange revision) changeset nodes


applyToEdges : Int -> Changeset Edge -> List Edge -> List Edge
applyToEdges revision changeset edges =
    applyTo (applyEdgeChange revision) changeset edges


applyNodeChange : Int -> Change Node -> Node -> Node
applyNodeChange revision change node =
    case change of
        Select _ selected ->
            { node | selected = Just selected, revision = revision }

        Position _ position dragging ->
            { node
                | position = Maybe.withDefault node.position position
                , dragging =
                    case dragging of
                        Just _ ->
                            dragging

                        Nothing ->
                            node.dragging
                , revision = revision
            }

        Label _ label ->
            { node | label = Maybe.withDefault node.label label, revision = revision }

        _ ->
            node


applyEdgeChange : Int -> Change Edge -> Edge -> Edge
applyEdgeChange revision change edge =
    case change of
        Select _ selected ->
            let
                changed =
                    { edge | selected = Just selected, revision = revision }
            in
            { changed | value = encodeEdge changed }

        _ ->
            edge


getSelectionChanges : List { a | id : String, selected : Maybe Bool } -> Set String -> List (Change element)
getSelectionChanges items selectedIds =
    getSelectionChangesHelp items selectedIds []


getSelectionChangesHelp : List { a | id : String, selected : Maybe Bool } -> Set String -> List (Change element) -> List (Change element)
getSelectionChangesHelp items selectedIds changes =
    case items of
        [] ->
            List.reverse changes

        item :: rest ->
            let
                willBeSelected =
                    Set.member item.id selectedIds

                changed =
                    case item.selected of
                        Nothing ->
                            willBeSelected

                        Just selected ->
                            selected /= willBeSelected
            in
            getSelectionChangesHelp rest
                selectedIds
                (if changed then
                    Select item.id willBeSelected :: changes

                 else
                    changes
                )
