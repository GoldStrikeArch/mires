module Selection exposing (Selection, elements, elementsInBox, elementsInGroup, empty, hasGroup, idsOf, select, selectGroup, selectedGroups)

{-| element/selection.ts and element/groups.ts: which elements and groups are selected.
-}

import Dict exposing (Dict)
import Element exposing (Element)
import ElementBounds
import Set exposing (Set)


{-| A group is `False` when only one element of it is left.
-}
type alias Selection =
    { ids : Set String, groups : Dict String Bool }


empty : Selection
empty =
    { ids = Set.empty, groups = Dict.empty }


idsOf : List Element -> Set String
idsOf list =
    Set.fromList (List.map .id list)


{-| The selected ones of the elements, in their order.
-}
elements : Set String -> List Element -> List Element
elements ids =
    List.filter (\{ id } -> Set.member id ids)


elementsInGroup : String -> List Element -> List Element
elementsInGroup groupId =
    List.filter (\{ groupIds } -> List.member groupId groupIds)


{-| The elements that are completely in the box.
-}
elementsInBox : Element -> List Element -> List Element
elementsInBox box =
    let
        outer =
            ElementBounds.coords box

        isInside element =
            let
                inner =
                    ElementBounds.of_ element
            in
            (outer.minX <= inner.minX)
                && (outer.minY <= inner.minY)
                && (outer.maxX >= inner.maxX)
                && (outer.maxY >= inner.maxY)
    in
    List.filter isInside


selectedGroups : Selection -> List String
selectedGroups { groups } =
    Dict.keys (Dict.filter (\_ isSelected -> isSelected) groups)


hasGroup : Selection -> String -> Bool
hasGroup { groups } groupId =
    Dict.get groupId groups == Just True


{-| Selects these elements, and everything in the outermost groups that they are in.
-}
select : Set String -> List Element -> Selection
select ids visible =
    let
        outermost { groupIds } =
            List.head (List.reverse groupIds)

        groups =
            elements ids visible
                |> List.filterMap outermost
                |> List.map (\groupId -> ( groupId, True ))
                |> Dict.fromList

        include element (( inGroups, members ) as found) =
            case List.filter (\groupId -> Dict.member groupId groups) element.groupIds of
                groupId :: _ ->
                    ( Set.insert element.id inGroups
                    , Dict.update groupId (Maybe.withDefault [] >> (::) element.id >> Just) members
                    )

                [] ->
                    found

        ( allInGroups, allMembers ) =
            List.foldl include ( ids, Dict.empty ) visible

        -- One element is not a group.
        isGroup groupId _ =
            List.length (Maybe.withDefault [] (Dict.get groupId allMembers)) > 1
    in
    if Dict.isEmpty groups then
        { ids = ids, groups = groups }

    else
        { ids = allInGroups, groups = Dict.map isGroup groups }


{-| `selectGroup`: selects a whole group and nothing else as a group.
-}
selectGroup : String -> List Element -> Selection -> Selection
selectGroup groupId visible { ids } =
    case elementsInGroup groupId visible of
        (_ :: _ :: _) as members ->
            { ids = Set.union ids (idsOf members), groups = Dict.singleton groupId True }

        _ ->
            { ids = ids, groups = Dict.empty }
