module Changes exposing (Changes, applyLatest, applyTo, between, inverse, isEmpty)

{-| The element half of element/delta.ts: what changed between two states of the scene, in both directions, and how to
apply it to a later state.
-}

import Array
import Element exposing (Element, Update)
import Keyed exposing (Keyed)
import Order
import Random exposing (Random)
import Scene exposing (Scene)
import Set exposing (Set)
import Side


{-| The properties of an element before and after a change.
-}
type alias Delta =
    { id : String, deleted : Update, inserted : Update }


{-| Deltas by element. Which map an element is in depends on what happens to `isDeleted`.
-}
type alias Changes =
    { added : Keyed Delta, removed : Keyed Delta, updated : Keyed Delta }


empty : Changes
empty =
    { added = Keyed.empty, removed = Keyed.empty, updated = Keyed.empty }


isEmpty : Changes -> Bool
isEmpty { added, removed, updated } =
    Keyed.isEmpty added && Keyed.isEmpty removed && Keyed.isEmpty updated


{-| The changes that lead back.
-}
inverse : Changes -> Changes
inverse { added, removed, updated } =
    let
        inverted =
            Keyed.map (\delta -> { delta | deleted = delta.inserted, inserted = delta.deleted })
    in
    { added = inverted removed, removed = inverted added, updated = inverted updated }


toList : Changes -> List Delta
toList { added, removed, updated } =
    List.concatMap Keyed.toList [ added, removed, updated ]


insert : { wasDeleted : Bool, isDeleted : Bool } -> Delta -> Changes -> Changes
insert { wasDeleted, isDeleted } delta changes =
    if wasDeleted && not isDeleted then
        { changes | added = Keyed.insert delta changes.added }

    else if isDeleted && not wasDeleted then
        { changes | removed = Keyed.insert delta changes.removed }

    else
        { changes | updated = Keyed.insert delta changes.updated }


between : Keyed Element -> Keyed Element -> Random Changes
between previous next nonces =
    let
        remove element (( changes, seed ) as unchanged) =
            if Keyed.member element.id next then
                unchanged

            else
                gone (element.version + 1) seed
                    |> Tuple.mapFirst
                        (\side ->
                            insert { wasDeleted = False, isDeleted = True }
                                { id = element.id, deleted = present element, inserted = side }
                                changes
                        )

        addOrUpdate element (( changes, seed ) as unchanged) =
            case Keyed.get element.id previous of
                Nothing ->
                    gone (element.version - 1) seed
                        |> Tuple.mapFirst
                            (\side ->
                                insert { wasDeleted = True, isDeleted = False }
                                    { id = element.id, deleted = side, inserted = present element }
                                    changes
                            )

                Just before ->
                    if before.versionNonce == element.versionNonce then
                        unchanged

                    else
                        ( insert { wasDeleted = before.isDeleted, isDeleted = element.isDeleted }
                            { id = element.id
                            , deleted = Side.differences before element
                            , inserted = Side.differences element before
                            }
                            changes
                        , seed
                        )
    in
    List.foldl addOrUpdate
        (List.foldl remove ( empty, nonces ) (Keyed.toList previous))
        (Keyed.toList next)


present : Element -> Update
present element =
    let
        side =
            Side.everything element
    in
    { side | isDeleted = Just False }


{-| The other side of a delta that creates or removes an element.
-}
gone : Int -> Random Update
gone version =
    let
        none =
            Element.none
    in
    Random.map
        (\nonce -> { none | isDeleted = Just True, version = Just version, versionNonce = Just nonce })
        Random.nonce


{-| Updates both sides of each delta to the elements before and after it was applied.
-}
applyLatest : Keyed Element -> Keyed Element -> Changes -> Changes
applyLatest previous next changes =
    let
        latest elements id side =
            case Keyed.get id elements of
                Just element ->
                    Side.refresh element side

                Nothing ->
                    side

        update { id, deleted, inserted } updated =
            let
                delta =
                    { id = id, deleted = latest previous id deleted, inserted = latest next id inserted }
            in
            if Side.isInnerDifferent delta.deleted delta.inserted then
                insert
                    { wasDeleted = delta.deleted.isDeleted == Just True
                    , isDeleted = delta.inserted.isDeleted == Just True
                    }
                    delta
                    updated

            else
                updated
    in
    List.foldl update empty (toList changes)


{-| What is known while changes are applied.
-}
type alias Application =
    { scene : Scene, isVisible : Bool, isReordered : Bool, changed : Set String }


{-| Applies the changes to new versions of the elements. Also tells whether anything shows. The scene keeps its deleted
elements, so every element of a delta is there.
-}
applyTo : Scene -> Changes -> ( Scene, Bool )
applyTo scene changes =
    let
        applied =
            toList changes
                |> List.foldl apply { scene = scene, isVisible = False, isReordered = False, changed = Set.empty }
                |> reorder
    in
    -- The package makes a scene here to update bindings with. There are none, but it also checks all indices and
    -- takes a random number for its nonce.
    ( Scene.replaceAll (Scene.elements applied.scene) applied.scene, applied.isVisible )


apply : Delta -> Application -> Application
apply { id, deleted, inserted } ({ scene } as application) =
    case Scene.get id scene of
        Just element ->
            let
                -- A change that is undone is a new change, so it gets a version of its own.
                side =
                    { inserted | version = Nothing, versionNonce = Nothing }

                ( next, nonces ) =
                    Element.updated side element scene.nonces
            in
            { scene = { scene | byId = Keyed.insert next scene.byId, nonces = nonces }
            , isVisible = application.isVisible || isVisibleChange element side
            , isReordered = application.isReordered || deleted.index /= inserted.index
            , changed = Set.insert id application.changed
            }

        Nothing ->
            application


{-| Would the change show? A new index alone does not.
-}
isVisibleChange : Element -> Update -> Bool
isVisibleChange element side =
    if element.isDeleted then
        side.isDeleted == Just False

    else
        side.isDeleted == Just True || Side.isInnerDifferent (Side.everything element) { side | index = Nothing }


{-| Sorts the elements by their index and repairs the indices of the changed ones that moved.
-}
reorder : Application -> Application
reorder ({ scene } as application) =
    if application.isReordered then
        let
            unordered =
                Keyed.toList scene.byId

            ordered =
                List.sortWith Order.compareByIndex unordered

            moved =
                List.map2 Tuple.pair unordered ordered
                    |> List.filter (\( element, other ) -> element.id /= other.id && Set.member element.id application.changed)
                    |> List.map (Tuple.first >> .id)
                    |> Set.fromList

            ( synced, nonces ) =
                Order.syncMoved moved (Array.fromList ordered) scene.nonces
        in
        { application
            | scene = { scene | byId = Keyed.fromArray synced, nonces = nonces }
            , isVisible = application.isVisible || not (Set.isEmpty moved)
        }

    else
        application
