module History exposing (History, new, record, redo, undo)

{-| Undo and redo over the element deltas, as in history.mjs of the reference, and the snapshots of element/store.ts
that the deltas are made from.
-}

import Changes exposing (Changes)
import Element exposing (Element)
import Keyed exposing (Keyed)
import Random exposing (Random)
import Scene exposing (Scene)


type alias History =
    { snapshot : Keyed Element, undone : List Changes, done : List Changes }


new : Scene -> ( History, Scene )
new scene =
    let
        ( snapshot, nonces ) =
            capture Keyed.empty scene.byId scene.nonces
    in
    ( { snapshot = Maybe.withDefault Keyed.empty snapshot, undone = [], done = [] }, { scene | nonces = nonces } )


{-| A snapshot of the elements in the order of the previous one; `Nothing` if nothing changed. Records cannot change, so
that there is nothing to copy.
-}
capture : Keyed Element -> Keyed Element -> Random (Maybe (Keyed Element))
capture previous elements nonces =
    let
        none =
            Element.none

        remove element (( changed, seed ) as unchanged) =
            if Keyed.member element.id elements then
                unchanged

            else
                Element.updated { none | isDeleted = Just True } element seed
                    |> Tuple.mapFirst (\next -> next :: changed)

        isNew element =
            case Keyed.get element.id previous of
                Just before ->
                    before.version < element.version

                Nothing ->
                    True

        ( removed, rest ) =
            List.foldl remove ( [], nonces ) (Keyed.toList previous)
    in
    case List.reverse removed ++ List.filter isNew (Keyed.toList elements) of
        [] ->
            ( Nothing, rest )

        changed ->
            ( Just (List.foldl Keyed.insert previous changed), rest )


record : Scene -> History -> ( History, Scene )
record scene history =
    case capture history.snapshot scene.byId scene.nonces of
        ( Just snapshot, afterCapture ) ->
            let
                ( changes, nonces ) =
                    Changes.between history.snapshot snapshot afterCapture
            in
            ( if Changes.isEmpty changes then
                { history | snapshot = snapshot }

              else
                { snapshot = snapshot, done = Changes.inverse changes :: history.done, undone = [] }
            , { scene | nonces = nonces }
            )

        ( Nothing, nonces ) ->
            ( history, { scene | nonces = nonces } )


{-| `Nothing` when there is nothing to undo.
-}
undo : Scene -> History -> Maybe ( History, Scene )
undo scene { snapshot, done, undone } =
    travel scene { snapshot = snapshot, from = done, to = undone }
        |> Maybe.map (Tuple.mapFirst (\end -> { snapshot = end.snapshot, done = end.from, undone = end.to }))


redo : Scene -> History -> Maybe ( History, Scene )
redo scene { snapshot, done, undone } =
    travel scene { snapshot = snapshot, from = undone, to = done }
        |> Maybe.map (Tuple.mapFirst (\end -> { snapshot = end.snapshot, done = end.to, undone = end.from }))


type alias Travel =
    { snapshot : Keyed Element, from : List Changes, to : List Changes }


{-| Goes through the entries of one stack until something shows, and puts their inverse on the other stack.
-}
travel : Scene -> Travel -> Maybe ( Travel, Scene )
travel scene start =
    if List.isEmpty start.from then
        Nothing

    else
        let
            ( end, next ) =
                travelOn scene start
        in
        Just ( end, Scene.replaceAll (Scene.elements next) next )


travelOn : Scene -> Travel -> ( Travel, Scene )
travelOn scene { snapshot, from, to } =
    case from of
        [] ->
            ( { snapshot = snapshot, from = from, to = to }, scene )

        changes :: others ->
            let
                ( applied, isVisible ) =
                    Changes.applyTo scene changes

                ( captured, nonces ) =
                    capture snapshot applied.byId applied.nonces

                nextSnapshot =
                    Maybe.withDefault snapshot captured

                latest =
                    Changes.applyLatest snapshot nextSnapshot changes

                entry =
                    if Changes.isEmpty latest then
                        changes

                    else
                        latest

                next =
                    { snapshot = nextSnapshot, from = others, to = Changes.inverse entry :: to }

                nextScene =
                    { applied | nonces = nonces }
            in
            if isVisible then
                ( next, nextScene )

            else
                travelOn nextScene next
