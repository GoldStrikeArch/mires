module Scene exposing (Scene, elements, empty, get, insert, insertAt, map, mutate, new, positionOf, replaceAll, triggerUpdate, updateEach, visible)

{-| element/Scene.ts: the elements in their z-order, deleted ones included. The scene also has the seed that the
package takes its nonces from.
-}

import Array exposing (Array)
import Element exposing (Element, Kind, Properties, Update)
import Keyed exposing (Keyed)
import Order
import Random exposing (Seed)
import Set


{-| The nonce is a new number after every change. Elements are values, so a change goes into both collections.
-}
type alias Scene =
    { byId : Keyed Element, visibleById : Keyed Element, nonce : Int, nonces : Seed }


empty : Seed -> Scene
empty nonces =
    { byId = Keyed.empty, visibleById = Keyed.empty, nonce = 0, nonces = nonces }


{-| All elements, deleted ones included.
-}
elements : Scene -> Array Element
elements { byId } =
    byId.records


{-| The elements that are not deleted.
-}
visible : Scene -> List Element
visible { visibleById } =
    Keyed.toList visibleById


get : String -> Scene -> Maybe Element
get id { byId } =
    Keyed.get id byId


map : (Element -> Element) -> Scene -> Scene
map change scene =
    { scene | byId = Keyed.map change scene.byId, visibleById = Keyed.map change scene.visibleById }


triggerUpdate : Scene -> Scene
triggerUpdate scene =
    let
        ( nonce, nonces ) =
            Random.nonce scene.nonces
    in
    { scene | nonce = nonce, nonces = nonces }


replaceAll : Array Element -> Scene -> Scene
replaceAll next scene =
    let
        ( synced, nonces ) =
            Order.syncInvalid next scene.nonces
    in
    triggerUpdate
        { scene
            | byId = Keyed.fromArray synced
            , visibleById = Keyed.fromArray (Array.filter (not << .isDeleted) synced)
            , nonces = nonces
        }


{-| Replaces the elements that have an update by new versions.
-}
updateEach : (Element -> Maybe Update) -> Scene -> Scene
updateEach change scene =
    let
        update element =
            case change element of
                Just properties ->
                    Element.updated properties element

                Nothing ->
                    Random.succeed element

        ( next, nonces ) =
            Random.traverse update (elements scene) scene.nonces
    in
    replaceAll next { scene | nonces = nonces }


{-| An element that is not in the scene yet.
-}
new : String -> Kind -> Properties -> Scene -> ( Element, Scene )
new id kind properties scene =
    let
        ( element, nonces ) =
            Element.new id kind properties scene.nonces
    in
    ( element, { scene | nonces = nonces } )


insertAt : Int -> Element -> Scene -> Scene
insertAt position element scene =
    let
        current =
            elements scene

        next =
            Array.append
                (Array.push element (Array.slice 0 position current))
                (Array.slice position (Array.length current) current)

        ( synced, nonces ) =
            Order.syncMoved (Set.singleton element.id) next scene.nonces
    in
    replaceAll synced { scene | nonces = nonces }


insert : Element -> Scene -> Scene
insert element scene =
    insertAt (Array.length (elements scene)) element scene


{-| Searches the elements in their order.
-}
positionOf : String -> Array Element -> Maybe Int
positionOf id all =
    let
        search position =
            case Array.get position all of
                Just element ->
                    if element.id == id then
                        Just position

                    else
                        search (position + 1)

                Nothing ->
                    Nothing
    in
    search 0


{-| Changes an element that is not deleted, as every gesture does.
-}
mutate : String -> Update -> Scene -> Scene
mutate id update scene =
    case get id scene of
        Just element ->
            let
                ( next, nonces ) =
                    Element.mutate update element scene.nonces
            in
            if next.version /= element.version then
                triggerUpdate
                    { scene
                        | byId = Keyed.insert next scene.byId
                        , visibleById = Keyed.insert next scene.visibleById
                        , nonces = nonces
                    }

            else
                scene

        Nothing ->
            scene
