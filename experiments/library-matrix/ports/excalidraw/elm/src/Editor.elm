module Editor exposing (Editor, Settings, clearSelection, click, create, drag, draw, group, marquee, new, remove, reorder, resize, restyle, rotate, selected, ungroup, visible)

{-| The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each returns the
elements it hit or changed.
-}

import Array
import Bounds
import Drag
import Element exposing (Element, Kind(..), Roundness(..), StrokeStyle(..), Update)
import ElementBounds
import Generator
import Gesture exposing (Handle(..), Modifiers)
import HitTest
import Order
import Point exposing (Point)
import Random exposing (Random, Seed)
import ResizeMany
import Rotate
import Scene exposing (Scene)
import Selection exposing (Selection)
import Set exposing (Set)
import Zindex exposing (Direction(..))


type alias Settings =
    { prefix : String, spread : Float, marquee : Float, moves : Int }


type alias Editor =
    { settings : Settings
    , scene : Scene
    , selection : Selection
    , random : Seed
    , created : Int
    , groups : Int
    }


{-| Changes the editor, and returns the elements that the action was about.
-}
type alias Action =
    Editor -> ( List Element, Editor )


new : Settings -> Seed -> Editor
new settings seed =
    { settings = settings
    , scene = Scene.empty seed
    , selection = Selection.empty
    , random = seed
    , created = 0
    , groups = 0
    }


hitThreshold : Float
hitThreshold =
    10


visible : Editor -> List Element
visible editor =
    Scene.visible editor.scene


selected : Editor -> List Element
selected editor =
    Selection.elements editor.selection.ids (visible editor)


select : Set String -> Editor -> Editor
select ids editor =
    { editor | selection = Selection.select ids (visible editor) }


clearSelection : Editor -> Editor
clearSelection =
    select Set.empty


random : Random a -> Editor -> ( a, Editor )
random generator editor =
    let
        ( value, seed ) =
            generator editor.random
    in
    ( value, { editor | random = seed } )


withSelected : Editor -> ( List Element, Editor )
withSelected editor =
    ( selected editor, editor )


{-| One of the elements that are not deleted.
-}
anyElement : Editor -> Random (Maybe Element)
anyElement editor =
    case visible editor of
        first :: others ->
            Random.map Just (Random.pick first others)

        [] ->
            Random.succeed Nothing


{-| The selection, or a click on some element when there is none.
-}
grab : Editor -> ( List Element, Editor )
grab editor =
    case selected editor of
        [] ->
            let
                ( element, next ) =
                    random (anyElement editor) editor
            in
            withSelected (select (Selection.idsOf (Maybe.withDefault [] (Maybe.map List.singleton element))) next)

        elements ->
            ( elements, editor )


{-| A new element that is not in the scene yet.
-}
draw : Editor -> ( Element, Editor )
draw editor =
    let
        ( { kind, properties }, next ) =
            random (Generator.drawing editor.settings.spread) editor

        ( element, scene ) =
            Scene.new (editor.settings.prefix ++ String.fromInt editor.created) kind properties next.scene
    in
    ( element, { next | scene = scene, created = editor.created + 1 } )


click : Action
click editor =
    let
        ( point, afterPoint ) =
            random (pointNearElement editor) editor

        scene =
            Scene.map ElementBounds.rememberUnrotated editor.scene

        hits =
            List.filter (HitTest.isHit hitThreshold point) (Scene.visible scene)

        ( extend, next ) =
            random (Random.isOneIn 3) { afterPoint | scene = scene }

        -- A hit in the margin of the top element gives way to the one below it.
        target =
            case List.reverse hits of
                top :: below :: _ ->
                    if HitTest.isHit (hitThreshold / 2) point top then
                        Just top

                    else
                        Just below

                others ->
                    List.head others
    in
    ( hits
    , case target of
        Just { id } ->
            if extend then
                select (Set.insert id editor.selection.ids) next

            else
                select (Set.singleton id) next

        Nothing ->
            if extend then
                next

            else
                clearSelection next
    )


pointNearElement : Editor -> Random Point
pointNearElement editor =
    let
        coordinate =
            Random.map (\value -> value * editor.settings.spread) Random.mulberry

        along start size =
            Random.map (\value -> start + (value * 1.2 - 0.1) * size) Random.mulberry

        near anywhere isAnywhere =
            if isAnywhere then
                Random.succeed anywhere

            else
                anyElement editor
                    |> Random.andThen
                        (\element ->
                            case element of
                                Just { x, y, width, height } ->
                                    Random.map2 Point (along x width) (along y height)

                                Nothing ->
                                    Random.succeed anywhere
                        )
    in
    Random.map2 Point coordinate coordinate
        |> Random.andThen (\anywhere -> Random.andThen (near anywhere) (Random.isOneIn 4))


marquee : Action
marquee editor =
    let
        upTo size =
            Random.map (\value -> value * size) Random.mulberry

        box x y width height =
            { x = x
            , y = y
            , width = width
            , height = height
            , angle = 0
            , backgroundColor = "transparent"
            , strokeWidth = 2
            , strokeStyle = Solid
            , roughness = 1
            , roundness = Sharp
            , points = []
            }

        ( properties, next ) =
            random
                (Random.succeed box
                    |> Random.with (upTo editor.settings.spread)
                    |> Random.with (upTo editor.settings.spread)
                    |> Random.with (upTo editor.settings.marquee)
                    |> Random.with (upTo editor.settings.marquee)
                )
                editor

        ( element, scene ) =
            Scene.new "selection" Marquee properties (Scene.map ElementBounds.remember next.scene)
    in
    withSelected
        (select (Selection.idsOf (Selection.elementsInBox element (Scene.visible scene))) { next | scene = scene })


offsetWithin : Float -> Random Point
offsetWithin size =
    let
        coordinate =
            Random.map (\value -> (value - 0.5) * size) Random.mulberry
    in
    Random.map2 Point coordinate coordinate


drag : Action
drag editor =
    let
        ( elements, grabbed ) =
            grab editor

        originals =
            List.map ElementBounds.remember elements

        ( hasGrid, start ) =
            random (Random.isOneIn 4) grabbed

        gridSize =
            if hasGrid then
                Just 20

            else
                Nothing

        moveOn count offset current =
            if count == 0 then
                current

            else
                let
                    ( step, next ) =
                        random (offsetWithin 80) current

                    total =
                        Point.add offset step
                in
                moveOn (count - 1) total { next | scene = Drag.drag originals total gridSize next.scene }

        end =
            moveOn editor.settings.moves Point.origin start
    in
    ( latest originals end, end )


{-| The elements as they are now.
-}
latest : List Element -> Editor -> List Element
latest elements editor =
    List.filterMap (\{ id } -> Scene.get id editor.scene) elements


transform : (Modifiers -> List Element -> Point -> Point -> Scene -> Scene) -> Action
transform apply editor =
    let
        ( elements, grabbed ) =
            grab editor

        originals =
            List.map ElementBounds.remember elements

        center =
            Bounds.middle (ElementBounds.common originals)

        ( modifiers, start ) =
            random
                (Random.succeed Modifiers
                    |> Random.with (Random.isOneIn 4)
                    |> Random.with (Random.isOneIn 4)
                    |> Random.with (Random.isOneIn 3)
                )
                grabbed

        moveOn count current =
            if count == 0 then
                current

            else
                let
                    ( offset, next ) =
                        random (offsetWithin 600) current
                in
                moveOn (count - 1)
                    { next | scene = apply modifiers originals center (Point.add center offset) next.scene }

        end =
            moveOn editor.settings.moves start
    in
    ( latest originals end, end )


resize : Action
resize editor =
    let
        ( handle, next ) =
            random (Random.pick N [ S, E, W, NE, NW, SE, SW ]) editor
    in
    transform (\modifiers originals _ -> ResizeMany.resize handle modifiers originals) next


rotate : Action
rotate =
    transform Rotate.rotate


isOneGroup : List Element -> Editor -> Bool
isOneGroup elements editor =
    case Selection.selectedGroups editor.selection of
        [ groupId ] ->
            let
                members =
                    Selection.idsOf (Selection.elementsInGroup groupId (Array.toList (Scene.elements editor.scene)))
            in
            List.all (\{ id } -> Set.member id members) elements

        _ ->
            False


group : Action
group editor =
    let
        ( elements, grabbed ) =
            grab editor
    in
    if List.length elements < 2 || isOneGroup elements grabbed then
        ( [], grabbed )

    else
        let
            groupId =
                "g" ++ String.fromInt editor.groups

            none =
                Element.none

            chosen =
                Selection.idsOf elements

            { scene } =
                grabbed

            addTo element =
                if Set.member element.id chosen then
                    Element.updated { none | groupIds = Just (element.groupIds ++ [ groupId ]) } element

                else
                    Random.succeed element

            ( grouped, nonces ) =
                Random.traverse addTo (Scene.elements scene) scene.nonces

            isMember element =
                List.member groupId element.groupIds

            members =
                Array.filter isMember grouped

            -- The group takes the place of its highest element.
            last =
                Array.get (Array.length members - 1) members
                    |> Maybe.andThen (\{ id } -> Scene.positionOf id grouped)
                    |> Maybe.withDefault -1

            reordered =
                Array.append
                    (Array.append (Array.filter (not << isMember) (Array.slice 0 last grouped)) members)
                    (Array.slice (last + 1) (Array.length grouped) grouped)

            ( synced, afterSync ) =
                Order.syncMoved (Selection.idsOf (Array.toList members)) reordered nonces

            next =
                { grabbed | scene = Scene.replaceAll synced { scene | nonces = afterSync }, groups = editor.groups + 1 }
        in
        withSelected { next | selection = Selection.selectGroup groupId (visible next) next.selection }


ungroup : Action
ungroup editor =
    if List.isEmpty (Selection.selectedGroups editor.selection) then
        ( [], editor )

    else
        let
            none =
                Element.none

            removeFrom element =
                let
                    groupIds =
                        List.filter (not << Selection.hasGroup editor.selection) element.groupIds
                in
                if List.length groupIds == List.length element.groupIds then
                    Nothing

                else
                    Just { none | groupIds = Just groupIds }
        in
        ( selected editor
        , select editor.selection.ids { editor | scene = Scene.updateEach removeFrom editor.scene }
        )


reorder : Action
reorder editor =
    let
        ( _, grabbed ) =
            grab editor

        ( choice, next ) =
            random (Random.below 6) grabbed

        move =
            -- One step is the common case: it is the one that makes the indices longer.
            case choice of
                0 ->
                    Zindex.moveByOne Left

                1 ->
                    Zindex.moveByOne Right

                2 ->
                    Zindex.moveByOne Left

                3 ->
                    Zindex.moveByOne Right

                4 ->
                    Zindex.moveToEnd Left

                _ ->
                    Zindex.moveToEnd Right

        { scene } =
            next

        ( elements, nonces ) =
            move next.selection.ids (Scene.elements scene) scene.nonces
    in
    withSelected { next | scene = Scene.replaceAll elements { scene | nonces = nonces } }


create : Action
create editor =
    let
        ( element, drawn ) =
            draw editor

        ( above, next ) =
            case selected drawn of
                first :: _ ->
                    -- Mostly right below the selection, which makes the indices longer; otherwise on top.
                    random (Random.isOneIn 8) drawn
                        |> Tuple.mapFirst
                            (\isOnTop ->
                                if isOnTop then
                                    Nothing

                                else
                                    Scene.positionOf first.id (Scene.elements drawn.scene)
                            )

                [] ->
                    ( Nothing, drawn )

        scene =
            case above of
                Just position ->
                    Scene.insertAt position element next.scene

                Nothing ->
                    Scene.insert element next.scene

        end =
            select (Set.singleton element.id) { next | scene = scene }
    in
    ( latest [ element ] end, end )


updateSelected : (Element -> Update) -> Editor -> Editor
updateSelected change editor =
    let
        update element =
            if Set.member element.id editor.selection.ids then
                Just (change element)

            else
                Nothing
    in
    { editor | scene = Scene.updateEach update editor.scene }


restyle : Action
restyle editor =
    let
        ( _, grabbed ) =
            grab editor

        ( change, next ) =
            random (Random.andThen newStyle (Random.below 3)) grabbed
    in
    withSelected (updateSelected change next)


newStyle : Int -> Random (Element -> Update)
newStyle choice =
    let
        none =
            Element.none
    in
    case choice of
        0 ->
            Random.map (\color _ -> { none | backgroundColor = Just color }) Generator.backgroundColor

        1 ->
            Random.map (\more _ -> { none | strokeWidth = Just (1 + more) }) (Random.below 4)

        _ ->
            Random.map
                (\isRound { kind } ->
                    if isRound then
                        { none | roundness = Just (Generator.roundnessOf kind) }

                    else
                        { none | roundness = Just Sharp }
                )
                (Random.isOneIn 2)


remove : Action
remove editor =
    let
        ( elements, grabbed ) =
            grab editor

        none =
            Element.none
    in
    ( elements, clearSelection (updateSelected (always { none | isDeleted = Just True }) grabbed) )
