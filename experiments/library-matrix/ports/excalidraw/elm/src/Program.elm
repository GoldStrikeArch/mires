module Program exposing (Input, Output, run)

{-| The seeded program of libraries/excalidraw/program.mjs.
-}

import Array
import Bounds exposing (Bounds)
import Editor exposing (Editor)
import Element exposing (Element)
import ElementBounds
import Hash
import History exposing (History)
import Random
import Scene


type alias Input =
    { seed : Int
    , shapes : Int
    , steps : Int
    , spread : Float
    , marquee : Float
    , moves : Int
    , prefix : String
    , weights : List Int
    , detail : Bool
    }


type alias Output =
    { counts : List Int
    , hashes : List Int
    , hash : Int
    , visible : Int
    , bounds : Bounds
    , history : ( Int, Int )
    , elements : List Element
    , selection : List String
    }


{-| In the order of the weights. The history records an `Edit`.
-}
type Action
    = Look (Editor -> ( List Element, Editor ))
    | Edit (Editor -> ( List Element, Editor ))
    | Create
    | Undo
    | Redo


actions : List Action
actions =
    [ Look Editor.click
    , Look Editor.marquee
    , Edit Editor.drag
    , Edit Editor.resize
    , Edit Editor.rotate
    , Edit Editor.group
    , Edit Editor.ungroup
    , Edit Editor.reorder
    , Create
    , Edit Editor.restyle
    , Edit Editor.remove
    , Undo
    , Redo
    ]


chooseAction : List ( Int, Action ) -> Int -> Action
chooseAction weighted rest =
    case weighted of
        [ ( _, action ) ] ->
            action

        ( weight, action ) :: others ->
            if rest < weight then
                action

            else
                chooseAction others (rest - weight)

        [] ->
            Redo


type alias Session =
    { editor : Editor, history : History }


perform : Action -> Session -> ( List Element, Session )
perform action ({ editor, history } as session) =
    let
        recorded edit =
            let
                ( elements, next ) =
                    edit editor

                ( nextHistory, scene ) =
                    History.record next.scene history
            in
            ( elements, { editor = { next | scene = scene }, history = nextHistory } )

        travelled moved =
            case moved of
                Just ( nextHistory, scene ) ->
                    let
                        next =
                            Editor.clearSelection { editor | scene = scene }
                    in
                    ( Editor.visible next, { editor = next, history = nextHistory } )

                Nothing ->
                    ( [], session )

        ifVisible run_ =
            if List.isEmpty (Editor.visible editor) then
                ( [], session )

            else
                run_ ()
    in
    case action of
        Look look ->
            ifVisible (\() -> Tuple.mapSecond (\next -> { session | editor = next }) (look editor))

        Edit edit ->
            ifVisible (\() -> recorded edit)

        Create ->
            recorded Editor.create

        Undo ->
            travelled (History.undo editor.scene history)

        Redo ->
            travelled (History.redo editor.scene history)


start : Input -> Session
start input =
    let
        settings =
            { prefix = input.prefix, spread = input.spread, marquee = input.marquee, moves = input.moves }

        ( elements, drawn ) =
            drawAll input.shapes [] (Editor.new settings input.seed)

        ( history, scene ) =
            History.new (Scene.replaceAll (Array.fromList elements) drawn.scene)
    in
    { editor = { drawn | scene = scene }, history = history }


drawAll : Int -> List Element -> Editor -> ( List Element, Editor )
drawAll count elements editor =
    if count == 0 then
        ( List.reverse elements, editor )

    else
        let
            ( element, next ) =
                Editor.draw editor
        in
        drawAll (count - 1) (element :: elements) next


run : Input -> Output
run input =
    let
        weighted =
            List.map2 Tuple.pair input.weights actions

        total =
            List.sum input.weights

        step count results ({ editor } as session) =
            if count == 0 then
                ( List.reverse results, session )

            else
                let
                    ( choice, random ) =
                        Random.below total editor.random

                    ( elements, next ) =
                        perform (chooseAction weighted choice)
                            { session | editor = { editor | random = random } }
                in
                step (count - 1) (( List.length elements, Hash.placements elements ) :: results) next

        ( steps, end ) =
            step input.steps [] (start input)

        visible =
            Editor.visible end.editor

        elementList =
            Array.toList (Scene.elements end.editor.scene)
    in
    { counts = List.map Tuple.first steps
    , hashes = List.map Tuple.second steps
    , hash = Hash.scene elementList
    , visible = List.length visible
    , bounds = ElementBounds.common visible
    , history = ( List.length end.history.done, List.length end.history.undone )
    , elements = elementList
    , selection = List.map .id (Editor.selected end.editor)
    }
