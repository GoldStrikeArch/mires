module Dom exposing (createElement, createText, encode, insertBefore, moveBefore, nextSibling, parentNode, remove)

{-| The operations that change the place of a DOM node. They go to the host, and the links follow.
-}

import Arena exposing (Arena)
import Json.Encode as Encode
import VNode exposing (Primitive(..))
import World exposing (Dom, Namespace(..), Op(..), World, emit)


add : Namespace -> (Int -> Op) -> World c v msg env -> ( Int, World c v msg env )
add namespace op world =
    let
        ( id, doms ) =
            Arena.add (World.detached namespace) world.doms
    in
    ( id, emit (op id) { world | doms = doms } )


createText : Int -> String -> World c v msg env -> ( Int, World c v msg env )
createText parent text =
    add Html (\id -> CreateText id parent text)


{-| The host creates the element with its parent as the options, as Preact does.
-}
createElement : Int -> Namespace -> String -> World c v msg env -> ( Int, World c v msg env )
createElement parent namespace tag =
    add namespace (\id -> CreateElement id parent namespace tag)


parentNode : Int -> World c v msg env -> Maybe Int
parentNode id world =
    Arena.get id world.doms |> Maybe.andThen .parent


nextSibling : Int -> World c v msg env -> Maybe Int
nextSibling id world =
    Arena.get id world.doms |> Maybe.andThen .next


insertBefore : Int -> Int -> Maybe Int -> World c v msg env -> World c v msg env
insertBefore parent id before =
    place (InsertBefore parent id before) (unlink id >> link parent id before)


moveBefore : Int -> Int -> Maybe Int -> World c v msg env -> World c v msg env
moveBefore parent id before =
    place (MoveBefore parent id before) (unlink id >> link parent id before)


remove : Int -> World c v msg env -> World c v msg env
remove id =
    place (Remove id) (unlink id)


place : Op -> (Arena (Dom msg) -> Arena (Dom msg)) -> World c v msg env -> World c v msg env
place op change world =
    { world | ops = op :: world.ops, doms = change world.doms }


updateMaybe : Maybe Int -> (Dom msg -> Dom msg) -> Arena (Dom msg) -> Arena (Dom msg)
updateMaybe id change doms =
    case id of
        Just dom ->
            Arena.update dom change doms

        Nothing ->
            doms


unlink : Int -> Arena (Dom msg) -> Arena (Dom msg)
unlink id doms =
    case Arena.get id doms of
        Just dom ->
            case dom.parent of
                Just parent ->
                    doms
                        |> updateMaybe dom.previous (\previous -> { previous | next = dom.next })
                        |> updateMaybe dom.next (\next -> { next | previous = dom.previous })
                        |> Arena.update parent (withoutChild id dom)
                        |> Arena.set id { dom | parent = Nothing, previous = Nothing, next = Nothing }

                Nothing ->
                    doms

        Nothing ->
            doms


{-| Only an end of the list concerns the parent.
-}
withoutChild : Int -> Dom msg -> Dom msg -> Dom msg
withoutChild id dom parent =
    if parent.firstChild == Just id || parent.lastChild == Just id then
        { parent
            | firstChild =
                if parent.firstChild == Just id then
                    dom.next

                else
                    parent.firstChild
            , lastChild =
                if parent.lastChild == Just id then
                    dom.previous

                else
                    parent.lastChild
        }

    else
        parent


link : Int -> Int -> Maybe Int -> Arena (Dom msg) -> Arena (Dom msg)
link parent id before doms =
    let
        previous =
            case before of
                Just next ->
                    Arena.get next doms |> Maybe.andThen .previous

                Nothing ->
                    Arena.get parent doms |> Maybe.andThen .lastChild

        orElse current value =
            if value == Nothing then
                Just id

            else
                current
    in
    doms
        |> updateMaybe previous (\dom -> { dom | next = Just id })
        |> updateMaybe before (\dom -> { dom | previous = Just id })
        |> (if previous == Nothing || before == Nothing then
                Arena.update parent
                    (\dom -> { dom | firstChild = orElse dom.firstChild previous, lastChild = orElse dom.lastChild before })

            else
                identity
           )
        |> Arena.update id (\dom -> { dom | parent = Just parent, previous = previous, next = before })


{-| An operation as the host takes it: the name of its function and the arguments.
-}
encode : Op -> Encode.Value
encode op =
    case op of
        CreateText id parent text ->
            call "createText" [ Encode.int id, Encode.int parent, Encode.string text ]

        CreateElement id parent namespace tag ->
            call "createElement" [ Encode.int id, Encode.int parent, Encode.string (uri namespace), Encode.string tag ]

        InsertBefore parent id before ->
            call "insertBefore" [ Encode.int parent, Encode.int id, nullable Encode.int before ]

        MoveBefore parent id before ->
            call "moveBefore" [ Encode.int parent, Encode.int id, nullable Encode.int before ]

        Remove id ->
            call "remove" [ Encode.int id ]

        SetData id text ->
            call "setData" [ Encode.int id, Encode.string text ]

        Assign id name value attribute ->
            call "assign" [ Encode.int id, Encode.string name, encodeValue value, nullable encodeValue attribute ]

        SetAttribute id name value ->
            call "setAttribute" [ Encode.int id, Encode.string name, encodeValue value ]

        RemoveAttribute id name ->
            call "removeAttribute" [ Encode.int id, Encode.string name ]

        SetCssText id css ->
            call "setCssText" [ Encode.int id, Encode.string css ]

        SetCustomStyle id name value ->
            call "setCustomStyle" [ Encode.int id, Encode.string name, Encode.string value ]

        AssignStyle id name value ->
            call "assignStyle" [ Encode.int id, Encode.string name, Encode.string value ]

        SyncValue id value ->
            call "syncValue" [ Encode.int id, Encode.string value ]

        SyncChecked id value ->
            call "syncChecked" [ Encode.int id, Encode.bool value ]

        AddListener id event name capture ->
            call "addListener" [ Encode.int id, Encode.string event, Encode.string name, Encode.bool capture ]

        RemoveListener id event name capture ->
            call "removeListener" [ Encode.int id, Encode.string event, Encode.string name, Encode.bool capture ]

        Title id title ->
            call "setTitle" [ Encode.int id, Encode.string title ]

        StampEvent time ->
            call "stampEvent" [ Encode.int time ]


call : String -> List Encode.Value -> Encode.Value
call name arguments =
    Encode.list identity (Encode.string name :: arguments)


uri : Namespace -> String
uri namespace =
    case namespace of
        Html ->
            "http://www.w3.org/1999/xhtml"

        Svg ->
            "http://www.w3.org/2000/svg"


nullable : (a -> Encode.Value) -> Maybe a -> Encode.Value
nullable encoder value =
    Maybe.map encoder value |> Maybe.withDefault Encode.null


encodeValue : Primitive -> Encode.Value
encodeValue value =
    case value of
        String text ->
            Encode.string text

        Int int ->
            Encode.int int

        Bool bool ->
            Encode.bool bool
