module Props exposing (find, setProperty)

{-| diff/props.js
-}

import Arena
import Set exposing (Set)
import VNode exposing (Attribute, Handler, Primitive(..), Value(..))
import World exposing (Listener, Namespace(..), Op(..), World, emit, updateDom)


{-| Properties that Preact writes as attributes even when the element has them.
-}
attributeNames : Set String
attributeNames =
    Set.fromList
        [ "width", "height", "href", "list", "form", "tabIndex", "download", "rowSpan", "colSpan", "role", "popover" ]


find : String -> List { a | name : String } -> Maybe { a | name : String }
find name items =
    case items of
        [] ->
            Nothing

        item :: rest ->
            if item.name == name then
                Just item

            else
                find name rest


setProperty :
    Int
    -> Namespace
    -> String
    -> Maybe (Value msg)
    -> Maybe (Value msg)
    -> World c v msg env
    -> World c v msg env
setProperty dom namespace name value old =
    if name == "style" then
        setStyles dom value old

    else if String.startsWith "on" name then
        setListener dom name value old

    else if namespace == Svg then
        setAttribute dom (svgName name) value

    else if Set.member name attributeNames then
        setAttribute dom name value

    else
        case value of
            Just (PlainValue primitive) ->
                emit (Assign dom name primitive (toAttribute name primitive))

            _ ->
                emit (Assign dom name (String "") Nothing)


setAttribute : Int -> String -> Maybe (Value msg) -> World c v msg env -> World c v msg env
setAttribute dom name value =
    case value of
        Just (ListenerValue _) ->
            identity

        Just (PlainValue primitive) ->
            case toAttribute name primitive of
                Just attribute ->
                    emit (SetAttribute dom name attribute)

                Nothing ->
                    emit (RemoveAttribute dom name)

        _ ->
            emit (RemoveAttribute dom name)


toAttribute : String -> Primitive -> Maybe Primitive
toAttribute name value =
    case value of
        Bool False ->
            if String.slice 4 5 name == "-" then
                Just value

            else
                Nothing

        Bool True ->
            if name == "popover" then
                Just (String "")

            else
                Just value

        _ ->
            Just value


{-| `name.replace(/xlink(H|:h)/, 'h').replace(/sName$/, 's')`
-}
svgName : String -> String
svgName name =
    let
        local =
            replaceFirst "xlink:h" "h" (replaceFirst "xlinkH" "h" name)
    in
    if String.endsWith "sName" local then
        String.dropRight 4 local

    else
        local


replaceFirst : String -> String -> String -> String
replaceFirst old new text =
    case String.indexes old text of
        index :: _ ->
            String.left index text ++ new ++ String.dropLeft (index + String.length old) text

        [] ->
            text


setStyles : Int -> Maybe (Value msg) -> Maybe (Value msg) -> World c v msg env -> World c v msg env
setStyles dom value old world =
    case value of
        Just (PlainValue (String css)) ->
            emit (SetCssText dom css) world

        _ ->
            let
                properties =
                    toProperties value

                oldProperties =
                    toProperties old

                removeOld ( name, _ ) =
                    if List.any (\( other, _ ) -> other == name) properties then
                        identity

                    else
                        setStyle dom name Nothing

                setNew ( name, property ) =
                    if List.member ( name, property ) oldProperties then
                        identity

                    else
                        setStyle dom name property

                cleared =
                    case old of
                        Just (PlainValue (String _)) ->
                            emit (SetCssText dom "") world

                        _ ->
                            world
            in
            List.foldl setNew (List.foldl removeOld cleared oldProperties) properties


toProperties : Maybe (Value msg) -> List ( String, Maybe String )
toProperties value =
    case value of
        Just (StyleValue properties) ->
            properties

        _ ->
            []


setStyle : Int -> String -> Maybe String -> World c v msg env -> World c v msg env
setStyle dom name value =
    if String.startsWith "-" name then
        emit (SetCustomStyle dom name (Maybe.withDefault "" value))

    else
        emit (AssignStyle dom name (Maybe.withDefault "" value))


toHandler : Maybe (Value msg) -> Maybe (Handler msg)
toHandler value =
    case value of
        Just (ListenerValue handler) ->
            Just handler

        _ ->
            Nothing


setListener : Int -> String -> Maybe (Value msg) -> Maybe (Value msg) -> World c v msg env -> World c v msg env
setListener dom name value old world =
    let
        handler =
            toHandler value

        store listener =
            updateDom dom (\it -> { it | listeners = listener :: List.filter (\other -> other.name /= name) it.listeners })

        attached =
            Arena.get dom world.doms
                |> Maybe.andThen (.listeners >> find name)
                |> Maybe.map .attached
                |> Maybe.withDefault 0
    in
    if handler /= Nothing && toHandler old /= Nothing then
        store (Listener name handler attached) world

    else
        let
            bubbling =
                withoutCapture name

            suffix =
                String.dropLeft 2 bubbling

            event =
                if String.left 1 suffix < "a" then
                    String.toLower suffix

                else
                    suffix

            op =
                if handler /= Nothing then
                    AddListener

                else
                    RemoveListener
        in
        world
            |> store (Listener name handler world.eventClock)
            |> emit (op dom event name (name /= bubbling))


{-| Strips a final "Capture" in any case, but not that of "PointerCapture".
-}
withoutCapture : String -> String
withoutCapture name =
    let
        lower =
            String.toLower name
    in
    if String.endsWith "capture" lower && not (String.endsWith "pointercapture" lower) then
        String.dropRight 7 name

    else
        name
