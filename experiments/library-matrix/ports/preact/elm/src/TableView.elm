module TableView exposing (button, ghost, groups, row, stats, toolbar)

{-| The table's components.
-}

import Array exposing (Array)
import Job
import Store exposing (Action(..))
import Types exposing (Definition, Element, Msg(..), Press, Props(..), RowProps, ToolbarProps, Value(..))
import UseHooks exposing (useReducer)
import VNode exposing (Child(..), Ref(..), Step(..), Update(..), attr, component, fragment, h, keyed, maybeAttr, on, withRef)
import World exposing (Class(..), methods)


pure : String -> Element -> Definition
pure name element =
    Class (methods name (\_ -> Job.succeed element))


button : { id : String, press : Press } -> Definition
button { id, press } =
    pure "Button" <|
        h "button" [ attr "type" "button", attr "className" "btn", attr "id" id, on "onClick" press ] [ Text id ]


toolbar : ToolbarProps -> Definition
toolbar { size, dispatch, toggleTheme } =
    let
        command ( id, action ) =
            keyed id (component (Button { id = id, press = [ Dispatch dispatch (Act action) ] }))

        commands =
            [ ( "create", Create size )
            , ( "append", Append size )
            , ( "update", Update )
            , ( "edit", Edit )
            , ( "shuffle", Shuffle )
            , ( "swap", Swap )
            , ( "insert", Insert )
            , ( "drop", Drop )
            , ( "reverse", Reverse )
            , ( "clear", Clear )
            ]
    in
    pure "Toolbar" <|
        h "div"
            [ attr "className" "toolbar" ]
            [ Many (List.map command commands), component (Button { id = "theme", press = toggleTheme }) ]


row : RowProps -> Definition
row { item, selected, dispatch } =
    let
        base =
            methods "Row" (\_ -> Job.succeed (tableRow item selected dispatch))

        shouldUpdate next =
            case next of
                Row props ->
                    props.item /= item || props.selected /= selected

                _ ->
                    True
    in
    Class { base | shouldUpdate = Just shouldUpdate }


tableRow : Store.Row -> Bool -> VNode.HookId -> Element
tableRow { id, label } selected dispatch =
    let
        click action =
            on "onClick" [ Dispatch dispatch (Act action) ]

        cell name =
            h "td" [ attr "className" name ]

        icon =
            h "span" [ attr "className" "glyphicon glyphicon-remove", attr "aria-hidden" "true" ] []
    in
    h "tr"
        [ attr "className"
            (if selected then
                "danger"

             else
                ""
            )
        ]
        [ cell "col-md-1" [ Text (String.fromInt id) ]
        , cell "col-md-4" [ h "a" [ click (Select id) ] [ Text label ] ]
        , cell "col-md-1" [ h "a" [ click (Remove id) ] [ icon ] ]
        , cell "col-md-6" []
        ]


{-| An array with keys, text, holes and an unkeyed nested list whose element types change.
-}
stats : { count : Int, selected : Int } -> Definition
stats { count, selected } =
    let
        isEven number =
            modBy 2 number == 0

        title =
            if isEven selected then
                Just "even"

            else
                Nothing

        digit char =
            h
                (if isEven (Char.toCode char - Char.toCode '0') then
                    "u"

                 else
                    "s"
                )
                []
                [ Text (String.fromChar char) ]
    in
    pure "Stats" <|
        Many
            [ keyed "count" (h "b" [] [ Text (String.fromInt count) ])
            , Text " rows"
            , if selected /= 0 then
                keyed "selected" (h "i" [ maybeAttr "title" title ] [ Text "row ", Text (String.fromInt selected) ])

              else
                Hole
            , Hole
            , Many (List.map digit (String.toList (String.fromInt (count + selected))))
            ]


ghost : Definition
ghost =
    pure "Ghost" Hole


allGroups : Array Int
allGroups =
    Array.initialize 7 identity


{-| Keyed fragments of zero to three nodes, sampled and reordered by a click.
-}
groups : Definition
groups =
    let
        slot =
            { wrap = OrderValue
            , unwrap =
                \value ->
                    case value of
                        OrderValue order ->
                            Just order

                        _ ->
                            Nothing
            }

        mix _ _ =
            Store.sample allGroups 2
    in
    Class <|
        methods "Groups" <|
            \_ ->
                useReducer slot { reduce = mix, isSame = \_ _ -> False } allGroups
                    |> Job.map (\( order, setOrder ) -> groupList order setOrder)


groupList : Array Int -> VNode.HookId -> Element
groupList order setOrder =
    let
        length =
            String.fromInt (Array.length order)

        trace =
            ConstantRef "trace"
                { attach = [ Log "list attached" ], cleanup = Nothing, detach = [ Log "list detached" ] }

        rule =
            CallbackRef
                { attach = [ Log ("rule after " ++ length) ]
                , cleanup = Just [ Log ("no rule after " ++ length) ]
                , detach = []
                }
    in
    withRef trace <|
        h "dl"
            []
            [ h "button" [ attr "type" "button", attr "id" "mix", on "onClick" [ Dispatch setOrder Mix ] ] [ Text "mix" ]
            , Many (List.map group (Array.toList order))
            , withRef rule (h "hr" [] [])
            ]


group : Int -> Element
group id =
    let
        name =
            String.fromInt id
    in
    keyed name <|
        fragment
            [ if modBy 4 id == 1 then
                component Ghost

              else
                h "dt" [] [ Text ("term " ++ name) ]
            , if modBy 3 id == 0 then
                Hole

              else
                h "dd" [] [ Text ("text " ++ name) ]
            , if modBy 2 id == 0 then
                Text ("(" ++ name ++ ")")

              else
                Hole
            ]
