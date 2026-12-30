module App exposing (define)

import Array
import Job
import Store exposing (Table)
import TableView
import Types exposing (Definition, Element, Fuse(..), Msg(..), Props(..), Theme(..), Value(..))
import UseHooks exposing (useCallback, useMemoChild, useReducer, useState)
import VNode exposing (Child(..), Component(..), HookId, Kind(..), Update(..), attr, component, componentWith, h, keyed)
import Widgets exposing (fuseName, theme)
import World exposing (Class(..), Dep(..), methods)


{-| What the renderer calls for a component of the app.
-}
define : Props -> Definition
define props =
    case props of
        App app ->
            root app

        Button button ->
            TableView.button button

        Toolbar toolbar ->
            TableView.toolbar toolbar

        Row row ->
            TableView.row row

        Stats stats ->
            TableView.stats stats

        Ghost ->
            TableView.ghost

        Groups ->
            TableView.groups

        Branch branch ->
            Widgets.branch branch

        Form form ->
            Widgets.form form

        Boundary ->
            Widgets.boundary

        Fused fuse ->
            Widgets.fuse fuse


tableSlot : UseHooks.Slot Table Value
tableSlot =
    { wrap = TableValue
    , unwrap =
        \value ->
            case value of
                TableValue table ->
                    Just table

                _ ->
                    Nothing
    }


toggleTheme : Msg -> Theme -> Theme
toggleTheme _ current =
    case current of
        Light ->
            Dark

        Dark ->
            Light


reduce : Msg -> Table -> Store.Env -> ( Table, Store.Env )
reduce message table env =
    case message of
        Act action ->
            Store.reduce action table env

        _ ->
            ( table, env )


root : { size : Int, depth : Int, breadth : Int, hint : String } -> Definition
root { size, depth, breadth, hint } =
    let
        toolbar dispatch toggle =
            useMemoChild [ IntDep size ]
                (\_ -> component (Toolbar { size = size, dispatch = dispatch, toggleTheme = toggle }))

        page currentTheme ( table, dispatch ) toolbarElement =
            provide currentTheme <|
                h "div"
                    [ attr "className" "container" ]
                    [ toolbarElement
                    , h "p" [] [ component (Stats { count = Array.length table.rows, selected = table.selected }) ]
                    , h "table"
                        [ attr "className" "table table-hover table-striped test-data" ]
                        [ h "tbody" [] [ Many (List.map (keyedRow table.selected dispatch) (Array.toList table.rows)) ] ]
                    , h "ul"
                        [ attr "className" "tree" ]
                        [ component (Branch { path = "0", depth = depth, breadth = breadth }) ]
                    , component (Form { hint = hint })
                    , component Groups
                    , Many (List.map guarded [ RenderFuse, LayoutFuse, EffectFuse ])
                    ]
    in
    Class <|
        methods "App" <|
            \_ ->
                useState theme.slot toggleTheme Light
                    |> Job.andThen
                        (\( currentTheme, setTheme ) ->
                            useReducer tableSlot { reduce = reduce, isSame = \_ _ -> False } Store.emptyTable
                                |> Job.andThen
                                    (\table ->
                                        useCallback [] [ Dispatch setTheme ToggleTheme ]
                                            |> Job.andThen (toolbar (Tuple.second table))
                                            |> Job.map (page currentTheme table)
                                    )
                        )


provide : Theme -> Element -> Element
provide value child =
    Node { kind = ComponentKind (Provider theme.id (ThemeValue value)) child, key = Nothing, ref = Nothing, original = 0 }


keyedRow : Int -> HookId -> Store.Row -> Element
keyedRow selected dispatch item =
    keyed (String.fromInt item.id) <|
        component (Row { item = item, selected = item.id == selected, dispatch = dispatch })


guarded : Fuse -> Element
guarded kind =
    keyed (fuseName kind) (componentWith Boundary [ component (Fused kind) ])
