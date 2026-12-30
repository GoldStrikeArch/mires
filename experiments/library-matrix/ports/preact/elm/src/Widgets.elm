module Widgets exposing (boundary, branch, form, fuse, fuseName, theme)

{-| The stateful tree, the form and the error boundaries.
-}

import Job
import Types exposing (BranchProps, Definition, Element, FormState, Fuse(..), Msg(..), Props(..), Theme(..), Value(..))
import UseHooks exposing (Slot, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState)
import VNode exposing (Attribute, Child(..), Ref(..), Step(..), Update(..), attr, component, flag, fragment, h, keyed, number, on, style, withRef)
import World exposing (Class(..), Dep(..), methods)


theme : UseHooks.Context Theme Types.Value
theme =
    { id = 0
    , default = Light
    , slot =
        Slot ThemeValue
            (\value ->
                case value of
                    ThemeValue it ->
                        Just it

                    _ ->
                        Nothing
            )
    }


openSlot : Slot Bool Types.Value
openSlot =
    Slot OpenValue
        (\value ->
            case value of
                OpenValue isOpen ->
                    Just isOpen

                _ ->
                    Nothing
        )


countSlot : Slot Int Types.Value
countSlot =
    Slot CountValue
        (\value ->
            case value of
                CountValue count ->
                    Just count

                _ ->
                    Nothing
        )


labelSlot : Slot String Types.Value
labelSlot =
    Slot LabelValue
        (\value ->
            case value of
                LabelValue label ->
                    Just label

                _ ->
                    Nothing
        )


heatSlot : Slot Int Types.Value
heatSlot =
    Slot HeatValue
        (\value ->
            case value of
                HeatValue heat ->
                    Just heat

                _ ->
                    Nothing
        )


toggle : Msg -> Bool -> Bool
toggle _ isOpen =
    not isOpen


add : Msg -> Int -> Int
add message count =
    case message of
        Add step ->
            count + step

        _ ->
            count


branch : BranchProps -> Definition
branch props =
    let
        { path, depth } =
            props

        render ( currentTheme, ( isOpen, setOpen ), ( count, dispatch ) ) =
            useRef
                |> Job.andThen
                    (\button ->
                        useMemo labelSlot [ StringDep path, IntDep count ] (\_ -> path ++ "/" ++ String.fromInt count)
                            |> Job.andThen
                                (\label ->
                                    useCallback [ IntDep depth ] [ Dispatch dispatch (Add 1), Dispatch dispatch (Add depth) ]
                                        |> Job.andThen
                                            (\bump ->
                                                branchEffects path isOpen button label
                                                    |> Job.map
                                                        (\_ ->
                                                            branchItem props
                                                                { theme = currentTheme
                                                                , isOpen = isOpen
                                                                , toggle = [ Dispatch setOpen ToggleOpen ]
                                                                , label = label
                                                                , button = button
                                                                , bump = bump
                                                                }
                                                        )
                                            )
                                )
                    )
    in
    Class <|
        methods "Branch" <|
            \_ ->
                useContext theme
                    |> Job.andThen
                        (\currentTheme ->
                            useState openSlot toggle (depth > 1)
                                |> Job.andThen
                                    (\open ->
                                        useState countSlot add 0
                                            |> Job.andThen (\count -> render ( currentTheme, open, count ))
                                    )
                        )


branchEffects : String -> Bool -> VNode.HookId -> String -> Types.Render ()
branchEffects path isOpen button label =
    let
        state =
            if isOpen then
                "open "

            else
                "shut "
    in
    useLayoutEffect [ StringDep path, BoolDep isOpen ]
        { run = [ Log (state ++ path) ], cleanup = Just [ Log ("toggle " ++ path) ] }
        |> Job.next
            (useEffect [ StringDep label ]
                { run = [ SetTitle button label, Log ("count " ++ label) ], cleanup = Just [ Log ("leave " ++ label) ] }
            )


branchItem :
    BranchProps
    ->
        { theme : Theme
        , isOpen : Bool
        , toggle : Types.Press
        , label : String
        , button : VNode.HookId
        , bump : Types.Press
        }
    -> Element
branchItem { path, depth, breadth } view =
    let
        child i =
            keyed (String.fromInt i) <|
                component
                    (Branch { path = path ++ "." ++ String.fromInt i, depth = depth - 1, breadth = breadth })

        children =
            if view.isOpen && depth > 0 then
                List.map child (List.range 0 (breadth - 1))

            else
                []

        color =
            if view.isOpen then
                Just "green"

            else
                Nothing

        styles =
            [ ( "paddingLeft", Just (String.fromInt (depth * 8) ++ "px") )
            , ( "--level", Just (String.fromInt depth) )
            , ( "color", color )
            ]
    in
    h "li"
        [ attr "className" (themeName view.theme), style styles ]
        [ withRef (ObjectRef view.button) <|
            h "button" [ attr "type" "button", attr "className" "bump", on "onClick" view.bump ] [ Text view.label ]
        , h "a"
            [ attr "className" "toggle", flag "aria-expanded" view.isOpen, on "onClick" view.toggle ]
            [ Text
                (if view.isOpen then
                    "-"

                 else
                    "+"
                )
            ]
        , if List.isEmpty children then
            Hole

          else
            h "ul" [] [ Many children ]
        ]


themeName : Theme -> String
themeName it =
    case it of
        Light ->
            "light"

        Dark ->
            "dark"


formState : Maybe Types.Value -> FormState
formState value =
    case value of
        Just (FormValue state) ->
            state

        _ ->
            { text = "", checked = False, edits = 0 }


form : { hint : String } -> Definition
form { hint } =
    let
        base =
            methods "Form" (\this -> Job.succeed (fields hint this.id (formState this.state)))

        update event message value =
            let
                state =
                    formState (Just value)
            in
            case message of
                Typed ->
                    FormValue { state | text = event.value ++ "!" }

                Edited ->
                    FormValue { state | edits = state.edits + 1 }

                ToggleChecked ->
                    FormValue { state | checked = not state.checked }

                _ ->
                    value

        edits value =
            String.fromInt (formState value).edits

        didUpdate oldProps old new =
            case oldProps of
                Form props ->
                    [ Log ("form " ++ props.hint ++ " " ++ edits old ++ " > " ++ hint ++ " " ++ edits new) ]

                _ ->
                    []
    in
    Class
        { base
            | initialState = Just (FormValue (formState Nothing))
            , update = update
            , didMount = Just [ Log "form mounted" ]
            , didUpdate = Just didUpdate
            , willUnmount = Just [ Log "form unmounted" ]
        }


fields : String -> Int -> FormState -> Element
fields hint this { text, checked, edits } =
    let
        ( styles, click ) =
            if checked then
                ( attr "style" "color: red", Attribute "onClick" Nothing )

            else
                ( style [ ( "color", Just "blue" ), ( "fontWeight", Just "bold" ) ]
                , on "onClick" [ ForceUpdate this [ Log "forced" ] ]
                )
    in
    fragment
        [ h "input"
            [ attr "id" "text"
            , attr "type" "text"
            , attr "placeholder" hint
            , attr "value" text
            , on "onInput" [ SetState this Typed [], SetState this Edited [] ]
            ]
            []
        , h "input"
            [ attr "id" "check"
            , attr "type" "checkbox"
            , flag "checked" checked
            , on "onChange" [ SetState this ToggleChecked [ Log "checked" ] ]
            ]
            []
        , h "label" [ attr "id" "force", number "tabIndex" edits, styles, click ] [ Text text ]
        , if checked then
            h "svg"
                [ attr "className" "mark", attr "viewBox" "0 0 8 8" ]
                [ h "path" [ attr "d" "M1 4l2 2 4-4" ] [] ]

          else
            Hole
        ]


boundary : Definition
boundary =
    let
        render this =
            case this.state of
                Just (ErrorValue (Just error)) ->
                    h "p"
                        [ attr "role" "alert" ]
                        [ Text error
                        , h "button"
                            [ attr "type" "button", attr "className" "retry", on "onClick" [ SetState this.id Retry [] ] ]
                            [ Text "retry" ]
                        ]

                _ ->
                    this.children

        base =
            methods "Boundary" (render >> Job.succeed)
    in
    Class
        { base
            | initialState = Just (ErrorValue Nothing)
            , update = \_ _ _ -> ErrorValue Nothing
            , stateFromError = Just (Just >> ErrorValue)
            , didCatch = Just (\error -> [ Log ("caught " ++ error) ])
        }


fuseName : Fuse -> String
fuseName kind =
    case kind of
        RenderFuse ->
            "render"

        LayoutFuse ->
            "layout"

        EffectFuse ->
            "effect"


fuse : Fuse -> Definition
fuse kind =
    let
        name =
            fuseName kind

        error =
            name ++ " fuse"

        effectAt at heat =
            { run =
                if at == kind && heat == 2 then
                    [ Fail error ]

                else
                    []
            , cleanup = Nothing
            }

        blow heat =
            if kind == RenderFuse && heat == 2 then
                Job.fail error

            else
                Job.succeed ()
    in
    Class <|
        methods "Fuse" <|
            \_ ->
                useState heatSlot (\_ heat -> heat + 1) 0
                    |> Job.andThen
                        (\( heat, setHeat ) ->
                            blow heat
                                |> Job.next (useLayoutEffect [ IntDep heat ] (effectAt LayoutFuse heat))
                                |> Job.next (useEffect [ IntDep heat ] (effectAt EffectFuse heat))
                                |> Job.map
                                    (\_ ->
                                        h "button"
                                            [ attr "type" "button"
                                            , attr "className" "fuse"
                                            , on "onClick" [ Dispatch setHeat Heat ]
                                            ]
                                            [ Text (name ++ " " ++ String.fromInt heat) ]
                                    )
                        )
