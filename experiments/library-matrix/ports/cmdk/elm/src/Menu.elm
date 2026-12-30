module Menu exposing
    ( Filter, Key, Menu, Options
    , init, setOptions, controlValue, scrollOnMount, runTasks
    , addItem, removeItem, addGroup, removeGroup, setText
    , setSearch, selectValue, pressKey
    )

{-| The state of a command menu and what changes it.
-}

import Dict exposing (Dict)
import Json.Decode as Decode
import Page exposing (Action(..), Command(..), Query(..), andThen, perform)
import Set exposing (Set)


{-| Rates a value and its keywords for a search. Zero hides the item.
-}
type alias Filter =
    String -> String -> List String -> Float


type alias Options =
    { value : Maybe String -- the selected value, if the application controls it
    , filter : Filter
    , shouldFilter : Bool
    , loop : Bool
    , vimBindings : Bool
    }


type alias Text =
    { value : String, keywords : List String }


type alias Menu =
    { options : Options
    , search : String
    , value : Maybe String
    , selectedItemId : Maybe String
    , count : Int
    , scores : Dict String Float
    , shownGroups : Set String
    , items : Set String
    , groups : Dict String (Set String)
    , texts : Dict String Text
    , tasks : Dict Int Task
    , waiting : List Int -- the numbers of the tasks to run, as they came: a Dict has no such order
    }


type alias Step =
    Menu -> Action Menu


init : Options -> Menu
init options =
    { options = options
    , search = ""
    , value = Just (Maybe.withDefault "" options.value)
    , selectedItemId = Nothing
    , count = 0
    , scores = Dict.empty
    , shownGroups = Set.empty
    , items = Set.empty
    , groups = Dict.empty
    , texts = Dict.empty
    , tasks = Dict.empty
    , waiting = []
    }


setOptions : Options -> Step
setOptions options menu =
    Done { menu | options = options }


{-| Publishes the state, for the next time a component reads it.
-}
publish : Step
publish menu =
    perform
        (SetSnapshot
            { search = menu.search, value = menu.value, selectedItemId = menu.selectedItemId, count = menu.count }
        )
        menu


emit : Step
emit =
    perform Emit



-- SCHEDULED WORK


{-| Work for the next layout effect. There is one task of each kind at most.
-}
type Task
    = SelectFirst
    | SortRescored
    | AddedItems
    | RemovedItem Bool -- whether it was the selected one
    | ScrollAfterSelecting
    | ScrollOnMount
    | ReportSelected


numberOf : Task -> Int
numberOf task =
    case task of
        SelectFirst ->
            1

        SortRescored ->
            2

        AddedItems ->
            3

        RemovedItem _ ->
            4

        ScrollAfterSelecting ->
            5

        ScrollOnMount ->
            6

        ReportSelected ->
            7


schedule : Task -> Step
schedule task menu =
    let
        number =
            numberOf task

        waiting =
            if Dict.member number menu.tasks then
                menu.waiting

            else
                menu.waiting ++ [ number ]
    in
    perform RenderAgain { menu | tasks = Dict.insert number task menu.tasks, waiting = waiting }


{-| Also runs the tasks that a task adds. One that takes the place of a finished task is lost.
-}
runTasks : Step
runTasks menu =
    case menu.waiting of
        [] ->
            Done { menu | tasks = Dict.empty }

        number :: waiting ->
            case Dict.get number menu.tasks of
                Just task ->
                    runTask task { menu | waiting = waiting } |> andThen runTasks

                Nothing ->
                    runTasks { menu | waiting = waiting }


runTask : Task -> Step
runTask task menu =
    case task of
        SelectFirst ->
            selectFirst menu

        SortRescored ->
            sort menu |> andThen emit

        AddedItems ->
            filterItems menu
                |> andThen sort
                |> andThen (when (\{ value } -> Maybe.withDefault "" value == "") selectFirst)
                |> andThen emit

        RemovedItem wasSelected ->
            filterItems menu |> andThen (when (always wasSelected) selectFirst) |> andThen emit

        ScrollAfterSelecting ->
            perform ScrollToSelected menu

        ScrollOnMount ->
            perform ScrollToSelected menu

        ReportSelected ->
            ask SelectedId (Decode.nullable Decode.string) (\id -> publish { menu | selectedItemId = id })
                |> andThen emit


scrollOnMount : Step
scrollOnMount =
    schedule ScrollOnMount


when : (Menu -> Bool) -> Step -> Step
when condition step menu =
    if condition menu then
        step menu

    else
        Done menu


ask : Query -> Decode.Decoder a -> (a -> Action Menu) -> Action Menu
ask query decoder next =
    Ask query (Decode.map next decoder)



-- ITEMS AND GROUPS


addItem : String -> Maybe String -> Step
addItem id group menu =
    let
        add members =
            Just (Set.insert id (Maybe.withDefault Set.empty members))

        groups =
            Maybe.map (\parent -> Dict.update parent add menu.groups) group
    in
    schedule AddedItems
        { menu | items = Set.insert id menu.items, groups = Maybe.withDefault menu.groups groups }


removeItem : String -> Step
removeItem id menu =
    perform (SetShown id False)
        { menu
            | texts = Dict.remove id menu.texts
            , items = Set.remove id menu.items
            , scores = Dict.remove id menu.scores
        }
        |> andThen
            (\next ->
                ask SelectedId
                    (Decode.nullable Decode.string)
                    (\selected -> schedule (RemovedItem (selected == Just id)) next)
            )


addGroup : String -> Step
addGroup id menu =
    Done { menu | groups = Dict.update id (Maybe.withDefault Set.empty >> Just) menu.groups }


removeGroup : String -> Step
removeGroup id menu =
    Done { menu | texts = Dict.remove id menu.texts, groups = Dict.remove id menu.groups }


{-| Keeps the value of an item or a group. A group without a heading has none.
-}
setText : String -> Maybe String -> List String -> Step
setText id text keywords menu =
    case text of
        Just value ->
            if Maybe.map .value (Dict.get id menu.texts) == text then
                Done menu

            else
                let
                    rank =
                        rate value keywords menu
                in
                { menu
                    | texts = Dict.insert id (Text value keywords) menu.texts
                    , scores = Dict.insert id rank menu.scores
                }
                    |> perform (SetShown id (rank > 0))
                    |> andThen (schedule SortRescored)

        Nothing ->
            Done menu



-- SCORES, FILTERING AND ORDER


rate : String -> List String -> Menu -> Float
rate value keywords { options, search } =
    if String.isEmpty value then
        0

    else
        options.filter value search keywords


isIdle : Menu -> Bool
isIdle { options, search } =
    String.isEmpty search || not options.shouldFilter


scoreOf : Menu -> String -> Float
scoreOf { scores } id =
    Maybe.withDefault 0 (Dict.get id scores)


filterItems : Step
filterItems menu =
    if isIdle menu then
        publish { menu | count = Set.size menu.items }

    else
        let
            rateItem id scores =
                let
                    value =
                        Dict.get id menu.texts |> Maybe.map .value |> Maybe.withDefault ""

                    keywords =
                        Dict.get id menu.texts |> Maybe.map .keywords |> Maybe.withDefault []
                in
                Dict.insert id (rate value keywords menu) scores

            scored =
                { menu | scores = Set.foldl rateItem menu.scores menu.items }

            isShown id =
                scoreOf scored id > 0

            hasShown members =
                List.any isShown (Set.toList members)

            shown =
                List.filter isShown (Set.toList menu.items)

            groups =
                Dict.keys (Dict.filter (always hasShown) menu.groups)
        in
        { scored | shownGroups = Set.fromList groups, count = List.length shown }
            |> perform (SetFiltered { items = shown, groups = groups })
            |> andThen publish


{-| Moves the items into the order of their scores, and the groups into that of their best items.
-}
sort : Step
sort menu =
    if isIdle menu then
        Done menu

    else
        let
            best id =
                Dict.get id menu.groups
                    |> Maybe.withDefault Set.empty
                    |> Set.foldl (\item highest -> max (scoreOf menu item) highest) 0

            groups =
                Set.toList menu.shownGroups
                    |> List.map (\id -> ( id, best id ))
                    |> List.sortBy (\( _, score ) -> negate score)
                    |> List.map Tuple.first

            order ids =
                List.indexedMap Tuple.pair ids
                    |> List.sortBy (\( _, id ) -> negate (scoreOf menu id))
                    |> List.map Tuple.first
        in
        ask ValidItems
            (Decode.list Decode.string)
            (\ids -> perform (MoveItems (order ids)) menu |> andThen (perform (MoveGroups groups)))


setSearch : String -> Step
setSearch search menu =
    if menu.search == search then
        Done menu

    else
        filterItems { menu | search = search }
            |> andThen sort
            |> andThen (schedule SelectFirst)
            |> andThen emit



-- THE SELECTION


{-| The application's value, whenever it changes.
-}
controlValue : String -> Step
controlValue value menu =
    publish { menu | value = Just (String.trim value) } |> andThen emit


setValue : { scroll : Bool } -> Maybe String -> Step
setValue { scroll } value menu =
    if menu.value == value then
        Done menu

    else
        publish { menu | value = value }
            |> andThen (perform FocusInput)
            |> andThen (schedule ReportSelected)
            |> andThen (when (always scroll) (schedule ScrollAfterSelecting))
            |> andThen
                (if menu.options.value == Nothing then
                    emit

                 else
                    perform (ReportValue (Maybe.withDefault "" value))
                )


{-| Selects what the pointer is over, which needs no scrolling.
-}
selectValue : Maybe String -> Step
selectValue =
    setValue { scroll = False }


selectFirst : Step
selectFirst menu =
    let
        noText value =
            if value == Just "" then
                Nothing

            else
                value
    in
    ask FirstValue (Decode.nullable Decode.string) (\value -> setValue { scroll = True } (noText value) menu)


{-| Selects the item that a query finds, if there is one.
-}
selectFound : Query -> Step -> Step
selectFound query otherwise menu =
    ask query
        (Decode.nullable Decode.string)
        (\found ->
            case found of
                Just value ->
                    setValue { scroll = True } (Just value) menu

                Nothing ->
                    otherwise menu
        )


type Direction
    = Next
    | Previous


stepOf : Direction -> Int
stepOf direction =
    case direction of
        Next ->
            1

        Previous ->
            -1


selectAt : Int -> Step
selectAt index =
    selectFound (ValueAt index) Done


selectEnd : Direction -> Step
selectEnd direction menu =
    case direction of
        Next ->
            ask ItemCount Decode.int (\count -> selectAt (count - 1) menu)

        Previous ->
            selectAt 0 menu


selectBeside : Direction -> Step
selectBeside direction menu =
    let
        next selected count =
            let
                index =
                    selected + stepOf direction

                place =
                    if menu.options.loop && index < 0 then
                        count - 1

                    else if menu.options.loop && index == count then
                        0

                    else
                        index
            in
            selectFound (ValueInLast place) Done menu
    in
    Ask SelectedPlace (Decode.map2 next (Decode.field "index" Decode.int) (Decode.field "count" Decode.int))


selectInNextGroup : Direction -> Step
selectInNextGroup direction =
    selectFound (ValueInNextGroup (stepOf direction)) (selectBeside direction)


type alias Key =
    { key : String, ctrl : Bool, alt : Bool, meta : Bool, isPrevented : Bool, isComposing : Bool }


pressKey : Key -> Step
pressKey event menu =
    let
        move direction =
            if event.meta then
                selectEnd direction

            else if event.alt then
                selectInNextGroup direction

            else
                selectBeside direction

        handle step =
            perform PreventDefault menu |> andThen step

        handleVim direction =
            if menu.options.vimBindings && event.ctrl then
                handle (move direction)

            else
                Done menu
    in
    if event.isPrevented || event.isComposing then
        Done menu

    else
        case event.key of
            "ArrowDown" ->
                handle (move Next)

            "ArrowUp" ->
                handle (move Previous)

            "n" ->
                handleVim Next

            "j" ->
                handleVim Next

            "p" ->
                handleVim Previous

            "k" ->
                handleVim Previous

            "Home" ->
                handle (selectEnd Previous)

            "End" ->
                handle (selectEnd Next)

            "Enter" ->
                handle (perform Choose)

            _ ->
                Done menu
