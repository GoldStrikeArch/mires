module Protocol exposing
    ( Input, Request(..), View, request
    , encodeCatalog, encodeCommand, encodeQuery, encodeRow, encodeUserAction
    )

{-| The JSON between the host and Elm.
-}

import Catalog exposing (Catalog, HeadingStyle(..), Kind(..))
import Json.Decode as Decode exposing (Decoder, bool, field, float, int, list, nullable, string)
import Json.Encode as Encode exposing (Value)
import Menu
import Page exposing (Query(..))
import User exposing (Modifier(..), Pointing(..))


type Request
    = Start Input
      -- The menu
    | SetOptions Options
    | ControlValue String
    | ScrollOnMount
    | RunTasks
    | AddItem String (Maybe String)
    | RemoveItem String
    | AddGroup String
    | RemoveGroup String
    | SetText String (Maybe String) (List String)
    | SetSearch String
    | SelectValue (Maybe String)
    | PressKey Menu.Key
    | Answer Value
      -- The user
    | Act String User.View
    | Selected String
    | Look View
    | NormaliseIds String
    | Malformed String


type alias Options =
    { value : Maybe String, shouldFilter : Bool }


type alias Input =
    { user : User.Settings
    , filter : String
    , loop : Bool
    , vim : Bool
    , controlled : Bool
    , stride : Int
    }


{-| What the page shows after a step. The host reads every `stride`-th item.
-}
type alias View =
    { op : String
    , typed : String
    , items : Int
    , values : List String
    , groups : List ( String, Bool )
    , footer : String
    , selected : Maybe String
    , isActive : Bool
    , isEmpty : Bool
    , scrollTop : Float
    , rendered : Int
    , changes : Int
    }


request : Value -> Request
request value =
    case Decode.decodeValue (field "type" string |> Decode.andThen decoder) value of
        Ok message ->
            message

        Err error ->
            Malformed (Decode.errorToString error)


andField : String -> Decoder a -> Decoder (a -> b) -> Decoder b
andField name value =
    Decode.map2 (|>) (field name value)


decoder : String -> Decoder Request
decoder kind =
    case kind of
        "start" ->
            Decode.map Start (field "input" input)

        "options" ->
            Decode.map2 Options (field "value" (nullable string)) (field "shouldFilter" bool)
                |> Decode.map SetOptions

        "control" ->
            Decode.map ControlValue (field "value" string)

        "scrollOnMount" ->
            Decode.succeed ScrollOnMount

        "runTasks" ->
            Decode.succeed RunTasks

        "addItem" ->
            Decode.map2 AddItem (field "id" string) (field "group" (nullable string))

        "removeItem" ->
            Decode.map RemoveItem (field "id" string)

        "addGroup" ->
            Decode.map AddGroup (field "id" string)

        "removeGroup" ->
            Decode.map RemoveGroup (field "id" string)

        "text" ->
            Decode.map3 SetText
                (field "id" string)
                (field "text" (nullable string))
                (field "keywords" (list string))

        "search" ->
            Decode.map SetSearch (field "search" string)

        "select" ->
            Decode.map SelectValue (field "value" (nullable string))

        "key" ->
            Decode.map6 Menu.Key
                (field "key" string)
                (field "ctrl" bool)
                (field "alt" bool)
                (field "meta" bool)
                (field "isPrevented" bool)
                (field "isComposing" bool)
                |> Decode.map PressKey

        "answer" ->
            Decode.map Answer (field "answer" Decode.value)

        "act" ->
            Decode.map2 Act
                (field "op" string)
                (Decode.map2 User.View (field "typed" string) (field "items" int))

        "selected" ->
            Decode.map Selected (field "value" string)

        "look" ->
            Decode.map Look look

        "normaliseIds" ->
            Decode.map NormaliseIds (field "html" string)

        _ ->
            Decode.fail ("unknown request " ++ kind)


input : Decoder Input
input =
    Decode.map6 Input
        settings
        (field "filter" string)
        (field "loop" bool)
        (field "vim" bool)
        (field "controlled" bool)
        (field "stride" int)


settings : Decoder User.Settings
settings =
    Decode.map8 User.Settings
        (field "seed" int)
        (field "salt" int)
        (field "commands" int)
        (field "groups" int)
        (Decode.map4 Catalog.Settings
            (field "distinct" int)
            (field "disabled" int)
            (field "blank" bool)
            (field "pinned" bool)
        )
        (field "filtering" bool)
        (field "recall" int)
        (field "length" int)


look : Decoder View
look =
    Decode.succeed View
        |> andField "op" string
        |> andField "typed" string
        |> andField "items" int
        |> andField "values" (list string)
        |> andField "groups" (list (Decode.map2 Tuple.pair (field "value" string) (field "hidden" bool)))
        |> andField "footer" string
        |> andField "selected" (nullable string)
        |> andField "isActive" bool
        |> andField "isEmpty" bool
        |> andField "scrollTop" float
        |> andField "rendered" int
        |> andField "changes" int



-- TO THE HOST


tagged : String -> List ( String, Value ) -> Value
tagged kind fields =
    Encode.object (( "type", Encode.string kind ) :: fields)


encodeMaybe : Maybe String -> Value
encodeMaybe =
    Maybe.map Encode.string >> Maybe.withDefault Encode.null


encodeCommand : Page.Command -> Value
encodeCommand command =
    case command of
        Page.SetSnapshot { search, value, selectedItemId, count } ->
            tagged "snapshot"
                [ ( "search", Encode.string search )
                , ( "value", encodeMaybe value )
                , ( "selectedItemId", encodeMaybe selectedItemId )
                , ( "count", Encode.int count )
                ]

        Page.SetFiltered { items, groups } ->
            tagged "filtered"
                [ ( "items", Encode.list Encode.string items ), ( "groups", Encode.list Encode.string groups ) ]

        Page.SetShown id isShown ->
            tagged "shown" [ ( "id", Encode.string id ), ( "isShown", Encode.bool isShown ) ]

        Page.Emit ->
            tagged "emit" []

        Page.RenderAgain ->
            tagged "renderAgain" []

        Page.ReportValue value ->
            tagged "reportValue" [ ( "value", Encode.string value ) ]

        Page.FocusInput ->
            tagged "focusInput" []

        Page.ScrollToSelected ->
            tagged "scrollToSelected" []

        Page.PreventDefault ->
            tagged "preventDefault" []

        Page.Choose ->
            tagged "choose" []

        Page.MoveItems places ->
            tagged "moveItems" [ ( "places", Encode.list Encode.int places ) ]

        Page.MoveGroups ids ->
            tagged "moveGroups" [ ( "ids", Encode.list Encode.string ids ) ]


encodeQuery : Query -> Value
encodeQuery query =
    case query of
        ValidItems ->
            tagged "validItems" []

        SelectedId ->
            tagged "selectedId" []

        SelectedPlace ->
            tagged "selectedPlace" []

        ItemCount ->
            tagged "itemCount" []

        FirstValue ->
            tagged "firstValue" []

        ValueAt index ->
            tagged "valueAt" [ ( "index", Encode.int index ) ]

        ValueInLast index ->
            tagged "valueInLast" [ ( "index", Encode.int index ) ]

        ValueInNextGroup step ->
            tagged "valueInNextGroup" [ ( "step", Encode.int step ) ]


encodeCatalog : Catalog -> Value
encodeCatalog { loose, groups } =
    Encode.object
        [ ( "loose", Encode.list encodeItem loose ), ( "groups", Encode.list encodeGroup groups ) ]


encodeItem : Catalog.Command -> Value
encodeItem { id, name, kind, keywords, shortcut, disabled } =
    Encode.object
        [ ( "id", Encode.string id )
        , ( "name", Encode.string name )
        , ( "kind"
          , case kind of
                TextChild ->
                    Encode.string "text"

                ExplicitValue ->
                    Encode.string "value"

                ElementChild ->
                    Encode.string "content"
          )
        , ( "keywords", Encode.list Encode.string keywords )
        , ( "shortcut", Encode.string shortcut )
        , ( "disabled", Encode.bool disabled )
        ]


encodeGroup : Catalog.Group -> Value
encodeGroup { id, title, style, pinned, commands } =
    Encode.object
        [ ( "id", Encode.string id )
        , ( "title", Encode.string title )
        , ( "style"
          , case style of
                Missing ->
                    Encode.string "none"

                Element ->
                    Encode.string "element"

                Title ->
                    Encode.string "text"
          )
        , ( "pinned", Encode.bool pinned )
        , ( "commands", Encode.list encodeItem commands )
        ]


encodeUserAction : User.Action -> Value
encodeUserAction action =
    case action of
        User.Edit start text ->
            tagged "edit" [ ( "start", Encode.int start ), ( "text", Encode.string text ) ]

        User.Press key modifier ->
            tagged "press"
                [ ( "init"
                  , Encode.object
                        [ ( "key", Encode.string key )
                        , ( "ctrlKey", Encode.bool (modifier == Just Ctrl) )
                        , ( "altKey", Encode.bool (modifier == Just Alt) )
                        , ( "metaKey", Encode.bool (modifier == Just Meta) )
                        , ( "isComposing", Encode.bool (modifier == Just Composing) )
                        ]
                  )
                ]

        User.Point Hover place ->
            tagged "hover" [ ( "place", Encode.int place ) ]

        User.Point Click place ->
            tagged "click" [ ( "place", Encode.int place ) ]

        User.ChangeCatalog catalog ->
            tagged "catalog" [ ( "catalog", encodeCatalog catalog ) ]

        User.SetFiltering filtering ->
            tagged "filtering" [ ( "filtering", Encode.bool filtering ) ]

        User.DoNothing ->
            tagged "nothing" []


encodeRow : View -> { selects : Int, hash : Int } -> Value
encodeRow shown { selects, hash } =
    Encode.list identity
        [ Encode.string shown.op
        , Encode.string shown.typed
        , Encode.int shown.items
        , Encode.string shown.footer
        , encodeMaybe shown.selected
        , Encode.bool shown.isActive
        , Encode.bool shown.isEmpty
        , Encode.int (floor (shown.scrollTop + 0.5))
        , Encode.int shown.rendered
        , Encode.int selects
        , Encode.int shown.changes
        , Encode.int hash
        ]
