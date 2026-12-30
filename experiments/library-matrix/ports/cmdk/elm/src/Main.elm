port module Main exposing (main)

{-| cmdk and the program of libraries/cmdk/program.mjs without React and the DOM. The JS host
(js/index.js) has the components, listens to the DOM and reads it. It sends one request at a time and
gets the reply before `send` returns.
-}

import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode exposing (Value)
import Menu exposing (Menu)
import Page exposing (Action(..))
import Protocol exposing (Input, Request(..), View)
import Random32 as Random
import Score exposing (commandScore)
import User exposing (User)


port request : (Value -> msg) -> Sub msg


port reply : Value -> Cmd msg


type Model
    = NotStarted
    | Running Session


type alias Session =
    { input : Input
    , menu : Menu
    , rest : Decoder (Action Menu) -- what to do with the answer the menu waits for
    , user : User
    , log : Log
    }


type alias Log =
    { selects : Int, hash : Int }


main : Program () Model Request
main =
    Platform.worker
        { init = \_ -> ( NotStarted, Cmd.none )
        , update = update
        , subscriptions = \_ -> request Protocol.request
        }


update : Request -> Model -> ( Model, Cmd Request )
update message model =
    case ( message, model ) of
        ( Malformed error, _ ) ->
            ( model, reply (encodeError error) )

        ( Start input, _ ) ->
            let
                user =
                    User.start input.user
            in
            ( Running
                { input = input
                , menu = Menu.init (optionsOf input { value = controlled input, shouldFilter = input.user.filtering })
                , rest = nothingAsked
                , user = user
                , log = { selects = 0, hash = 0 }
                }
            , reply (Protocol.encodeCatalog user.catalog)
            )

        ( _, Running session ) ->
            answer message session |> Tuple.mapBoth Running reply

        ( _, NotStarted ) ->
            ( model, reply (encodeError "the program has not started") )


encodeError : String -> Value
encodeError error =
    Encode.object [ ( "error", Encode.string error ) ]


nothingAsked : Decoder a
nothingAsked =
    Decode.fail "the menu has asked nothing"


controlled : Input -> Maybe String
controlled input =
    if input.controlled then
        Just ""

    else
        Nothing


optionsOf : Input -> { value : Maybe String, shouldFilter : Bool } -> Menu.Options
optionsOf { filter, loop, vim } { value, shouldFilter } =
    { value = value
    , filter =
        if filter == "words" then
            wordFilter

        else
            commandScore
    , shouldFilter = shouldFilter
    , loop = loop
    , vimBindings = vim
    }


{-| A filter an application might pass instead of command-score: every typed word must occur.
-}
wordFilter : Menu.Filter
wordFilter value search keywords =
    let
        words =
            List.filter (not << String.isEmpty) (String.split " " (String.toLower search))

        matches text =
            List.all (\word -> String.contains word (String.toLower text)) words
    in
    if matches value then
        1

    else if List.any matches keywords then
        0.5

    else
        0


answer : Request -> Session -> ( Session, Value )
answer message ({ menu, log } as session) =
    case message of
        SetOptions options ->
            run (Menu.setOptions (optionsOf session.input options) menu) session

        ControlValue value ->
            run (Menu.controlValue value menu) session

        ScrollOnMount ->
            run (Menu.scrollOnMount menu) session

        RunTasks ->
            run (Menu.runTasks menu) session

        AddItem id group ->
            run (Menu.addItem id group menu) session

        RemoveItem id ->
            run (Menu.removeItem id menu) session

        AddGroup id ->
            run (Menu.addGroup id menu) session

        RemoveGroup id ->
            run (Menu.removeGroup id menu) session

        SetText id text keywords ->
            run (Menu.setText id text keywords menu) session

        SetSearch search ->
            run (Menu.setSearch search menu) session

        SelectValue value ->
            run (Menu.selectValue value menu) session

        PressKey key ->
            run (Menu.pressKey key menu) session

        Answer value ->
            case Decode.decodeValue session.rest value of
                Ok action ->
                    run action session

                Err error ->
                    ( session, encodeError (Decode.errorToString error) )

        Act op view ->
            let
                ( action, user ) =
                    User.act op view session.user
            in
            ( { session | user = user }, Protocol.encodeUserAction action )

        Selected value ->
            ( { session | log = { selects = log.selects + 1, hash = Random.hashString value log.hash } }, Encode.null )

        Look look ->
            let
                next =
                    { log | hash = hashLook session.input.stride look log.hash }
            in
            ( { session | log = next }, Protocol.encodeRow look next )

        NormaliseIds html ->
            ( session, Encode.string (User.normaliseIds html) )

        Start _ ->
            ( session, encodeError "the program runs already" )

        Malformed error ->
            ( session, encodeError error )


{-| Collects the commands of an action up to its end or its next question.
-}
run : Action Menu -> Session -> ( Session, Value )
run action session =
    runHelp action [] session


runHelp : Action Menu -> List Value -> Session -> ( Session, Value )
runHelp action commands session =
    case action of
        Perform command rest ->
            runHelp rest (Protocol.encodeCommand command :: commands) session

        Done menu ->
            ( { session | menu = menu, rest = nothingAsked }, encodeStep commands Encode.null )

        Ask query rest ->
            ( { session | rest = rest }, encodeStep commands (Protocol.encodeQuery query) )


encodeStep : List Value -> Value -> Value
encodeStep commands query =
    Encode.object [ ( "commands", Encode.list identity (List.reverse commands) ), ( "query", query ) ]


hashLook : Int -> View -> Int -> Int
hashLook stride { values, groups } hash =
    let
        hashItem value ( n, mixed ) =
            ( n + stride, Random.hashString value (Random.mix mixed n) )

        hashGroup ( value, isHidden ) mixed =
            Random.mix (Random.hashString value mixed)
                (if isHidden then
                    1

                 else
                    0
                )
    in
    List.foldl hashGroup (Tuple.second (List.foldl hashItem ( 0, hash ) values)) groups
