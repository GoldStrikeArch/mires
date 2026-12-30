port module Main exposing (main)

{-| The Elm side of the driver: answers each request of the host at once with DOM operations.
-}

import App
import Component
import Dom
import Job exposing (Job)
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Random
import Render
import Store exposing (Env)
import Types exposing (Msg, Props(..), Value)
import VNode exposing (Child(..), component)
import World


port request : (Decode.Value -> msg) -> Sub msg


port response : Encode.Value -> Cmd msg


type alias World =
    World.World Props Value Msg Env


type alias Settings =
    { rows : Int, depth : Int, breadth : Int }


type alias Model =
    { world : World, settings : Settings, mounts : Int, root : Maybe Int, picks : Random.Seed }


type Request
    = Start { seed : Int, salt : Int, canMove : Bool, settings : Settings }
    | Mount
    | Unmount
    | Settle
    | Pick Int
    | Fire { dom : Int, name : String, dispatched : Maybe Int, event : World.Event }
    | Hash String
    | ReadJournal


main : Program () Model Decode.Value
main =
    Platform.worker
        { init = \_ -> ( start { seed = 0, salt = 0, canMove = False, settings = Settings 0 0 0 }, Cmd.none )
        , update = update
        , subscriptions = \_ -> request identity
        }


start : { seed : Int, salt : Int, canMove : Bool, settings : Settings } -> Model
start { seed, salt, canMove, settings } =
    { world = World.init App.define (Store.seed (seed + salt) (1 + salt)) canMove
    , settings = settings
    , mounts = 0
    , root = Nothing
    , picks = Random.seed seed
    }


update : Decode.Value -> Model -> ( Model, Cmd msg )
update value model =
    case Decode.decodeValue decoder value of
        Ok message ->
            answer message model |> Tuple.mapSecond (Encode.object >> response)

        Err error ->
            ( model, response (Encode.object [ ( "error", Encode.string (Decode.errorToString error) ) ]) )


answer : Request -> Model -> ( Model, List ( String, Encode.Value ) )
answer message model =
    case message of
        Start options ->
            operate Job.succeed (start options)

        Mount ->
            let
                { rows, depth, breadth } =
                    model.settings

                mounts =
                    model.mounts + 1

                app =
                    App { size = rows, depth = depth, breadth = breadth, hint = "mount " ++ String.fromInt mounts }
            in
            operate (render (component app)) { model | mounts = mounts }

        Unmount ->
            operate (render Hole) model

        Settle ->
            operate (\root -> Render.settle |> Job.map (\_ -> root)) model

        Pick limit ->
            let
                ( index, picks ) =
                    Random.below limit model.picks
            in
            ( { model | picks = picks }, [ ( "index", Encode.int index ) ] )

        Fire event ->
            operate (\root -> Job.modify (Component.fire event) |> Job.map (\_ -> root)) model

        Hash text ->
            ( model, [ ( "hash", Encode.int (Random.hash text 0) ) ] )

        ReadJournal ->
            let
                journal =
                    List.reverse model.world.journal
            in
            ( model
            , [ ( "hash", Encode.int (List.foldl Random.hash 0 journal) ), ( "journal", Encode.list Encode.string journal ) ]
            )


render : Types.Element -> Maybe Int -> Job World (Maybe Int)
render child =
    Render.render child >> Job.map Just


{-| Runs a job on the world and hands over the operations it left.
-}
operate : (Maybe Int -> Job World (Maybe Int)) -> Model -> ( Model, List ( String, Encode.Value ) )
operate job model =
    let
        ( result, world ) =
            job model.root model.world

        ( root, error ) =
            case result of
                Ok next ->
                    ( next, Encode.null )

                Err text ->
                    ( model.root, Encode.string text )
    in
    ( { model | world = { world | ops = [] }, root = root }
    , [ ( "ops", Encode.list Dom.encode (List.reverse world.ops) )
      , ( "journaled", Encode.int (List.length world.journal) )
      , ( "error", error )
      ]
    )


decoder : Decoder Request
decoder =
    Decode.field "type" Decode.string
        |> Decode.andThen
            (\kind ->
                case kind of
                    "start" ->
                        Decode.map Start <|
                            Decode.map4 (\seed salt canMove settings -> { seed = seed, salt = salt, canMove = canMove, settings = settings })
                                (Decode.at [ "input", "seed" ] Decode.int)
                                (Decode.at [ "input", "salt" ] Decode.int)
                                (Decode.field "canMove" Decode.bool)
                                (Decode.field "input"
                                    (Decode.map3 Settings
                                        (Decode.field "rows" Decode.int)
                                        (Decode.field "depth" Decode.int)
                                        (Decode.field "breadth" Decode.int)
                                    )
                                )

                    "mount" ->
                        Decode.succeed Mount

                    "unmount" ->
                        Decode.succeed Unmount

                    "settle" ->
                        Decode.succeed Settle

                    "pick" ->
                        Decode.map Pick (Decode.field "limit" Decode.int)

                    "fire" ->
                        Decode.map Fire <|
                            Decode.map4 (\dom name dispatched value -> { dom = dom, name = name, dispatched = dispatched, event = { value = value } })
                                (Decode.field "dom" Decode.int)
                                (Decode.field "name" Decode.string)
                                (Decode.field "dispatched" (Decode.nullable Decode.int))
                                (Decode.field "value" Decode.string)

                    "hash" ->
                        Decode.map Hash (Decode.field "text" Decode.string)

                    "journal" ->
                        Decode.succeed ReadJournal

                    _ ->
                        Decode.fail ("unknown request " ++ kind)
            )
