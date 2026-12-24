port module Main exposing (main)

{-| The seeded program of libraries/yjs/reference.mjs. The JS host (js/index.js) sends the input
through the `request` port and returns what comes back through `response`.
-}

import Array exposing (Array)
import Bitwise
import Bytes exposing (Bytes)
import Bytes.Decode as BD
import Dict
import Doc
import Json.Decode as D
import Json.Encode as E
import Model exposing (Doc, Kind(..), YValue(..))
import Platform
import Random
import Transaction
import Update
import Value exposing (Value)
import YArray
import YMap
import YText


port request : (D.Value -> msg) -> Sub msg


port response : E.Value -> Cmd msg


type alias Input =
    { seed : Int, salt : Int, peers : Int, edits : Int, syncEvery : Int, keys : Int, detail : Bool }


decoder : D.Decoder Input
decoder =
    D.map7 Input
        (D.field "seed" D.int)
        (D.field "salt" D.int)
        (D.field "peers" D.int)
        (D.field "edits" D.int)
        (D.field "syncEvery" D.int)
        (D.field "keys" D.int)
        (D.field "detail" D.bool)


type alias Entry =
    { author : Int, update : Bytes }


type alias Peer =
    { doc : Doc, text : Int, map : Int, list : Int, cursor : Int, seen : Int }


{-| `seed` is the state of the generator that shapes the program, `content` of the one that fills it.
-}
type alias World =
    { seed : Int, content : Int, peers : Array Peer, log : Array Entry }


{-| An edited peer with the states of both generators.
-}
type alias Edited =
    { seed : Int, content : Int, peer : Peer }



-- RANDOM CONTENT


{-| A number below `n` from an advanced state.
-}
roll : Int -> Int -> Int
roll n state =
    truncate (Random.draw state * toFloat n)


letters : String
letters =
    "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"


word : Int -> Int -> ( String, Int )
word length content =
    wordHelp length "" content


wordHelp : Int -> String -> Int -> ( String, Int )
wordHelp left string content =
    if left <= 0 then
        ( string, content )

    else
        let
            next =
                Random.advance content

            at =
                roll (String.length letters) next
        in
        wordHelp (left - 1) (string ++ String.slice at (at + 1) letters) next


{-| A random value, and the states after it.
-}
randomValue : Int -> Int -> ( Value, Int, Int )
randomValue seed content =
    let
        seed1 =
            Random.advance seed

        content1 =
            Random.advance content

        pick n =
            toFloat (roll n content1)
    in
    case roll 6 seed1 of
        0 ->
            ( Value.Number (pick 200 - 100), seed1, content1 )

        1 ->
            ( Value.Number (pick 1000000 * 1000), seed1, content1 )

        2 ->
            ( Value.Number (pick 64 / 8 + 0.125), seed1, content1 )

        3 ->
            ( Value.Number (pick 1000 / 7 + 0.1), seed1, content1 )

        4 ->
            ( Value.Boolean (roll 2 content1 == 1), seed1, content1 )

        _ ->
            let
                seed2 =
                    Random.advance seed1

                ( string, content2 ) =
                    word (3 + roll 6 seed2) content
            in
            ( Value.Text string, seed2, content2 )



-- PEERS


openPeer : Int -> Peer
openPeer clientId =
    { doc =
        Doc.create clientId
            |> Transaction.on "update" collectLocal
            |> Doc.define "text" TextKind
            |> Doc.define "map" MapKind
            |> Doc.define "list" ListKind
    , text = 0
    , map = 1
    , list = 2
    , cursor = 0
    , seen = 0
    }


collectLocal : Maybe Bytes -> Maybe String -> List Bytes -> List Bytes
collectLocal update origin outbox =
    case origin of
        Just "remote" ->
            outbox

        _ ->
            case update of
                Just bytes ->
                    bytes :: outbox

                Nothing ->
                    outbox


withDoc : Doc -> Peer -> Peer
withDoc doc peer =
    { doc = doc, text = peer.text, map = peer.map, list = peer.list, cursor = peer.cursor, seen = peer.seen }


sync : Array Entry -> Peer -> Peer
sync log peer =
    case Array.get peer.seen log of
        Just { author, update } ->
            sync log
                { doc =
                    if author - peer.doc.clientId == 0 then
                        peer.doc

                    else
                        Update.applyUpdate update "remote" peer.doc
                , text = peer.text
                , map = peer.map
                , list = peer.list
                , cursor = peer.cursor
                , seen = peer.seen + 1
                }

        Nothing ->
            peer


sizeOf : Int -> Peer -> Int
sizeOf shared peer =
    (Model.getShared shared peer.doc).length



-- EDITS


edit : Input -> Int -> Int -> Peer -> Edited
edit input seed content peer =
    let
        seed1 =
            Random.advance seed

        op =
            roll 100 seed1
    in
    if op < 50 then
        typeText seed1 content peer

    else if op < 62 then
        deleteText seed1 content peer

    else if op < 72 then
        let
            seed2 =
                Random.advance seed1

            ( value, seed3, content1 ) =
                randomValue seed2 content
        in
        Edited seed3 content1 (withDoc (YMap.set peer.map (key input seed2) (Plain value) peer.doc) peer)

    else if op < 75 then
        let
            seed2 =
                Random.advance seed1
        in
        Edited seed2 content (withDoc (YMap.delete peer.map (key input seed2) peer.doc) peer)

    else if op < 85 then
        insertRecord seed1 content peer

    else if sizeOf peer.list peer == 0 then
        Edited seed1 content peer

    else
        let
            seed2 =
                Random.advance seed1

            at =
                roll (sizeOf peer.list peer) seed2
        in
        if op < 95 then
            editRecord at seed2 content peer

        else
            Edited seed2 content (withDoc (YArray.delete peer.list at 1 peer.doc) peer)


key : Input -> Int -> String
key input state =
    "key" ++ String.fromInt (roll input.keys state)


{-| Typing at a cursor that sometimes jumps.
-}
typeText : Int -> Int -> Peer -> Edited
typeText seed content peer =
    let
        size =
            sizeOf peer.text peer

        seed1 =
            Random.advance seed

        ( cursor, seed2 ) =
            if roll 12 seed1 == 0 || peer.cursor - size > 0 then
                let
                    next =
                        Random.advance seed1
                in
                ( roll (size + 1) next, next )

            else
                ( peer.cursor, seed1 )

        ( count, seed3 ) =
            burst 10 40 seed2

        ( typed, content1 ) =
            word count content
    in
    Edited seed3
        content1
        { doc = YText.insert peer.text cursor typed peer.doc
        , text = peer.text
        , map = peer.map
        , list = peer.list
        , cursor = cursor + String.length typed
        , seen = peer.seen
        }


{-| Mostly 1 to 3, and one time in `rare` up to `most`.
-}
burst : Int -> Int -> Int -> ( Int, Int )
burst rare most seed =
    let
        seed1 =
            Random.advance seed

        seed2 =
            Random.advance seed1
    in
    if roll rare seed1 == 0 then
        ( 1 + roll most seed2, seed2 )

    else
        ( 1 + roll 3 seed2, seed2 )


deleteText : Int -> Int -> Peer -> Edited
deleteText seed content peer =
    let
        size =
            sizeOf peer.text peer

        ( wanted, seed1 ) =
            burst 8 30 seed

        count =
            min size wanted
    in
    if count > 0 then
        let
            seed2 =
                Random.advance seed1

            at =
                roll (size - count + 1) seed2
        in
        Edited seed2
            content
            { doc = YText.delete peer.text at count peer.doc
            , text = peer.text
            , map = peer.map
            , list = peer.list
            , cursor = at
            , seen = peer.seen
            }

    else
        Edited seed1 content peer


insertRecord : Int -> Int -> Peer -> Edited
insertRecord seed content peer =
    let
        seed1 =
            Random.advance seed

        at =
            roll (sizeOf peer.list peer + 1) seed1

        seed2 =
            Random.advance seed1

        ( title, content1 ) =
            word (4 + roll 12 seed2) content

        content2 =
            Random.advance content1

        ( label, content3 ) =
            word 3 content2

        content4 =
            Random.advance content3

        content5 =
            Random.advance content4

        tags =
            [ Value.Number (toFloat (roll 10 content2))
            , Value.Text label
            , Value.Object
                [ ( "rank", Value.Number (toFloat (roll 5 content4)) )
                , ( "pinned", Value.Boolean (roll 2 content5 == 1) )
                ]
            ]

        insert doc =
            let
                item =
                    Array.length doc.types
            in
            doc
                |> Doc.addShared MapKind
                |> YArray.insert peer.list at [ SharedValue item ]
                |> YMap.set item "title" (Plain (Value.Text title))
                |> YMap.set item "done" (Plain (Value.Boolean False))
                |> YMap.set item "tags" (Plain (Value.List (Array.fromList tags)))
    in
    Edited seed2 content5 (withDoc (Doc.transact insert peer.doc) peer)


editRecord : Int -> Int -> Int -> Peer -> Edited
editRecord at seed content peer =
    let
        ( found, doc ) =
            YArray.get peer.list at peer.doc

        seed1 =
            Random.advance seed
    in
    case found of
        Just (SharedValue item) ->
            if roll 2 seed1 == 0 then
                let
                    isDone =
                        case YMap.get item "done" doc of
                            Plain (Value.Boolean flag) ->
                                flag

                            _ ->
                                False
                in
                Edited seed1 content (withDoc (YMap.set item "done" (Plain (Value.Boolean (not isDone))) doc) peer)

            else
                let
                    seed2 =
                        Random.advance seed1

                    ( title, content1 ) =
                        word (4 + roll 12 seed2) content
                in
                Edited seed2 content1 (withDoc (YMap.set item "title" (Plain (Value.Text title)) doc) peer)

        _ ->
            Edited seed1 content (withDoc (Model.fail "a list value is not a map" doc) peer)


play : Input -> Int -> World -> World
play input left world =
    if left <= 0 then
        world

    else
        let
            count =
                Array.length world.peers

            seed1 =
                Random.advance world.seed

            at =
                roll count seed1
        in
        case Array.get at world.peers of
            Nothing ->
                world

            Just peer ->
                let
                    edited =
                        edit input seed1 world.content peer

                    ( updates, doc ) =
                        Doc.drain edited.peer.doc

                    log =
                        List.foldr (\update out -> Array.push { author = doc.clientId, update = update } out) world.log updates

                    peers =
                        Array.set at (withDoc doc edited.peer) world.peers

                    seed2 =
                        Random.advance edited.seed
                in
                if roll input.syncEvery seed2 == 0 then
                    let
                        seed3 =
                            Random.advance seed2

                        other =
                            roll count seed3
                    in
                    play input
                        (left - 1)
                        { seed = seed3
                        , content = edited.content
                        , peers =
                            case Array.get other peers of
                                Just behind ->
                                    Array.set other (sync log behind) peers

                                Nothing ->
                                    peers
                        , log = log
                        }

                else
                    play input (left - 1) { seed = seed2, content = edited.content, peers = peers, log = log }



-- RESULT


mix : Int -> Int -> Int
mix value hash =
    Bitwise.or 0 (hash * 31 + value)


hashBytes : Bytes -> Int -> Result String Int
hashBytes bytes hash =
    let
        advance ( left, value ) =
            if left == 0 then
                BD.succeed (BD.Done value)

            else
                BD.map (\byte -> BD.Loop ( left - 1, mix byte value )) BD.unsignedInt8
    in
    BD.decode (BD.loop ( Bytes.width bytes, hash ) advance) bytes
        |> Result.fromMaybe "could not read encoded bytes"


{-| Over the UTF-16 units.
-}
hashString : String -> Int
hashString string =
    String.foldl
        (\char hash ->
            let
                code =
                    Char.toCode char
            in
            if code < 0x00010000 then
                mix code hash

            else
                hash
                    |> mix (0xD800 + Bitwise.shiftRightZfBy 10 (code - 0x00010000))
                    |> mix (0xDC00 + Bitwise.and 0x03FF code)
        )
        0
        string


encodeValue : Value -> E.Value
encodeValue value =
    case value of
        Value.Undefined ->
            E.null

        Value.Null ->
            E.null

        Value.Boolean flag ->
            E.bool flag

        Value.Number num ->
            E.float num

        Value.Text string ->
            E.string string

        Value.List items ->
            E.array encodeValue items

        Value.Object fields ->
            E.object (List.map (\( name, field ) -> ( name, encodeValue field )) fields)


encodeEntry : Doc -> Int -> String -> E.Value
encodeEntry doc map name =
    case YMap.get map name doc of
        Plain value ->
            encodeValue value

        SharedValue _ ->
            E.null


encodeRecord : Doc -> YValue -> E.Value
encodeRecord doc value =
    case value of
        SharedValue item ->
            E.list (encodeEntry doc item) [ "title", "done", "tags" ]

        Plain plain ->
            encodeValue plain


report : Input -> Peer -> Result String (List E.Value)
report input { doc, text, map, list } =
    let
        string =
            YText.toString text doc

        entries =
            List.map (\name -> E.list identity [ E.string name, encodeEntry doc map name ]) (YMap.keys map doc)

        records =
            YArray.toList (encodeRecord doc) list doc

        rows state stateHash vectorHash =
            let
                totals =
                    E.list E.int
                        [ String.length string
                        , hashString string
                        , List.length entries
                        , List.length records
                        , Dict.foldl (\_ structs count -> count + Array.length structs) 0 doc.store
                        , Bytes.width state
                        , stateHash
                        , vectorHash
                        ]
            in
            if input.detail then
                [ totals, E.list identity [ E.string string, E.list identity entries, E.list identity records ] ]

            else
                [ totals ]
    in
    Update.encodeStateAsUpdate doc
        |> Result.andThen
            (\state -> Result.map2 (rows state) (hashBytes state 0) (hashBytes (Update.encodeStateVector doc) 0))


run : Input -> Result String E.Value
run input =
    let
        world =
            play input
                input.edits
                { seed = input.seed
                , content = Bitwise.or 0 (input.seed + input.salt)
                , peers = Array.initialize input.peers (\i -> openPeer (1000 + i * 77))
                , log = Array.empty
                }

        peers =
            Array.toList (Array.map (sync world.log) world.peers)

        first =
            Maybe.withDefault (openPeer 0) (List.head peers)

        reader =
            Result.map (\state -> withRemote state (openPeer 1)) (Update.encodeStateAsUpdate first.doc)

        -- what a reconnecting peer with an old copy is sent
        late =
            Array.foldl (\entry peer -> withRemote entry.update peer)
                (openPeer 2)
                (Array.slice 0 (Array.length world.log // 2) world.log)
    in
    Result.map2 Tuple.pair reader (Update.encodeStateAsUpdateTo (Update.encodeStateVector late.doc) first.doc)
        |> Result.andThen (\( loaded, missing ) -> summarize input world.log (peers ++ [ loaded ]) late missing)


summarize : Input -> Array Entry -> List Peer -> Peer -> Bytes -> Result String E.Value
summarize input log peers late missing =
    let
        caughtUp =
            withRemote missing late

        logEntry { update } total =
            Result.andThen
                (\( size, hash ) ->
                    Result.map (Tuple.pair (size + Bytes.width update)) (hashBytes update hash)
                )
                total

        rows ( size, hash ) reports missingHash finalHash =
            E.list identity
                (E.list E.int [ Array.length log, size, hash ]
                    :: reports
                    ++ [ E.list E.int [ Bytes.width missing, missingHash, finalHash ] ]
                )
    in
    case List.filterMap (\peer -> peer.doc.failure) (caughtUp :: peers) of
        failure :: _ ->
            Err failure

        [] ->
            Result.map4 rows
                (Array.foldl logEntry (Ok ( 0, 0 )) log)
                (List.foldr (\peer rest -> Result.map2 (++) (report input peer) rest) (Ok []) peers)
                (hashBytes missing 0)
                (Update.encodeStateAsUpdate caughtUp.doc |> Result.andThen (\state -> hashBytes state 0))


withRemote : Bytes -> Peer -> Peer
withRemote update peer =
    withDoc (Update.applyUpdate update "remote" peer.doc) peer


handle : D.Value -> E.Value
handle value =
    case D.decodeValue decoder value of
        Ok input ->
            case run input of
                Ok rows ->
                    E.object [ ( "ok", rows ) ]

                Err message ->
                    E.object [ ( "error", E.string message ) ]

        Err error ->
            E.object [ ( "error", E.string (D.errorToString error) ) ]


main : Program () () D.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (handle value) )
        , subscriptions = \_ -> request identity
        }
