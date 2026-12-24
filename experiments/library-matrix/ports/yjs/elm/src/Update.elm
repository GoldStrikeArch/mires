module Update exposing (applyUpdate, encodeStateAsUpdate, encodeStateAsUpdateTo, encodeStateVector)

{-| encoding.js: update format V1.
-}

import Bitwise exposing (and)
import Bytes exposing (Bytes)
import Bytes.Decode as D exposing (Decoder)
import Bytes.Encode as E
import Decoder exposing (readAnys, readCounted, readUint8, readVarString, readVarUint)
import DeleteSet
import Dict exposing (Dict)
import Encoder
import Model exposing (..)
import Store exposing (Found(..))
import Struct exposing (Decoded, Resolved(..))
import Transaction



-- DECODING


{-| The structs of an update by client, in the order of their clocks.
-}
type alias Refs =
    Dict Int (List Decoded)


readId : Decoder Id
readId =
    D.map2 Id readVarUint readVarUint


readIdIf : Bool -> Decoder Id
readIdIf present =
    if present then
        readId

    else
        D.succeed noId


readContent : Int -> Decoder Content
readContent ref =
    case ref of
        1 ->
            D.map Deleted readVarUint

        4 ->
            D.map Str readVarString

        7 ->
            D.andThen readType readVarUint

        8 ->
            D.map Any (readAnys ())

        _ ->
            D.fail


readType : Int -> Decoder Content
readType kind =
    case kind of
        0 ->
            D.succeed (NewType ListKind)

        1 ->
            D.succeed (NewType MapKind)

        2 ->
            D.succeed (NewType TextKind)

        _ ->
            D.fail


{-| When both origins are absent, V1 carries either a root name or the id of a nested type.
The program defines every root before applying updates.
-}
readParent : Doc -> Int -> Decoder ( Int, Id )
readParent doc flag =
    case flag of
        0 ->
            D.map (Tuple.pair -1) readId

        1 ->
            D.andThen
                (\name ->
                    case Dict.get name doc.share of
                        Just parent ->
                            D.succeed ( parent, noId )

                        Nothing ->
                            D.fail
                )
                readVarString

        _ ->
            D.fail


readStruct : Doc -> Id -> Int -> Decoder Decoded
readStruct doc id info =
    if and 31 info == 0 then
        D.map (\len -> { struct = makeCollected id len, parentId = noId }) readVarUint

    else
        let
            hasParentInfo =
                and 192 info == 0

            parentInfo =
                if hasParentInfo then
                    D.andThen (readParent doc) readVarUint

                else
                    D.succeed ( -1, noId )

            parentSub =
                if hasParentInfo && and 32 info > 0 then
                    D.map Just readVarString

                else
                    D.succeed Nothing

            item origin rightOrigin ( parent, parentId ) sub content =
                { struct = makeItem id -1 origin -1 rightOrigin parent sub content, parentId = parentId }
        in
        D.map5 item
            (readIdIf (and 128 info > 0))
            (readIdIf (and 64 info > 0))
            parentInfo
            parentSub
            (readContent (and 31 info))


readStructs : Doc -> Int -> Id -> Decoder (List Decoded)
readStructs doc count start =
    let
        advance ( left, clock, structs ) =
            if left == 0 then
                D.succeed (D.Done (List.reverse structs))

            else
                D.andThen (readStruct doc { client = start.client, clock = clock }) readUint8
                    |> D.map (\decoded -> D.Loop ( left - 1, clock + decoded.struct.length, decoded :: structs ))
    in
    D.loop ( count, start.clock, [] ) advance


readClientsStructRefs : Doc -> Decoder Refs
readClientsStructRefs doc =
    let
        readClient refs =
            D.map2 Tuple.pair readVarUint readId
                |> D.andThen
                    (\( count, id ) ->
                        D.map (\structs -> Dict.insert id.client structs refs) (readStructs doc count id)
                    )
    in
    readCounted readClient Dict.empty



-- INTEGRATION


{-| `ids` are the clients that are left, the highest first; `state` caches the state of the clients
because it is used very often; `stack` holds the structs that wait for others.
-}
type alias Progress =
    { ids : List Int, refs : Refs, state : Dict Int Int, stack : List Decoded }


type Next
    = Next Decoded Progress
    | Done


{-| The next struct: one that waits, or the first of the current client, or of the next client.
-}
nextStruct : Progress -> Next
nextStruct progress =
    case progress.stack of
        struct :: stack ->
            Next struct { ids = progress.ids, refs = progress.refs, state = progress.state, stack = stack }

        [] ->
            case progress.ids of
                client :: ids ->
                    case Dict.get client progress.refs of
                        Just (struct :: rest) ->
                            Next struct
                                { ids = progress.ids
                                , refs = Dict.insert client rest progress.refs
                                , state = progress.state
                                , stack = []
                                }

                        _ ->
                            nextStruct { ids = ids, refs = progress.refs, state = progress.state, stack = [] }

                [] ->
                    Done


{-| One self-recursive function, which compiles to a loop: calls between two functions would use a
stack frame per struct.
-}
integrateStructs : Progress -> Doc -> Doc
integrateStructs progress doc =
    case nextStruct progress of
        Done ->
            doc

        Next decoded { ids, refs, state, stack } ->
            let
                { client, clock } =
                    decoded.struct.id

                localClock =
                    case Dict.get client state of
                        Just known ->
                            known

                        Nothing ->
                            Store.getState client doc

                offset =
                    localClock - clock
            in
            if offset < 0 then
                -- an update from the same client is missing
                pending doc

            else
                case Struct.getMissing decoded doc of
                    Missing other ->
                        -- continue with the struct that has to come first
                        case Dict.get other refs of
                            Just (struct :: rest) ->
                                integrateStructs
                                    { ids = ids
                                    , refs = Dict.insert other rest refs
                                    , state = Dict.insert client localClock state
                                    , stack = struct :: decoded :: stack
                                    }
                                    doc

                            _ ->
                                pending doc

                    Resolved struct resolved ->
                        if offset == 0 || offset - struct.length < 0 then
                            integrateStructs
                                { ids = ids
                                , refs = refs
                                , state = Dict.insert client (clock + struct.length) state
                                , stack = stack
                                }
                                (Struct.integrate struct offset resolved)

                        else
                            integrateStructs
                                { ids = ids, refs = refs, state = Dict.insert client localClock state, stack = stack }
                                resolved


{-| Upstream keeps structs that depend on an unknown update for later. This program delivers the
updates in order, so there are none.
-}
pending : Doc -> Doc
pending =
    fail "an update depends on an unknown one"


readAndApplyDeleteSet : Doc -> Decoder Doc
readAndApplyDeleteSet =
    let
        readRange client state doc =
            D.map2 (\clock len -> deleteRange client state clock (clock + len) doc) readVarUint readVarUint

        readClient doc =
            D.andThen
                (\client -> readCounted (readRange client (Store.getState client doc)) doc)
                readVarUint
    in
    readCounted readClient


deleteRange : Int -> Int -> Int -> Int -> Doc -> Doc
deleteRange client state clock clockEnd doc =
    if state - clockEnd < 0 then
        pending doc

    else
        let
            structs =
                Store.structsOf client doc

            position =
                Store.findIndex structs clock doc

            first =
                getItem (Store.structAt position structs) doc
        in
        if not (isDeleted first) && first.id.clock - clock < 0 then
            -- split the first item
            let
                (Found _ split) =
                    Store.splitAt client structs position (clock - first.id.clock) doc
            in
            deleteStructs client clockEnd (position + 1) split

        else
            deleteStructs client clockEnd position doc


deleteStructs : Int -> Int -> Int -> Doc -> Doc
deleteStructs client clockEnd position doc =
    let
        structs =
            Store.structsOf client doc

        index =
            Store.structAt position structs
    in
    if index < 0 then
        doc

    else
        let
            struct =
                getItem index doc
        in
        if struct.id.clock - clockEnd >= 0 then
            doc

        else if isDeleted struct then
            deleteStructs client clockEnd (position + 1) doc

        else if clockEnd - struct.id.clock - struct.length < 0 then
            let
                (Found _ split) =
                    Store.splitAt client structs position (clockEnd - struct.id.clock) doc
            in
            deleteStructs client clockEnd (position + 1) (Struct.delete index split)

        else
            deleteStructs client clockEnd (position + 1) (Struct.delete index doc)


applyUpdate : Bytes -> String -> Doc -> Doc
applyUpdate update origin doc =
    let
        integrate current refs =
            integrateStructs
                { ids = List.reverse (Dict.keys refs), refs = refs, state = Dict.empty, stack = [] }
                current
                |> readAndApplyDeleteSet

        apply current =
            case D.decode (D.andThen (integrate current) (readClientsStructRefs current)) update of
                Just integrated ->
                    integrated

                Nothing ->
                    fail "invalid V1 update" current
    in
    Transaction.transact (Just origin) False apply doc



-- ENCODING


decodeStateVector : Bytes -> Result String (Dict Int Int)
decodeStateVector bytes =
    let
        readState states =
            D.map (\id -> Dict.insert id.client id.clock states) readId
    in
    D.decode (readCounted readState Dict.empty) bytes
        |> Result.fromMaybe "invalid state vector"


{-| The structs that a peer with the given state vector does not have, and all deletions.
-}
encodeStateAsUpdateTo : Bytes -> Doc -> Result String Bytes
encodeStateAsUpdateTo target doc =
    Result.map (\states -> encodeFor states doc) (decodeStateVector target)


encodeFor : Dict Int Int -> Doc -> Bytes
encodeFor states doc =
    Encoder.empty
        |> Transaction.writeClientsStructs states doc
        |> DeleteSet.write (DeleteSet.fromStore doc)
        |> Encoder.finish


encodeStateAsUpdate : Doc -> Result String Bytes
encodeStateAsUpdate doc =
    encodeStateAsUpdateTo (E.encode (E.unsignedInt8 0)) doc


encodeStateVector : Doc -> Bytes
encodeStateVector doc =
    let
        states =
            Store.stateVector doc
    in
    Dict.foldr (\client clock out -> Encoder.writeVarUint clock (Encoder.writeVarUint client out))
        (Encoder.writeVarUint (Dict.size states) Encoder.empty)
        states
        |> Encoder.finish
