module Doc exposing (create, define, drain, addShared, transact, valueAt)

{-| Doc.js: a document and its root types.
-}

import Array
import Bytes exposing (Bytes)
import Dict
import Model exposing (..)
import Struct
import Transaction
import Value


create : Int -> Doc
create clientId =
    { clientId = clientId
    , share = Dict.empty
    , listeners = Dict.empty
    , outbox = []
    , failure = Nothing
    , items = Array.empty
    , types = Array.empty
    , store = Dict.empty
    , timestamp = 0
    , transaction = Transaction.none
    }


transact : (Doc -> Doc) -> Doc -> Doc
transact =
    Transaction.transact Nothing True


{-| Adds a root type.
-}
define : String -> Kind -> Doc -> Doc
define name kind doc =
    let
        index =
            Array.length doc.types

        shared =
            newShared kind

        added =
            { doc
                | types = Array.push { shared | prelim = Integrated } doc.types
                , share = Dict.insert name index doc.share
            }
    in
    case kind of
        ListKind ->
            transact (Struct.integrateType index -1) added

        _ ->
            added


{-| Adds a type that is not part of the document yet; its index is the length of the types before.
-}
addShared : Kind -> Doc -> Doc
addShared kind doc =
    { doc | types = Array.push (newShared kind) doc.types }


{-| What the listeners added since the last time, the latest first.
-}
drain : Doc -> ( List Bytes, Doc )
drain doc =
    case doc.outbox of
        [] ->
            ( [], doc )

        outbox ->
            ( outbox, { doc | outbox = [] } )


{-| `content.getContent()[index]`; the values are in a map or an array.
-}
valueAt : Int -> Content -> YValue
valueAt index content =
    case content of
        Any arr ->
            case Array.get index arr of
                Just value ->
                    Plain value

                Nothing ->
                    Plain Value.Undefined

        Type shared ->
            SharedValue shared

        Str str ->
            Plain (Value.Text (String.slice index (index + 1) str))

        _ ->
            Plain Value.Undefined
