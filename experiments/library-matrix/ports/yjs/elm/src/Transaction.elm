module Transaction exposing (emit, none, on, transact, writeClientsStructs)

{-| Transaction.js and the parts of Doc.js that run transactions: every change of a document happens
in one. When the outermost ends, deleted contents are dropped, structs are merged and the change is
encoded for the `update` listeners.

Upstream queues the transactions that listeners start. A listener here only returns what it adds to
the outbox, so there is one transaction to clean up at a time.

-}

import Array exposing (Array)
import Bytes exposing (Bytes)
import DeleteSet
import Dict exposing (Dict)
import Encoder exposing (Encoder)
import Model exposing (..)
import Set
import Store
import Struct


none : Transaction
none =
    { active = False
    , local = False
    , origin = Nothing
    , beforeState = Dict.empty
    , afterState = Dict.empty
    , deleteSet = Dict.empty
    , changed = Dict.empty
    , changedParentTypes = Dict.empty
    , mergeStructs = []
    }


on : String -> Listener -> Doc -> Doc
on name listener doc =
    { doc | listeners = Dict.update name (\known -> Just (Maybe.withDefault [] known ++ [ listener ])) doc.listeners }


emit : String -> Maybe Bytes -> Maybe String -> Doc -> Doc
emit name update origin doc =
    case Dict.get name doc.listeners of
        Just listeners ->
            { doc | outbox = List.foldl (\listener outbox -> listener update origin outbox) doc.outbox listeners }

        Nothing ->
            doc


{-| Runs a change in the current transaction, or in a new one that ends with it.
-}
transact : Maybe String -> Bool -> (Doc -> Doc) -> Doc -> Doc
transact origin local change doc =
    if doc.transaction.active then
        change doc

    else
        doc
            |> setTransaction
                { active = True
                , local = local
                , origin = origin
                , beforeState = Store.stateVector doc
                , afterState = Dict.empty
                , deleteSet = Dict.empty
                , changed = Dict.empty
                , changedParentTypes = Dict.empty
                , mergeStructs = []
                }
            |> emit "beforeAllTransactions" Nothing Nothing
            |> emit "beforeTransaction" Nothing Nothing
            |> change
            |> cleanup


cleanup : Doc -> Doc
cleanup doc =
    let
        transaction =
            doc.transaction

        ds =
            DeleteSet.sortAndMerge transaction.deleteSet

        observed =
            setTransaction { transaction | afterState = Store.stateVector doc, deleteSet = ds } doc
                |> emit "beforeObserverCalls" Nothing Nothing
                |> callObservers
                |> emit "afterTransaction" Nothing Nothing

        merged =
            observed
                -- Replace deleted items with `Deleted` contents or collected structs.
                -- This is where content is actually removed from the document.
                |> tryGcDeleteSet ds
                |> tryMergeDeleteSet ds
                |> mergeChanged observed.transaction
                |> mergeSplit transaction.mergeStructs
                |> checkClientId transaction
                |> emit "afterTransactionCleanup" Nothing Nothing
                |> emitUpdate
    in
    setTransaction none merged
        |> emit "afterAllTransactions" Nothing Nothing


{-| Upstream picks a new random client id when another peer uses this one.
-}
checkClientId : Transaction -> Doc -> Doc
checkClientId transaction doc =
    if transaction.local || Store.getState doc.clientId doc - stateBefore doc.clientId transaction == 0 then
        doc

    else
        fail "another peer uses the client id" doc



-- EVENTS


callObservers : Doc -> Doc
callObservers doc =
    Dict.foldl
        (\index subs current ->
            let
                item =
                    (getShared index current).item
            in
            if item < 0 || not (isDeleted (getItem item current)) then
                callObserver index subs current

            else
                current
        )
        doc
        doc.transaction.changed


callObserver : Int -> Subs -> Doc -> Doc
callObserver index subs doc =
    let
        shared =
            getShared index doc

        event =
            { target = index
            , childListChanged = subs.list && shared.kind == TextKind
            , keysChanged = subs.keys
            }

        cleared =
            -- the markers are not kept up to date with remote changes
            if doc.transaction.local || List.isEmpty shared.markers then
                doc

            else
                setMarkers index [] doc

        transaction =
            cleared.transaction
    in
    setTransaction
        { transaction | changedParentTypes = callTypeObservers index event cleared transaction.changedParentTypes }
        cleared


{-| Records the event under the type and all its parents.
-}
callTypeObservers : Int -> Event -> Doc -> Dict Int (List Event) -> Dict Int (List Event)
callTypeObservers index event doc events =
    let
        known =
            case Dict.get index events of
                Just list ->
                    list

                Nothing ->
                    []

        added =
            Dict.insert index (event :: known) events

        item =
            (getShared index doc).item
    in
    if item < 0 then
        added

    else
        callTypeObservers (getItem item doc).parent event doc added



-- MERGING


{-| How many structs were merged, the structs that are left, and the document.
-}
type Merged
    = Merged Int (Array Int) Doc


{-| Merges the struct at `position` with those to its left.
-}
tryToMergeWithLefts : Array Int -> Int -> Doc -> Merged
tryToMergeWithLefts structs position doc =
    mergeLefts structs position (Store.structAt position structs) position doc


mergeLefts : Array Int -> Int -> Int -> Int -> Doc -> Merged
mergeLefts structs position right i doc =
    if i <= 0 then
        removeMerged structs position i doc

    else
        let
            left =
                Store.structAt (i - 1) structs
        in
        case Struct.mergeWith left right doc of
            Just merged ->
                mergeLefts structs position left (i - 1) (moveKey left right merged)

            Nothing ->
                removeMerged structs position i doc


{-| When the merged item is the current value of a key, the left one takes its place.
-}
moveKey : Int -> Int -> Doc -> Doc
moveKey left right doc =
    let
        item =
            getItem right doc
    in
    case item.parentSub of
        Nothing ->
            doc

        Just key ->
            if item.parent < 0 then
                doc

            else
                let
                    parent =
                        getShared item.parent doc
                in
                case Dict.get key parent.map of
                    Just current ->
                        if current - right == 0 then
                            setShared item.parent { parent | map = Dict.insert key left parent.map } doc

                        else
                            doc

                    Nothing ->
                        doc


removeMerged : Array Int -> Int -> Int -> Doc -> Merged
removeMerged structs position i doc =
    let
        length =
            Array.length structs
    in
    if position - i == 0 then
        Merged 0 structs doc

    else if length - position == 1 then
        Merged (position - i) (Array.slice 0 (i + 1) structs) doc

    else
        Merged (position - i)
            (Array.append (Array.slice 0 (i + 1) structs) (Array.slice (position + 1) length structs))
            doc


{-| Merges from a position down to the last one for which `continues` holds.
-}
mergeDown : (Int -> Array Int -> Doc -> Bool) -> Array Int -> Int -> Doc -> Merged
mergeDown continues structs position doc =
    if position > 0 && continues position structs doc then
        let
            (Merged count left merged) =
                tryToMergeWithLefts structs position doc
        in
        mergeDown continues left (position - 1 - count) merged

    else
        Merged 0 structs doc


tryGcDeleteSet : DeleteSet -> Doc -> Doc
tryGcDeleteSet ds doc =
    Dict.foldl (\client items current -> List.foldr (gcRange client) current items) doc ds


gcRange : Int -> DeleteItem -> Doc -> Doc
gcRange client { start, len } doc =
    gcFrom client (start + len) (Store.findIndex (Store.structsOf client doc) start doc) doc


gcFrom : Int -> Int -> Int -> Doc -> Doc
gcFrom client end position doc =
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
        if struct.id.clock - end >= 0 then
            doc

        else if isDeleted struct && not (isCollected struct) && not (isKept struct) then
            gcFrom client end (position + 1) (Struct.gc index False doc)

        else
            gcFrom client end (position + 1) doc


tryMergeDeleteSet : DeleteSet -> Doc -> Doc
tryMergeDeleteSet ds doc =
    -- from right to left for better efficiency and so that no merge target is missed
    Dict.foldl
        (\client items current ->
            let
                (Merged _ structs merged) =
                    List.foldr mergeRange (Merged 0 (Store.structsOf client current) current) items
            in
            setStructs client structs merged
        )
        doc
        ds


mergeRange : DeleteItem -> Merged -> Merged
mergeRange { start, len } (Merged _ structs doc) =
    let
        last =
            Array.length structs - 1

        -- start with merging the item next to the last deleted item
        next =
            1 + Store.findIndex structs (start + len - 1) doc

        startsInRange position current currentDoc =
            (getItem (Store.structAt position current) currentDoc).id.clock - start >= 0
    in
    mergeDown startsInRange
        structs
        (if next - last > 0 then
            last

         else
            next
        )
        doc


{-| On all affected clients, tries to merge.
-}
mergeChanged : Transaction -> Doc -> Doc
mergeChanged transaction doc =
    Dict.foldl
        (\client clock current ->
            let
                beforeClock =
                    stateBefore client transaction
            in
            if beforeClock - clock == 0 then
                current

            else
                let
                    structs =
                        Store.structsOf client current

                    firstChange =
                        Store.findIndex structs beforeClock current

                    (Merged _ left merged) =
                        mergeDown (\position _ _ -> position - firstChange >= 0) structs (Array.length structs - 1) current
                in
                setStructs client left merged
        )
        doc
        transaction.afterState


{-| Tries to merge what was split, the latest first.
-}
mergeSplit : List Int -> Doc -> Doc
mergeSplit indices doc =
    case indices of
        index :: rest ->
            let
                { client, clock } =
                    (getItem index doc).id

                structs =
                    Store.structsOf client doc

                position =
                    Store.findIndex structs clock doc

                (Merged count structs1 doc1) =
                    if position + 1 - Array.length structs < 0 then
                        tryToMergeWithLefts structs (position + 1) doc

                    else
                        Merged 0 structs doc

                (Merged count2 structs2 doc2) =
                    if count <= 1 && position > 0 then
                        tryToMergeWithLefts structs1 position doc1

                    else
                        Merged 0 structs1 doc1
            in
            mergeSplit rest
                (if count + count2 == 0 then
                    doc2

                 else
                    setStructs client structs2 doc2
                )

        [] ->
            doc



-- ENCODING


{-| Writes the structs that a peer with the state `known` does not have.
-}
writeClientsStructs : Dict Int Int -> Doc -> Encoder -> Encoder
writeClientsStructs known doc encoder =
    let
        newer =
            Dict.filter (\client clock -> Store.getState client doc - clock > 0) known

        states =
            Dict.foldl
                (\client _ sm ->
                    if Dict.member client known then
                        sm

                    else
                        Dict.insert client 0 sm
                )
                newer
                (Store.stateVector doc)
    in
    -- Higher client ids first: this heavily improves the conflict algorithm.
    Dict.foldr (\client clock out -> writeStructs client clock doc out)
        (Encoder.writeVarUint (Dict.size states) encoder)
        states


writeStructs : Int -> Int -> Doc -> Encoder -> Encoder
writeStructs client known doc encoder =
    let
        structs =
            Store.structsOf client doc

        firstClock =
            (getItem (Store.structAt 0 structs) doc).id.clock

        -- make sure the first id exists
        clock =
            if known - firstClock > 0 then
                known

            else
                firstClock

        start =
            Store.findIndex structs clock doc

        first =
            Store.structAt start structs
    in
    encoder
        |> Encoder.writeVarUint (Array.length structs - start)
        |> Encoder.writeVarUint client
        |> Encoder.writeVarUint clock
        |> Struct.write first (clock - (getItem first doc).id.clock) doc
        |> writeFrom (start + 1) structs doc


writeFrom : Int -> Array Int -> Doc -> Encoder -> Encoder
writeFrom position structs doc encoder =
    let
        index =
            Store.structAt position structs
    in
    if index < 0 then
        encoder

    else
        writeFrom (position + 1) structs doc (Struct.write index 0 doc encoder)


emitUpdate : Doc -> Doc
emitUpdate doc =
    let
        transaction =
            doc.transaction

        hasNewState =
            List.any (\( client, clock ) -> Dict.get client transaction.beforeState /= Just clock)
                (Dict.toList transaction.afterState)
    in
    if not (Dict.member "update" doc.listeners) || (Dict.isEmpty transaction.deleteSet && not hasNewState) then
        doc

    else
        let
            update =
                Encoder.empty
                    |> writeClientsStructs transaction.beforeState doc
                    |> DeleteSet.write (DeleteSet.sortAndMerge transaction.deleteSet)
                    |> Encoder.finish
        in
        emit "update" (Just update) transaction.origin doc
