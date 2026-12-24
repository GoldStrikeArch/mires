module DeleteSet exposing (fromStore, sortAndMerge, write)

{-| DeleteSet.js: the deleted clock ranges of each client.
-}

import Array exposing (Array)
import Dict
import Encoder exposing (Encoder)
import Model exposing (..)
import Store


{-| Sorts the ranges of each client and joins those that touch.
-}
sortAndMerge : DeleteSet -> DeleteSet
sortAndMerge ds =
    Dict.map (\_ items -> join (List.sortBy .start items) []) ds


join : List DeleteItem -> List DeleteItem -> List DeleteItem
join items joined =
    case items of
        right :: rest ->
            case joined of
                left :: before ->
                    if left.start + left.len - right.start >= 0 then
                        join rest ({ start = left.start, len = longer left.len (right.start + right.len - left.start) } :: before)

                    else
                        join rest (right :: joined)

                [] ->
                    join rest [ right ]

        [] ->
            List.reverse joined


longer : Int -> Int -> Int
longer a b =
    if a - b > 0 then
        a

    else
        b


fromStore : Doc -> DeleteSet
fromStore doc =
    Dict.foldl
        (\client structs ds ->
            case deletedRanges structs doc of
                [] ->
                    ds

                ranges ->
                    Dict.insert client ranges ds
        )
        Dict.empty
        doc.store


{-| Neighbouring deleted structs make one range.
-}
deletedRanges : Array Int -> Doc -> List DeleteItem
deletedRanges structs doc =
    let
        add index ( isOpen, ranges ) =
            let
                struct =
                    getItem index doc
            in
            if isDeleted struct then
                case ranges of
                    range :: rest ->
                        if isOpen then
                            ( True, { start = range.start, len = range.len + struct.length } :: rest )

                        else
                            ( True, { start = struct.id.clock, len = struct.length } :: ranges )

                    [] ->
                        ( True, [ { start = struct.id.clock, len = struct.length } ] )

            else
                ( False, ranges )
    in
    List.reverse (Tuple.second (Array.foldl add ( False, [] ) structs))


write : DeleteSet -> Encoder -> Encoder
write ds encoder =
    Dict.foldr
        (\client items out ->
            List.foldl
                (\item inner -> Encoder.writeVarUint item.len (Encoder.writeVarUint item.start inner))
                (Encoder.writeVarUint (List.length items) (Encoder.writeVarUint client out))
                items
        )
        (Encoder.writeVarUint (Dict.size ds) encoder)
        ds
