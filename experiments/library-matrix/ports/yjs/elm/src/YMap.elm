module YMap exposing (delete, get, keys, set)

{-| YMap.js.
-}

import Dict
import Doc
import Model exposing (..)
import Struct
import Value


set : Int -> String -> YValue -> Doc -> Doc
set map key value doc =
    let
        shared =
            getShared map doc
    in
    case shared.prelim of
        MapPrelim entries ->
            setShared map { shared | prelim = MapPrelim (setEntry key value entries) } doc

        _ ->
            Doc.transact (Struct.mapSet map key value) doc


setEntry : String -> YValue -> List ( String, YValue ) -> List ( String, YValue )
setEntry key value entries =
    if List.any (\( known, _ ) -> known == key) entries then
        List.map
            (\(( known, _ ) as entry) ->
                if known == key then
                    ( key, value )

                else
                    entry
            )
            entries

    else
        ( key, value ) :: entries


delete : Int -> String -> Doc -> Doc
delete map key doc =
    Doc.transact
        (\current ->
            case Dict.get key (getShared map current).map of
                Just index ->
                    Struct.delete index current

                Nothing ->
                    current
        )
        doc


get : Int -> String -> Doc -> YValue
get map key doc =
    case Dict.get key (getShared map doc).map of
        Just index ->
            let
                item =
                    getItem index doc
            in
            if isDeleted item then
                Plain Value.Undefined

            else
                Doc.valueAt (item.length - 1) item.content

        Nothing ->
            Plain Value.Undefined


{-| Sorted, unlike upstream's, which are in insertion order.
-}
keys : Int -> Doc -> List String
keys map doc =
    Dict.foldr
        (\key index list ->
            if isDeleted (getItem index doc) then
                list

            else
                key :: list
        )
        []
        (getShared map doc).map
