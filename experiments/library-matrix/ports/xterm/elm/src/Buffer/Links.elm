module Buffer.Links exposing
    ( Links
    , Markers
    , addRow
    , count
    , detach
    , follow
    , clearRow
    , isEmpty
    , knownId
    , make
    , noMarkers
    , rowsOf
    , register
    , uris
    )

{-| OSC 8 links and the markers that keep track of the rows they are on.

In the original a link and its markers refer to each other, and a link goes when its last marker
does. Here each screen keeps the rows of every link, together with its URI, so that a link without
rows is gone by itself.

-}

import Buffer.CircularList exposing (Change(..))
import Dict exposing (Dict)


{-| The links on the rows of one screen, by id. The rows are in the order in which they were marked.
-}
type alias Markers =
    Dict Int { uri : String, rows : List Int }


type alias Links =
    { -- By `id;;uri`, for links that name an id. The link may be gone; numbers are not used again.
      ids : Dict String Int
    , nextId : Int

    -- What a full reset leaves behind: rows of screens that no longer exist.
    , detached : Markers
    }


make : Links
make =
    { ids = Dict.empty, nextId = 1, detached = noMarkers }


noMarkers : Markers
noMarkers =
    Dict.empty


isEmpty : Markers -> Bool
isEmpty =
    Dict.isEmpty


{-| The number of marked rows.
-}
count : Markers -> Int
count =
    Dict.foldl (\_ { rows } sum -> sum + List.length rows) 0


rowsOf : Int -> Markers -> List Int
rowsOf id markers =
    case Dict.get id markers of
        Just { rows } ->
            rows

        Nothing ->
            []


uris : Markers -> Dict Int String
uris =
    Dict.map (\_ { uri } -> uri)


{-| Marks a row as part of a link.
-}
addRow : Int -> String -> Int -> Markers -> Markers
addRow id uri row markers =
    Dict.insert id { uri = uri, rows = rowsOf id markers ++ [ row ] } markers


key : String -> String -> String
key name uri =
    name ++ ";;" ++ uri


{-| The number of a link that was registered with this name and URI.
-}
knownId : Maybe String -> String -> Links -> Maybe Int
knownId name uri links =
    name |> Maybe.andThen (\given -> Dict.get (key given uri) links.ids)


register : Maybe String -> String -> Links -> ( Int, Links )
register name uri links =
    ( links.nextId
    , { links
        | nextId = links.nextId + 1
        , ids =
            case name of
                Just given ->
                    Dict.insert (key given uri) links.nextId links.ids

                Nothing ->
                    links.ids
      }
    )


detach : Markers -> Links -> Links
detach markers links =
    let
        merge id { uri, rows } detached =
            Dict.insert id { uri = uri, rows = rowsOf id detached ++ rows } detached
    in
    { links | detached = Dict.foldl merge links.detached markers }


changeRows : (Int -> Maybe Int) -> Markers -> Markers
changeRows change markers =
    let
        changeLink id { uri, rows } changed =
            case List.filterMap change rows of
                [] ->
                    changed

                left ->
                    Dict.insert id { uri = uri, rows = left } changed
    in
    if Dict.isEmpty markers then
        markers

    else
        Dict.foldl changeLink Dict.empty markers


clearRow : Int -> Markers -> Markers
clearRow cleared =
    changeRows
        (\row ->
            if row == cleared then
                Nothing

            else
                Just row
        )


{-| Moves the rows along with the lines of the list.
-}
follow : Change -> Markers -> Markers
follow change =
    changeRows
        (\row ->
            case change of
                Trim amount ->
                    if row < amount then
                        Nothing

                    else
                        Just (row - amount)

                Insert index amount ->
                    if row >= index then
                        Just (row + amount)

                    else
                        Just row

                Delete index amount ->
                    if row < index then
                        Just row

                    else if row < index + amount then
                        Nothing

                    else
                        Just (row - amount)
        )
