module Buffer.Screens exposing
    ( Active(..)
    , Screens
    , activateAlternate
    , activateNormal
    , current
    , links
    , make
    , markLink
    , registerLink
    , reset
    , resize
    , scroll
    , size
    , update
    )

{-| The size of the terminal, its two screens, scrolling, and the links on both screens:
`BufferService`, `BufferSet` and `OscLinkService` of the original.
-}

import Buffer.Attributes exposing (Attributes)
import Buffer.CircularList as CircularList
import Buffer.Line as Line
import Buffer.Links as Links exposing (Links, Markers)
import Buffer.Screen as Screen exposing (Options, Screen)
import Dict


type Active
    = Normal
    | Alternate


type alias Screens =
    { options : Options
    , cols : Int
    , rows : Int

    -- With scrollback.
    , normal : Screen

    -- Without scrollback.
    , alternate : Screen
    , active : Active
    , links : Links
    }


make : Options -> { cols : Int, rows : Int } -> Screens
make options { cols, rows } =
    { options = options
    , cols = cols
    , rows = rows
    , normal = Screen.make options True { cols = cols, rows = rows }
    , alternate = Screen.make options False { cols = cols, rows = rows }
    , active = Normal
    , links = Links.make
    }
        |> fillNormal


fillNormal : Screens -> Screens
fillNormal screens =
    { screens | normal = Screen.fillRows (size screens) Buffer.Attributes.default screens.normal }


size : Screens -> { cols : Int, rows : Int }
size { cols, rows } =
    { cols = cols, rows = rows }


{-| RIS. The links stay known.
-}
reset : Screens -> Screens
reset screens =
    let
        empty =
            make screens.options (size screens)
    in
    { empty
        | links =
            screens.links
                |> Links.detach screens.normal.markers
                |> Links.detach screens.alternate.markers
    }


current : Screens -> Screen
current screens =
    case screens.active of
        Normal ->
            screens.normal

        Alternate ->
            screens.alternate


update : (Screen -> Screen) -> Screens -> Screens
update change screens =
    case screens.active of
        Normal ->
            { screens | normal = change screens.normal }

        Alternate ->
            { screens | alternate = change screens.alternate }


moveCursorTo : { a | x : Int, y : Int } -> Screen -> Screen
moveCursorTo { x, y } screen =
    { screen | x = x, y = y }


{-| Leaves the alternate screen, which must be active.
-}
activateNormal : Screens -> Screens
activateNormal screens =
    { screens
        | active = Normal
        , normal = moveCursorTo screens.alternate screens.normal
        , alternate = Screen.clear screens.options (size screens) screens.alternate
    }


{-| Enters the alternate screen, which must not be active.
-}
activateAlternate : Attributes -> Screens -> Screens
activateAlternate erase screens =
    { screens
        | active = Alternate
        , alternate =
            screens.alternate
                |> Screen.fillRows (size screens) erase
                |> moveCursorTo screens.normal
    }


resize : { cols : Int, rows : Int } -> Screens -> Screens
resize new screens =
    let
        resizeScreen =
            Screen.resize screens.options (size screens) new >> Screen.extendTabStops new.cols
    in
    { screens
        | cols = new.cols
        , rows = new.rows
        , normal = resizeScreen screens.normal
        , alternate = resizeScreen screens.alternate
    }


{-| Scrolls the scroll region up by one line. The top line goes to the scrollback if the region starts
at the top of the screen.
-}
scroll : Attributes -> Bool -> Screens -> Screens
scroll erase isWrapped screens =
    let
        screen =
            current screens

        blank =
            Line.make screens.cols erase |> Line.setWrapped isWrapped

        bottom =
            screen.ybase + screen.scrollBottom

        addLine =
            if bottom /= screen.lines.length - 1 then
                CircularList.insert (bottom + 1) blank

            else if CircularList.isFull screen.lines then
                CircularList.recycle blank

            else
                CircularList.push blank

        shiftRegion lines =
            lines
                |> CircularList.shiftDown (screen.ybase + screen.scrollTop + 1) (screen.scrollBottom - screen.scrollTop)
                |> CircularList.set bottom blank

        scrolled =
            if screen.scrollTop /= 0 then
                { screen | lines = shiftRegion screen.lines }

            else if CircularList.isFull screen.lines then
                Screen.change addLine screen

            else
                Screen.change addLine { screen | ybase = screen.ybase + 1 }
    in
    update (always { scrolled | ydisp = scrolled.ybase }) screens



-- LINKS


{-| Where the rows of links are. A link has them in the order in which they were marked: while the
alternate screen has any, the normal one gets no new ones.
-}
markers : Screens -> List Markers
markers screens =
    [ screens.links.detached, screens.normal.markers, screens.alternate.markers ]


linkRows : Int -> Screens -> List Int
linkRows id screens =
    List.concatMap (Links.rowsOf id) (markers screens)


{-| Every link that is still on a row, with its URI and rows, in the order of creation.
-}
links : Screens -> List ( Int, String, List Int )
links screens =
    markers screens
        |> List.foldl (Links.uris >> Dict.union) Dict.empty
        |> Dict.toList
        |> List.map (\( id, uri ) -> ( id, uri, linkRows id screens ))


{-| Marks the cursor's row as part of a link, unless it already is or the link is gone.
-}
markLink : Int -> Screens -> Screens
markLink id screens =
    case List.head (List.filterMap (Dict.get id) (markers screens)) of
        Just { uri } ->
            if List.member (Screen.row (current screens)) (linkRows id screens) then
                screens

            else
                update (Screen.addMarker id uri) screens

        Nothing ->
            screens


{-| Registers a link on the cursor's row and returns its id; a link with a known name and URI is
reused.
-}
registerLink : Maybe String -> String -> Screens -> ( Int, Screens )
registerLink name uri screens =
    let
        ( newId, registered ) =
            Links.register name uri screens.links

        new =
            ( newId, update (Screen.addMarker newId uri) { screens | links = registered } )
    in
    case Links.knownId name uri screens.links of
        Just id ->
            if List.isEmpty (linkRows id screens) then
                new

            else
                ( id, markLink id screens )

        Nothing ->
            new
