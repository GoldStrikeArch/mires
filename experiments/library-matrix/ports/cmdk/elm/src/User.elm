module User exposing (Action(..), Modifier(..), Pointing(..), Settings, User, View, act, normaliseIds, start)

{-| The user of program.mjs, who types, presses keys, clicks and edits the commands.
-}

import Array exposing (Array)
import Catalog exposing (Catalog, Command, Generation)
import Dict exposing (Dict)
import Random32 as Random exposing (Seed)


type alias Settings =
    { seed : Int
    , salt : Int
    , commands : Int
    , groups : Int
    , generator : Catalog.Settings
    , filtering : Bool
    , recall : Int
    , length : Int
    }


type alias User =
    { settings : Settings
    , seed : Seed -- decides what to click and to edit
    , generation : Generation -- decides what the commands and the typed texts are
    , catalog : Catalog
    , filtering : Bool
    , target : List Char -- the characters the user is still going to type
    }


{-| What the user sees: the typed text and the number of items.
-}
type alias View =
    { typed : String, items : Int }


type Action
    = Edit Int String -- replaces the text from a place on
    | Press String (Maybe Modifier)
    | Point Pointing Int
    | ChangeCatalog Catalog
    | SetFiltering Bool
    | DoNothing


type Modifier
    = Ctrl
    | Alt
    | Meta
    | Composing


type Pointing
    = Hover
    | Click


start : Settings -> User
start settings =
    let
        ( catalog, generation ) =
            Catalog.start settings.generator (Random.seed (settings.seed + settings.salt))
                |> Catalog.newCatalog settings.commands settings.groups
    in
    { settings = settings
    , seed = Random.seed settings.seed
    , generation = generation
    , catalog = catalog
    , filtering = settings.filtering
    , target = []
    }


act : String -> View -> User -> ( Action, User )
act op view user =
    case op of
        "type" ->
            typeNext view user

        "typo" ->
            let
                ( index, next ) =
                    pick (String.length typos) user
            in
            ( append view (String.slice index (index + 1) typos), next )

        "back" ->
            ( Edit (String.length (dropLastCharacter view.typed)) "", user )

        "clear" ->
            ( Edit 0 "", { user | target = [] } )

        "paste" ->
            let
                ( target, next ) =
                    chooseTarget user
            in
            ( Edit 0 (String.fromList target), { next | target = [] } )

        "down" ->
            ( Press "ArrowDown" Nothing, user )

        "up" ->
            ( Press "ArrowUp" Nothing, user )

        "ctrl-n" ->
            ( Press "n" (Just Ctrl), user )

        "ctrl-p" ->
            ( Press "p" (Just Ctrl), user )

        "ctrl-j" ->
            ( Press "j" (Just Ctrl), user )

        "ctrl-k" ->
            ( Press "k" (Just Ctrl), user )

        "alt-down" ->
            ( Press "ArrowDown" (Just Alt), user )

        "alt-up" ->
            ( Press "ArrowUp" (Just Alt), user )

        "meta-down" ->
            ( Press "ArrowDown" (Just Meta), user )

        "meta-up" ->
            ( Press "ArrowUp" (Just Meta), user )

        "home" ->
            ( Press "Home" Nothing, user )

        "end" ->
            ( Press "End" Nothing, user )

        "enter" ->
            ( Press "Enter" Nothing, user )

        "compose" ->
            ( Press "Enter" (Just Composing), user )

        "letter" ->
            ( Press "n" Nothing, user )

        "hover" ->
            point Hover view user

        "click" ->
            point Click view user

        "filtering" ->
            ( SetFiltering (not user.filtering), { user | filtering = not user.filtering } )

        _ ->
            edit op user



-- TYPING


typos : String
typos =
    "etaoinshrdlu-_ .é"


append : View -> String -> Action
append { typed } text =
    Edit (String.length typed) text


typeNext : View -> User -> ( Action, User )
typeNext view user =
    case user.target of
        character :: target ->
            ( append view (String.fromChar character), { user | target = target } )

        [] ->
            case chooseTarget user of
                ( character :: target, next ) ->
                    ( append view (String.fromChar character), { next | target = target } )

                ( [], next ) ->
                    ( DoNothing, next )


{-| `String.dropRight` would leave half of a character outside the basic plane.
-}
dropLastCharacter : String -> String
dropLastCharacter text =
    let
        characters =
            String.toList text
    in
    String.fromList (List.take (List.length characters - 1) characters)


{-| Some of the characters of a command's name, in order: what a user remembers of it.
-}
chooseTarget : User -> ( List Char, User )
chooseTarget user =
    let
        commands =
            Array.fromList (Catalog.commands user.catalog)

        ( index, chosen ) =
            pick (Array.length commands) user
    in
    case Array.get index commands of
        Nothing ->
            ( [ '?' ], user )

        Just { name } ->
            let
                ( keepsCase, cased ) =
                    pick 4 chosen

                text =
                    if keepsCase == 0 then
                        name

                    else
                        String.toLower name

                remember character ( kept, current ) =
                    let
                        ( chance, next ) =
                            pick 100 current
                    in
                    ( if chance < user.settings.recall then
                        character :: kept

                      else
                        kept
                    , next
                    )
            in
            case String.foldl remember ( [], cased ) text of
                ( [], next ) ->
                    ( [ 'e' ], next )

                ( kept, next ) ->
                    ( List.take user.settings.length (List.reverse kept), next )



-- CHOICES


{-| A number for the content.
-}
pick : Int -> User -> ( Int, User )
pick count user =
    let
        generation =
            user.generation

        ( value, seed ) =
            Random.int count generation.seed
    in
    ( value, { user | generation = { generation | seed = seed } } )


{-| A number for an action.
-}
choose : Int -> User -> ( Int, User )
choose count user =
    let
        ( value, seed ) =
            Random.int count user.seed
    in
    ( value, { user | seed = seed } )


point : Pointing -> View -> User -> ( Action, User )
point pointing { items } user =
    if items == 0 then
        ( DoNothing, user )

    else
        Tuple.mapFirst (Point pointing) (choose (min items 40) user)



-- EDITING THE COMMANDS


edit : String -> User -> ( Action, User )
edit op user =
    case op of
        "add" ->
            let
                ( command, next ) =
                    generate Catalog.newCommand user
            in
            withRandomPlace (\place -> change (Catalog.withCommand place command)) next

        "remove" ->
            withRandomCommand (\{ id } -> change (Catalog.withoutCommand id)) user

        "regroup" ->
            withRandomCommand
                (\command ->
                    withRandomPlace
                        (\place -> change (Catalog.withoutCommand command.id >> Catalog.withCommand place command))
                )
                user

        "rename" ->
            withRandomCommand
                (\command current ->
                    let
                        ( name, next ) =
                            generate Catalog.newName current
                    in
                    change (Catalog.replaceCommand { command | name = name }) next
                )
                user

        "disable" ->
            withRandomCommand
                (\command -> change (Catalog.replaceCommand { command | disabled = not command.disabled }))
                user

        "add-group" ->
            let
                ( group, next ) =
                    generate (Catalog.newGroup 2) user
            in
            change (Catalog.withGroup group) next

        "drop-group" ->
            withRandom .groups (\{ id } -> change (Catalog.withoutGroup id)) user

        _ ->
            ( DoNothing, user )


generate : (Generation -> ( a, Generation )) -> User -> ( a, User )
generate create user =
    let
        ( value, generation ) =
            create user.generation
    in
    ( value, { user | generation = generation } )


change : (Catalog -> Catalog) -> User -> ( Action, User )
change update user =
    let
        catalog =
            update user.catalog
    in
    ( ChangeCatalog catalog, { user | catalog = catalog } )


withRandom : (Catalog -> List a) -> (a -> User -> ( Action, User )) -> User -> ( Action, User )
withRandom list use user =
    let
        values =
            Array.fromList (list user.catalog)

        ( index, next ) =
            choose (Array.length values) user
    in
    case Array.get index values of
        Just value ->
            use value next

        Nothing ->
            ( DoNothing, user )


withRandomCommand : (Command -> User -> ( Action, User )) -> User -> ( Action, User )
withRandomCommand =
    withRandom Catalog.commands


withRandomPlace : (Int -> User -> ( Action, User )) -> User -> ( Action, User )
withRandomPlace use user =
    let
        ( place, next ) =
            choose (List.length user.catalog.groups + 1) user
    in
    use place next



-- OUTPUT


{-| React's ids count up for the lifetime of the page: number them by first appearance.
-}
normaliseIds : String -> String
normaliseIds html =
    case String.split "radix-_r_" html of
        head :: parts ->
            head ++ String.concat (List.reverse (Tuple.first (List.foldl numberId ( [], Dict.empty ) parts)))

        [] ->
            html


numberId : String -> ( List String, Dict String Int ) -> ( List String, Dict String Int )
numberId part ( done, seen ) =
    case String.split "_" part of
        id :: rest ->
            let
                number =
                    Maybe.withDefault (Dict.size seen) (Dict.get id seen)
            in
            ( ("#" ++ String.fromInt number ++ String.join "_" rest) :: done, Dict.insert id number seen )

        [] ->
            ( part :: done, seen )
