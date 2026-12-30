module Catalog exposing
    ( Catalog, Command, Group, HeadingStyle(..), Kind(..), Generation, Settings
    , commands, withCommand, withoutCommand, replaceCommand, withGroup, withoutGroup
    , start, newCatalog, newCommand, newGroup, newName
    )

{-| The commands of the palette and their generator.
-}

import Array exposing (Array)
import Random32 as Random exposing (Generator)


type Kind
    = TextChild
    | ExplicitValue
    | ElementChild


type HeadingStyle
    = Missing
    | Element
    | Title


type alias Command =
    { id : String
    , name : String
    , kind : Kind
    , keywords : List String
    , shortcut : String
    , disabled : Bool
    }


type alias Group =
    { id : String
    , title : String
    , style : HeadingStyle
    , pinned : Bool
    , commands : List Command
    }


type alias Catalog =
    { loose : List Command
    , groups : List Group
    }


commands : Catalog -> List Command
commands { loose, groups } =
    loose ++ List.concatMap .commands groups


{-| Changes the list that has the command. The other groups stay the same records.
-}
change : String -> (List Command -> List Command) -> Catalog -> Catalog
change id update { loose, groups } =
    let
        updateIfThere list =
            if List.any (\command -> command.id == id) list then
                Just (update list)

            else
                Nothing

        updateGroup group =
            updateIfThere group.commands
                |> Maybe.map (\list -> { group | commands = list })
                |> Maybe.withDefault group
    in
    { loose = Maybe.withDefault loose (updateIfThere loose), groups = List.map updateGroup groups }


withoutCommand : String -> Catalog -> Catalog
withoutCommand id =
    change id (List.filter (\command -> command.id /= id))


replaceCommand : Command -> Catalog -> Catalog
replaceCommand next =
    change next.id
        (List.map
            (\command ->
                if command.id == next.id then
                    next

                else
                    command
            )
        )


{-| Place 0 is the list outside the groups, place n the n-th group.
-}
withCommand : Int -> Command -> Catalog -> Catalog
withCommand place command catalog =
    if place == 0 then
        { catalog | loose = catalog.loose ++ [ command ] }

    else
        let
            add n group =
                if n == place - 1 then
                    { group | commands = group.commands ++ [ command ] }

                else
                    group
        in
        { catalog | groups = List.indexedMap add catalog.groups }


withGroup : Group -> Catalog -> Catalog
withGroup group catalog =
    { catalog | groups = catalog.groups ++ [ group ] }


withoutGroup : String -> Catalog -> Catalog
withoutGroup id catalog =
    { catalog | groups = List.filter (\group -> group.id /= id) catalog.groups }



-- GENERATOR


type alias Settings =
    { distinct : Int
    , disabledShare : Int
    , blank : Bool
    , pinned : Bool
    }


{-| The random numbers and the numbers of the next command and group.
-}
type alias Generation =
    { settings : Settings
    , seed : Random.Seed
    , nextCommand : Int
    , nextGroup : Int
    }


start : Settings -> Random.Seed -> Generation
start settings seed =
    { settings = settings, seed = seed, nextCommand = 0, nextGroup = 0 }


choose : a -> Array a -> Generator a
choose default values =
    Random.map (\index -> Maybe.withDefault default (Array.get index values)) (Random.int (Array.length values))


chooseText : Array String -> Generator String
chooseText =
    choose ""


nameFor : Settings -> Int -> Generator String
nameFor { distinct } n =
    Random.constant (\verb noun -> verb ++ " " ++ noun ++ " " ++ String.fromInt (modBy distinct n))
        |> Random.andMap (chooseText verbs)
        |> Random.andMap (chooseText nouns)


command_ : Settings -> Int -> Generator Command
command_ settings n =
    let
        create kind name texts letter share =
            { id = "c" ++ String.fromInt n
            , name = name
            , kind = kind
            , keywords = texts
            , shortcut = "Ctrl+" ++ String.fromChar (Char.fromCode (Char.toCode 'A' + letter))
            , disabled = share < settings.disabledShare
            }
    in
    Random.constant create
        |> Random.andMap (choose TextChild (Array.fromList [ TextChild, ExplicitValue, ElementChild ]))
        |> Random.andMap (Random.when (not settings.blank || n > 0) "" (nameFor settings n))
        |> Random.andMap (Random.int 4 |> Random.andThen (\count -> Random.list count (chooseText keywords)))
        |> Random.andMap (Random.int 26)
        |> Random.andMap (Random.int 100)


newCommand : Generation -> ( Command, Generation )
newCommand generation =
    let
        ( command, seed ) =
            command_ generation.settings generation.nextCommand generation.seed
    in
    ( command, { generation | seed = seed, nextCommand = generation.nextCommand + 1 } )


newName : Generation -> ( String, Generation )
newName generation =
    let
        ( name, seed ) =
            nameFor generation.settings generation.nextCommand generation.seed
    in
    ( name, { generation | seed = seed, nextCommand = generation.nextCommand + 1 } )


newGroup : Int -> Generation -> ( Group, Generation )
newGroup size generation =
    let
        n =
            generation.nextGroup

        ( heading, seed ) =
            chooseText headings generation.seed

        ( list, next ) =
            repeat size newCommand { generation | seed = seed, nextGroup = n + 1 }
    in
    ( { id = "g" ++ String.fromInt n
      , title = heading ++ " " ++ String.fromInt n
      , style =
            case modBy 4 n of
                3 ->
                    Missing

                1 ->
                    Element

                _ ->
                    Title
      , pinned = generation.settings.pinned && n == 0
      , commands = list
      }
    , next
    )


newCatalog : Int -> Int -> Generation -> ( Catalog, Generation )
newCatalog count groupCount generation =
    let
        share =
            count // (groupCount + 1)

        ( loose, afterLoose ) =
            repeat (count - share * groupCount) newCommand generation

        ( groups, next ) =
            repeat groupCount (newGroup share) afterLoose
    in
    ( { loose = loose, groups = groups }, next )


repeat : Int -> (Generation -> ( a, Generation )) -> Generation -> ( List a, Generation )
repeat count create generation =
    repeatHelp count create ( [], generation )


repeatHelp : Int -> (Generation -> ( a, Generation )) -> ( List a, Generation ) -> ( List a, Generation )
repeatHelp count create ( values, generation ) =
    if count <= 0 then
        ( List.reverse values, generation )

    else
        repeatHelp (count - 1) create (Tuple.mapFirst (\value -> value :: values) (create generation))


verbs : Array String
verbs =
    Array.fromList
        [ "Open", "Close", "Toggle", "New", "Copy", "Find in", "Go to", "Öffnen", "切り替え", "Créer", "Re-run", "Показать" ]


nouns : Array String
nouns =
    Array.fromList
        [ "File"
        , "Folder"
        , "Terminal"
        , "Settings"
        , "Color Theme"
        , "Größe"
        , "設定"
        , "Emoji 😀 Picker"
        , "Git: Commit"
        , "user_name"
        , "C++ Snippet"
        , "İstanbul Office"
        , "src/lib.rs"
        , "Keyboard (All)"
        , "Café \"Menu\""
        , "Split & Join"
        ]


keywords : Array String
keywords =
    Array.fromList
        [ "edit", "view", "window", "version control", "New File", "größe", "設定", "search_all", "two-way", " padded " ]


headings : Array String
headings =
    Array.fromList [ "Files", "Ansicht", "ヘルプ", "Git & More", "Settings" ]
