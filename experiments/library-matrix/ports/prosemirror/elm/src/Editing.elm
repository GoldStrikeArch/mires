module Editing exposing (Session, Tally, edits, start)

{-| The random edits of an author.
-}

import Array exposing (Array)
import Author exposing (Author, Direction(..), Entry)
import Commands exposing (Choice, Command(..))
import Error exposing (Error)
import Hash
import Kit exposing (Kit)
import Model exposing (Node)
import Random exposing (Generator, Seeds)
import Transform


{-| What all edits share.
-}
type alias Session =
    { kit : Kit
    , seeds : Seeds
    , hash : Int
    , tallies : Array Tally
    , rejections : Array String
    }


{-| How the edits of one operation ended.
-}
type alias Tally =
    { applied : Int, idle : Int, rejected : Int }


type Operation
    = Run Command
    | Undo
    | Redo


{-| The operations with their weights, in percent.
-}
operations : List ( Int, Operation )
operations =
    [ ( 26, Run TypeText )
    , ( 12, Run Backspace )
    , ( 6, Run DeleteRange )
    , ( 10, Run ToggleMark )
    , ( 8, Run Split )
    , ( 6, Run Join )
    , ( 5, Run Wrap )
    , ( 5, Run Lift )
    , ( 5, Run SetBlockType )
    , ( 5, Run Paste )
    , ( 3, Run InsertNode )
    , ( 3, Run SetAttrs )
    , ( 1, Run ToggleNodeMark )
    , ( 1, Run Move )
    , ( 2, Run Raw )
    , ( 1, Undo )
    , ( 1, Redo )
    ]


start : Kit -> Seeds -> Session
start kit seeds =
    { kit = kit
    , seeds = seeds
    , hash = 0
    , tallies = Array.repeat (List.length operations) { applied = 0, idle = 0, rejected = 0 }
    , rejections = Array.empty
    }


{-| Picks the operation for a number below 100, and its place in the list.
-}
pickOperation : Int -> ( Int, Operation )
pickOperation roll =
    let
        search index remaining rest =
            case rest of
                ( weight, operation ) :: others ->
                    if remaining < weight then
                        ( index, operation )

                    else
                        search (index + 1) (remaining - weight) others

                [] ->
                    ( index, Redo )
    in
    search 0 roll operations


edits : Int -> ( Author, Session ) -> ( Author, Session )
edits count state =
    if count <= 0 then
        state

    else
        edits (count - 1) (edit state)


edit : ( Author, Session ) -> ( Author, Session )
edit ( author, session ) =
    let
        ( rolled, seeds ) =
            Random.below 100 session.seeds

        ( index, operation ) =
            pickOperation (Result.withDefault 0 rolled)

        ( result, nextSeeds ) =
            (choose author |> Random.andThen (perform session author operation)) seeds

        tally count =
            Maybe.withDefault session.tallies
                (Maybe.map (\found -> Array.set index (count found) session.tallies) (Array.get index session.tallies))
    in
    case result of
        Ok (Applied edited hash) ->
            ( edited
            , { session | seeds = nextSeeds, hash = hash, tallies = tally (\t -> { t | applied = t.applied + 1 }) }
            )

        Ok (Idle edited hash) ->
            ( edited
            , { session | seeds = nextSeeds, hash = hash, tallies = tally (\t -> { t | idle = t.idle + 1 }) }
            )

        Err error ->
            ( author
            , { session
                | seeds = nextSeeds
                , hash = Hash.text (Error.message error) session.hash
                , tallies = tally (\t -> { t | rejected = t.rejected + 1 })
                , rejections = Array.push (Error.message error) session.rejections
              }
            )


{-| Chooses a position close to the cursor, or anywhere, and one that is at most 24 after it.
-}
choose : Author -> Generator Choice
choose { doc, cursor } =
    let
        range jump at span =
            (if jump < 0.2 then
                Commands.anywhere doc at

             else
                Commands.settle doc (clamp 0 (Model.content doc).size (cursor + floor (at * 41) - 20))
            )
                |> Result.andThen
                    (\from -> Result.map (Tuple.pair from) (Commands.after doc from (span * span * 24)))

        create ( from, to ) span far pick =
            { from = from, to = to, span = span, far = far, pick = pick }
    in
    Random.float
        |> Random.andThen
            (\jump ->
                Random.map2 Tuple.pair Random.float Random.float
                    |> Random.andThen
                        (\( at, span ) ->
                            Random.map2 (\far pick range_ -> create range_ span far pick) Random.float (Random.below 0x00010000)
                                |> Random.andThen (\withRange -> Random.map withRange (Random.fromResult (range jump at span)))
                        )
            )


{-| The author after an edit, and the hash. An idle undo still moves the cursor.
-}
type Outcome
    = Applied Author Int
    | Idle Author Int


perform : Session -> Author -> Operation -> Choice -> Generator Outcome
perform { kit, hash } author operation choice =
    case operation of
        Run command ->
            Commands.run kit command choice (Transform.fromDoc kit.schema author.doc)
                |> Random.andThen
                    (\tr ->
                        if Transform.docChanged tr then
                            Author.commit choice.from tr hash author
                                |> Result.map
                                    (\( edited, entries, newHash ) ->
                                        Applied { edited | done = Array.append edited.done entries, undone = Array.empty } newHash
                                    )
                                |> Random.fromResult

                        else
                            Random.succeed (Idle author hash)
                    )

        Undo ->
            Random.fromResult
                (travel kit Backward author.done choice hash author
                    |> Result.map
                        (moved (\taken left edited -> { edited | done = left, undone = Array.append edited.undone taken }))
                )

        Redo ->
            Random.fromResult
                (travel kit Forward author.undone choice hash author
                    |> Result.map
                        (moved (\taken left edited -> { edited | undone = left, done = Array.append edited.done taken }))
                )


type alias Travel =
    { taken : Array Entry, left : Array Entry, author : Author, hash : Int }


{-| Undoes or redoes up to 16 entries of a history.
-}
travel : Kit -> Direction -> Array Entry -> Choice -> Int -> Author -> Result Error Travel
travel kit direction history { from, pick } hash author =
    let
        count =
            1 + modBy 16 pick

        taken =
            Author.latest count history
    in
    Transform.fromDoc kit.schema author.doc
        |> Author.replay direction taken
        |> Result.andThen (\tr -> Author.commit from tr hash author)
        |> Result.map
            (\( edited, _, newHash ) ->
                { taken = taken, left = Array.slice 0 (Array.length history - Array.length taken) history, author = edited, hash = newHash }
            )


{-| Moves the entries from one history to the other.
-}
moved : (Array Entry -> Array Entry -> Author -> Author) -> Travel -> Outcome
moved update { taken, left, author, hash } =
    if Array.isEmpty taken then
        Idle author hash

    else
        Applied (update taken left author) hash
