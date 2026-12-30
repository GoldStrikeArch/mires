module Program exposing (Input, Output, run)

{-| The seeded session of libraries/prosemirror/program.mjs: an author's random edits, a long undo and redo
run, and rounds of collaborative editing.
-}

import Array exposing (Array)
import Arrays
import Author exposing (Author, Direction(..))
import Collaboration exposing (Round)
import Compiler
import Content
import Editing exposing (Session, Tally)
import Error exposing (Error)
import Json
import Kit exposing (Kit)
import Model exposing (Node)
import Probes
import Random
import Step exposing (Step)
import Summary exposing (Difference, Summary)
import Transform


type alias Input =
    { seed : Int
    , salt : Int
    , blocks : Int
    , edits : Int
    , undo : Int
    , rounds : Int
    , burst : Int
    , expressions : Array String
    , probe : Bool
    , detail : Bool
    }


type alias Output =
    { expressions : Array String
    , probes : List String
    , phases : List Summary
    , operations : Array Tally
    , steps : { log : Int, done : Int, undone : Int }
    , differences : List (Maybe Difference)
    , restored : List Bool
    , rounds : Array Round
    , hash : Int
    , start : Node
    , history : Array Step
    , rejections : Array String
    , edited : Node
    , middle : Node
    , shared : Node
    }


{-| Fails only for a bug in the library, as all errors that input can cause are part of the output.
-}
run : Input -> Result Error Output
run input =
    Kit.build |> Result.andThen (runWith input)


runWith : Input -> Kit -> Result Error Output
runWith input kit =
    let
        ( document, seeds ) =
            Content.document kit input.blocks (Random.initialSeeds input.seed input.salt)
    in
    document |> Result.andThen (\start -> edit input start (Editing.start kit seeds))


edit : Input -> Node -> Session -> Result Error Output
edit input start session =
    let
        ( author, edited ) =
            Editing.edits input.edits ( Author.open start, session )

        undone =
            Author.latest input.undo author.done
    in
    Transform.fromDoc session.kit.schema author.doc
        |> Author.replay Backward undone
        |> Result.andThen
            (\undo ->
                Author.replay Forward (Arrays.reverse undone) undo
                    |> Result.andThen
                        (\redo ->
                            collaborate input.rounds input.burst redo.doc ( Array.empty, edited )
                                |> Result.andThen
                                    (finish input
                                        { start = start
                                        , author = author
                                        , undone = Array.length undone
                                        , middle = undo.doc
                                        , redone = redo.doc
                                        }
                                    )
                        )
            )


{-| Runs the rounds one after the other, each on the document that the one before it ended with.
-}
collaborate : Int -> Int -> Node -> ( Array Round, Session ) -> Result Error ( Array Round, Session )
collaborate count burst shared ( rounds, session ) =
    if count <= 0 then
        Ok ( rounds, session )

    else
        Collaboration.collaborate burst shared session
            |> Result.andThen
                (\( round, next ) -> collaborate (count - 1) burst round.doc ( Array.push round rounds, next ))


type alias Documents =
    { start : Node, author : Author, undone : Int, middle : Node, redone : Node }


finish : Input -> Documents -> ( Array Round, Session ) -> Result Error Output
finish input { start, author, undone, middle, redone } ( rounds, session ) =
    let
        kit =
            session.kit

        edited =
            author.doc

        shared =
            Array.foldl (\round _ -> round.doc) redone rounds

        create phases probes saved =
            { expressions = Array.map (describeExpression kit) input.expressions
            , probes = probes
            , phases = phases
            , operations = session.tallies
            , steps = { log = Array.length author.log, done = Array.length author.done, undone = undone }
            , differences =
                [ Summary.difference start edited
                , Summary.difference edited middle
                , Summary.difference edited shared
                ]
            , restored = [ saved == edited, redone == edited ]
            , rounds = rounds
            , hash = session.hash
            , start = start
            , history = Collaboration.compress (Array.map .step author.log)
            , rejections = session.rejections
            , edited = edited
            , middle = middle
            , shared = shared
            }
    in
    Result.map3 create
        (Result.map3 (\first second third -> [ first, second, third ])
            (Summary.summarize kit.schema start)
            (Summary.summarize kit.schema edited)
            (Summary.summarize kit.schema middle)
        )
        (if input.probe then
            Probes.probe kit start

         else
            Ok []
        )
        (Json.decodeNode kit.schema (Json.encodeNode edited))


describeExpression : Kit -> String -> String
describeExpression kit source =
    case Compiler.describe kit.schema.nodeTypes source of
        Ok text ->
            text

        Err error ->
            Error.message error
