module Program.Program exposing (run)

{-| Drives the terminal as libraries/xterm/program.mjs drives the npm package.
-}

import Array exposing (Array)
import Input.Utf16 as Utf16
import Program.Fuzz as Fuzz
import Program.Generator as Generator
import Program.Input exposing (Encoding(..), Input, Operation(..))
import Program.Output as Output exposing (Output)
import Program.Random as Random
import Program.Session as Session exposing (Session)


{-| The session after all writes, and the final hash.
-}
run : Input -> ( Session, Int )
run input =
    let
        options =
            { scrollback = input.scrollback, reflowCursorLine = input.reflowCursorLine }

        session =
            Session.make options { cols = input.cols, rows = input.rows }
                |> script input
                |> generate input
    in
    ( session, Session.finish session )



-- SCRIPTED WRITES


{-| Strings as they are (UTF-16), or one byte per character (UTF-8 input).
-}
script : Input -> Session -> Session
script input session =
    let
        write =
            case input.encoding of
                Utf16 ->
                    Session.writeUnits

                Utf8 ->
                    Session.writeBytes

        parts =
            List.concatMap (Utf16.units >> chunksOf input.split) input.writes

        once written =
            List.foldl Session.resize (List.foldl write written parts) input.sizes
    in
    repeat input.repeat once session


repeat : Int -> (a -> a) -> a -> a
repeat count change value =
    if count <= 0 then
        value

    else
        repeat (count - 1) change (change value)


{-| Parts of `size` units; everything if `size` is 0.
-}
chunksOf : Int -> List Int -> List (List Int)
chunksOf size units =
    if List.isEmpty units then
        []

    else if size <= 0 then
        [ units ]

    else
        takeChunks size units []


takeChunks : Int -> List Int -> List (List Int) -> List (List Int)
takeChunks size units chunks =
    if List.isEmpty units then
        List.reverse chunks

    else
        takeChunks size (List.drop size units) (List.take size units :: chunks)



-- GENERATED WRITES


type alias Progress =
    { input : Input
    , step : Int
    , produced : Int

    -- The size of the next chunk.
    , size : Int
    , out : Output
    , session : Session
    }


{-| Operations in the order of the schedule until `bytes` are produced, cut into chunks of random size that ignore
sequence and character boundaries. Resizes fall between chunks, wherever the output happens to be cut.
-}
generate : Input -> Session -> Session
generate input session =
    let
        ( size, out ) =
            nextSize input (Output.make input.salt)
    in
    if List.isEmpty input.schedule then
        session

    else
        go (Array.fromList input.schedule)
            { input = input, step = 0, produced = 0, size = size, out = out, session = session }


nextSize : Input -> Output -> ( Int, Output )
nextSize input out =
    let
        ( value, seed ) =
            Random.below input.chunk out.seed
    in
    ( 1 + value, { out | seed = seed } )


go : Array Operation -> Progress -> Session
go schedule progress =
    let
        { input, out } =
            progress
    in
    if progress.produced >= input.bytes then
        if out.length > 0 then
            Session.writeBytes (Tuple.first (Output.take out)) progress.session

        else
            progress.session

    else
        let
            { screens } =
                progress.session.terminal.state

            operated =
                case Array.get (modBy (Array.length schedule) progress.step) schedule of
                    Just operation ->
                        operate operation { cols = screens.cols, rows = screens.rows } out

                    Nothing ->
                        out

            written =
                writeChunks { progress | out = operated }

            resized =
                if input.resizeEvery > 0 && modBy input.resizeEvery progress.step == input.resizeEvery - 1 then
                    resize written

                else
                    written
        in
        go schedule
            { resized
                | step = progress.step + 1
                , produced = progress.produced + operated.length - out.length
            }


operate : Operation -> { cols : Int, rows : Int } -> Output -> Output
operate operation screen =
    case operation of
        Log ->
            Generator.log

        Frame ->
            Generator.frame screen

        Unicode ->
            Generator.unicode

        Long ->
            Generator.long

        Fuzz ->
            Fuzz.fuzz screen


{-| Writes all whole chunks and leaves the rest in the output.
-}
writeChunks : Progress -> Progress
writeChunks progress =
    if progress.out.length < progress.size then
        progress

    else
        let
            ( bytes, out ) =
                Output.take progress.out
        in
        writeFrom bytes { progress | out = out }


writeFrom : List Int -> Progress -> Progress
writeFrom bytes progress =
    let
        ( chunk, rest ) =
            splitAt progress.size bytes []
    in
    case rest of
        Nothing ->
            { progress | out = Output.append chunk progress.out }

        Just others ->
            let
                ( size, out ) =
                    nextSize progress.input progress.out
            in
            writeFrom others
                { progress
                    | size = size
                    , out = out
                    , session = Session.writeBytes chunk progress.session
                }


{-| The first `count` bytes and the others, or everything if there are fewer.
-}
splitAt : Int -> List Int -> List Int -> ( List Int, Maybe (List Int) )
splitAt count bytes taken =
    if count == 0 then
        ( List.reverse taken, Just bytes )

    else
        case bytes of
            byte :: rest ->
                splitAt (count - 1) rest (byte :: taken)

            [] ->
                ( List.reverse taken, Nothing )


resize : Progress -> Progress
resize progress =
    let
        { cols, rows } =
            progress.input

        -- Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
        ( stepsOfFour, first ) =
            Random.below (cols // 4) progress.out.seed

        ( moreRows, second ) =
            Random.below (rows + 1) first

        { out } =
            progress

        size =
            { cols = 4 + 4 * (cols // 8 + stepsOfFour), rows = max (rows // 2) 1 + moreRows }
    in
    { progress | out = { out | seed = second }, session = Session.resize size progress.session }
