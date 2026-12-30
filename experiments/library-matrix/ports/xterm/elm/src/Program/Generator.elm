module Program.Generator exposing (frame, log, long, unicode, words)

{-| Realistic terminal output, one operation at a time.
-}

import Program.Output exposing (Output, append, ascii, below, csi, csi2, number, pick, repeat)
import Program.Vocabulary exposing (keys, levels, phrases, unicodeWords)


words : Int -> Output -> Output
words count =
    pick phrases append >> repeat (count - 1) (ascii " " >> pick phrases append)


{-| Leaves the alternate screen before anything that belongs to the shell.
-}
shell : Output -> Output
shell out =
    if out.fullScreen then
        { out | fullScreen = False }
            |> ascii "\u{001B}[?25h\u{001B}[?1049l\u{001B}[23;0;0t\u{001B}[?1002l"
            |> ascii "\u{001B}[?1006l\u{001B}[?2004l\u{001B}[?1l\u{001B}>"

    else
        out


{-| Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
-}
log : Output -> Output
log =
    shell >> repeat 8 logLine


{-| A random number below a limit, written with an offset.
-}
randomNumber : Int -> Int -> Output -> Output
randomNumber offset limit =
    below limit (\value -> number (offset + value))


{-| The same as the parameter of a control sequence.
-}
randomCsi : Int -> Int -> String -> Output -> Output
randomCsi offset limit end =
    below limit (\value -> csi (offset + value) end)


logLine : Output -> Output
logLine =
    ascii "\u{001B}[90m2026-01-"
        >> randomNumber 10 20
        >> ascii "T"
        >> randomNumber 10 14
        >> ascii ":"
        >> randomNumber 10 50
        >> ascii "Z\u{001B}[39m "
        >> pick levels (\{ name, color } -> csi2 1 color "m" >> ascii name)
        >> ascii "\u{001B}[0m "
        >> csi2 38 5 ";"
        >> randomNumber 0 256
        >> ascii "m"
        >> pick phrases append
        >> ascii "\u{001B}[m "
        >> below 4 (\more -> words (1 + more))
        >> below 8 lineEnd
        >> ascii "\u{000D}\n"


lineEnd : Int -> Output -> Output
lineEnd kind =
    case kind of
        0 ->
            hyperlink

        1 ->
            repeat 3 progress

        _ ->
            below 3 (\count -> repeat count field)


hyperlink : Output -> Output
hyperlink =
    ascii " \u{001B}]8;id="
        >> randomNumber 0 20
        >> ascii ";https://example.test/"
        >> pick phrases append
        >> ascii "\u{001B}\\\u{001B}[4mopen\u{001B}[24m\u{001B}]8;;\u{001B}\\"


progress : Output -> Output
progress =
    ascii "\u{000D}\u{001B}[K\u{001B}[32m["
        >> randomCsi 1 20 "C"
        >> ascii "] "
        >> randomNumber 0 100
        >> ascii "%\u{001B}[0m"


field : Output -> Output
field =
    ascii " \u{001B}[3;38;2;"
        >> randomNumber 0 256
        >> ascii ";"
        >> randomNumber 0 256
        >> ascii ";"
        >> randomNumber 0 256
        >> ascii "m"
        >> pick keys append
        >> ascii "\u{001B}[23;39m="
        >> randomNumber 0 100000


{-| One frame of a full-screen program: borders in the line-drawing charset, cursor addressing, repeated
characters, a scroll region, inserted and deleted lines and characters.
-}
frame : { a | cols : Int, rows : Int } -> Output -> Output
frame { cols, rows } =
    enterFullScreen
        >> ascii "\u{001B}[?2026h\u{001B}[?25l\u{001B}[H\u{001B}[7m "
        >> words 2
        >> ascii "\u{001B}[K\u{001B}[0m\u{001B}[2;1H\u{001B}(0lq"
        >> csi (max (cols - 3) 1) "bk\u{001B}(B"
        >> (\out -> List.foldl (tableRow cols) out (List.range 3 (rows - 2)))
        >> scrollRegion rows
        >> csi2 (max (rows - 1) 1) 1 "H\u{001B}7"
        >> words 1
        >> ascii "\u{001B}8\u{001B}[4h> \u{001B}[4l"
        >> randomCsi 1 4 "@"
        >> randomCsi 1 4 "P"
        >> csi2 rows 1 "H\u{001B}[48;2;"
        >> randomNumber 0 256
        >> ascii ";40;80;97m\t"
        >> words 1
        >> ascii "\u{001B}[K\u{001B}[m\u{001B}[?2026l"


enterFullScreen : Output -> Output
enterFullScreen out =
    if out.fullScreen then
        out

    else
        { out | fullScreen = True }
            |> ascii "\u{001B}[?1049h\u{001B}[22;0;0t\u{001B}[?1h\u{001B}="
            |> ascii "\u{001B}[?2004h\u{001B}[?1002h\u{001B}[?1006h\u{001B}]2;"
            |> pick phrases append
            |> ascii " - monitor\u{0007}"


tableRow : Int -> Int -> Output -> Output
tableRow cols row =
    csi2 row 1 "H\u{001B}(0x\u{001B}(B"
        >> csi2 38 5 ";"
        >> randomNumber 0 256
        >> ascii "m"
        >> randomNumber 1000 60000
        >> ascii "\u{001B}[39m"
        >> csi 12 "G"
        >> pick phrases append
        >> csi 4 "X"
        >> randomCsi 2 6 "C"
        >> csi2 48 5 ";"
        >> randomNumber 16 216
        >> ascii "m "
        >> randomCsi 1 12 "b\u{001B}[49m "
        >> below 2 (\more -> words (1 + more))
        >> ascii "\u{001B}[K"
        >> csi2 row cols "H\u{001B}(0x\u{001B}(B"


scrollRegion : Int -> Output -> Output
scrollRegion rows =
    if rows > 6 then
        csi2 4 (rows - 2) "r"
            >> csi2 (rows - 2) 2 "H\n"
            >> words 1
            >> csi2 5 3 "H"
            >> randomCsi 1 2 "M"
            >> randomCsi 1 2 "L"
            >> words 1
            >> ascii "\u{001B}[4;1H\u{001B}M\u{001B}[r"

    else
        identity


{-| Three lines of mixed scripts with extended underline attributes.
-}
unicode : Output -> Output
unicode =
    shell >> repeat 3 unicodeLine


unicodeLine : Output -> Output
unicodeLine =
    below 4 underline
        >> below 20 (\more -> repeat (6 + more) unicodeWord)
        >> ascii "\u{001B}[0m\u{000D}\n"


underline : Int -> Output -> Output
underline kind =
    case kind of
        0 ->
            csi 4 ":3;58:5:" >> randomNumber 0 256 >> ascii "m"

        1 ->
            ascii "\u{001B}[9;53;58:2::" >> randomNumber 0 256 >> ascii ":20:30m"

        _ ->
            identity


unicodeWord : Output -> Output
unicodeWord =
    pick unicodeWords append
        >> below 3
            (\space ->
                if space > 0 then
                    ascii " "

                else
                    identity
            )


{-| One logical line that wraps over many rows, plain or with wide characters.
-}
long : Output -> Output
long =
    shell
        >> below 3 (\wide -> below 40 (\more -> repeat (10 + more) (longWord (wide == 0))))
        >> ascii "\u{000D}\n"


longWord : Bool -> Output -> Output
longWord isWide =
    if isWide then
        below 4
            (\kind ->
                pick
                    (if kind == 0 then
                        unicodeWords

                     else
                        phrases
                    )
                    append
            )
            >> ascii " "

    else
        pick phrases append >> ascii " "
