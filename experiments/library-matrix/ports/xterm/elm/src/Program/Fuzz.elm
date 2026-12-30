module Program.Fuzz exposing (fuzz)

{-| The random part of the corpus: any sequence, valid or not.
-}

import Array exposing (Array)
import Program.Bytes exposing (Bytes, encode)
import Program.Generator as Generator
import Program.Output exposing (Output, append, ascii, below, byte, number, pick, repeat)
import Program.Vocabulary exposing (unicodeWords)


{-| Twenty random sequences, malformed ones and invalid UTF-8 included.
-}
fuzz : { a | cols : Int, rows : Int } -> Output -> Output
fuzz { cols, rows } =
    repeat 20 (below 16 (sequence { cols = cols, rows = rows }))


type alias Size =
    { cols : Int
    , rows : Int
    }


sequence : Size -> Int -> Output -> Output
sequence size kind =
    if kind < 5 then
        pick finals (control size)

    else if kind < 7 then
        rendition

    else
        case kind of
            7 ->
                pick escapes append

            8 ->
                pick controls byte

            9 ->
                pick strings append

            10 ->
                mode

            11 ->
                below 4 (\more -> repeat (more + 1) (below 256 byte))

            12 ->
                pick unicodeWords append

            _ ->
                below 2 (\more -> Generator.words (1 + more))


parameter : Size -> Int -> Output -> Output
parameter { cols, rows } kind =
    case kind of
        0 ->
            identity

        1 ->
            number 0

        2 ->
            below (cols + 3) number

        3 ->
            below (rows + 3) number

        4 ->
            number 999

        _ ->
            below 5 (\value -> number (1 + value))


separated : Int -> (Output -> Output) -> Output -> Output
separated count item =
    if count <= 0 then
        identity

    else
        item >> repeat (count - 1) (ascii ";" >> item)


control : Size -> String -> Output -> Output
control size final =
    let
        isErase =
            final == "J" || final == "?J"

        isPrefixed =
            String.length final > 1 && String.left 1 final >= "<" && String.left 1 final <= "?"

        prefixLength =
            if isPrefixed then
                1

            else
                0
    in
    -- ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
    (if isErase then
        ascii "\u{001B}[1G"

     else
        identity
    )
        >> ascii "\u{001B}["
        >> ascii (String.left prefixLength final)
        >> (if isErase || final == "K" || final == "?K" || final == "g" then
                below 5 number

            else
                below 4 (\count -> separated count (below 7 (parameter size)))
           )
        >> ascii (String.dropLeft prefixLength final)


rendition : Output -> Output
rendition =
    ascii "\u{001B}["
        >> below 5 (\more -> separated (more + 1) (below 8 attribute))
        >> ascii "m"


attribute : Int -> Output -> Output
attribute kind =
    case kind of
        0 ->
            pick colors ascii

        1 ->
            ascii "4:" >> below 8 number

        2 ->
            below 20 (\value -> number (90 + value))

        _ ->
            below 60 number


mode : Output -> Output
mode =
    below 4
        (\query ->
            below 5
                (\kind ->
                    if kind == 0 then
                        ascii "\u{001B}[" >> pick ansiModes number

                    else
                        ascii "\u{001B}[?" >> pick modes number >> below 4 (secondMode (query == 0))
                )
                >> (if query == 0 then
                        ascii "$p"

                    else
                        below 2
                            (\reset ->
                                if reset == 0 then
                                    ascii "h"

                                else
                                    ascii "l"
                            )
                   )
        )


secondMode : Bool -> Int -> Output -> Output
secondMode isQuery kind =
    if kind == 0 && not isQuery then
        ascii ";" >> pick modes number

    else
        identity


ansiModes : Array Int
ansiModes =
    Array.fromList [ 2, 4, 12, 20, 99 ]


finals : Array String
finals =
    Array.fromList
        [ "@"
        , " @"
        , "A"
        , " A"
        , "B"
        , "C"
        , "D"
        , "E"
        , "F"
        , "G"
        , "H"
        , "H"
        , "I"
        , "J"
        , "?J"
        , "K"
        , "?K"
        , "L"
        , "M"
        , "P"
        , "S"
        , "T"
        , "X"
        , "Z"
        , "`"
        , "a"
        , "b"
        , "c"
        , ">c"
        , "d"
        , "e"
        , "f"
        , "g"
        , "n"
        , "?n"
        , "!p"
        , " q"
        , "r"
        , "r"
        , "s"
        , "u"
        , "t"
        , "'}"
        , "'~"
        , "\"q"
        , "y"
        , "=z"
        , "#%x"
        ]


colors : Array String
colors =
    Array.fromList
        [ "38;5;200"
        , "48;5;17"
        , "38;2;1;2;3"
        , "48;2;250;128;7"
        , "38:5:99"
        , "48:2::9:8:7"
        , "38:2:9:8:7"
        , "58:5:130"
        , "58:2::1:2:3"
        , "58;5;44"
        , "38"
        , "48;5"
        , "38;7"
        , "59"
        , "39"
        , "49"
        , "58;2;5"
        ]


modes : Array Int
modes =
    Array.fromList
        [ 1
        , 2
        , 3
        , 6
        , 6
        , 7
        , 9
        , 12
        , 25
        , 45
        , 45
        , 47
        , 66
        , 1000
        , 1002
        , 1003
        , 1004
        , 1005
        , 1006
        , 1015
        , 1016
        , 1047
        , 1048
        , 1049
        , 2004
        , 2026
        , 8
        , 67
        , 77
        ]


controls : Array Int
controls =
    Array.fromList
        [ 7
        , 8
        , 9
        , 10
        , 11
        , 12
        , 13
        , 14
        , 15
        , 0
        , 24
        , 26
        , 27
        , 127
        ]


escapes : Array Bytes
escapes =
    Array.fromList <|
        List.map encode
            [ "\u{001B}7"
            , "\u{001B}8"
            , "\u{001B}D"
            , "\u{001B}E"
            , "\u{001B}H"
            , "\u{001B}M"
            , "\u{001B}="
            , "\u{001B}>"
            , "\u{001B}c"
            , "\u{001B}n"
            , "\u{001B}o"
            , "\u{001B}|"
            , "\u{001B}}"
            , "\u{001B}~"
            , "\u{001B}%@"
            , "\u{001B}%G"
            , "\u{001B}(0"
            , "\u{001B}(B"
            , "\u{001B})0"
            , "\u{001B})A"
            , "\u{001B}*4"
            , "\u{001B}+5"
            , "\u{001B}-C"
            , "\u{001B}.R"
            , "\u{001B}/Q"
            , "\u{001B}(K"
            , "\u{001B}(Y"
            , "\u{001B}(E"
            , "\u{001B}(6"
            , "\u{001B}(Z"
            , "\u{001B}(H"
            , "\u{001B}(7"
            , "\u{001B}(="
            , "\u{001B}(<"
            , "\u{001B}#8"
            , "\u{001B}#3"
            , "\u{001B}\\"
            , "\u{001B}z"
            , "\u{009B}2C"
            , "\u{0084}"
            , "\u{0085}"
            , "\u{0088}"
            ]


strings : Array Bytes
strings =
    Array.fromList <|
        List.map encode
            [ "\u{001B}]0;both\u{0007}"
            , "\u{001B}]1;icon\u{001B}\\"
            , "\u{001B}]2;títle 端\u{0007}"
            , "\u{001B}]2;aborted\u{0018}"
            , "\u{001B}]2\u{0007}"
            , "\u{001B}]7;file://host/dir\u{0007}"
            , "\u{001B}]x;y\u{0007}"
            , "\u{001B}]8;;https://a.test\u{0007}"
            , "\u{001B}]8;id=7;https://b.test/x;y\u{0007}"
            , "\u{001B}]8;k=v:id=;https://c.test\u{0007}"
            , "\u{001B}]8;;\u{0007}"
            , "\u{001B}]8;x;\u{0007}"
            , "\u{001B}]8\u{0007}"
            , "\u{009D}2;c1\u{009C}"
            , "\u{001B}P$qm\u{001B}\\"
            , "\u{001B}P$qr\u{001B}\\"
            , "\u{001B}P$q\"q\u{001B}\\"
            , "\u{001B}P$q\"p\u{001B}\\"
            , "\u{001B}P$q q\u{001B}\\"
            , "\u{001B}P$qz\u{001B}\\"
            , "\u{001B}P$qr\u{0018}"
            , "\u{001B}P1;2|x\u{001B}\\"
            , "\u{001B}P>q\u{001B}\\"
            , "\u{001B}Pq#0é\u{009C}"
            , "\u{001B}_apc\u{001B}\\"
            , "\u{001B}^pm\u{009C}"
            , "\u{001B}Xsos\u{001B}\\"
            ]
