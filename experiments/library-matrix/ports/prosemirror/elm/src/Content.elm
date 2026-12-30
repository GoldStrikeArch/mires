module Content exposing (document, image, node, write)

{-| The random content of the session.
-}

import Array exposing (Array)
import ContentMatch
import Error exposing (Error(..))
import Fragment
import Kit exposing (Kit)
import Model exposing (Mark, Node, NodeType)
import Named
import NodeType
import Random exposing (Generator, Seeds)
import Schema
import Value exposing (Attrs, Value(..))


letters : Array String
letters =
    Array.fromList (String.split "" "etaoinshrdlucmfwypvbgkjqxzéßя語")


astral : Array String
astral =
    Array.fromList [ "😀", "🎉", "𝒳", "🦀" ]


{-| Text of the given number of characters. With `lines`, some of the spaces are newlines.
-}
write : { lines : Bool } -> Int -> Generator String
write { lines } count =
    let
        writeFrom index written seeds =
            if index == count then
                ( Ok (String.concat (List.reverse written)), seeds )

            else if modBy 6 index == 5 then
                writeFrom (index + 1)
                    ((if lines && modBy 4 index == 1 then
                        "\n"

                      else
                        " "
                     )
                        :: written
                    )
                    seeds

            else if modBy 17 (index + count) == 3 then
                writeFromAlphabet astral index written seeds

            else
                writeFromAlphabet letters index written seeds

        writeFromAlphabet alphabet index written seeds =
            let
                ( chosen, rest ) =
                    Random.letterBelow (Array.length alphabet) seeds
            in
            writeFrom (index + 1) (Maybe.withDefault "" (Array.get chosen alphabet) :: written) rest
    in
    writeFrom 0 []


text : Kit -> Array Mark -> String -> Generator Node
text kit marks string =
    Random.fromResult (Schema.text kit.schema marks string)


{-| A node with content that has to be valid.
-}
node : Kit -> NodeType -> Maybe Attrs -> Array Node -> Result Error Node
node kit type_ attrs children =
    NodeType.createChecked kit.schema attrs (Fragment.fromArray children) type_


generate : Kit -> NodeType -> Maybe Attrs -> Generator (Array Node) -> Generator Node
generate kit type_ attrs =
    Random.andThen (Random.fromResult << node kit type_ attrs)


single : a -> Array a
single item =
    Array.fromList [ item ]


someMarks : Kit -> Int -> Result Error (Array Mark)
someMarks kit n =
    case n of
        0 ->
            Ok (single kit.em)

        1 ->
            Ok (single kit.strong)

        2 ->
            Result.map (\link -> Array.fromList [ kit.strong, link ]) (Kit.link kit n)

        3 ->
            Result.map single (Kit.link kit n)

        4 ->
            Ok (single kit.code)

        5 ->
            Result.map2 (\a b -> Array.fromList [ a, b ]) (Kit.comment kit 1) (Kit.comment kit 2)

        _ ->
            Ok Array.empty


image : Kit -> Generator Node
image kit =
    let
        create src alt =
            Random.fromResult (node kit kit.image (Just (Named.fromList [ ( "src", String ("/" ++ String.fromInt src) ), ( "alt", alt ) ])) Array.empty)
    in
    Random.below 9
        |> Random.andThen
            (\src ->
                Random.below 2
                    |> Random.andThen
                        (\hasAlt ->
                            if hasAlt == 1 then
                                Random.andThen (String >> create src) (write { lines = False } 4)

                            else
                                create src Null
                        )
            )


inlineNode : Kit -> Generator Node
inlineNode kit =
    let
        markedText string =
            Random.below 16
                |> Random.andThen (someMarks kit >> Random.fromResult)
                |> Random.andThen (\marks -> text kit marks string)
    in
    Random.below 12
        |> Random.andThen
            (\kind ->
                case kind of
                    0 ->
                        image kit

                    1 ->
                        Random.fromResult (node kit kit.hardBreak Nothing Array.empty)

                    _ ->
                        writeSome { lines = False } 2 24 |> Random.andThen markedText
            )


{-| Text of `least` and up to `more` characters.
-}
writeSome : { lines : Bool } -> Int -> Int -> Generator String
writeSome options least more =
    Random.andThen (\extra -> write options (least + extra)) (Random.below more)


{-| Between one item and the given number of them.
-}
some : Int -> Generator a -> Generator (Array a)
some most generator =
    Random.andThen (\extra -> Random.array (1 + extra) generator) (Random.below most)


paragraph : Kit -> Generator Node
paragraph kit =
    generate kit kit.paragraph Nothing (some 4 (inlineNode kit))


listItem : Kit -> Int -> Generator Node
listItem kit depth =
    let
        addBlock first =
            Random.below 4
                |> Random.andThen
                    (\roll ->
                        if roll == 0 then
                            Random.map (\second -> Array.fromList [ first, second ]) (block kit (depth + 1))

                        else
                            Random.succeed (single first)
                    )
    in
    generate kit kit.listItem Nothing (Random.andThen addBlock (paragraph kit))


tableRow : Kit -> Generator Node
tableRow kit =
    let
        cell =
            generate kit kit.tableCell Nothing (Random.map single (paragraph kit))
    in
    generate kit kit.tableRow Nothing (Random.array 2 cell)


block : Kit -> Int -> Generator Node
block kit depth =
    Random.below
        (if depth < 2 then
            12

         else
            6
        )
        |> Random.andThen (blockOfKind kit depth)


blockOfKind : Kit -> Int -> Int -> Generator Node
blockOfKind kit depth kind =
    let
        plainText options least more =
            Random.map single (Random.andThen (text kit Array.empty) (writeSome options least more))

        withNumber name most continue =
            Random.andThen (\value -> continue (Just (Named.fromList [ ( name, Number (1 + value) ) ]))) (Random.below most)
    in
    if kind < 4 then
        paragraph kit

    else if kind == 4 then
        withNumber "level" 3 (\level -> generate kit kit.heading level (plainText { lines = False } 3 12))

    else if kind == 5 then
        generate kit kit.codeBlock Nothing (plainText { lines = True } 8 30)

    else if kind == 6 then
        Random.fromResult (node kit kit.horizontalRule Nothing Array.empty)

    else if kind == 7 then
        generate kit kit.blockquote Nothing (some 2 (block kit (depth + 1)))

    else if kind < 10 then
        generate kit kit.bulletList Nothing (some 4 (listItem kit depth))

    else if kind == 10 then
        withNumber "order" 9 (\order -> generate kit kit.orderedList order (some 4 (listItem kit depth)))

    else
        generate kit kit.table Nothing (some 2 (tableRow kit))


document : Kit -> Int -> Generator Node
document kit blocks =
    if blocks == 0 then
        ContentMatch.createAndFill kit.schema kit.doc
            |> Result.fromMaybe (RangeError "The document type cannot be filled")
            |> Random.fromResult

    else
        generate kit kit.doc Nothing (Random.array blocks (block kit 0))
