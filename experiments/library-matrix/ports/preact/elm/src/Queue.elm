module Queue exposing (Queue, empty, fromList, isEmpty, length, pop, push, toList)

{-| First in, first out, with the length at hand as Preact has it.
-}


type Queue a
    = Queue Int (List a) (List a)


empty : Queue a
empty =
    Queue 0 [] []


fromList : List a -> Queue a
fromList items =
    Queue (List.length items) items []


toList : Queue a -> List a
toList (Queue _ front back) =
    front ++ List.reverse back


isEmpty : Queue a -> Bool
isEmpty queue =
    length queue == 0


length : Queue a -> Int
length (Queue count _ _) =
    count


push : a -> Queue a -> Queue a
push item (Queue count front back) =
    Queue (count + 1) front (item :: back)


pop : Queue a -> Maybe ( a, Queue a )
pop (Queue count front back) =
    case front of
        item :: rest ->
            Just ( item, Queue (count - 1) rest back )

        [] ->
            case List.reverse back of
                item :: rest ->
                    Just ( item, Queue (count - 1) rest [] )

                [] ->
                    Nothing
