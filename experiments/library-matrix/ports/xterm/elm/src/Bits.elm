module Bits exposing (clear, has, set)

{-| Flags in packed words. -}

import Bitwise


has : Int -> Int -> Bool
has flag word =
    Bitwise.and flag word /= 0


set : Int -> Int -> Int
set flag word =
    Bitwise.or flag word


clear : Int -> Int -> Int
clear flag word =
    Bitwise.and (Bitwise.complement flag) word
