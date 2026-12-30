module Gesture exposing (Handle(..), Modifiers, isCorner, isHorizontal, isVertical, movesEast, movesNorth, movesSouth, movesWest)


{-| The eight handles around a selection.
-}
type Handle
    = N
    | S
    | E
    | W
    | NE
    | NW
    | SE
    | SW


{-| The modifier keys.
-}
type alias Modifiers =
    { discreteAngle : Bool, fromCenter : Bool, keepRatio : Bool }


movesEast : Handle -> Bool
movesEast handle =
    handle == E || handle == NE || handle == SE


movesWest : Handle -> Bool
movesWest handle =
    handle == W || handle == NW || handle == SW


movesNorth : Handle -> Bool
movesNorth handle =
    handle == N || handle == NE || handle == NW


movesSouth : Handle -> Bool
movesSouth handle =
    handle == S || handle == SE || handle == SW


isHorizontal : Handle -> Bool
isHorizontal handle =
    movesEast handle || movesWest handle


isVertical : Handle -> Bool
isVertical handle =
    movesNorth handle || movesSouth handle


isCorner : Handle -> Bool
isCorner handle =
    isHorizontal handle && isVertical handle
