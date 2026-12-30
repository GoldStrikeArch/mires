module Side exposing (differences, everything, isInnerDifferent, refresh)

{-| One side of a delta: some properties of an element. The package loops over the keys of an object.
-}

import Element exposing (Element, Update)


{-| All properties of an element.
-}
everything : Element -> Update
everything element =
    { x = Just element.x
    , y = Just element.y
    , width = Just element.width
    , height = Just element.height
    , angle = Just element.angle
    , points = Just element.points
    , backgroundColor = Just element.backgroundColor
    , strokeWidth = Just element.strokeWidth
    , roundness = Just element.roundness
    , groupIds = Just element.groupIds
    , index = element.index
    , isDeleted = Just element.isDeleted
    , version = Just element.version
    , versionNonce = Just element.versionNonce
    }


{-| The properties of the first element that are different in the second one.
-}
differences : Element -> Element -> Update
differences element other =
    { x = changedIn .x element other
    , y = changedIn .y element other
    , width = changedIn .width element other
    , height = changedIn .height element other
    , angle = changedIn .angle element other
    , points = changedIn .points element other
    , backgroundColor = changedIn .backgroundColor element other
    , strokeWidth = changedIn .strokeWidth element other
    , roundness = changedIn .roundness element other
    , groupIds = changedIn .groupIds element other
    , index = Maybe.andThen identity (changedIn .index element other)
    , isDeleted = changedIn .isDeleted element other
    , version = changedIn .version element other
    , versionNonce = changedIn .versionNonce element other
    }


changedIn : (Element -> a) -> Element -> Element -> Maybe a
changedIn get element other =
    if get element == get other then
        Nothing

    else
        Just (get element)


{-| The same properties as the side has, with the values of the element.
-}
refresh : Element -> Update -> Update
refresh element side =
    { x = Maybe.map (always element.x) side.x
    , y = Maybe.map (always element.y) side.y
    , width = Maybe.map (always element.width) side.width
    , height = Maybe.map (always element.height) side.height
    , angle = Maybe.map (always element.angle) side.angle
    , points = Maybe.map (always element.points) side.points
    , backgroundColor = Maybe.map (always element.backgroundColor) side.backgroundColor
    , strokeWidth = Maybe.map (always element.strokeWidth) side.strokeWidth
    , roundness = Maybe.map (always element.roundness) side.roundness
    , groupIds = Maybe.map (always element.groupIds) side.groupIds
    , index = Maybe.andThen (always element.index) side.index
    , isDeleted = Maybe.map (always element.isDeleted) side.isDeleted
    , version = Maybe.map (always element.version) side.version
    , versionNonce = Maybe.map (always element.versionNonce) side.versionNonce
    }


{-| Does any property that both sides have differ?
-}
isInnerDifferent : Update -> Update -> Bool
isInnerDifferent a b =
    differs a.x b.x
        || differs a.y b.y
        || differs a.width b.width
        || differs a.height b.height
        || differs a.angle b.angle
        || differs a.points b.points
        || differs a.backgroundColor b.backgroundColor
        || differs a.strokeWidth b.strokeWidth
        || differs a.roundness b.roundness
        || differs a.groupIds b.groupIds
        || differs a.index b.index
        || differs a.isDeleted b.isDeleted
        || differs a.version b.version
        || differs a.versionNonce b.versionNonce


differs : Maybe a -> Maybe a -> Bool
differs a b =
    a /= Nothing && b /= Nothing && a /= b
