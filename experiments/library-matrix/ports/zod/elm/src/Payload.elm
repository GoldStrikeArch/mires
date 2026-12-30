module Payload exposing (Event(..), Payload, adopt, fail, finish, hear, isAborted, isExplicitlyAborted, start)

import Host exposing (Query)
import Issue exposing (Issue, PathKey, Resume(..), ZodIssue)
import Value exposing (Value)


{-| What a parser has to tell the program besides its result: a host operation it assumed passed, or an error that Zod throws.
-}
type Event
    = Asked Query
    | Thrown String


{-| `issues` has the latest one first.
-}
type alias Payload =
    { value : Value, issues : List Issue, aborted : Bool, events : List Event }


start : Value -> Payload
start value =
    { value = value, issues = [], aborted = False, events = [] }


fail : Issue -> Payload -> Payload
fail issue payload =
    { payload | issues = issue :: payload.issues }


{-| Takes over the issues of a child at the key: `push(...prefixIssues(key, issues))`.
-}
adopt : PathKey -> List Issue -> Payload -> Payload
adopt key issues payload =
    { payload | issues = List.map (Issue.prefix key) issues ++ payload.issues }


{-| Takes over the events of a child.
-}
hear : Payload -> Payload -> Payload
hear child payload =
    if List.isEmpty child.events then
        payload

    else
        { payload | events = child.events ++ payload.events }


isAborted : Payload -> Bool
isAborted payload =
    payload.aborted || List.any (\issue -> issue.resume /= Resumes) payload.issues


isExplicitlyAborted : Payload -> Bool
isExplicitlyAborted payload =
    payload.aborted || List.any (\issue -> issue.resume == Stops) payload.issues


finish : Value -> Payload -> List ZodIssue
finish undefined payload =
    List.reverse payload.issues |> List.map (Issue.finish undefined)
