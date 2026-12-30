// Width of a character and whether it joins the one before it.
type properties

// There is no character to join.
let none: properties

let make: (int, ~preceding: properties) => properties

let width: properties => int

let shouldJoin: properties => bool
