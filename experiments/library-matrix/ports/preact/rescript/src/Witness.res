// Typed injection into one universal type, so that components with different props, states and hook
// values can live in one tree without casts.
type univ = ..
type t<'a> = {inject: 'a => univ, project: univ => 'a}

exception Mismatch

let make = (type a, ()): t<a> => {
  module Case = {
    type univ += Value(a)
  }
  {
    inject: value => Case.Value(value),
    project: value =>
      switch value {
      | Case.Value(value) => value
      | _ => throw(Mismatch)
      },
  }
}
