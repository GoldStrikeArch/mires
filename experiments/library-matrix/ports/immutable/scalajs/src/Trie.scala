// TrieUtils.js: the constants and small tools that the map and the list share.
package immutable

import scala.scalajs.js

final val Shift = 5
final val Size = 32
final val Mask = 31

/** `OwnerID`: an identity. A `withMutations` session changes the nodes with its owner in place. */
final class Owner

/** `MakeRef`: a flag that an update sets for its caller. */
final class Ref:
  var value = false

/** `array(idx) = value`, where `idx` may be past the end: the slots in between become `hole`.
  * The small functions of this port are @inline because a call on an object goes through its accessor.
  */
@inline def put[A](array: js.Array[A], idx: Int, value: A, hole: A): Unit =
  while array.length < idx do array.push(hole)
  if idx < array.length then array(idx) = value else array.push(value)
