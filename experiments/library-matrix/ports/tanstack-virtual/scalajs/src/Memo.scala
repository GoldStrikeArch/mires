package virtual

/** `memo` of virtual-core: the result stays until one of the dependencies changes identity. */
final class Memo[D <: AnyRef, R](same: (D, D) => Boolean, var result: R, var deps: D | Null = null):
  /** Stores the dependencies; true when the result has to be computed again. */
  def changed(next: D): Boolean =
    val previous = deps
    if previous != null && same(previous.asInstanceOf[D], next) then false
    else
      deps = next
      true
