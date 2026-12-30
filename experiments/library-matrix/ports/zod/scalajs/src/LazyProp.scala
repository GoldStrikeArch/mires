package zod

/** Zod's `defineLazyInternal`: a fact about a schema, computed on first read and then kept. A recursive read gives
  * the default, and what was computed from it is not kept.
  */
final class LazyProp[A](default: A, compute: => A):
  private var known: Option[A] = None
  private var reading = false

  def value: A = known.getOrElse:
    if reading then
      LazyProp.broke = true
      default
    else
      reading = true
      val outer = LazyProp.broke
      LazyProp.broke = false
      val computed = compute
      if !LazyProp.broke then known = Some(computed)
      reading = false
      LazyProp.broke ||= outer
      computed

object LazyProp:
  /** Whether the computation in progress read a fact that is itself being computed. */
  private var broke = false
