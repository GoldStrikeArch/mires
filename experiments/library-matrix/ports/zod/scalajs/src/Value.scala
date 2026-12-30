// The untyped JavaScript values Zod reads and builds, and the host functions it calls on them.

package zod

import scala.scalajs.js
import scala.scalajs.js.annotation.{JSBracketAccess, JSGlobal}

type Items = js.Array[js.Any]

/** An object that is read by key. Unlike a `js.Dictionary` it gives `undefined` for an absent key, and what the object
  * inherits.
  */
@js.native
trait Fields extends js.Object:
  @JSBracketAccess def apply(key: String): js.Any = js.native
  @JSBracketAccess def update(key: String, value: js.Any): Unit = js.native

val undefined: js.Any = js.undefined

/** Matches an array. */
object Items:
  def unapply(value: Any): Option[Items] = value match
    case items: js.Array[?] => Some(items.asInstanceOf[Items])
    case _ => None

/** Matches an object that is neither `null` nor an array. */
object Fields:
  def unapply(value: Any): Option[Fields] =
    val isFields = js.typeOf(value) == "object" && value != null && !js.Array.isArray(value.asInstanceOf[js.Any])
    Option.when(isFields)(value.asInstanceOf[Fields])

/** Matches a function, which only a name an input object inherits gives, such as `toString`. */
object Callable:
  def unapply(value: Any): Option[Fields] =
    Option.when(js.typeOf(value) == "function")(value.asInstanceOf[Fields])

@js.native
@JSGlobal("Reflect")
private object Reflect extends js.Object:
  def ownKeys(target: Fields): js.Array[String] = js.native
  def has(target: Fields, key: String): Boolean = js.native

@js.native
@JSGlobal("URL")
object HostUrl extends js.Object:
  def canParse(text: String): Boolean = js.native

@js.native
@JSGlobal("Object.prototype")
private object ObjectPrototype extends js.Object:
  val hasOwnProperty: js.ThisFunction1[js.Any, String, Boolean] = js.native
  val propertyIsEnumerable: js.ThisFunction1[js.Any, String, Boolean] = js.native

@js.native
@JSGlobal
final class WeakMap[K <: js.Object, V] extends js.Object:
  def get(key: K): js.UndefOr[V] = js.native
  def set(key: K, value: V): this.type = js.native

@js.native
@JSGlobal
final class WeakSet[V <: js.Any] extends js.Object:
  def add(value: V): this.type = js.native
  def has(value: V): Boolean = js.native

@js.native
private trait HostText extends js.Any:
  def trim(): String = js.native

def newFields(): Fields = (new js.Object).asInstanceOf[Fields]

extension (text: String)
  /** Scala's own `trim` removes other characters. */
  def jsTrim: String = text.asInstanceOf[HostText].trim()

extension (fields: Fields)
  def fieldNames: js.Array[String] = js.Object.keys(fields)
  def ownKeys: js.Array[String] = Reflect.ownKeys(fields)
  def has(key: String): Boolean = Reflect.has(fields, key)
  def hasOwn(key: String): Boolean = ObjectPrototype.hasOwnProperty(fields, key)
  def isEnumerable(key: String): Boolean = ObjectPrototype.propertyIsEnumerable(fields, key)

  /** Zod's `isPlainObject`: not an instance of a class. */
  def isPlain: Boolean = fields("constructor") match
    case Callable(constructor) =>
      constructor("prototype") match
        case Fields(prototype) => prototype.hasOwn("isPrototypeOf")
        case _ => false
    case _ => true

  /** The name of the class of an object that is not a plain one. */
  def className: Option[String] =
    val isPlain = js.Object.getPrototypeOf(fields) eq js.Object.getPrototypeOf(new js.Object)
    fields("constructor") match
      case Callable(constructor) if !isPlain => Some(asText(constructor("name")))
      case _ => None

def asText(value: js.Any): String = js.Dynamic.global.String(value).asInstanceOf[String]
def asNumber(value: js.Any): Double = js.Dynamic.global.Number(value).asInstanceOf[Double]
def asBoolean(value: js.Any): Boolean = js.Dynamic.global.Boolean(value).asInstanceOf[Boolean]

/** `length` of any value that has one, which need not be a number. */
def lengthOf(value: js.Any): Option[js.Any] =
  if value == null || js.isUndefined(value) then None
  else Some(value.asInstanceOf[Fields]("length")).filterNot(js.isUndefined)

/** Zod's `shallowClone`, for the values a default can have here. */
def shallowClone(value: js.Any): js.Any = value match
  case Fields(fields) if fields.isPlain => js.Object.assign(new js.Object, fields)
  case Items(items) => items.jsSlice()
  case _ => value
