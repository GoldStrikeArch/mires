package prosemirror

import scala.collection.immutable.ListMap

/** An attribute value, and what documents and steps are serialized to. All numbers are integers. */
enum Json:
  case Null
  case Bool(value: Boolean)
  case Num(value: Int)
  case Str(value: String)
  case Arr(items: Seq[Json])
  case Obj(fields: ListMap[String, Json])

  /** The name that `validate` specifications use for the type of the value. */
  def typeName: String = this match
    case Null => "null"
    case Bool(_) => "boolean"
    case Num(_) => "number"
    case Str(_) => "string"
    case Arr(_) | Obj(_) => "object"

  def get(name: String): Option[Json] = this match
    case Obj(fields) => fields.get(name)
    case _ => None

  def string(name: String): Option[String] = get(name).collect { case Str(value) => value }

  def int(name: String): Option[Int] = get(name).collect { case Num(value) => value }

  /** The attributes in the field `attrs` of a serialized node or mark. */
  def attrs: Option[Attrs] = get("attrs").collect { case Obj(fields) => fields }

object Json:
  def obj(fields: (String, Json)*): Json = Obj(ListMap(fields*))

/** Attribute values by name, in the order of the schema. */
type Attrs = ListMap[String, Json]

def attrs(values: (String, Json)*): Attrs = ListMap(values*)
