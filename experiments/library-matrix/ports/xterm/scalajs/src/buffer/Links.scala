package xterm.buffer

import scala.collection.mutable

/** A row that is tracked while the list around it changes. */
final class Marker(var line: Int, val link: Link)

/** An OSC 8 link and the rows it is on. `key` is there for links that name an id. */
final class Link(val id: Int, val key: Option[LinkKey], val uri: String):
  val lines: mutable.ArrayBuffer[Marker] = mutable.ArrayBuffer.empty

final case class LinkKey(id: String, uri: String)

/** The markers of one buffer. */
final class Markers(links: LinkService) extends ListObserver:
  private val markers = mutable.ArrayBuffer.empty[Marker]

  def size: Int = markers.size

  def add(line: Int, link: Link): Marker =
    val marker = Marker(line, link)
    markers += marker
    marker

  def clearLine(line: Int): Unit = disposeIf(_.line == line)

  def clear(): Unit = disposeIf(_ => true)

  def onTrim(amount: Int): Unit = disposeIf { marker =>
    marker.line -= amount
    marker.line < 0
  }

  def onInsert(index: Int, amount: Int): Unit =
    for marker <- markers if marker.line >= index do marker.line += amount

  def onDelete(index: Int, amount: Int): Unit = disposeIf { marker =>
    val isDeleted = marker.line >= index && marker.line < index + amount
    if !isDeleted && marker.line > index then marker.line -= amount
    isDeleted
  }

  private def disposeIf(test: Marker => Boolean): Unit =
    if markers.nonEmpty then
      markers.filterInPlace { marker =>
        val isDisposed = test(marker)
        if isDisposed then
          marker.line = -1
          links.removeMarker(marker)
        !isDisposed
      }

final class LinkService:
  private val byKey = mutable.HashMap.empty[LinkKey, Link]
  private val byId = mutable.LinkedHashMap.empty[Int, Link]
  private var nextId = 1

  def links: Iterable[Link] = byId.values

  /** Registers a link on a row and returns its id; a link with a known id and URI is reused. */
  def register(markers: Markers, id: Option[String], uri: String, row: Int): Int =
    val key = id.map(LinkKey(_, uri))
    key.flatMap(byKey.get) match
      case Some(link) =>
        addLine(markers, link.id, row)
        link.id
      case None =>
        val link = Link(nextId, key, uri)
        nextId += 1
        link.lines += markers.add(row, link)
        key.foreach(byKey(_) = link)
        byId(link.id) = link
        link.id

  /** Marks a row as part of a link unless it already is. */
  def addLine(markers: Markers, linkId: Int, row: Int): Unit =
    for link <- byId.get(linkId) if !link.lines.exists(_.line == row) do link.lines += markers.add(row, link)

  def removeMarker(marker: Marker): Unit =
    val link = marker.link
    link.lines -= marker
    if link.lines.isEmpty then
      link.key.foreach(byKey.remove)
      byId.remove(link.id)
