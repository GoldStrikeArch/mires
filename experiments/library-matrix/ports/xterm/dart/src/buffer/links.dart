import 'circular_list.dart';

/// A row that is tracked while the list around it changes.
class Marker {
  Marker(this.line, this.link);

  int line;
  final Link link;
}

/// An OSC 8 link and the rows it is on.
class Link {
  Link(this.id, this.key, this.uri);

  final int id;

  /// `id;;uri`, for links that name an id.
  final String? key;
  final String uri;
  final List<Marker> lines = [];
}

/// The markers of one buffer.
class Markers implements ListObserver {
  Markers(this._links);

  final LinkService _links;
  final List<Marker> _markers = [];

  int get length => _markers.length;

  Marker add(int line, Link link) {
    final marker = Marker(line, link);
    _markers.add(marker);
    return marker;
  }

  void clearLine(int line) => _disposeWhere((marker) => marker.line == line);

  void clear() => _disposeWhere((_) => true);

  @override
  void onTrim(int amount) => _disposeWhere((marker) {
    marker.line -= amount;
    return marker.line < 0;
  });

  @override
  void onInsert(int index, int amount) {
    for (final marker in _markers) {
      if (marker.line >= index) marker.line += amount;
    }
  }

  @override
  void onDelete(int index, int amount) => _disposeWhere((marker) {
    if (marker.line >= index && marker.line < index + amount) return true;
    if (marker.line > index) marker.line -= amount;
    return false;
  });

  void _disposeWhere(bool Function(Marker) test) => _markers.removeWhere((marker) {
    if (!test(marker)) return false;
    marker.line = -1;
    _links._removeMarker(marker);
    return true;
  });
}

class LinkService {
  final Map<String, Link> _byKey = {};
  final Map<int, Link> _byId = {};
  int _nextId = 1;

  Iterable<Link> get links => _byId.values;

  /// Registers a link on a row and returns its id; a link with a known id and URI is reused.
  int register(Markers markers, {required String? id, required String uri, required int row}) {
    final key = id == null ? null : '$id;;$uri';
    final known = _byKey[key];
    if (known != null) {
      addLine(markers, known.id, row);
      return known.id;
    }
    final link = Link(_nextId++, key, uri);
    link.lines.add(markers.add(row, link));
    if (key != null) _byKey[key] = link;
    _byId[link.id] = link;
    return link.id;
  }

  /// Marks a row as part of a link unless it already is.
  void addLine(Markers markers, int linkId, int row) {
    final link = _byId[linkId];
    if (link == null) return;
    if (link.lines.every((marker) => marker.line != row)) link.lines.add(markers.add(row, link));
  }

  void _removeMarker(Marker marker) {
    final link = marker.link;
    if (!link.lines.remove(marker) || link.lines.isNotEmpty) return;
    _byKey.remove(link.key);
    _byId.remove(link.id);
  }
}
